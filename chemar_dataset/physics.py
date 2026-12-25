"""Химические источники, UV-равновесие и проверки сохранённых состояний."""

import numpy as np
import pyarrow.csv as csv
from scipy.optimize import least_squares

from .mechanism import P_STD, R


def read_trajectory(path, mechanism):
    table = csv.read_csv(path, read_options=csv.ReadOptions(use_threads=False))

    def values(*names):
        if len(names) == 1:
            return np.asarray(table[names[0]].to_numpy(), dtype=np.float64)
        return np.column_stack([values(name) for name in names])

    t = values("time_s")
    temperature = values("temperature_K")
    rho = values("density_kg_m3")
    c = values(*(f"c_{s}_mol_m3" for s in mechanism.names))
    h, u, entropy, cp_molar = mechanism.thermo(temperature)
    forward, reverse, net = (
        values(*(f"reaction_{j}_{suffix}_mol_m3_s" for j in range(1, len(mechanism.reactions) + 1)))
        for suffix in ("forward", "reverse", "net")
    )
    molar_source = net @ mechanism.nu.T
    mass_source = molar_source * mechanism.mass
    cp = (c*cp_molar).sum(axis=1) / rho
    cv = (c*(cp_molar - R)).sum(axis=1) / rho
    q_u = -(molar_source*u).sum(axis=1)
    q_h = -(molar_source*h).sum(axis=1)
    y = values(*(f"mass_fraction_{s}" for s in mechanism.names))
    x = values(*(f"mole_fraction_{s}" for s in mechanism.names))
    return dict(t=t, temperature=temperature, rho=rho, c=c, x=x, y=y,
                p=values("pressure_Pa"), h=values("specific_enthalpy_J_kg"),
                u=values("specific_internal_energy_J_kg"), entropy=values("specific_entropy_J_kg_K"),
                molar_mass=values("mean_molar_mass_kg_mol"), cp=cp, cv=cv, q_u=q_u, q_h=q_h,
                dTdt=q_u/(rho*cv), source=mass_source, dYdt=mass_source/rho[:, None],
                forward=forward, reverse=reverse, net=net, M=c.sum(axis=1),
                thermo_h=h, thermo_u=u, thermo_s=entropy)


def row_max(values):
    return np.max(np.abs(values), axis=1)


def rate_check(data, m):
    t, c = data["temperature"], data["c"]
    gibbs = data["thermo_h"] - t[:, None]*data["thermo_s"]
    forward, reverse = data["forward"], data["reverse"]
    error = np.zeros(len(t))
    for j, reaction in enumerate(m.reactions):
        a = reaction["forward"]
        kf = a["A"] * t**a["n"] * np.exp(-a["activation_temperature_K"]/t)
        log_kc = -(gibbs @ m.nu[:, j])/(R*t) + m.nu[:, j].sum()*np.log(P_STD/(R*t))
        multiplier = data["M"] if m.third_body[j] else 1
        expected_forward = kf*np.prod(c**m.left[:, j], axis=1)*multiplier
        expected_reverse = kf*np.exp(-log_kc)*np.prod(c**m.right[:, j], axis=1)*multiplier
        scale = np.maximum(np.maximum(forward[:, j], reverse[:, j]), 1.0)
        error = np.maximum(error, np.maximum(np.abs(expected_forward - forward[:, j]),
                                             np.abs(expected_reverse - reverse[:, j]))/scale)
    return error


def verify(data, mechanism, options):
    c, rho, y, x = (data[key] for key in ("c", "rho", "y", "x"))
    mass_flow = data["source"]
    molar_flow = mass_flow / mechanism.mass
    element = c @ mechanism.atoms
    element_flow = molar_flow @ mechanism.atoms
    n2 = mechanism.names.index("N2")
    mass_scale = np.maximum(1.0, np.abs(mass_flow).sum(axis=1))
    atom_scale = np.maximum(1.0, np.abs(molar_flow) @ mechanism.atoms)
    reconstructed_u = (c*data["thermo_u"]).sum(axis=1) / rho
    reconstructed_heat = -(molar_flow*data["thermo_u"]).sum(axis=1)
    net = data["forward"] - data["reverse"]
    reconstruction = (net @ mechanism.nu.T)*mechanism.mass
    pressure = R*data["temperature"]*c.sum(axis=1)
    invalid = sum(np.size(values) - np.count_nonzero(np.isfinite(values)) for values in data.values())
    residuals = {
        "mass": np.abs((c @ mechanism.mass) - rho)/rho,
        "mass_fraction_sum": np.abs(y.sum(axis=1) - 1),
        "mole_fraction_sum": np.abs(x.sum(axis=1) - 1),
        "mass_fraction_definition": row_max(y - c*mechanism.mass/rho[:, None]),
        "negative_concentration": np.maximum(0, -c.min(axis=1)),
        "energy": np.abs(reconstructed_u - data["u"][0])/max(1.0, abs(data["u"][0])),
        "density": np.abs(rho - rho[0])/rho[0],
        "nitrogen_fraction": np.abs(y[:, n2] - y[0, n2]),
        "nitrogen_source": np.abs(mass_flow[:, n2]),
        "source_mass_balance": np.abs(mass_flow.sum(axis=1))/mass_scale,
        "source_H_balance": np.abs(element_flow[:, 0])/atom_scale[:, 0],
        "source_O_balance": np.abs(element_flow[:, 1])/atom_scale[:, 1],
        "source_N_balance": np.abs(element_flow[:, 2])/atom_scale[:, 2],
        "equation_of_state": np.abs(pressure - data["p"])/pressure,
        "temperature_equation": np.abs(data["dTdt"]*rho*data["cv"] - reconstructed_heat)
                                /np.maximum(1.0, np.abs(reconstructed_heat)),
        "reaction_net_balance": row_max(net - data["net"])/np.maximum(1.0, row_max(data["forward"] + data["reverse"])),
        "sources_from_rates": row_max(mass_flow - reconstruction)/mass_scale,
        "mass_action_rates": rate_check(data, mechanism),
    }
    for i, label in enumerate("HON"):
        residuals[f"element_{label}"] = np.abs(element[:, i] - element[0, i])/max(1.0, abs(element[0, i]))
    result = {"nonfinite_values": int(invalid), "nonincreasing_intervals": int(np.sum(np.diff(data["t"]) <= 0))}
    passed = not any(result.values())
    for key, values in residuals.items():
        threshold = options.get(f"{key}_tolerance", options["tolerance"])
        if key == "mass_action_rates":
            threshold = options["rate_tolerance"]
        maximum, mean = float(np.max(values)), float(np.mean(values))
        result[f"{key}_max"] = maximum if np.isfinite(maximum) else None
        result[f"{key}_mean"] = mean if np.isfinite(mean) else None
        passed &= bool(np.isfinite(maximum) and maximum <= threshold)
    result["passed"] = passed
    return result


def equilibrium(data, m):
    """Решить независимо алгебраическую задачу UV по потенциалам элементов."""
    totals = data["c"][0] @ m.atoms
    active_elements = totals > 0
    usable = np.all(m.atoms[:, ~active_elements] == 0, axis=1)
    atoms = m.atoms[usable][:, active_elements]
    initial = totals[active_elements]
    e0 = data["u"][0] * data["rho"][0]
    scale = max(abs(e0), R*data["temperature"][0]*data["M"][0], 1.0)

    def at(temperature):
        h, u, s, _ = m.thermo(temperature)
        return (h[0, usable] - temperature*s[0, usable])/(R*temperature), u[0, usable]

    temperature_guess = data["temperature"][-1]
    gibbs, _ = at(temperature_guess)
    terminal = data["c"][-1, usable]
    if np.count_nonzero(terminal > 0) < len(initial):
        return None
    positive = terminal > 0
    potentials = np.linalg.lstsq(atoms[positive], gibbs[positive] + np.log(
        terminal[positive]*R*temperature_guess/P_STD), rcond=None)[0]

    def state(variables):
        temperature = variables[-1]*1000
        gibbs_local, u = at(temperature)
        log_c = atoms @ variables[:-1] - gibbs_local + np.log(P_STD/(R*temperature))
        # Guard trial points of the nonlinear solver, never the returned state.
        concentration = np.exp(np.minimum(log_c, 80))
        return temperature, concentration, u, log_c

    def residual(variables):
        _, c, u, _ = state(variables)
        return np.r_[np.log((c @ atoms)/initial), (c @ u - e0)/scale]

    fit = least_squares(residual, np.r_[potentials, temperature_guess/1000],
                        bounds=(np.r_[np.full(len(initial), -np.inf), m.tmin/1000],
                                np.r_[np.full(len(initial), np.inf), m.tmax/1000]),
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=250)
    temperature, concentrations, _, log_c = state(fit.x)
    error = float(np.max(np.abs(fit.fun)))
    if error > 1e-8 or np.any(log_c >= 80):
        return None
    fractions = np.zeros(len(m.names))
    fractions[usable] = concentrations*m.mass[usable]/data["rho"][0]
    return float(temperature), fractions, error


def crossing(t, value, target):
    hits = np.flatnonzero(value >= target)
    if not len(hits):
        return None
    i = hits[0]
    if not i:
        return float(t[0])
    weight = (target - value[i - 1])/(value[i] - value[i - 1])
    return float(t[i - 1] + weight*(t[i] - t[i - 1]))


def diagnostics(data, m, options):
    t, temperature = data["t"], data["temperature"]
    uv = equilibrium(data, m)
    start = temperature[0]
    ignition = crossing(t, temperature, start + options["ignition_temperature_rise_K"])
    tail = t >= t[-1]*(1 - options["tail_fraction"])
    tail_temperature = float(np.max(np.abs(data["dTdt"][tail])))
    tail_source = float(np.max(np.abs(data["dYdt"][tail])))
    settled = (uv is not None
               and abs(temperature[-1] - uv[0]) <= options["equilibrium_temperature_error_K"]
               and np.max(np.abs(data["y"][-1] - uv[1])) <= options["equilibrium_mass_fraction_error"]
               and tail_temperature <= options["tail_max_temperature_rate_K_s"]
               and tail_source <= options["tail_max_mass_fraction_rate_s"])
    result = dict(ignition_time_s=ignition, ignition_status="ignited" if ignition is not None else "not_reached",
                  relaxation_status="verified" if settled else "equilibrium_unavailable" if uv is None else "not_reached",
                  temperature_rate_peak_time_s=float(t[np.argmax(data["dTdt"])]),
                  heat_release_peak_time_s=float(t[np.argmax(data["q_u"])]),
                  max_temperature_K=float(temperature.max()), final_temperature_K=float(temperature[-1]),
                  equilibrium_temperature_K=uv[0] if uv else None, equilibrium_residual=uv[2] if uv else None,
                  max_pressure_Pa=float(data["p"].max()), final_pressure_Pa=float(data["p"][-1]),
                  tail_max_temperature_rate_K_s=tail_temperature, tail_max_mass_fraction_rate_s=tail_source)
    for name in options["radicals"]:
        fraction = data["y"][:, m.names.index(name)]
        peak = int(fraction.argmax())
        result[f"peak_Y_{name}"] = float(fraction[peak])
        result[f"peak_time_{name}_s"] = float(t[peak]) if fraction[peak] > 0 else None
    for level in options["progress_percent"]:
        result[f"progress_{level}_s"] = crossing(t, temperature, start + level/100*(uv[0] - start)) if uv and uv[0] > start else None
    lo, hi = (result.get(f"progress_{level}_s") for level in (10, 90))
    result["front_duration_s"] = hi - lo if hi is not None and lo is not None else None
    result["progress_status"] = "undefined_equilibrium" if uv is None or uv[0] <= start else (
        "complete" if all(result[f"progress_{level}_s"] is not None for level in options["progress_percent"]) else "partial")
    return result

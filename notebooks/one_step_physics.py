"""Термодинамика G0, квадратура времени и независимая проверка через CHEMAR."""
import ctypes as ct

import numpy as np
import yaml

import kinetic_study as k

out = k.out / "one_step_nn"
folder = out / "constant"
names = ["H2", "O2", "H2O", "N2"]
features = ["temperature_K", "density_kg_m3", "phi", "x_N2"]
species = dict(model="Glushko_Gurvich", species=[k.d.thermo[s] for s in names])
reaction = dict(id=1, name="G0", reversible=True,
                reactants={"H2": 2, "O2": 1}, products={"H2O": 2})
m = k.Mechanism(species, {"reactions": [reaction]})
nu = m.nu[:, 0]
native = k.native_solver("simulate_arrhenius")


def export(A, Ta):
    """Записываем самостоятельный вариант CHEMAR с общей парой коэффициентов."""
    initial = yaml.safe_load((k.d.meta / "initial_template.yaml").read_bytes())
    initial.update(temperature_K=1100., density_kg_m3=.18, time_end_s=.001,
                   mole_fractions={"H2": .4, "O2": .2, "N2": .4},
                   reverse_rates="thermodynamic")
    initial["solver"].update(theta=.5, relative_tolerance=1e-8, max_step_s=1e-6,
                             absolute_tolerance_mol_m3=1e-11, nonlinear_tolerance=.001)
    initial["output"] = {"csv": "output/reduction/one_step_nn/example.csv", "save_every": 1}
    forward = dict(A=float(A), n=0., activation_temperature_K=float(Ta))
    mechanism = dict(units="SI_mol_m_s_K", reactions=[dict(reaction, forward=forward)])
    folder.mkdir(parents=True, exist_ok=True)
    for name, obj in [("initial", initial), ("species", species), ("reactions", mechanism)]:
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf8")


def initial_c(rows):
    x = np.array([[getattr(r, "X0_"+s) for s in names] for r in rows])
    rho = np.array([r.density_kg_m3 for r in rows])
    np.testing.assert_allclose(x.sum(axis=1), 1., rtol=1e-13)
    return x * (rho / (x @ m.mass))[:, None]


def reaction_terms(T, c, h, entropy):
    log_kc = -((h - T[:, None]*entropy) @ nu)/(k.R*T)
    log_kc += nu.sum()*np.log(k.P_STD/(k.R*T))
    return c[:, 0]**2*c[:, 1], c[:, 2]**2*np.exp(-log_kc)


def driving_force(T, c, h, entropy):
    forward, reverse = reaction_terms(T, c, h, entropy)
    return forward - reverse


def equilibrium(rows):
    """Равновесие G0 при заданных U и V, независимо от интегратора и Аррениуса."""
    c0 = initial_c(rows)
    t0 = np.array([row.temperature_K for row in rows])
    U0 = (c0*m.thermo(t0)[1]).sum(axis=1)
    u_max = m.thermo(m.tmax)[1][0]
    extent_at_tmax = (U0-c0 @ u_max)/(nu @ u_max)
    limit = np.minimum.reduce([c0[:, 0]/2, c0[:, 1], extent_at_tmax*(1-1e-12)])

    def state(fraction):
        c = c0 + (limit*fraction)[:, None]*nu
        T = t0.copy()
        t_low, t_high = t0.copy(), np.full_like(t0, m.tmax)
        for _ in range(64):
            h, u, entropy, cp = m.thermo(T)
            residual = (c*u).sum(axis=1) - U0
            cv = (c*(cp-k.R)).sum(axis=1)
            if not np.isfinite(cv).all() or (cv <= 0).any():
                raise ValueError("Некорректная теплоёмкость при поиске равновесия")
            step = residual/cv
            done = abs(step) <= 1e-9
            if done.all():
                return T, c, reaction_terms(T, c, h, entropy), residual
            t_low = np.where(residual < 0, T, t_low)
            t_high = np.where(residual > 0, T, t_high)
            proposal = T-step
            inside = (proposal >= t_low) & (proposal <= t_high)
            T = np.where(done, T, np.where(inside, proposal, (t_low+t_high)/2))
        raise ValueError("Восстановление температуры из U не сошлось")

    low, high = np.zeros_like(t0), np.ones_like(t0)
    _, _, (f_low, r_low), _ = state(low)
    _, _, (f_high, r_high), _ = state(high)
    if not ((f_low > r_low).all() and (f_high < r_high).all()):
        raise ValueError("Корень G0 не заключён в допустимом интервале степени реакции")
    for _ in range(48):
        mid = (low + high)/2
        _, _, (forward, reverse), _ = state(mid)
        positive = forward > reverse
        low = np.where(positive, mid, low)
        high = np.where(positive, high, mid)

    T, c, (forward, reverse), residual = state((low + high)/2)
    balance = abs(forward-reverse)/(forward+reverse)
    energy = abs(residual)/np.maximum(abs(U0), 1.)
    result = np.column_stack([T, c, balance, energy])
    if (not np.isfinite(result).all() or c.min() < 0
            or balance.max() > 1e-9 or energy.max() > 1e-9):
        raise ValueError("Нарушены условия равновесия G0")
    return result


def state_at_temperature(c0, energy, T):
    """Состав и термоданные вдоль G0 при постоянной объёмной энергии."""
    h, u, entropy, cp = m.thermo(T)
    delta_u = u @ nu
    xi = (energy - (c0*u).sum(axis=1))/delta_u
    c = c0 + xi[:, None]*nu
    cv = (c*(cp-k.R)).sum(axis=1)
    return c, cv, delta_u, driving_force(T, c, h, entropy)


def interval_quadrature(rows, low, high, order=16):
    """Узлы и веса dt = dξ / r, без множителя 1/k(T)."""
    if low.shape != high.shape or low.shape[0] != len(rows) or not (high > low).all():
        raise ValueError("Некорректные температурные интервалы квадратуры")
    t0 = np.array([r.temperature_K for r in rows])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = (high - low)[:, :, None]/2
    T = (low[:, :, None] + half*(1 + nodes)).ravel()
    dT = (half*weights).ravel()

    # При заданной T состав однозначно находится из сохранения U.
    c0 = initial_c(rows)
    energy = (c0*m.thermo(t0)[1]).sum(axis=1)
    repeat = low.shape[1]*order
    c, cv, delta_u, force = state_at_temperature(
        np.repeat(c0, repeat, axis=0), np.repeat(energy, repeat), T)
    if c.min() < 0 or force.min() <= 0 or cv.min() <= 0 or delta_u.max() >= 0:
        raise ValueError("Интервал выходит за монотонную ветвь нагрева G0")
    weight = -dT*cv/(delta_u*force)
    shape = (*low.shape, order)
    return T.reshape(shape), weight.reshape(shape)


def quadrature(rows, order=16):
    """Задержка воспламенения и ширина фронта."""
    t0 = np.array([r.temperature_K for r in rows])
    rise = np.array([r.equilibrium_temperature_K for r in rows]) - t0
    low = np.column_stack([t0, t0 + .10*rise])
    high = np.column_stack([t0 + 100, t0 + .90*rise])
    return interval_quadrature(rows, low, high, order)


def run(row, A, Ta, tol=1e-8, max_step=1e-6):
    """Передаём в CHEMAR только начальное состояние, горизонт и коэффициенты."""
    params = np.array([A, 0., Ta], dtype=float)
    if not np.isfinite(params).all() or A <= 0 or Ta < 0:
        raise ValueError("Ожидались конечные A > 0 и Ta ≥ 0")
    buf = np.empty((20000, 12))
    stats = np.empty(5)
    error = ct.create_string_buffer(1024)
    n = native(str(folder).encode(), 4, initial_c([row])[0], row.temperature_K,
               row.density_kg_m3, row.horizon_s, tol, 1, params, max_step,
               len(buf), buf, stats, error, len(error))
    if n < 0:
        raise RuntimeError(f"{row.experiment_id}: {error.value.decode(errors='replace')}")
    return buf[:n].copy()


def check(row, data, A, Ta):
    """Пересчитываем физические невязки по всем принятым шагам, без обрезания."""
    t, T, rate, heat = data[:, :4].T
    c, source = data[:, 4:8], data[:, 8:]
    assert np.isfinite(data).all() and t[0] == 0 and t[-1] == row.horizon_s
    assert (np.diff(t) > 0).all() and c.min() >= -1e-11 and T.min() > 0
    np.testing.assert_allclose(c[0], initial_c([row])[0], rtol=1e-12)
    assert T[0] == row.temperature_K
    h, u, entropy, cp = m.thermo(T)
    cv = (c*(cp-k.R)).sum(axis=1)
    U = (c*u).sum(axis=1)
    atoms = c @ m.atoms
    Y = c*m.mass/row.density_kg_m3
    pressure = k.R*T*c.sum(axis=1)
    assert cv.min() > 0 and pressure.min() > 0
    force = driving_force(T, c, h, entropy)
    r = A*np.exp(-Ta/T)*force
    q = -(source*u).sum(axis=1)

    def relative(error, scale):
        return np.max(abs(error)) / max(np.max(abs(scale)), 1e-30)

    errors = dict(mass=np.max(abs(c @ m.mass/row.density_kg_m3 - 1)),
                  sum_Y=np.max(abs(Y.sum(axis=1) - 1)),
                  energy=relative(U-U[0], U[0]),
                  N2=np.max(abs(c[:, 3]-c[0, 3])),
                  source_N2=np.max(abs(source[:, 3])),
                  p0=abs(pressure[0]/row.p0_Pa-1),
                  source=relative(source-r[:, None]*nu, source),
                  source_mass=relative(source @ m.mass, source*m.mass),
                  source_atoms=relative(source @ m.atoms, source),
                  heat=relative(heat-q, q), dTdt=relative(rate-q/cv, rate))
    for j, atom in enumerate("HON"):
        errors[atom] = np.max(abs(atoms[:, j]-atoms[0, j]))/max(1., atoms[0, j])
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-8:
        raise ValueError(f"{row.experiment_id}: {errors}")
    return dict(errors, min_c=c.min(), min_cv=cv.min(), min_p=pressure.min(), points=len(t))


def times(row, data):
    t, T = data[:, :2].T
    rise = row.equilibrium_temperature_K-row.temperature_K
    tau, a, b = [k.crossing(t, T, T[0]+v) for v in (100, .1*rise, .9*rise)]
    return tau, b-a if a is not None and b is not None else None


columns = ["time_s", "temperature_K", "dTdt_K_s", "heat_release_u_W_m3",
           "Y_H2", "Y_O2", "Y_H2O", "source_H2O_kg_m3_s", "pressure_Pa"]


def evaluate(job):
    row, label, A, Ta = job
    data = run(row, A, Ta)
    checks = check(row, data, A, Ta)
    ref = k.reference(row, columns)
    t, T, rate, heat = data[:, :4].T
    tau, width = times(row, data)
    c = data[:, 4:8]
    Y = c*m.mass/row.density_kg_m3
    grid = np.union1d(t, ref.time_s)
    h, _, entropy, _ = m.thermo(T[-1:])
    forward, reverse = reaction_terms(T[-1:], c[-1:], h, entropy)
    final_balance = (abs(forward-reverse)/(forward+reverse))[0]

    def error(pred, truth):
        return 100*abs(pred/truth-1) if pred is not None else np.nan

    def l2(pred, field, offset=0.):
        actual = np.interp(grid, t, pred)
        truth = np.interp(grid, ref.time_s, ref[field])
        return k.relative_l2(grid, actual-offset, truth-offset)

    return dict(experiment_id=row.experiment_id, split=row.split, model=label,
                A=A, Ta=Ta, Ea=k.R*Ta, tau_s=tau, width_s=width,
                err_tau=error(tau, row.ignition_time_s),
                err_width=error(width, row.front_duration_s),
                err_rate=error(rate.max(), ref.dTdt_K_s.max()),
                err_heat=error(heat.max(), ref.heat_release_u_W_m3.max()),
                err_T=l2(T, "temperature_K", T[0]),
                err_p=l2(k.R*T*c.sum(axis=1), "pressure_Pa"),
                err_H2=l2(Y[:, 0], "Y_H2"), err_O2=l2(Y[:, 1], "Y_O2"),
                err_H2O=l2(Y[:, 2], "Y_H2O"),
                err_source=l2(data[:, 10]*m.mass[2], "source_H2O_kg_m3_s"),
                final_K=T[-1]-ref.temperature_K.iloc[-1], final_T_K=T[-1],
                final_balance=final_balance,
                **{f"final_c_{s}": c[-1, j] for j, s in enumerate(names)}, **checks)

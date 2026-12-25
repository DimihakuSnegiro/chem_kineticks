"""Нелинейная подгонка трёх стадий G0, G5, G6 с интегрированием CHEMAR."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
import yaml

import kinetic_study as k

d = k.d
out = k.out / "three_step"
out.mkdir(parents=True, exist_ok=True)
model = d.repo / "data/reduced_three_step"
codes = ["G0", "G5", "G6"]
names = ["H2", "H2O", "O2", "H", "O", "N2"]
anchor = np.array([1100., 2500., 2500.])
# Каждый параметр представляет log k в опорной точке или T_a / 10000 K.
prior = np.array([3., 2., 0., 5., 2., 6.])
lower = np.array([-8., 0., -10., 0., -10., 0.])
upper = np.array([12., 6., 12., 10., 12., 10.])
fields = ["temperature_K", *[f"Y_{name}" for name in names[:-1]]]
features = ["temperature_K", "density_kg_m3", "phi", "x_N2"]
feature_center = np.array([1100., .18, 1., .325])
feature_halfwidth = np.array([100., .03, .2, .325])
native = k.native_solver("simulate_arrhenius")


def arrhenius(params):
    log_rate, scaled_activation = np.asarray(params).reshape(3, 2).T
    activation = 1e4*scaled_activation
    A = np.exp(log_rate + activation/anchor)
    return np.ascontiguousarray(np.column_stack([A, np.zeros(3), activation]))


def export(folder, params):
    selected = json.loads((d.out / "models.json").read_text(encoding="utf8"))
    assert selected["3"] == codes
    basis = pd.read_csv(d.out / "directions.csv", index_col=0).loc[d.species, codes]
    assert np.linalg.matrix_rank(basis) == 3 and not (d.atoms @ basis.to_numpy()).any()
    reactions = []
    for j, (name, (A, n, Ta)) in enumerate(zip(codes, arrhenius(params)), 1):
        v = basis[name]
        reaction = dict(id=j, name=name, reversible=True,
                        reactants={s: int(-c) for s, c in v.items() if c < 0},
                        products={s: int(c) for s, c in v.items() if c > 0},
                        forward=dict(A=float(A), n=float(n), activation_temperature_K=float(Ta)))
        if name in ("G5", "G6"):
            reaction["third_body"] = dict(default_efficiency=1., efficiencies={})
        reactions.append(reaction)
    initial = yaml.safe_load((d.meta / "initial_template.yaml").read_bytes())
    initial.update(temperature_K=1100., density_kg_m3=.18, time_end_s=.001,
                   mole_fractions={"H2": .4, "O2": .2, "N2": .4}, reverse_rates="thermodynamic")
    initial["solver"].update(theta=.5, relative_tolerance=1e-8, absolute_tolerance_mol_m3=1e-11,
                             nonlinear_tolerance=.001)
    initial["output"] = {"csv": "output/reduction/three_step/single.csv", "save_every": 1}
    files = {"initial": initial, "species": dict(model="Glushko_Gurvich", species=[d.thermo[s] for s in names]),
             "reactions": dict(units="SI_mol_m_s_K", reactions=reactions)}
    folder.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        (folder / f"{filename}.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf8")


class Case:
    def __init__(self, row):
        self.row = row
        self.ref = k.reference(row, ["time_s", *fields])
        X = np.array([getattr(row, f"X0_{s}") for s in names])
        self.mass = np.array([d.thermo[s]["molar_mass_kg_mol"] for s in names])
        self.c0 = row.density_kg_m3 * X / (X @ self.mass)
        self.folder = out / "template"
        t = self.ref.time_s.to_numpy()
        a, b = row.progress_10_s, row.progress_90_s
        self.time = np.unique(np.r_[np.linspace(0, a, 12), np.linspace(a, b, 17),
                                    b + np.geomspace(1e-8, t[-1]-b, 13), t[-1]])
        self.target = np.column_stack([np.interp(self.time, t, self.ref[name]) for name in fields])
        s = np.ptp(self.ref[fields].to_numpy(), axis=0)
        self.scale = np.maximum(s, [100, *([1e-7]*5)])
        self.weight = np.array([1., .3, .3, .3, .15, .15])

    def run(self, params, accurate=False, with_thermal_rates=False):
        row = self.row
        tol, step = (1e-8, 1e-6) if accurate else (3e-6, 2e-5)
        buf = np.empty((20000, 4 + 2*len(names)))
        stats = np.empty(5)
        error = ct.create_string_buffer(1024)
        count = native(str(self.folder).encode(), len(names), self.c0, row.temperature_K,
                       row.density_kg_m3, row.horizon_s, tol, 3, arrhenius(params),
                       step, len(buf), buf, stats, error, len(error))
        if count < 0:
            raise RuntimeError(f"{row.experiment_id}: {error.value.decode(errors='replace')}")
        data = buf[:count]
        y = data[:, 4:4+len(names)]*self.mass/row.density_kg_m3
        assert np.isfinite(data).all() and data[-1, 0] == row.horizon_s and y.min() >= -1e-11
        values = np.column_stack([data[:, 1], y[:, :-1]])
        if with_thermal_rates:
            # CHEMAR вычисляет dT/dt и тепловыделение из правой части ОДУ.
            values = np.column_stack([values, data[:, 2:4]])
        return data[:, 0], values, stats

    def residual(self, params):
        t, values, _ = self.run(params)
        pred = np.column_stack([np.interp(self.time, t, v) for v in values.T])
        diff = (pred-self.target)/self.scale
        trajectory = (diff*self.weight).ravel()/np.sqrt(len(self.time))
        tau = k.crossing(t, values[:, 0], self.row.temperature_K+100)
        if tau is None:
            # Конечный штраф плюс мера дефицита нагрева для случаев без воспламенения.
            gap = max(0., self.row.temperature_K+100-values[:, 0].max())
            tau = t[-1]*(1+gap/100)
        ignition = .6*np.log(max(tau, 1e-10)/self.row.ignition_time_s)
        return np.r_[trajectory, ignition]


def solve(cases, start, penalty, iterations, pool=None, center=None):
    center = start if center is None else center
    def residual(x):
        if pool is None:
            blocks = [case.residual(x) for case in cases]
        else:
            blocks = list(pool.map(lambda case: case.residual(x), cases))
        return np.r_[np.concatenate(blocks)/np.sqrt(len(cases)), np.sqrt(penalty)*(x-center)]
    def jac(x):
        # Запас над погрешностью интегрирования при калибровочном допуске.
        base = residual(x)
        result = []
        for j in range(len(x)):
            h = 3e-3 if x[j]+3e-3 <= upper[j] else -3e-3
            next_x = x.copy()
            next_x[j] += h
            result.append((residual(next_x)-base)/h)
        return np.column_stack(result)
    return least_squares(residual, start, jac=jac, bounds=(lower, upper),
                         max_nfev=iterations, ftol=5e-4, xtol=2e-4, gtol=1e-4)


def metrics(case, params):
    t, values, stats = case.run(params, accurate=True)
    target = case.ref
    grid = np.union1d(t, target.time_s)
    tau = k.crossing(t, values[:, 0], case.row.temperature_K+100)
    result = dict(experiment_id=case.row.experiment_id, split=case.row.split,
                  tau=tau, ref_tau=case.row.ignition_time_s,
                  error_tau=100*abs(tau/case.row.ignition_time_s-1) if tau is not None else np.nan,
                  mass=stats[1], atoms=stats[2], energy=stats[3])
    for j, field in enumerate(fields):
        pred = np.interp(grid, t, values[:, j])
        ref = np.interp(grid, target.time_s, target[field])
        if field == "temperature_K":
            result["max_K"] = np.max(abs(pred-ref))
            result["final_K"] = abs(pred[-1]-ref[-1])
            ref -= case.row.temperature_K
            pred -= case.row.temperature_K
        result["L2_"+field] = k.relative_l2(grid, pred, ref)
    return result


def matched_parameters(case, start):
    """Уточняем A0 на известном опыте при фиксированных остальных параметрах."""
    row = case.row
    trial = start.copy()
    def error(log_k0):
        trial[0] = log_k0
        t, values, _ = case.run(trial, accurate=True)
        tau = k.crossing(t, values[:, 0], row.temperature_K+100)
        return (tau if tau is not None else t[-1])-row.ignition_time_s

    # Ищем локальную скобку вокруг индивидуальной оценки.
    lo = max(lower[0], start[0]-1.)
    hi = min(upper[0], start[0]+1.)
    if error(lo)*error(hi) > 0:
        return None
    trial[0] = brentq(error, lo, hi, xtol=1e-7)
    return trial


def match_ignition(case, start):
    """Диагностика формы фронта при фиксированной задержке на известном опыте."""
    row = case.row
    trial = matched_parameters(case, start)
    if trial is None:
        return dict(experiment_id=row.experiment_id, matched=False)
    t, values, _ = case.run(trial, accurate=True)
    rise = row.equilibrium_temperature_K - row.temperature_K
    a = k.crossing(t, values[:, 0], row.temperature_K+.1*rise)
    b = k.crossing(t, values[:, 0], row.temperature_K+.9*rise)
    result = metrics(case, trial)
    result["matched"] = True
    result["width_ratio"] = (b-a)/row.front_duration_s if a is not None and b is not None else np.nan
    return result


def matched_fronts(cases):
    labels = pd.read_csv(out / "local_test.csv").set_index("experiment_id")
    columns = [f"p{i}" for i in range(6)]
    starts = labels.loc[[case.row.experiment_id for case in cases], columns].to_numpy()
    with ThreadPoolExecutor(k.workers) as pool:
        rows = list(pool.map(lambda pair: match_ignition(*pair), zip(cases, starts)))
    data = pd.DataFrame(rows)
    data.to_csv(out / "matched_fronts.csv", index=False)
    return data


def design(cases):
    x = np.array([[getattr(case.row, name) for name in features] for case in cases])
    return (x-feature_center)/feature_halfwidth


def predictors(x, quadratic=False):
    columns = [np.ones(len(x)), *x.T]
    if quadratic:
        columns.extend(x[:, i]*x[:, j] for i in range(4) for j in range(i, 4))
    return np.column_stack(columns)


def ridge(x, y, alpha):
    pen = np.eye(x.shape[1])
    pen[0, 0] = 0
    return np.linalg.solve(x.T@x+alpha*pen, x.T@y)


def setup():
    export(out / "template", prior)
    cases = {split: [Case(row) for row in k.cases(split, count)]
             for split, count in [("train", 32), ("validation", 12), ("test", 16)]}
    corners = []
    for row in k.cases("boundary"):
        x = (np.array([getattr(row, field) for field in features])-feature_center)/feature_halfwidth
        if np.allclose(abs(x), 1, atol=1e-12, rtol=0):
            corners.append(Case(row))
    assert len(corners) == 16
    cases["boundary"] = corners
    return cases


def fit_record(case, start):
    result = solve([case], start, penalty=2e-3, iterations=26)
    record = {f"p{i}": x for i, x in enumerate(result.x)}
    spectrum = np.linalg.svd(result.jac[:-len(start)], compute_uv=False)
    record.update(experiment_id=case.row.experiment_id, split=case.row.split, cost=result.cost,
                  status=result.status, evaluations=result.nfev, bound=int(np.count_nonzero(result.active_mask)),
                  condition=float(spectrum[0]/spectrum[-1]) if spectrum[-1] > 0 else np.inf)
    return record


def calibrate():
    cases = setup()
    with ThreadPoolExecutor(k.workers) as pool:
        # Для обоих начальных приближений центр регуляризации одинаков.
        seeds = [prior, prior + np.array([.7, .5, 0., 0., 0., 0.])]
        fitted = [solve(cases["train"][:12], seed, 2e-4, 36, pool, prior) for seed in seeds]
        result = min(fitted, key=lambda fit: fit.cost)
        x = result.x
        spectrum = np.linalg.svd(result.jac[:-len(x)], compute_uv=False)
        np.savez(out / "global.npz", x=x, costs=[fit.cost for fit in fitted],
                 status=result.status, nfev=result.nfev, spectrum=spectrum)
        print("Общая подгонка", x, result.cost, result.status, flush=True)
        for split in ["train", "validation", "test", "boundary"]:
            fits = list(pool.map(lambda case: fit_record(case, x), cases[split]))
            pd.DataFrame(fits).to_csv(out / f"local_{split}.csv", index=False)
            print("Индивидуальные параметры", split, len(fits), flush=True)
    export(model, x)


def evaluate():
    cases = setup()
    saved = np.load(out / "global.npz")
    global_x = saved["x"]
    params = [f"p{i}" for i in range(len(global_x))]
    local = {split: pd.read_csv(out / f"local_{split}.csv").set_index("experiment_id")
             for split in cases}
    train = cases["train"]
    val = cases["validation"]
    y_train = local["train"].loc[[case.row.experiment_id for case in train], params].to_numpy()
    y_val = local["validation"].loc[[case.row.experiment_id for case in val], params].to_numpy()

    def prediction(sample, coef, quadratic):
        return np.clip(predictors(design(sample), quadratic) @ coef, lower, upper)

    def score(sample, estimates, pool):
        residuals = list(pool.map(lambda pair: pair[0].residual(pair[1]), zip(sample, estimates)))
        return float(np.sqrt(np.mean(np.square(residuals))))

    trials = []
    with ThreadPoolExecutor(k.workers) as pool:
        baseline = np.tile(global_x, (len(val), 1))
        trials.append(dict(model="global", quadratic=False, alpha=0.,
                           score=score(val, baseline, pool),
                           parameter_rmse=np.sqrt(np.mean((baseline-y_val)**2))))
        for quadratic in [False, True]:
            for alpha in [.05, .5, 5.]:
                coef = ridge(predictors(design(train), quadratic), y_train, alpha)
                estimates = prediction(val, coef, quadratic)
                trials.append(dict(model="quadratic" if quadratic else "linear", quadratic=quadratic, alpha=alpha,
                                   score=score(val, estimates, pool),
                                   parameter_rmse=np.sqrt(np.mean((estimates-y_val)**2))))
        table = pd.DataFrame(trials)
        table.to_csv(out / "selection.csv", index=False)
        best = table[table.model != "global"].sort_values("score").iloc[0]
        coef = ridge(predictors(design(train), best.quadratic), y_train, best.alpha)
        np.savez(out / "condition_model.npz", coefficients=coef, quadratic=best.quadratic, alpha=best.alpha)
        for split, sample in cases.items():
            predicted_x = prediction(sample, coef, best.quadratic)
            comparison = [
                ("global", np.tile(global_x, (len(sample), 1))),
                ("condition", predicted_x),
                ("local", local[split].loc[[case.row.experiment_id for case in sample], params].to_numpy()),
            ]
            parameter_table = []
            for label, vectors in comparison:
                frame = pd.DataFrame(pool.map(lambda pair: metrics(*pair), zip(sample, vectors)))
                frame["model"] = label
                for i, field in enumerate(params):
                    frame[field] = vectors[:, i]
                parameter_table.append(frame)
            pd.concat(parameter_table).to_csv(out / f"trajectories_{split}.csv", index=False)
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    calibrate()
    evaluate()
    matched_fronts(setup()["test"])

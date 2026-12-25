"""Сравнение G0 и G0 + R3, R5, R6 на пилоте из ноутбука 12."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import least_squares
from scipy.special import logsumexp

import individual_kinetics as s

g = s.g
k = g.k
OUT = k.out / "extended_kinetics"
FOLDER = OUT / "G0_R3_R5_R6"
TREF = s.T_REF
WEIGHTS = s.weights(10., 10., 1.)
ROOT_W = np.sqrt(WEIGHTS)
IDS = [3, 5, 6]
LABELS = ["G0, n=0", "G0, n свободен", "4 реакции, n=0", "4 реакции, n свободен"]
LOW = np.array([-30., 0., -60.])
HIGH = np.array([30., 120000./TREF, 60.])


def load_pilot():
    table = pd.read_parquet(s.OUT / "reference.parquet")
    assert len(table) == 100 and table.split.eq("train").all() and table.experiment_id.is_unique
    rows = {r.experiment_id: r for r in k.cases("train")}
    cases = [s.Case(rows[r.experiment_id], r.T_eq_G0_K) for r in table.itertuples()]
    np.testing.assert_allclose([c.target for c in cases], table[s.KEYS], rtol=1e-12)
    params = pd.read_parquet(s.OUT / "individual_coefficients.parquet")
    old = params[params.model == "E3 вес пиков=1"].set_index("experiment_id").loc[table.experiment_id]
    assert old.fit_status.eq("ok").all()
    np.testing.assert_allclose(old[["weight_"+key for key in s.KEYS]], np.tile(WEIGHTS, (len(old), 1)))
    return table, cases, np.column_stack([old.beta, old.Ta/TREF, np.zeros(len(old))])


def create_extension():
    """G0 сохраняет собственный номер 1 в YAML, R3, R5, R6 — исходные номера."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    active = g.names + ["H", "O", "OH"]
    entries = [k.d.thermo[name] for name in active]
    initial = yaml.safe_load((g.folder / "initial.yaml").read_bytes())
    initial["output"]["csv"] = "output/reduction/extended_kinetics/example.csv"
    mechanism = yaml.safe_load((g.folder / "reactions.yaml").read_bytes())
    for number in IDS:
        reaction = deepcopy(k.d.reactions[number-1])
        assert reaction["id"] == number and reaction["reversible"]
        mechanism["reactions"].append(reaction)
    files = {"initial": initial, "reactions": mechanism,
             "species": dict(model="Glushko_Gurvich", species=entries)}
    for name, data in files.items():
        (FOLDER / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf8")
    return k.Reactor(FOLDER).m


def arrhenius(theta):
    beta, a, n = theta
    return np.array([np.exp(beta+a-n*np.log(TREF)), n, a*TREF])


def full_rank(m):
    return np.linalg.matrix_rank(m.nu) == len(m.names)-np.linalg.matrix_rank(m.atoms)


class Reactor:
    def __init__(self, folder, m):
        self.folder = str(folder).encode()
        self.m = m
        assert full_rank(m) and not (m.atoms.T @ m.nu).any()
        assert np.max(abs(m.mass @ m.nu)) < 1e-14
        self.base = np.zeros((len(m.reactions), 3))
        for j, reaction in enumerate(m.reactions[1:], 1):
            p = reaction["forward"]
            self.base[j] = [p["A"], p["n"], p["activation_temperature_K"]]

    def simulate(self, row, theta, tol=1e-8, max_step=1e-6):
        params = self.base.copy()
        params[0] = arrhenius(theta)
        x = np.array([getattr(row, "X0_"+s) for s in self.m.names])
        c = row.density_kg_m3*x/(x @ self.m.mass)
        buf = np.empty((30000, 4+2*len(c)))
        stats = np.empty(5)
        error = ct.create_string_buffer(1024)
        count = g.native(self.folder, len(c), c, row.temperature_K, row.density_kg_m3,
                         row.horizon_s, tol, len(params), params, max_step,
                         len(buf), buf, stats, error, len(error))
        if count < 0:
            raise RuntimeError(error.value.decode(errors="replace"))
        return buf[:count].copy()


def characteristics(case, data):
    t, T, rate, heat = data[:, :4].T
    levels = [k.crossing(t, T, level) for level in case.levels]
    times = s.time_values(k.crossing(t, T, T[0]+100), levels)
    return np.r_[times, heat.max(), rate.max()]


def residual(case, data):
    values = characteristics(case, data)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Не достигнуты температурные пороги на горизонте")
    return ROOT_W*np.log(values/case.target)


class SingleProfile:
    """E3 с аналитическим исключением β и двумя переменными a и n."""
    def __init__(self, case):
        self.case = case
        case.prepare_peaks(points=2401)
        self.log_T = -np.log1p(case.x)
        self.peak_x = TREF/case.peak_T - 1
        self.peak_log_T = np.log(case.peak_T/TREF)

    def values(self, z):
        a, n = z
        c = self.case
        terms = c.log_weight + a*c.x - n*self.log_T
        times = logsumexp(terms, axis=1)
        prob = np.exp(terms-times[:, None])
        da = (prob*c.x).sum(axis=1)
        dn = -(prob*self.log_T).sum(axis=1)

        # Находим максимум каждого пика и уточняем вершину параболой по log q.
        curves = c.peak_log - a*self.peak_x + n*self.peak_log_T
        peaks, peak_T = [], []
        for curve in curves:
            j = curve.argmax()
            height, temp = curve[j], c.peak_T[j]
            if 0 < j < len(curve)-1:
                slope = .5*(curve[j+1]-curve[j-1])
                curvature = curve[j-1] - 2*curve[j] + curve[j+1]
                if curvature < 0:
                    height -= .5*slope**2/curvature
                    temp -= (c.peak_T[1]-c.peak_T[0])*slope/curvature
            peaks.append(height)
            peak_T.append(temp)
        peak_T = np.array(peak_T)
        delta = np.r_[times, peaks]-np.log(c.target)
        J = np.column_stack([s.BETA_SIGN, np.r_[da, 1-TREF/peak_T],
                             np.r_[dn, np.log(peak_T/TREF)]])
        beta, _ = s.eliminate(delta, WEIGHTS, s.BETA_SIGN)
        return beta, ROOT_W*(delta+s.BETA_SIGN*beta), ROOT_W[:, None]*J

    def jac(self, z):
        _, _, J = self.values(z)
        b = J[:, 0]
        return J[:, 1:] - np.outer(b, b @ J[:, 1:])/(b @ b)

    def fit(self, start):
        guesses = [start[1:], (40., -25.), (70., -50.), (5., 8.)]
        results = [least_squares(lambda z: self.values(z)[1], guess, jac=self.jac,
                                 bounds=(LOW[1:], HIGH[1:]), max_nfev=100)
                   for guess in guesses]
        best = min(results, key=lambda result: result.cost)
        beta, _, J = self.values(best.x)
        theta = np.r_[beta, best.x]
        assert LOW[0] < beta < HIGH[0]
        return theta, J, int(best.status), sum(r.nfev for r in results)


def finite_jacobian(fun, theta, step):
    J = []
    for shift in step*np.eye(len(theta)):
        J.append((fun(theta+shift)-fun(theta-shift))/(2*step))
    return np.column_stack(J)


def fit_extension(case, reactor, starts, budget=16):
    """Конечные разности и локальный МНК на решениях CHEMAR."""
    calls, rejected = 0, 0
    size = len(starts[0])
    def fun(theta):
        nonlocal calls, rejected
        calls += 1
        try:
            data = reactor.simulate(case.row, full_theta(theta), tol=1e-6, max_step=1e-5)
            return residual(case, data)
        except (ValueError, RuntimeError):
            rejected += 1
            return np.full(len(WEIGHTS), 100.)

    def jac(theta):
        # Односторонний шаг больше шума интегрирования.
        base = fun(theta)
        return np.column_stack([(fun(theta+v)-base)/.004 for v in .004*np.eye(size)])

    start = min(starts, key=lambda x: np.linalg.norm(fun(x)))
    result = least_squares(fun, start, jac=jac, bounds=(LOW[:size], HIGH[:size]), max_nfev=budget,
                           ftol=2e-6, xtol=1e-5, gtol=1e-5)
    if np.max(abs(result.fun)) >= 100:
        raise RuntimeError("Не удалось подобрать допустимый набор")
    return result.x, result.status, calls, rejected


def full_theta(theta):
    return theta if len(theta) == 3 else np.r_[theta, 0.]


def balances(m, row, data):
    t, T, rate, q = data[:, :4].T
    size = len(m.names)
    c = data[:, 4:4+size]
    source = data[:, 4+size:]
    assert np.isfinite(data).all() and t[0] == 0 and t[-1] == row.horizon_s
    assert np.all(np.diff(t) > 0) and c.min() >= -1e-11
    h, u, entropy, cp = m.thermo(T)
    U = (u*c).sum(axis=1)
    cv = (c*(cp-k.R)).sum(axis=1)
    assert cv.min() > 0
    atoms = c @ m.atoms
    nitrogen = m.names.index("N2")
    errors = dict(mass=np.max(abs(c @ m.mass/row.density_kg_m3-1)),
                  energy=np.max(abs(U/U[0]-1)),
                  N2=np.ptp(c[:, nitrogen]), source_N2=np.max(abs(source[:, nitrogen])),
                  q_check=np.max(abs(q+(u*source).sum(axis=1)))/abs(q).max(),
                  rate_check=np.max(abs(rate-q/cv))/abs(rate).max(),
                  atom_sources=abs(source @ m.atoms).max()/abs(source).max())
    for j, atom in enumerate("HON"):
        errors[atom] = abs(atoms[:, j]-atoms[0, j]).max()/max(1., atoms[0, j])
    assert np.isfinite(list(errors.values())).all() and max(errors.values()) < 1e-8
    return dict(errors, min_c=c.min())


def equilibrium(case, m, data):
    c = data[[0, -1], 4:4+len(m.names)]
    rho = case.row.density_kg_m3
    T = data[[0, -1], 1]
    u0 = (c[0] @ m.thermo(T[:1])[1][0])/rho
    result = s.detailed_equilibrium(dict(c=c, rho=[rho], temperature=T,
                                         M=rho/c.sum(axis=1), u=[u0]), m)
    if result is None:
        raise ValueError("Равновесие UV не найдено")
    return result[0], result[2]


def diagnostics(case, reactor, data):
    row, ref, m = case.row, case.ref, reactor.m
    t, T = data[:, :2].T
    grid = np.union1d(t, ref.time_s)

    def error(signal, name, offset=0.):
        pred = np.interp(grid, t, signal) - offset
        truth = np.interp(grid, ref.time_s, ref[name]) - offset
        return k.relative_l2(grid, pred, truth)

    values = characteristics(case, data)
    logs = residual(case, data)
    rel = 100*abs(values/case.target - 1)
    eq, eq_residual = equilibrium(case, m, data)
    metrics = dict(loss=logs@logs, err_tau=rel[0], err_width=rel[1], err_t10=rel[2],
                   err_shape=100*np.sqrt(np.mean(np.log(values[3:11]/case.target[3:11])**2)),
                   err_heat=rel[-2], err_rate=rel[-1], err_T=error(T, "temperature_K", T[0]),
                   err_final_K=abs(T[-1]-ref.temperature_K.iloc[-1]), final_K=T[-1],
                   eq_K=eq, eq_residual=eq_residual, eq_gap_K=eq-row.equilibrium_temperature_K,
                   final_eq_K=abs(T[-1]-eq))
    for name in g.names:
        i = m.names.index(name)
        metrics["err_Y_"+name] = error(data[:, 4+i]*m.mass[i]/row.density_kg_m3, "Y_"+name)
    assert np.isfinite(list(metrics.values())).all()
    return dict(metrics, **balances(m, row, data))


def record(case, reactor, label, theta, J, status, calls, rejected=0):
    data = reactor.simulate(case.row, theta)
    A, n, Ta = arrhenius(theta)
    singular = np.linalg.svd(J, compute_uv=False)
    result = diagnostics(case, reactor, data)
    return dict(result, experiment_id=case.row.experiment_id, split="train", model=label,
                beta=theta[0], A=A, n=n, Ta=Ta, Ea=Ta*k.R, condition=singular[0]/singular[-1],
                sigma_min=singular[-1], optimizer_status=status, calls=calls, rejected=rejected,
                at_bound=bool(np.any(np.isclose(theta, LOW) | np.isclose(theta, HIGH))),
                status="ok", error="")


def fit_record(case, reactor, label, starts):
    fit, status, calls, rejected = fit_extension(case, reactor, starts)
    def accurate(x):
        data = reactor.simulate(case.row, full_theta(x), tol=1e-7, max_step=3e-6)
        return residual(case, data)
    J = finite_jacobian(accurate, fit, .003)
    return record(case, reactor, label, full_theta(fit), J, status, calls, rejected)


def study_one(job):
    case, old, single, extended = job
    profile = SingleProfile(case)
    theta, J, status, calls = profile.fit(old)
    J0 = profile.values(old[1:])[2][:, :2]
    baseline = record(case, single, LABELS[0], old, J0, None, 0)
    free = record(case, single, LABELS[1], theta, J, status, calls)
    result = [baseline, free]
    for label, starts in [(LABELS[2], [old[:2]]), (LABELS[3], [old, theta])]:
        try:
            result.append(fit_record(case, extended, label, starts))
        except (ValueError, RuntimeError, AssertionError) as exc:
            result.append(dict(model=label, experiment_id=case.row.experiment_id,
                               split="train", status="failed", error=repr(exc)))
    return result


def study(cases, old, single, extended):
    jobs = [(c, x, single, extended) for c, x in zip(cases, old)]
    with ThreadPoolExecutor(k.workers) as pool:
        results = list(pool.map(study_one, jobs))
    return pd.DataFrame([item for group in results for item in group])


def parameters(record):
    return np.array([record.beta, record.Ta/TREF, record.n])


def check_extension(case, reactor, record, source_record):
    """Проверка переноса параметров и релаксации на более длинном горизонте."""
    copied = reactor.simulate(case.row, parameters(source_record))
    before = residual(case, copied)
    balances(reactor.m, case.row, copied)
    longer = case.row._replace(horizon_s=.010)
    data = reactor.simulate(longer, parameters(record), max_step=1e-5)
    balances(reactor.m, longer, data)
    return dict(experiment_id=case.row.experiment_id, model=record.model,
                copied_loss=before @ before, fitted_loss=record.loss,
                gap_1ms_K=record.final_eq_K, gap_10ms_K=abs(data[-1, 1]-record.eq_K))


def numerical_check(case, reactor, record):
    """Сверка допусков CHEMAR и проверка интегральной формулы для G0."""
    theta = parameters(record)
    runs = []
    for tol, step in [(1e-8, 1e-6), (1e-9, 5e-7)]:
        data = reactor.simulate(case.row, theta, tol, step)
        balances(reactor.m, case.row, data)
        runs.append(characteristics(case, data))
    diff = 100*abs(runs[0]/runs[1]-1)
    check = dict(experiment_id=record.experiment_id, model=record.model,
                 time_pct=diff[:-2].max(), heat_pct=diff[-2], rate_pct=diff[-1])
    if len(reactor.m.reactions) == 1:
        profile = SingleProfile(case)
        beta, logs, _ = profile.values(theta[1:])
        pred = case.target*np.exp(logs/ROOT_W + s.BETA_SIGN*(theta[0]-beta))
        gap = 100*abs(runs[0]/pred-1)
        check.update(quad_time_pct=gap[:-2].max(), quad_peak_pct=gap[-2:].max())
    return check


"""Индивидуальная идентификация Аррениуса для одной обратимой реакции G0."""

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import logsumexp

import one_step_physics as g
from chemar_dataset.physics import equilibrium as detailed_equilibrium

T_REF = 1100.
TA_MAX = 120000.
SEARCH = np.linspace(0, TA_MAX/T_REF, 241)
PERCENT = np.arange(10, 100, 10)
TIME_KEYS = ["tau", "width", "t10", *[f"dt_{p}_{p+10}" for p in PERCENT[:-1]]]
KEYS = [*TIME_KEYS, "heat", "rate"]
BETA_SIGN = np.r_[-np.ones(len(TIME_KEYS)), 1., 1.]
OUT = g.k.out / "individual_kinetics"
DETAIL = g.k.Reactor(g.k.full).m
FIELDS = ["time_s", "temperature_K", "dTdt_K_s", "heat_release_u_W_m3",
          *[f"Y_{s}" for s in DETAIL.names]]
ERRORS = ["err_tau", "err_width", "err_shape", "err_t10", "err_T", "err_heat", "err_rate",
          *[f"err_Y_{s}" for s in g.names], "err_final_K"]


def choose(train, n=100):
    """Maximin по четырём нормированным признакам, старт с точки около центра."""
    x = np.array([[getattr(r, f) for f in g.features] for r in train])
    x = (x-x.min(axis=0))/np.ptp(x, axis=0)
    index = int(np.argmin(np.sum((x-.5)**2, axis=1)))
    closest = np.full(len(x), np.inf)
    result = []
    for _ in range(n):
        result.append(train[index])
        distance = np.sum((x-x[index])**2, axis=1)
        closest = np.minimum(closest, distance)
        index = int(closest.argmax())
    return result, float(np.sqrt(closest.max()))


def intervals(row):
    T0 = row.temperature_K
    levels = T0 + PERCENT/100*(row.equilibrium_temperature_K-T0)
    low = np.r_[T0, levels[0], T0, levels[:-1]]
    high = np.r_[T0+100, levels[-1], levels[0], levels[1:]]
    return levels, low[None, :], high[None, :]


def time_values(ignition, progress):
    p = np.asarray(progress, dtype=float)
    return np.r_[np.asarray([ignition], dtype=float), p[-1]-p[0], p[0], np.diff(p)]


class Case:
    def __init__(self, row, eq_g0, order=32):
        self.row = row
        self.eq_g0 = eq_g0
        self.ref = g.k.reference(row, FIELDS)
        self.levels, low, high = intervals(row)
        t, T = self.ref[["time_s", "temperature_K"]].to_numpy().T
        self.ref_progress = [g.k.crossing(t, T, level) for level in self.levels]
        self.ref_progress[0], self.ref_progress[-1] = row.progress_10_s, row.progress_90_s
        times = time_values(row.ignition_time_s, self.ref_progress)
        peaks = self.ref[["heat_release_u_W_m3", "dTdt_K_s"]].max().to_numpy()
        self.target = np.r_[times, peaks]
        assert np.isfinite(self.target).all() and (self.target > 0).all()
        np.testing.assert_allclose(times[:2], [row.ignition_time_s, row.front_duration_s], rtol=1e-10)

        T, weight = g.interval_quadrature([row], low, high, order=order)
        self.x = T_REF/T[0] - 1
        self.log_weight = np.log(weight[0])
        self.time_profile = logsumexp(self.log_weight + SEARCH[:, None, None]*self.x, axis=2)

    def detail_eq(self):
        row = self.row
        start_end = self.ref.iloc[[0, -1]]
        rho = row.density_kg_m3
        c = rho*start_end[[f"Y_{s}" for s in DETAIL.names]].to_numpy()/DETAIL.mass
        T = start_end.temperature_K.to_numpy()
        u0 = (c[0]*DETAIL.thermo(T[:1])[1][0]).sum()/rho
        data = dict(c=c, u=[u0], temperature=T, rho=[rho], M=1/c.sum(axis=1)*rho)
        result = detailed_equilibrium(data, DETAIL)
        if result is None:
            raise ValueError(f"Не найдено равновесие 19 реакций: {row.experiment_id}")
        return result[0], result[2]

    def time_log(self, a):
        terms = self.log_weight + a*self.x
        value = logsumexp(terms, axis=1)
        derivative = (np.exp(terms-value[:, None])*self.x).sum(axis=1)
        return value, derivative

    def prepare_peaks(self, points=1601):
        # При положительном k(T) траектория нагрева проходит весь интервал
        # от T0 до равновесия G0. Последнюю точку D=0 исключаем из логарифма.
        T0 = self.row.temperature_K
        T = np.linspace(T0, self.eq_g0, points+1)[:-1]
        c0 = g.initial_c([self.row])
        energy = (c0*g.m.thermo(T[:1])[1]).sum()
        c, cv, delta_u, force = g.state_at_temperature(c0, energy, T)
        heat = -delta_u*force
        assert c.min() >= 0 and (heat > 0).all() and (cv > 0).all()
        self.peak_T = T
        self.peak_log = np.log(np.array([heat, heat/cv]))
        self.peak_spline = CubicSpline(T, self.peak_log, axis=1)
        self.peak_profile = (
            self.peak_log-SEARCH[:, None, None]*(T_REF/T - 1)
        ).max(axis=2)

    def peak_log_at(self, a):
        T = self.peak_T
        samples = self.peak_log - a*(T_REF/T - 1)
        value, derivative, temperature = [], [], []
        for j, curve in enumerate(samples):
            peak = int(curve.argmax())
            lo, hi = T[max(0, peak-1)], T[min(len(T)-1, peak+1)]

            def negative(t):
                return -float(self.peak_spline(t)[j] - a*(T_REF/t-1))

            opt = minimize_scalar(negative, bounds=(lo, hi), method="bounded")
            best_T = min([lo, hi, opt.x], key=negative)
            temperature.append(best_T)
            value.append(-negative(best_T))
            derivative.append(1-T_REF/best_T)
        return np.array(value), np.array(derivative), np.array(temperature)

    def logs(self, a, peaks):
        values, da = self.time_log(a)
        if peaks:
            p, dp, _ = self.peak_log_at(a)
            values, da = np.r_[values, p], np.r_[da, dp]
        return values, da


def weights(shape=0., position=0., peak=0.):
    return np.r_[1., 1., position, np.full(8, shape/8), peak, peak]


def eliminate(delta, omega, sign):
    """Для времени знак перед β равен −1, для обоих пиков +1."""
    beta = -(delta*(omega*sign)).sum(axis=-1)/omega.sum()
    residual = delta + np.asarray(beta)[..., None]*sign
    return beta, np.sum(omega*residual**2, axis=-1)


def profile_grid(case, w):
    idx = w > 0
    logs = case.time_profile
    if idx[-1]:
        logs = np.column_stack([logs, case.peak_profile])
    delta = logs[:, idx[:logs.shape[1]]] - np.log(case.target[idx])
    return eliminate(delta, w[idx], BETA_SIGN[idx])[1]


def fit(case, w):
    idx = w > 0
    target = np.log(case.target[idx])
    sign, omega = BETA_SIGN[idx], w[idx]

    def at(a):
        logs, _ = case.logs(a, idx[-1])
        delta = logs[idx[:len(logs)]]-target
        return eliminate(delta, omega, sign)

    grid_loss = profile_grid(case, w)
    interior = np.flatnonzero((grid_loss[1:-1] < grid_loss[:-2])
                              & (grid_loss[1:-1] < grid_loss[2:]))+1
    trial = [float(SEARCH[0]), float(SEARCH[-1])]
    # Включаем и приграничный интервал, если лучшая точка сетки на краю.
    for i in sorted(set(interior) | {int(grid_loss.argmin())}):
        result = minimize_scalar(lambda a: at(a)[1], method="bounded",
                                 bounds=(SEARCH[max(i-1, 0)], SEARCH[min(i+1, len(SEARCH)-1)]),
                                 options={"xatol": 1e-10})
        trial.append(float(result.x))
    a = min(trial, key=lambda a: at(a)[1])
    beta, value = at(a)
    return dict(beta=float(beta), Ta=a*T_REF, A=float(np.exp(beta+a)), Ea=a*T_REF*g.k.R,
                loss=float(value), grid_local_minima=len(interior),
                lower_bound=a < 1e-7, upper_bound=SEARCH[-1]-a < 1e-7)


def sensitivity(case, w, beta, Ta):
    idx = w > 0
    logs, da = case.logs(Ta/T_REF, idx[-1])
    used = idx[:len(logs)]
    residual = logs[used] + BETA_SIGN[idx]*beta - np.log(case.target[idx])
    J = np.sqrt(w[idx, None])*np.column_stack([BETA_SIGN[idx], da[used]])
    U, singular, Vt = np.linalg.svd(J, full_matrices=False)
    weak = Vt[-1]*np.sign(Vt[-1, 1])
    corr = -(J[:, 0] @ J[:, 1])/(np.linalg.norm(J[:, 0])*np.linalg.norm(J[:, 1]))
    return dict(sigma_max=singular[0], sigma_min=singular[-1],
                condition=singular[0]/singular[-1], correlation=corr,
                weak_beta=weak[0], weak_scaled_Ta=weak[1],
                grad_inf=np.max(abs(2*J.T @ (np.sqrt(w[idx])*residual))))


def direct_fit(case, w):
    """Непосредственная 2D-подгонка с тремя стартами, не использует профиль."""
    idx = w > 0
    sign, scale = BETA_SIGN[idx], np.sqrt(w[idx])
    target = np.log(case.target[idx])

    def residual(theta):
        beta, a = theta
        logs, _ = case.logs(a, idx[-1])
        return scale*(logs[idx[:len(logs)]] + sign*beta-target)

    results = [least_squares(residual, start, bounds=([-np.inf, 0], [np.inf, SEARCH[-1]]),
                             ftol=1e-12, gtol=1e-12, xtol=1e-12)
               for start in [(3., 5.), (5., 20.), (8., 50.)]]
    best = min(results, key=lambda r: r.fun @ r.fun)
    return best.x, float(best.fun @ best.fun)


def fit_job(job):
    case, method, w = job
    key = dict(experiment_id=case.row.experiment_id, model=method)
    try:
        fitted = fit(case, w)
        return dict(key, **fitted, **sensitivity(case, w, fitted["beta"], fitted["Ta"]),
                    fit_status="ok", fit_error="")
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(key, fit_status="failed", fit_error=str(error))


def evaluate(job):
    """Сравнение в физическом времени и проверка той же пары через CHEMAR."""
    case, record = job
    row = case.row
    base = dict(experiment_id=row.experiment_id, split=row.split, model=record.model)
    if record.fit_status != "ok":
        return dict(base, status="fit_failed", error=record.fit_error)
    try:
        data = g.run(row, record.A, record.Ta)
        physical = g.check(row, data, record.A, record.Ta)
        ref = case.ref
        t, T, rate, heat = data[:, :4].T
        progress = [g.k.crossing(t, T, level) for level in case.levels]
        actual_t = time_values(g.k.crossing(t, T, T[0]+100), progress)
        actual = np.r_[actual_t, heat.max(), rate.max()]
        errors = 100*abs(actual/case.target-1)
        log_ratios = np.log(actual/case.target)
        logs, _ = case.time_log(record.Ta/T_REF)
        integral_times = np.exp(logs-record.beta)
        gap = 100*abs(actual_t/integral_times-1)
        grid = np.union1d(t, ref.time_s)

        def trajectory(signal, name, offset=0.):
            prediction = np.interp(grid, t, signal) - offset
            truth = np.interp(grid, ref.time_s, ref[name]) - offset
            return g.k.relative_l2(grid, prediction, truth)

        Y = data[:, 4:8]*g.m.mass/row.density_kg_m3
        composition = {f"err_Y_{s}": trajectory(Y[:, j], f"Y_{s}")
                       for j, s in enumerate(g.names)}
        rms_shape = np.sqrt(np.mean(log_ratios[3:11]**2))
        peak_check = {}
        if hasattr(case, "peak_T"):
            values, _, peak_T = case.peak_log_at(record.Ta/T_REF)
            predicted = np.exp(values+record.beta)
            peak_check = dict(quad_heat=predicted[0], quad_rate=predicted[1],
                              quad_heat_T=peak_T[0], quad_rate_T=peak_T[1],
                              quad_heat_gap_pct=100*abs(actual[-2]/predicted[0]-1),
                              quad_rate_gap_pct=100*abs(actual[-1]/predicted[1]-1),
                              horizon_contains_peaks=T[-1] >= peak_T.max())
        finite_gap = gap[np.isfinite(gap)]
        status = "ok" if np.isfinite(actual_t).all() else "partial_front"
        return dict(base, status=status, error="", **physical, **composition, **peak_check,
                    **{f"pred_t{p}_s": v for p, v in zip(PERCENT, progress)},
                    **{f"pred_{key}": v for key, v in zip(KEYS, actual)},
                    **{f"log_{key}": v for key, v in zip(KEYS, log_ratios)},
                    **{f"quad_{key}_s": v for key, v in zip(TIME_KEYS, integral_times)},
                    **{f"quad_{key}_gap_pct": v for key, v in zip(TIME_KEYS, gap)},
                    err_tau=errors[0], err_width=errors[1], err_t10=errors[2],
                    err_shape=100*rms_shape, err_heat=errors[-2], err_rate=errors[-1],
                    err_T=trajectory(T, "temperature_K", T[0]),
                    err_final_K=abs(T[-1]-ref.temperature_K.iloc[-1]),
                    final_T_K=T[-1], final_eq_gap_K=abs(T[-1]-case.eq_g0),
                    time_check_max_pct=finite_gap.max() if finite_gap.size else np.nan)
    except (ValueError, RuntimeError, FloatingPointError, AssertionError) as error:
        return dict(base, status="simulation_failed", error=str(error) or type(error).__name__)


def evaluate_table(params, cases):
    by_id = {case.row.experiment_id: case for case in cases}
    return g.k.parallel(evaluate, [(by_id[r.experiment_id], r) for r in params.itertuples()])


def compare_losses(metrics, peaks=False):
    """Минимакс по P90 модулей лог-ошибок. Полнота фронта имеет приоритет."""
    rows = []
    for name, group in metrics.groupby("model", sort=False):
        abs_logs = group[[f"log_{key}" for key in KEYS]].abs()
        terms = abs_logs[["log_tau", "log_width", "log_t10"]].copy()
        terms["shape"] = group.err_shape/100
        if peaks:
            terms = pd.concat([terms, abs_logs[["log_heat", "log_rate"]]], axis=1)
        p90 = terms.quantile(.9)
        rows.append(dict(model=name, incomplete=group.status.ne("ok").sum(),
                         worst_p90=p90.max(), **p90.to_dict()))
    return pd.DataFrame(rows).set_index("model").sort_values(["incomplete", "worst_p90"])


"""Выбор путей H2/O2 на пилоте 12–13. Номера R соответствуют калиброванной базе."""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import least_squares

import extended_kinetics as e

k = e.k
OUT = k.out / "reaction_pathway_selection"
NAMES = e.g.names + ["H", "O", "OH"]
FULL = e.s.DETAIL
BASE = (3, 5, 6)
MODELS = dict(M0=BASE, M1=BASE+(1,), M2=BASE+(2,), M3=BASE+(7,), M4=BASE+(8,),
              M5=BASE+(1, 2), M6=BASE+(1, 2, 7), M7=(3, 5, 2), M8=(3, 5, 7), M9=(3, 1, 2))
CRITERIA = yaml.safe_load((k.d.repo / "configs/hydrogen_oxygen_nitrogen.yaml").read_bytes())["diagnostics"]
WINDOW = 4e-4


def mechanism(ids):
    # Зарезервируем отдельный id для G0, чтобы не дублировать R1.
    g0 = yaml.safe_load((e.g.folder / "reactions.yaml").read_bytes())["reactions"][0]
    assert g0["name"] == "G0" and len(set(ids)) == len(ids)
    reactions = [dict(g0, id=20)] + [k.d.reactions[i-1] for i in ids]
    assert all(r["reversible"] and set(r["reactants"]) | set(r["products"]) <= set(NAMES)
               for r in reactions)
    return k.Mechanism(dict(species=[k.d.thermo[s] for s in NAMES]), dict(reactions=reactions))


def structure(label, ids, supports):
    m = mechanism(ids)
    rank = np.linalg.matrix_rank(m.nu)
    extra = len(NAMES) - rank - np.linalg.matrix_rank(m.atoms)
    blocked = set()
    for start in supports:
        present = set(start)
        while True:
            before = len(present)
            for r in m.reactions:
                left, right = set(r["reactants"]), set(r["products"])
                if left <= present:
                    present.update(right)
                if right <= present:
                    present.update(left)
            if len(present) == before:
                break
        blocked.update(set(NAMES) - present - {"N2"})
    return dict(model=label, channels="G0 "+" ".join(f"R{i}" for i in ids), count=len(ids)+1,
                rank=rank, extra=extra, blocked=" ".join(sorted(blocked)), eligible=not (extra or blocked))


def export(label, ids):
    m = mechanism(ids)
    folder = OUT / label
    folder.mkdir(exist_ok=True, parents=True)
    initial = yaml.safe_load((e.g.folder / "initial.yaml").read_bytes())
    initial["output"]["csv"] = f"output/reduction/reaction_pathway_selection/{label}/single.csv"
    for name, data in dict(initial=initial, species=dict(model="Glushko_Gurvich", species=m.species),
                           reactions=dict(units="SI_mol_m_s_K", reactions=m.reactions)).items():
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf8")
    return e.Reactor(folder, m)


def equilibrium(case, m):
    r = case.row
    ends = case.ref.iloc[[0, -1]]
    c = ends[["Y_"+s for s in m.names]].to_numpy()*r.density_kg_m3/m.mass
    T = ends.temperature_K.to_numpy()
    u = c[0] @ m.thermo(T[:1])[1][0] / r.density_kg_m3
    result = e.s.detailed_equilibrium(dict(c=c, temperature=T, u=[u], rho=[r.density_kg_m3],
                                           M=r.density_kg_m3/c.sum(axis=1)), m)
    if result is None:
        raise ValueError(r.experiment_id)
    return result


def area(t, T, Y, t90, eq):
    """Интегралы модулей отклонений от собственного UV после фронта."""
    if not np.isfinite(t90) or t90+WINDOW > t[-1]:
        raise ValueError("Не хватает траектории для окна релаксации")
    grid = np.r_[t90, t[(t > t90) & (t < t90+WINDOW)], t90+WINDOW]
    errors = [abs(T-eq[0]), abs(Y-eq[1]).sum(axis=1)]
    return np.array([np.diff(grid) @ ((v[1:]+v[:-1])*.5)
                     for v in (np.interp(grid, t, x) for x in errors)])


def prepare():
    _, cases, _ = e.load_pilot()
    old = pd.read_parquet(e.OUT / "metrics.parquet")
    old = old[old.model == e.LABELS[3]].set_index("experiment_id", verify_integrity=True)
    assert old.status.eq("ok").all() and len(old) == len(cases)
    m = mechanism(BASE)
    supports = set()
    for c in cases:
        r = c.row
        supports.add(tuple(s for s in NAMES if getattr(r, "X0_"+s) > 0))
        c.start = e.parameters(old.loc[r.experiment_id])
        c.eq = equilibrium(c, m)
        c.detail = equilibrium(c, FULL)
        np.testing.assert_allclose([c.eq[0], c.detail[0]],
                                   [old.loc[r.experiment_id].eq_K, r.equilibrium_temperature_K], atol=1e-6, rtol=0)
        c.Y19 = c.ref[["Y_"+s for s in FULL.names]].to_numpy()
        c.tail = area(c.ref.time_s.to_numpy(), c.ref.temperature_K.to_numpy(), c.Y19, r.progress_90_s, c.detail)
        assert (c.tail > 0).all() and r.horizon_s == .001
    return cases, supports


def settled(data, m, rho, eq):
    y = m.mass/rho
    final = data[-1, 4:4+len(y)]*y
    tail = data[data[:, 0] >= data[-1, 0]*(1-CRITERIA["tail_fraction"])]
    gaps = dict(gap_K=abs(data[-1, 1]-eq[0]), gap_Y=abs(final-eq[1]).max(),
                dT=abs(tail[:, 2]).max(), dY=abs(tail[:, 4+len(y):]*y).max())
    limits = [CRITERIA[key] for key in ("equilibrium_temperature_error_K", "equilibrium_mass_fraction_error",
                                        "tail_max_temperature_rate_K_s", "tail_max_mass_fraction_rate_s")]
    return dict(gaps, settled=all(a <= b for a, b in zip(gaps.values(), limits)))


def fractions(case, data, m):
    return data[:, 4:4+len(m.names)]*m.mass/case.row.density_kg_m3


def observe(case, data, m, reactor=None):
    front = e.characteristics(case, data)
    if not np.isfinite(front).all() or (front <= 0).any():
        raise ValueError("Не определены характеристики фронта")
    if front[1]+front[2]+WINDOW > data[-1, 0] and reactor is not None:
        # Только для интеграла после позднего фронта. Диагностика остаётся при 1 мс.
        solver, theta = reactor
        longer = case.row._replace(horizon_s=.001+WINDOW)
        data = solver.simulate(longer, theta)
        e.balances(m, longer, data)
    tail = area(data[:, 0], data[:, 1], fractions(case, data, m), front[1]+front[2], case.eq)
    return front/case.target, tail/case.tail


def evaluate(case, reactor, theta):
    r, m = case.row, reactor.m
    data = reactor.simulate(r, theta)
    balance = e.balances(m, r, data)
    ratio, relax = observe(case, data, m, (reactor, theta))
    err = 100*abs(ratio-1)
    t, T = data[:, :2].T
    times = case.ref.time_s.to_numpy()
    grid = np.union1d(t, times)
    err_T = k.relative_l2(grid, np.interp(grid, t, T)-T[0],
                         np.interp(grid, times, case.ref.temperature_K)-T[0])
    Y = fractions(case, data, m)
    # Отсутствующие HO2, H2O2 считаем нулевыми. Без перенормировки.
    pred = np.zeros((len(t), len(FULL.names)))
    ix = [FULL.names.index(s) for s in m.names]
    pred[:, ix] = Y
    eq_y = np.zeros(len(FULL.names))
    eq_y[ix] = case.eq[1]
    delta = abs(eq_y-case.detail[1])
    yerr = {}
    for j, s in enumerate(FULL.names):
        yerr["eq_"+s] = delta[j]
        yerr["max_"+s] = abs(np.interp(grid, t, pred[:, j])-np.interp(grid, times, case.Y19[:, j])).max()
    A, n, Ta = e.arrhenius(theta)
    return dict(beta=theta[0], n=n, Ta=Ta, A=A, Ea=Ta*k.R, err_tau=err[0], err_width=err[1],
                err_t10=err[2], err_shape=100*np.sqrt(np.mean(np.log(ratio[3:11])**2)),
                err_heat=err[-2], err_rate=err[-1], err_T=err_T, eq_K=case.eq[0],
                eq_err_K=abs(case.eq[0]-case.detail[0]), eq_err_Y=delta.max(),
                eq_residual=max(case.eq[2], case.detail[2]), final_err_Y=abs(pred[-1]-case.Y19[-1]).max(),
                peak_radical=Y[:, -3:].max(), ratio_T=relax[0], ratio_Y=relax[1],
                err_relax_T=100*abs(relax[0]-1), err_relax_Y=100*abs(relax[1]-1),
                **settled(data, m, r.density_kg_m3, case.eq), **balance, **yerr)


def run(cases, reactors, function, filename):
    def one(job):
        label, case = job
        row = dict(model=label, experiment_id=case.row.experiment_id, split="train")
        try:
            return dict(row, **function(case, reactors[label]), status="ok", error="")
        except (ValueError, RuntimeError, AssertionError) as exc:
            return dict(row, status="failed", error=repr(exc))
    results = k.parallel(one, [(label, c) for label in reactors for c in cases])
    assert not results.duplicated(["model", "experiment_id"]).any()
    results.to_parquet(OUT / filename, index=False)
    return results


def transfer(case, reactor):
    return evaluate(case, reactor, case.start)


def catalog(supports):
    ids = MODELS.copy()
    existing = {tuple(sorted(v)) for v in ids.values()}
    for size in (3, 4, 5):
        for group in combinations(range(1, 9), size):
            if group not in existing:
                ids["G"+"".join(map(str, group))] = group
    table = pd.DataFrame([structure(label, v, supports) for label, v in ids.items()])
    assert table["count"].eq(4).sum() == 56
    return ids, table


def screen(cases, supports):
    ids, table = catalog(supports)
    labels = table.loc[table.eligible & table["count"].eq(4) & ~table.model.isin(MODELS), "model"]
    return run(cases, {label: export(label, ids[label]) for label in labels}, transfer, "extra.parquet")


# Разделяем вес формы между восемью интервалами, вес релаксации между T и Y.
WEIGHTS = np.r_[10., 10., 10., np.full(8, 10/8), 1., 1., 5., 5.]


def residual(case, reactor, theta, tol, step):
    data = reactor.simulate(case.row, theta, tol=tol, max_step=step)
    ratios = np.concatenate(observe(case, data, reactor.m))
    if not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError("Некорректная невязка")
    return np.sqrt(WEIGHTS)*np.log(ratios)


def fit(case, reactor, budget=12):
    rejected = calls = 0

    def fun(x):
        nonlocal rejected, calls
        calls += 1
        try:
            return residual(case, reactor, x, 1e-6, 1e-5)
        except (ValueError, RuntimeError):
            rejected += 1
            return np.full(len(WEIGHTS), 100.)

    def jac(x):
        base = fun(x)
        return np.column_stack([(fun(x+v)-base)/.004 for v in .004*np.eye(3)])

    opt = least_squares(fun, case.start, jac=jac, bounds=(e.LOW, e.HIGH), max_nfev=budget,
                        xtol=1e-5, ftol=2e-6, gtol=1e-5)

    def accurate(x):
        return residual(case, reactor, x, 1e-8, 1e-6)

    before = np.linalg.norm(accurate(case.start))
    try:
        after = np.linalg.norm(accurate(opt.x))
    except (ValueError, RuntimeError):
        after = np.inf
    theta = opt.x if after < before else case.start
    J = e.finite_jacobian(lambda x: residual(case, reactor, x, 1e-7, 3e-6), theta, .003)
    sv = np.linalg.svd(J, compute_uv=False)
    return dict(evaluate(case, reactor, theta), loss0=before**2, loss=min(before, after)**2,
                accepted=after < before, optimizer_status=opt.status, calls=calls, rejected=rejected,
                at_bound=np.any(np.isclose(theta, e.LOW) | np.isclose(theta, e.HIGH)),
                sigma_min=sv[-1], condition=sv[0]/sv[-1])


def shortlist(cases, supports):
    """Сравниваем все дополнительные схемы из 5 и 6 реакций на начале maximin-выборки."""
    ids, table = catalog(supports)
    sub = table[table.eligible & table["count"].isin([5, 6]) & ~table.model.isin(MODELS)]
    reactors = {label: export(label, ids[label]) for label in sub.model}
    probe = run(cases[:12], reactors, transfer, "probe.parquet")
    best = []
    for count in (5, 6):
        labels = sub.loc[sub["count"] == count, "model"]
        stats = summary(probe[probe.model.isin(labels)])
        best.extend(stats[stats.ok == 12].sort_values(["settled", "score"], ascending=[False, True]).index[:2])
    return run(cases, {label: reactors[label] for label in best}, transfer, "shortlist.parquet")


METRICS = ["eq_err_K", "eq_err_Y", "err_tau", "err_width", "err_shape", "err_heat", "err_rate",
           "err_T", "err_relax_T", "err_relax_Y", "gap_K", "gap_Y", "final_err_Y"]


def summary(frame):
    good = frame[frame.status.eq("ok")]
    table = good.groupby("model")[METRICS].quantile(.9).reindex(frame.model.unique())
    table["ok"] = frame.status.eq("ok").groupby(frame.model).sum()
    table["settled"] = frame.settled.eq(True).groupby(frame.model).sum()
    table["score"] = table[["err_tau", "err_width", "err_relax_T", "err_relax_Y"]].max(axis=1)
    return table


def timed(case, reactor, theta):
    """Одинаковый вызов DLL для всех схем. stats[0] измеряется в src/study.cpp."""
    r = case.row
    m = reactor.m
    params = reactor.base.copy()
    if theta is None:
        p = m.reactions[0]["forward"]
        params[0] = p["A"], p["n"], p["activation_temperature_K"]
    else:
        params[0] = e.arrhenius(theta)
    x = np.array([getattr(r, "X0_"+s) for s in m.names])
    c = r.density_kg_m3*x/(x @ m.mass)
    buf = np.empty((30000, 4+2*len(c)))
    stats = np.empty(5)
    error = e.ct.create_string_buffer(1024)
    start = perf_counter()
    count = e.g.native(reactor.folder, len(c), c, r.temperature_K, r.density_kg_m3,
                       r.horizon_s, 1e-8, len(params), params, 1e-6, len(buf), buf, stats, error, len(error))
    elapsed = perf_counter()-start
    if count < 0:
        raise RuntimeError(error.value.decode(errors="replace"))
    assert buf[count-1, 0] == r.horizon_s and max(stats[1:4]) < 1e-8
    if theta is None:
        np.testing.assert_allclose(buf[count-1, 1], r.final_temperature_K, atol=1e-5, rtol=0)
    return dict(seconds=stats[0], wall_s=elapsed, steps=count-1, rejected=int(stats[4]))


def benchmark(cases, ids, fitted, repeats=3):
    subset = cases[:12]
    assert FULL.reactions == k.d.reactions
    reactors = {"R19": e.Reactor(k.full, FULL)}
    lookup = {(r.model, r.experiment_id): e.parameters(r) for r in fitted.itertuples()}
    for label in fitted.model.unique():
        reactors[label] = export(label, ids[label])
    results = []
    rng = np.random.default_rng(14)
    for i in range(-1, repeats):
        for c in subset[:1] if i < 0 else subset:
            for name in rng.permutation(list(reactors)):
                eid = c.row.experiment_id
                theta = None if name == "R19" else lookup[name, eid]
                record = timed(c, reactors[name], theta)
                if i >= 0:
                    results.append(dict(record, experiment_id=eid, model=name, repeat=i))
    frame = pd.DataFrame(results)
    frame.to_parquet(OUT / "timing.parquet", index=False)
    return frame


def relaxation_time(t, temp, y, eq, t90):
    """Время от t90 до окончательного входа T и Y в допуски, с линейной интерполяцией."""
    dT = abs(temp-eq[0])/CRITERIA["equilibrium_temperature_error_K"]
    dY = abs(y-eq[1]).max(axis=1)/CRITERIA["equilibrium_mass_fraction_error"]
    ratio = np.maximum(dT, dY)
    outside = np.flatnonzero((t >= t90) & (ratio > 1))
    if not len(outside):
        return 0.
    i = outside[-1]
    if i+1 == len(t):
        return np.nan
    return t[i]-t90 + (t[i+1]-t[i])*(ratio[i]-1)/(ratio[i]-ratio[i+1])


def duration_check(cases, ids, fitted):
    """Отдельная проверка длительности релаксации, вне функции потерь."""
    lookup = {(r.model, r.experiment_id): e.parameters(r) for r in fitted.itertuples()}
    solvers = {a: export(a, ids[a]) for a in fitted.model.unique()}

    def pair(job):
        name, c = job
        r = c.row
        solver = solvers[name]
        data = solver.simulate(r, lookup[name, r.experiment_id])
        t, T = data[:, :2].T
        Y = fractions(c, data, solver.m)
        t90 = k.crossing(t, T, c.levels[-1])
        t50 = k.crossing(t, T, c.levels[4])
        ref = relaxation_time(c.ref.time_s.to_numpy(), c.ref.temperature_K.to_numpy(),
                              c.Y19, c.detail, r.progress_90_s)
        actual = relaxation_time(t, T, Y, c.eq, t90)
        assert np.isfinite(ref) and ref > 0
        return dict(model=name, experiment_id=r.experiment_id, t19_us=1e6*ref, duration_us=1e6*actual,
                    censored=not np.isfinite(actual), err_duration=100*abs(actual/ref-1),
                    err_t50=100*abs(t50/r.progress_50_s-1))

    frame = k.parallel(pair, [(a, c) for a in solvers for c in cases])
    frame.to_parquet(OUT / "duration.parquet", index=False)
    return frame


"""Опыт 17. Сопоставление функций потерь на фиксированной выборке G12378."""
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

import g12378_physics as phys

a, e, k, p = phys.a, phys.e, phys.k, phys.p
OUT = k.d.repo / "docs" / "g12378_losses"
CACHE = k.out / "g12378_losses"
E = [f"E{i}" for i in range(7)]
SEARCH = E + ["C6"]
SIGNALS = ["T", "H2", "O2", "H2O", "H", "OH"]
LIMITS = phys.LIMITS
BUDGET = 42
WORKERS = 8


def prepare(c):
    c.tr = c.ref.time_s.to_numpy()
    c.yr = c.ref[["temperature_K"]+["Y_"+s for s in SIGNALS[1:]]].to_numpy(copy=True)
    c.yr[:, 0] -= c.row.temperature_K
    c.duration = p.relaxation_time(c.tr, c.ref.temperature_K.to_numpy(), c.Y19,
                                   c.detail, c.row.progress_90_s)
    assert c.duration > 0 and c.row.horizon_s == .001
    return c


def curve_errors(c, t, T, y, m):
    """Относительная L² за весь опыт и RMSE каждой фазы в долях пика эталона."""
    levels = [c.row.progress_10_s, c.row.progress_90_s]
    v = np.column_stack([T-T[0], y[:, [m.names.index(s) for s in SIGNALS[1:]]]])
    grid = np.unique(np.concatenate([t, c.tr, levels]))
    target = np.array([np.interp(grid, c.tr, col) for col in c.yr.T])
    diff = np.array([np.interp(grid, t, col) for col in v.T])-target
    dt = np.diff(grid)

    def sq(z):
        l, r = z[:, :-1], z[:, 1:]
        return (l*l+l*r+r*r)*(dt/3)

    terms = sq(diff)
    rel = np.sqrt(terms.sum(1)/sq(target).sum(1))
    cuts = [0, *np.searchsorted(grid, levels), len(dt)]
    phase = np.array([terms[:, i:j].sum(1)/(grid[j]-grid[i]) for i, j in zip(cuts, cuts[1:])])
    staged = np.sqrt(np.array([.2, .5, .3]) @ phase)/target.max(1)
    return rel, staged


def losses(x):
    ratios = np.array([x["ratio_"+s] for s in e.s.KEYS+["relax_T", "relax_Y"]])
    primary = np.array([x[s]/v for s, v in LIMITS.items() if s != "eq_err_K"])
    extra = [x["err_rate"]/10, x["err_shape"]/10]
    groups = np.r_[primary, extra]
    phase = groups.copy()
    phase[3] = x["stage_T"]/5
    phase[4] = max(x["stage_"+s] for s in phys.MAJOR)/10
    phase = np.r_[phase, max(x["stage_H"], x["stage_OH"])/15]
    mse, worst = np.mean(groups**2), np.max(groups**2)
    return dict(E0=p.WEIGHTS @ np.log(ratios)**2, E1=mse, E2=worst,
                E3=.75*mse+.25*worst, E4=.5*(mse+worst), E5=.25*mse+.75*worst,
                E6=.5*(np.mean(phase**2)+np.max(phase**2)), C6=np.max(primary**2))


def measure(c, data, m, eq, exact):
    t, T, _, q = data[:, :4].T
    y = p.fractions(c, data, m)
    pred = e.characteristics(c, data)
    if not (pred > 0).all() or not np.isfinite(pred).all():
        raise ValueError("front")
    t90 = pred[1]+pred[2]
    dur = p.relaxation_time(t, T, y, eq, t90)
    tail = p.area(t, T, y, t90, eq)
    if not dur > 0 or not (tail > 0).all():
        raise ValueError("relaxation")
    ratios = pred/c.target
    rel, staged = curve_errors(c, t, T, y, m)
    result = dict(zip(["ratio_"+s for s in e.s.KEYS+["relax_T", "relax_Y"]],
                      np.r_[ratios, tail/c.tail]))
    result.update(err_tau=100*abs(ratios[0]-1), err_width=100*abs(ratios[1]-1),
                  err_heat=100*abs(ratios[11]-1), err_rate=100*abs(ratios[12]-1),
                  err_duration=100*abs(dur/c.duration-1), ratio_duration=dur/c.duration,
                  err_shape=100*np.sqrt(np.mean((ratios[3:11]-1)**2)),
                  eq_err_K=abs(eq[0]-c.detail[0]), err_major=100*max(rel[1:4]))
    for name, values in [("err_", rel), ("stage_", staged)]:
        result.update(zip([name+s for s in SIGNALS], 100*values))
    result.update(losses(result))
    if not np.isfinite(list(result.values())).all():
        raise ValueError("nonfinite")
    if exact:
        result.update(e.balances(m, c.row, data), **p.settled(data, m, c.row.density_kg_m3, eq))
        h = y[:, m.names.index("H")]
        result.update(H_at_q_pct=100*h[q.argmax()]/h.max(), H_lag_us=1e6*(t[h.argmax()]-t[q.argmax()]),
                      peaks_q=len(find_peaks(q, prominence=.05*q.max())[0]),
                      within_all=all(result[s] <= v for s, v in LIMITS.items()))
    return result


def dataset():
    cases, _ = p.prepare()
    old = pd.read_parquet(p.OUT/"fit_G12378.parquet").set_index("experiment_id", verify_integrity=True)
    assert len(cases) == len(old) == 100 and set(old.index) == {c.row.experiment_id for c in cases}
    for c in cases:
        prepare(c)
        row = old.loc[c.row.experiment_id]
        c.prev = e.parameters(row)
        c.old_loss = row.loss
    return cases


def basis(c):
    # Координаты: изменения ln k в начале и середине нагрева, изменение a.
    T = np.array([c.row.temperature_K+30, c.levels[2]])
    jac = np.column_stack([np.ones(2), 1-e.TREF/T, np.log(T/e.TREF)])
    return np.linalg.solve(np.vstack([jac, [0., 1., 0.]]), np.diag([.06, .16, 6.]))


def search(c, solver, budget=BUDGET, start=None, methods=SEARCH):
    saved = {}
    base = c.prev if start is None else start
    directions = basis(c)

    def trial(theta):
        key = tuple(theta)
        if key not in saved:
            try:
                data = solver.simulate(c.row, theta, tol=1e-6, max_step=1e-5)
                saved[key] = measure(c, data, solver.m, c.eq, False)
            except (RuntimeError, ValueError):
                saved[key] = None
        return saved[key]

    # Отражаем направление у границы, чтобы все начальные вершины были допустимы.
    simplex = np.vstack([np.zeros(3), np.eye(3)])
    for v in simplex[1:]:
        theta = base+directions @ v
        if np.any(theta < e.LOW) or np.any(theta > e.HIGH):
            v *= -1
    stats = {}
    for method in methods:
        def fun(z):
            theta = base+directions @ z
            violation = theta-np.clip(theta, e.LOW, e.HIGH)
            if np.any(violation):
                return 1e6+violation @ violation
            result = trial(theta)
            return result[method] if result is not None else 1e7

        opt = minimize(fun, np.zeros(3), method="Nelder-Mead",
                       options=dict(initial_simplex=simplex.copy(), maxfev=budget,
                                    xatol=1e-5, fatol=1e-7))
        stats[method] = (opt.nfev, opt.fun, opt.status)
    # Каждая функция получает доступ к одному и тому же набору посчитанных траекторий.
    if start is None:
        trial(c.prev)
        trial(c.start)
    valid = [(theta, values) for theta, values in saved.items() if values is not None]
    rows = []
    for method in methods:
        theta, best = min(valid, key=lambda pair: pair[1][method])
        calls, raw, status = stats[method]
        rows.append(dict(experiment_id=c.row.experiment_id, method=method, calls=calls,
                         search_status=status, own_loss=raw, pool_loss=best[method],
                         unique=len(saved), rejected=len(saved)-len(valid),
                         **dict(zip(a.THETA, theta))))
    return pd.DataFrame(rows)


def fit_all(cases, solver, resume=False):
    CACHE.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    def fit(c):
        path = CACHE/(c.row.experiment_id+".csv")
        if not resume or not path.exists():
            frame = search(c, solver)
            frame.to_csv(path, index=False)
        frame = pd.read_csv(path, float_precision="round_trip")
        assert frame.method.tolist() == SEARCH and frame.experiment_id.eq(c.row.experiment_id).all()
        return frame
    frames = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, frame in enumerate(pool.map(fit, cases), 1):
            frames.append(frame)
            if i % 10 == 0:
                print("Search", i, round(perf_counter()-start, 1), "s", flush=True)
    return pd.concat(frames, ignore_index=True)


def exact(c, solver, theta, method, tol=1e-8):
    data = solver.simulate(c.row, theta, tol=tol)
    return dict(experiment_id=c.row.experiment_id, method=method,
                **dict(zip(a.THETA, theta)), **measure(c, data, solver.m, c.eq, True))


def initial_rates(cases, frame, solver):
    """Проверка источников при нулевых концентрациях радикалов и воды в начальной смеси."""
    m = solver.m
    h = m.names.index("H")
    water = m.names.index("H2O")
    columns = ["time_s", "dTdt_K_s", "source_H_kg_m3_s", "source_H2O_kg_m3_s"]
    rows = []
    for c in cases:
        row = c.row
        assert all(getattr(row, "X0_"+s) == 0 for s in ["H", "O", "OH", "H2O", "HO2", "H2O2"])
        first = k.reference(row, columns).iloc[0]
        assert first.time_s == 0
        x = np.array([getattr(row, "X0_"+s) for s in m.names])
        conc = row.density_kg_m3*x/(x @ m.mass)
        _, u, _, cp = m.thermo(row.temperature_K)
        q_mol = -u[0] @ m.nu[:, 0]
        cv = conc @ (cp[0]-k.R)
        assert q_mol > 0 and cv > 0 and m.nu[h, 0] == 0
        for z in frame[frame.experiment_id.eq(row.experiment_id)].itertuples():
            A, n, Ta = e.arrhenius([z.beta, z.a, z.n])
            rate = A*row.temperature_K**n*np.exp(-Ta/row.temperature_K)*np.prod(conc**m.left[:, 0])
            rows.append(dict(experiment_id=row.experiment_id, method=z.method, dTdt_K_s=rate*q_mol/cv,
                             ref_dTdt_K_s=first.dTdt_K_s, H_kg_m3_s=rate*m.nu[h, 0]*m.mass[h],
                             ref_H_kg_m3_s=first.source_H_kg_m3_s,
                             H2O_kg_m3_s=rate*m.nu[water, 0]*m.mass[water],
                             ref_H2O_kg_m3_s=first.source_H2O_kg_m3_s))
    return pd.DataFrame(rows)


def refine(cases, solver, table):
    """Снова ранжируем финалистов после точного интегрирования."""
    def one(c):
        subset = table.loc[table.experiment_id.eq(c.row.experiment_id)]
        assert set(subset.method) == set(SEARCH)
        candidates = subset[a.THETA].drop_duplicates().to_numpy()
        old = exact(c, solver, c.prev, "previous")
        np.testing.assert_allclose(old["E0"], c.old_loss, rtol=1e-8)
        trials = [old]+[exact(c, solver, x, "candidate") for x in candidates
                        if not np.array_equal(x, c.prev)]
        results = [old]
        for method in SEARCH:
            best = min(trials, key=lambda item: item[method])
            results.append(dict(best, method=method))
        return pd.DataFrame(results)
    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.concat(pool.map(one, cases), ignore_index=True)


def stress(cases, solver):
    """Отдельная проверка чувствительности C6 к старту и бюджету, без изменения меток."""
    jobs = []
    for c in cases[::9]:
        # n=0 с теми же ln k в двух точках, что у исходной тройки.
        d = basis(c)[:, 2]
        zero = c.prev-d*(c.prev[2]/d[2])
        for name, x in [("prior", c.prev), ("stage13", c.start), ("zero_n", zero)]:
            assert (x >= e.LOW).all() and (x <= e.HIGH).all()
            jobs.append((c, name, x))

    def one(job):
        c, name, x = job
        fit = search(c, solver, budget=100, start=x, methods=["C6"]).iloc[0]
        result = exact(c, solver, fit[a.THETA].to_numpy(float), name)
        return dict(result, calls=fit.calls, status=fit.search_status, rejected=fit.rejected,
                    **dict(zip(["start_"+s for s in a.THETA], x)))
    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.DataFrame(pool.map(one, jobs))


def control(cases):
    seven = k.Reactor(k.d.repo/"data"/"reduced_seven_refit")
    assert seven.ids == [1, 2, 3, 7, 9, 10, 11]
    def one(c):
        data = seven.run(c.row)[0]
        eq = p.equilibrium(c, seven.m)
        return dict(experiment_id=c.row.experiment_id, method="S7",
                    **measure(c, data, seven.m, eq, True))
    return k.parallel(one, cases)


def check_s7(cases):
    """Контроль пограничного P90 релаксации. Обе схемы без прореживания сетки."""
    seven, full = k.Reactor(k.d.repo/"data/reduced_seven_refit"), k.Reactor(k.full)
    def one(c):
        row = c.row
        result = dict(experiment_id=row.experiment_id)
        for tag, solver in [("S7", seven), ("full", full)]:
            data = solver.run(row, tol=1e-9)[0]
            eq = p.equilibrium(c, solver.m)
            t, T = data[:, :2].T
            t90 = k.crossing(t, T, c.levels[-1])
            y = p.fractions(c, data, solver.m)
            result[tag] = p.relaxation_time(t, T, y, eq, t90)
            assert result[tag] > 0
        result["err_duration"] = 100*abs(result["S7"]/result["full"]-1)
        return result
    result = k.parallel(one, cases)
    result.to_csv(OUT/"s7_tight.csv", index=False)
    return result


def validate(train, labels, val, solver):
    """Один ранее выбранный класс регрессии, одна регуляризация для всех методов."""
    x = a.input_matrix([c.row for c in train])
    v = a.input_matrix([c.row for c in val])
    ids = [c.row.experiment_id for c in train]
    assert set(ids).isdisjoint(c.row.experiment_id for c in val)
    cfg = dict(family="cubic", degree=3, alpha=.0001)
    models, jobs = {}, []
    for method in [*SEARCH, "previous"]:
        subset = labels[labels.method.eq(method)].set_index("experiment_id").loc[ids]
        model = a.learn(x, subset[a.THETA].to_numpy(), cfg, a.SEED)
        models[method] = model
        theta = a.predict(model, v)
        clipped = (theta != a.predict(model, v, clip=False)).any(axis=1)
        jobs.extend(zip(val, theta, [method]*len(val), clipped))
    (OUT/"cubic.json").write_text(json.dumps(dict(features=a.FEATURES, theta=a.THETA,
        Tref=e.TREF, models=models), default=lambda v: v.tolist(), allow_nan=False), encoding="utf8")

    def one(job):
        c, theta, method, clipped = job
        return dict(exact(c, solver, theta, method), clipped=clipped)
    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.DataFrame(pool.map(one, jobs))


def summary(frame):
    records = []
    for method, part in frame.groupby("method"):
        metrics = list(LIMITS)+["err_"+s for s in SIGNALS[1:]+["shape","rate"]]
        assert np.isfinite(part[metrics]).all().all() and part.experiment_id.is_unique
        quantiles = part[metrics].quantile(.9)
        norms = quantiles[list(LIMITS)]/pd.Series(LIMITS)
        records.append(dict(method=method, n=len(part), J90=norms.max(), worst=norms.idxmax(),
                            passed=int((norms<=1).sum()), joint=part.within_all.sum(),
                            settled=part.settled.sum(), double_q=(part.peaks_q>=2).sum(),
                            median_H_at_q_pct=part.H_at_q_pct.median(),
                            median_lag_us=part.H_lag_us.median(),
                            **quantiles.to_dict(),
                            **{"ok_"+s: (part[s] <= v).sum() for s, v in LIMITS.items()}))
    return pd.DataFrame(records)


def save(frame, name):
    frame.to_csv(OUT/(name+".csv"), index=False)
    result = summary(frame)
    result.to_csv(OUT/(name+"_summary.csv"), index=False)
    print(name, result.iloc[:, :17].round(4).to_string(index=False), sep="\n", flush=True)


def report():
    """Независимая сверка сводок, распределения ошибок и сравнение с исходным опытом."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    order = ["previous", *SEARCH, "S7"]
    names = ["Опыт 14", *SEARCH, "S7"]
    records = []
    initial = pd.read_csv(OUT/"initial.csv")
    assert (initial.dTdt_K_s > 0).all() and (initial.ref_dTdt_K_s < 0).all()
    assert (initial.H_kg_m3_s == 0).all() and (initial.ref_H_kg_m3_s > 0).all()
    assert (initial.H2O_kg_m3_s > 0).all() and (initial.ref_H2O_kg_m3_s == 0).all()
    seven = k.Reactor(k.d.repo/"data/reduced_seven_refit")
    c = next(c for c in dataset() if c.row.experiment_id == "train-00167")
    extended = seven.run(c.row._replace(horizon_s=.002))[0]
    print("S7, train-00167, 2 ms", p.settled(extended, seven.m, c.row.density_kg_m3,
                                            p.equilibrium(c, seven.m)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    cmap = ListedColormap(["#cbe9de", "#f8ead1", "#f7c396", "#e68165", "#ac3c37"])
    norm = BoundaryNorm([0, 1.0000001, 1.5, 2, 3, np.inf], cmap.N)
    for ax, title, split, n in zip(axes, ["Индивидуальный подбор · 100", "Кубическая регрессия · 128"],
                                   ["train", "validation"], [100, 128]):
        frame = pd.read_csv(OUT/(split+".csv"), float_precision="round_trip")
        assert len(frame) == n*len(order) and not frame.duplicated(["method","experiment_id"]).any()
        assert frame.experiment_id.nunique() == n and set(order) == set(frame.method)
        assert frame.experiment_id.str.startswith(split+"-").all()
        assert frame.mass.max() < 1e-8 and frame.energy.max() < 1e-8 and frame.min_c.min() >= -1e-11
        assert frame.within_all.equals(frame[list(LIMITS)].le(pd.Series(LIMITS)).all(axis=1))
        assert np.allclose(frame.err_major, frame[["err_H2","err_O2","err_H2O"]].max(axis=1))
        for key in ["err_tau", "err_width", "err_heat", "err_rate", "err_duration"]:
            np.testing.assert_allclose(frame[key], 100*abs(frame["ratio_"+key[4:]]-1), atol=1e-9)
        if split == "validation":
            old = pd.read_parquet(a.OUT/"validation_G12378.parquet").query("method == 'cubic'")
            old = old.set_index("experiment_id").sort_index()
            new = frame[frame.method.eq("previous")].set_index("experiment_id").sort_index()
            assert old.index.equals(new.index)
            for key in ["err_tau", "err_width", "err_T", "err_heat", "err_duration"]:
                np.testing.assert_allclose(new[key], old[key], atol=.002, rtol=.0001)
        else:
            for key in SEARCH:
                values = frame[frame.method.ne("S7")].pivot(index="experiment_id", columns="method", values=key)
                np.testing.assert_allclose(values[key], values.min(axis=1), rtol=1e-10)
        for method, part in frame.groupby("method"):
            for key in [*LIMITS, "err_shape", "err_rate", "err_H2", "err_O2", "err_H2O", "err_H", "err_OH"]:
                values = part[key]
                records.append(dict(split=split, method=method, metric=key, p50=values.median(),
                                    p90=values.quantile(.9), p95=values.quantile(.95), maximum=values.max(),
                                    worst=part.loc[values.idxmax(), "experiment_id"]))
        errors = frame.groupby("method")[list(LIMITS)].quantile(.9).loc[order]/pd.Series(LIMITS)
        saved = pd.read_csv(OUT/(split+"_summary.csv")).set_index("method").loc[order]
        np.testing.assert_allclose(errors.max(axis=1), saved.J90)
        ax.imshow(errors, cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(range(len(order)), labels=names)
        ax.set_xticks(range(7), labels=["τ", "Ширина", "Релакс.", "Нагрев", "Состав", "Пик q", "T равн."])
        ax.tick_params(length=0, labelsize=10, pad=7)
        ax.xaxis.tick_top()
        ax.set_title(title, loc="left", weight="bold", pad=15)
        for side in ax.spines.values():
            side.set_visible(False)
        for (i, j), val in np.ndenumerate(errors.to_numpy()):
            ax.text(j, i, f"{val:.2f}".replace(".", ","), ha="center", va="center",
                    color="white" if val >= 3 else "#202d39", weight="bold" if val >= 3 else "normal")
    fig.suptitle("P90 ошибки в долях допуска", weight="bold", x=.02, ha="left", fontsize=16)
    fig.text(.02, .025, "Зелёный — в пределах допуска (≤ 1). Чем темнее красный, тем больше превышение. "
             "В ячейках округлённые значения.", fontsize=10)
    fig.tight_layout(rect=[0, .06, 1, .96])
    fig.savefig(OUT/"comparison.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(records).to_csv(OUT/"quantiles.csv", index=False)


def evaluate(train, solver, raw):
    raw.to_csv(OUT/"search.csv", index=False)
    fitted = refine(train, solver, raw)
    initial_rates(train, fitted, solver).to_csv(OUT/"initial.csv", index=False)
    save(pd.concat([fitted, control(train)], ignore_index=True), "train")
    val = [prepare(c) for c in a.holdout("validation", 128)]
    predictions = validate(train, fitted, val, solver)
    save(pd.concat([predictions, control(val)], ignore_index=True), "validation")


def main(resume=False):
    OUT.mkdir(exist_ok=True, parents=True)
    train = dataset()
    solver = a.reactor("G12378")
    assert solver.m.species == p.mechanism(p.BASE).species
    evaluate(train, solver, fit_all(train, solver, resume))
    stress(train, solver).to_csv(OUT/"multistart.csv", index=False)
    check_s7(train)
    report()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

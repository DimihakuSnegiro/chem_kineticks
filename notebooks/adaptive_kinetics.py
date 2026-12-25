"""Проверка адаптации G0 на независимых смесях. Продолжение опыта 14."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

import reaction_pathway_selection as p

e, k = p.e, p.k
OUT = k.out / "adaptive_kinetics"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ("G12378", "M6")
FEATURES = e.g.features
THETA = ["beta", "a", "n"]
PENALTY = 1000.
SEED = 1516


def reactor(name):
    directory = p.OUT / name
    m = k.Reactor(directory).m
    expected = p.mechanism((1, 2, 3, 7, 8) if name == "G12378" else p.MODELS[name])
    assert name in MODELS and m.names == p.NAMES and m.reactions == expected.reactions
    return e.Reactor(directory, m)


def train_table():
    labels = pd.read_parquet(p.OUT / "coefficients.parquet")
    labels = labels[labels.model.isin(MODELS)].copy()
    labels["a"] = labels.Ta / e.TREF
    rows = pd.DataFrame(k.cases("train"))
    result = labels.merge(rows[["experiment_id", *FEATURES]], on="experiment_id",
                          validate="many_to_one").sort_values(["model", "experiment_id"])
    assert len(result) == 200 and result.split.eq("train").all()
    assert result.groupby("experiment_id").model.nunique().eq(2).all()
    return result


def direct_fit(cases, solver, initial, tol, budget, step=1e-5):
    """Совместный МНК по всем переданным опытам с одной тройкой коэффициентов."""
    history = []
    delta = .005 if tol <= 1e-6 else .012
    with ThreadPoolExecutor(k.workers) as pool:
        def fun(theta):
            def one(c):
                try:
                    return p.residual(c, solver, theta, tol, step)
                except (ValueError, RuntimeError):
                    return np.full(len(p.WEIGHTS), np.sqrt(PENALTY/len(p.WEIGHTS)))
            r = np.array(list(pool.map(one, cases)))
            history.append((theta.copy(), np.mean(np.sum(r*r, axis=1)), r.ravel()))
            return r.ravel()

        def jac(theta):
            base = history[-1][2] if np.array_equal(theta, history[-1][0]) else fun(theta)
            return np.column_stack([(fun(theta+v)-base)/delta for v in delta*np.eye(3)])

        opt = least_squares(fun, initial, jac=jac, x_scale="jac", bounds=(e.LOW, e.HIGH),
                            max_nfev=budget, ftol=1e-5, xtol=1e-5, gtol=1e-5)
    return dict(zip(THETA, opt.x), initial_loss=history[0][1], loss=2*opt.cost/len(cases),
                calls=len(history), status=int(opt.status), tol=tol, size=len(cases))


def fit_constant(cases, name):
    """Разные начальные энергии активации и n, затем уточнение на всех 100 смесях."""
    solver = reactor(name)
    labels = train_table().query("model == @name")
    assert set(labels.experiment_id) == {c.row.experiment_id for c in cases}
    starts = [labels[THETA].mean().to_numpy(), [2.7, 30., -10.], [2.7, 12., 0.], [2.7, 88., -53.]]
    attempts = []
    for i, theta in enumerate(starts):
        attempts.append(dict(direct_fit(cases[:24], solver, theta, 1e-5, 10), start=i, stage="pilot"))
    seeds = pd.DataFrame(attempts).nsmallest(2, "loss")
    for r in seeds.itertuples():
        attempts.append(dict(direct_fit(cases, solver, [r.beta, r.a, r.n], 1e-6, 18),
                             start=r.start, stage="train"))
        pd.DataFrame(attempts).to_parquet(OUT / f"search_{name}.parquet", index=False)
    table = pd.DataFrame(attempts)
    # Сравниваем обе конечные точки и начальное среднее на точных допусках.
    finalists = [starts[0]] + table.loc[table.stage.eq("train"), THETA].values.tolist()
    rows = []
    for i, theta in enumerate(finalists):
        def accurate(c):
            try:
                err = p.residual(c, solver, theta, 1e-8, 1e-6)
                return dict(loss=err @ err, failed=False)
            except (ValueError, RuntimeError):
                return dict(loss=PENALTY, failed=True)
        values = k.parallel(accurate, cases)
        rows.append(dict(zip(THETA, theta), model=name, start=-1 if i == 0 else seeds.iloc[i-1].start,
                         loss=values.loss.mean(), failed=values.failed.sum()))
    ranked = pd.DataFrame(rows).sort_values("loss", ignore_index=True)
    ranked.to_parquet(OUT / f"constant_{name}.parquet", index=False)
    return ranked


def holdout(split, count=None):
    """Эталонные траектории нужны только для оценки и отдельной диагностики меток."""
    assert split in ("validation", "test")
    rows = k.cases(split, count)
    eq0 = e.g.equilibrium(rows)[:, 0]
    m = p.mechanism(p.BASE)
    cases = []
    for row, T in zip(rows, eq0):
        case = e.s.Case(row, T)
        case.eq = p.equilibrium(case, m)
        case.detail = p.equilibrium(case, p.FULL)
        assert abs(case.detail[0] - row.equilibrium_temperature_K) < 1e-6
        case.Y19 = case.ref[["Y_"+s for s in p.FULL.names]].to_numpy()
        case.tail = p.area(case.ref.time_s.to_numpy(), case.ref.temperature_K.to_numpy(),
                           case.Y19, row.progress_90_s, case.detail)
        assert row.horizon_s == .001 and (case.tail > 0).all()
        cases.append(case)
    return cases


def independent_labels(cases, name=MODELS[0]):
    """Воспроизвести цепочку 12 → 13 → 14 отдельно, без доступа к прогнозам."""
    base, target = e.Reactor(e.FOLDER, p.mechanism(p.BASE)), reactor(name)

    def refit(c):
        c.prepare_peaks()
        old = e.s.fit(c, e.WEIGHTS)
        zero = np.array([old["beta"], old["Ta"]/e.TREF, 0.])
        free = e.SingleProfile(c).fit(zero)[0]
        c.start = e.fit_extension(c, base, [zero, free])[0]
        fit = p.fit(c, target)
        return dict(experiment_id=c.row.experiment_id, split=c.row.split, a=fit["Ta"]/e.TREF,
                    **{s: fit[s] for s in ["beta", "Ta", "n", "loss", "condition", "optimizer_status"]})

    frame = k.parallel(refit, cases)
    frame.to_parquet(OUT / f"independent_{name}.parquet", index=False)
    return frame


# Опорные температуры для ошибки аппроксимации закона скорости.
TEMP = np.arange(1000., 3501., 100.)
BASIS = np.column_stack([np.ones_like(TEMP), 1-e.TREF/TEMP, np.log(TEMP/e.TREF)])
NEURAL_SEEDS = [42, 123, 314]
FAMILIES = ("linear", "quadratic", "cubic", "rbf")


def candidates():
    for degree, family in enumerate(FAMILIES[:3], 1):
        for alpha in (1e-4, .01, .1, 1., 10.):
            yield dict(family=family, degree=degree, alpha=alpha)
    for gamma in (.01, .05, .2, .5):
        for alpha in (1e-5, 1e-3, .1):
            yield dict(family="rbf", gamma=gamma, alpha=alpha)
    for layers in ([8], [16], [16, 8]):
        for alpha in (.01, .1, 1.):
            yield dict(family="mlp", layers=layers, alpha=alpha)


def poly(x, degree):
    return np.column_stack([x[:, indices].prod(axis=1) for d in range(1, degree+1)
                            for indices in combinations_with_replacement(range(x.shape[1]), d)])


def kernel(x, centers, gamma):
    return np.exp(-gamma*np.sum((x[:, None, :] - centers[None, :, :])**2, axis=2))


def neural_fit(z, target, cfg, seed):
    """Одна общая сеть с тремя выходами и L2 по матрицам весов."""
    rng = np.random.default_rng(seed)
    sizes = [z.shape[1], *cfg["layers"], target.shape[1]]
    shapes = [(i+1, j) for i, j in zip(sizes, sizes[1:])]
    cuts = np.cumsum([i*j for i, j in shapes])

    def unpack(flat):
        return [t.reshape(shape) for t, shape in zip(np.split(flat, cuts[:-1]), shapes)]

    alpha = cfg["alpha"]

    def objective(flat):
        layers = unpack(flat)
        activations = [z]
        for layer in layers:
            raw = activations[-1] @ layer[:-1] + layer[-1]
            activations.append(np.tanh(raw))
        delta = raw - target
        loss = (delta**2).sum() + alpha*sum((m[:-1]**2).sum() for m in layers)
        grads = []
        for j in reversed(range(len(layers))):
            w = layers[j][:-1]
            g = activations[j].T @ delta + alpha*w
            grads.append(np.vstack([g, delta.sum(axis=0)]).ravel())
            delta = (delta @ w.T)*(1-activations[j]**2)
        return .5*loss/len(z), np.concatenate(grads[::-1])/len(z)

    init = np.concatenate([rng.uniform(-1, 1, i*j)*np.sqrt(6/(i+j-1)) for i, j in shapes])
    step = rng.normal(size=len(init))*1e-6
    diff = (objective(init+step)[0]-objective(init-step)[0])/2
    np.testing.assert_allclose(diff, objective(init)[1] @ step, atol=1e-12, rtol=1e-5)
    opt = minimize(objective, init, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=10000, maxls=50, gtol=1e-5, ftol=1e-8))
    if not opt.success:
        raise RuntimeError(opt.message)
    layers = unpack(opt.x)
    return dict(weights=[m[:-1] for m in layers], bias=[m[-1] for m in layers], iterations=opt.nit)


def learn(x, y, cfg, seed):
    from sklearn.linear_model import Ridge
    from sklearn.kernel_ridge import KernelRidge

    model = dict(cfg, seed=seed, xm=x.mean(0), xs=x.std(0), ym=y.mean(0), ys=y.std(0))
    z = (x-model["xm"])/model["xs"]
    target = (y-model["ym"])/model["ys"]
    if cfg["family"] == "mlp":
        model.update(neural_fit(z, target, cfg, seed))
        return model
    elif cfg["family"] == "rbf":
        reg = KernelRidge(kernel="rbf", alpha=cfg["alpha"], gamma=cfg["gamma"]).fit(z, target)
        model.update(centers=z, weights=reg.dual_coef_)
        fitted = reg.predict(z)
    else:
        design = poly(z, cfg["degree"])
        reg = Ridge(alpha=cfg["alpha"]).fit(design, target)
        model.update(weights=reg.coef_.T, bias=reg.intercept_)
        fitted = reg.predict(design)
    np.testing.assert_allclose(predict(model, x, clip=False), fitted*model["ys"]+model["ym"],
                               atol=1e-7, rtol=1e-7)
    return model


def predict(model, x, clip=True):
    """На входе только T0, плотность, phi и мольная доля N2. На выходе beta, a, n."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError("Ожидается конечная матрица из четырёх признаков")
    if model["family"] == "constant":
        return np.tile(model["theta"], (len(x), 1))
    z = (x-model["xm"])/model["xs"]
    w = model["weights"]
    if model["family"] == "mlp":
        for j, (layer, shift) in enumerate(zip(w, model["bias"])):
            z = z @ layer + shift
            if j < len(w)-1:
                z = np.tanh(z)
    elif model["family"] == "rbf":
        z = kernel(z, np.asarray(model["centers"]), model["gamma"]) @ w
    else:
        z = poly(z, model["degree"]) @ w + model["bias"]
    theta = z*model["ys"]+model["ym"]
    return np.clip(theta, e.LOW, e.HIGH) if clip else theta


def cv_fit(name):
    from sklearn.model_selection import KFold
    from threadpoolctl import threadpool_limits

    table = train_table().query("model == @name")
    x, y = table[FEATURES].to_numpy(), table[THETA].to_numpy()
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(x))
    records, models = [], {}
    with threadpool_limits(limits=1):
        for cfg in candidates():
            seeds = NEURAL_SEEDS if cfg["family"] == "mlp" else [SEED]
            for seed in seeds:
                errors = []
                for tr, val in folds:
                    model = learn(x[tr], y[tr], cfg, seed)
                    pred = predict(model, x[val])
                    errors.extend(np.mean(((pred-y[val]) @ BASIS.T)**2, axis=1))
                records.append(dict(model=name, family=cfg["family"], config=json.dumps(cfg),
                                    seed=seed, mse_logk=np.mean(errors)))
        cv = pd.DataFrame(records)
        # Сначала выбираем конфигурацию по среднему по всем стартам.
        scores = cv.groupby(["family","config"]).mse_logk.mean()
        for family in [*FAMILIES, "mlp"]:
            cfg = json.loads(scores.loc[family].idxmin())
            for seed in (NEURAL_SEEDS if family == "mlp" else [SEED]):
                tag = f"mlp_{seed}" if family == "mlp" else family
                models[tag] = learn(x, y, cfg, seed)
    cv.to_parquet(OUT / f"cv_{name}.parquet", index=False)
    save_models(f"pool_{name}", models)
    return cv, models


def save_models(tag, models):
    obj = dict(features=FEATURES, theta=THETA, Tref=e.TREF, models=models)
    (OUT / f"{tag}.json").write_text(json.dumps(obj, default=lambda v: v.tolist(),
                                                allow_nan=False, indent=2), encoding="utf8")


def load_models(tag):
    obj = json.loads((OUT / f"{tag}.json").read_text(encoding="utf8"))
    assert obj["features"] == FEATURES and obj["theta"] == THETA and obj["Tref"] == e.TREF
    return obj["models"]


def input_matrix(rows):
    return np.array([[getattr(r, s) for s in FEATURES] for r in rows])


def score_case(c, solver, theta):
    data = solver.simulate(c.row, theta)
    m = solver.m
    balance = e.balances(m, c.row, data)
    front, tail = p.observe(c, data, m, (solver, theta))
    ratios = np.r_[front, tail]
    if not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError("Не определена положительная характеристика")
    parts = p.WEIGHTS*np.log(ratios)**2
    err = 100*abs(ratios-1)
    t, T = data[:, :2].T
    Y = p.fractions(c, data, m)
    ref_t = c.ref.time_s.to_numpy()
    grid = np.union1d(t, ref_t)
    err_temp = k.relative_l2(grid, np.interp(grid, t, T)-T[0],
                             np.interp(grid, ref_t, c.ref.temperature_K)-T[0])
    t90 = (front[1:3]*c.target[1:3]).sum()
    dur = p.relaxation_time(t, T, Y, c.eq, t90)
    dur19 = p.relaxation_time(ref_t, c.ref.temperature_K.to_numpy(), c.Y19,
                              c.detail, c.row.progress_90_s)
    status = p.settled(data, m, c.row.density_kg_m3, c.eq)
    joint = status["settled"] and abs(c.eq[0]-c.detail[0]) <= .5 and err[0] <= 20 and (
        err[[1, -2, -1]] <= 30).all()
    water = abs(np.interp(grid, t, Y[:, m.names.index("H2O")]) -
                np.interp(grid, ref_t, c.ref.Y_H2O)).max()
    return dict(loss=parts.sum(), timing=parts[:3].sum(), shape=parts[3:11].sum(),
                peaks=parts[11:13].sum(), relaxation=parts[-2:].sum(), err_tau=err[0],
                err_width=err[1], err_t10=err[2], err_heat=err[11], err_rate=err[12],
                err_relax_T=err[-2], err_relax_Y=err[-1], err_T=err_temp, max_H2O=water,
                err_duration=100*abs(dur/dur19-1), joint=joint, **status, **balance)


def evaluate(name, cases, models, split):
    assert all(c.row.split == split for c in cases)
    solver = reactor(name)
    x = input_matrix([c.row for c in cases])
    rows = []
    for tag, model in models.items():
        raw = predict(model, x, clip=False)
        theta = predict(model, x)
        assert np.isfinite(theta).all()
        for i, c in enumerate(cases):
            rows.append((c, tag, theta[i], bool((raw[i] != theta[i]).any())))

    def one(job):
        c, tag, theta, clipped = job
        A, n, Ta = e.arrhenius(theta)
        row = dict(model=name, split=split, experiment_id=c.row.experiment_id, method=tag,
                   clipped=clipped, beta=theta[0], a=theta[1], n=n, A=A, Ta=Ta, Ea=Ta*k.R)
        try:
            return dict(row, **score_case(c, solver, theta), failed=False, error="")
        except (RuntimeError, ValueError) as exc:
            return dict(row, loss=PENALTY, failed=True, error=repr(exc), settled=False, joint=False)

    result = k.parallel(one, rows)
    assert len(result) == len(cases)*len(models) and np.isfinite(result.loss).all()
    assert not result.duplicated(["experiment_id", "method"]).any()
    result.to_parquet(OUT / f"{split}_{name}.parquet", index=False)
    return result


def select(name, validation):
    assert validation.split.eq("validation").all() and validation.model.eq(name).all()
    pool = load_models("pool_"+name)
    scores = validation.groupby("method").loss.mean()
    assert set(scores.index) == set(pool)
    reg = scores.loc[list(FAMILIES)].idxmin()
    nn = scores.loc[[f"mlp_{s}" for s in NEURAL_SEEDS]].idxmin()
    table = pd.read_parquet(OUT / f"polished_{name}.parquet")
    const = dict(family="constant", theta=table.loc[table.loss.idxmin(), THETA].to_numpy(float))
    models = {"constant": const, reg: pool[reg], nn: pool[nn]}
    save_models("selected_"+name, models)
    return load_models("selected_"+name)


def polish_constant(cases, name):
    solver = reactor(name)
    ranked = pd.read_parquet(OUT / f"constant_{name}.parquet")
    start = ranked.loc[ranked.loss.idxmin(), THETA].to_numpy(float)
    opt = direct_fit(cases, solver, start, 1e-7, 12, step=1e-6)
    theta = np.array([opt[key] for key in THETA])

    def check(c):
        try:
            r = p.residual(c, solver, theta, 1e-8, 1e-6)
            return dict(loss=r @ r, failed=False)
        except (ValueError, RuntimeError):
            return dict(loss=PENALTY, failed=True)

    frame = k.parallel(check, cases)
    row = dict(opt, model=name, loss=frame.loss.mean(), failed=frame.failed.sum(), start=-2)
    table = pd.concat([ranked, pd.DataFrame([row])], ignore_index=True).sort_values("loss")
    table.to_parquet(OUT / f"polished_{name}.parquet", index=False)
    return table


def paired(frame, first, second, key="loss", block=64):
    """Положительная разность означает выигрыш второго метода на тех же смесях."""
    pairs = frame.pivot(index="experiment_id", columns="method", values=key)
    left, right = pairs[first].to_numpy(), pairs[second].to_numpy()
    diff = left-right
    assert np.isfinite(diff).all() and len(diff) % block == 0
    rng = np.random.default_rng(SEED)
    boot = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    low, high = np.quantile(boot, [.025, .975])
    groups = diff.reshape(-1, block).mean(axis=1)
    return dict(first=first, second=second, n=len(diff), before=left.mean(), after=right.mean(),
                delta=diff.mean(), low=low, high=high, gain_pct=100*diff.mean()/left.mean(),
                wins=int((diff > 0).sum()), blocks=int((groups > 0).sum()), worst_block=groups.min())


def compare_labels(labels, test, name=MODELS[0]):
    part = test[test.model == name]
    subset = part[part.experiment_id.isin(labels.experiment_id)]
    joined = subset.merge(labels[["experiment_id", *THETA]], on="experiment_id",
                          suffixes=("", "_ref"), validate="many_to_one")
    assert labels.split.eq("test").all() and len(joined) == 3*len(labels)
    scales = train_table().query("model == @name")[THETA].std(ddof=0).to_numpy()
    diff = joined[THETA].to_numpy()-joined[[s+"_ref" for s in THETA]].to_numpy()
    result = joined[["experiment_id", "method"]].copy()
    result["mse_logk"] = np.mean((diff @ BASIS.T)**2, axis=1)
    result["mse_theta"] = np.mean((diff/scales)**2, axis=1)
    result[["abs_beta","abs_a","abs_n"]] = abs(diff)
    return result


def contrasts(test, labels):
    results = []
    for model in MODELS:
        rows = test[test.model == model]
        methods = rows.method.unique()
        reg, = [tag for tag in methods if tag in FAMILIES]
        nn, = [tag for tag in methods if tag.startswith("mlp_")]
        for key, first, second in [("H1", "constant", reg), ("H2", reg, nn)]:
            results.append(dict(model=model, comparison=key, **paired(rows, first, second)))
        diagnostic = compare_labels(labels[model], test, model)
        for key in ("mse_logk", "mse_theta"):
            results.append(dict(model=model, comparison=key,
                                **paired(diagnostic, reg, nn, key, block=8)))
    return pd.DataFrame(results)


def parameters(name, x, method):
    """Коэффициенты для нового массива состояний, без обращения к эталонной кинетике."""
    selected = load_models("selected_"+name)
    theta = predict(selected[method], x)
    params = np.array([e.arrhenius(row) for row in theta])
    return pd.DataFrame(dict(beta=theta[:, 0], A=params[:, 0], n=params[:, 1],
                             Ta=params[:, 2], Ea=params[:, 2]*k.R))


def polynomial_coefficients(model):
    """Возвращает θ как полином нормированных входов в порядке FEATURES до ограничения границ."""
    if model["family"] not in FAMILIES[:3]:
        raise ValueError("Требуется полиномиальная регрессия")
    powers = [np.zeros(4, dtype=int)]
    for degree in range(1, model["degree"]+1):
        powers.extend(np.bincount(idx, minlength=4) for idx in combinations_with_replacement(range(4), degree))
    bias = np.asarray(model["bias"])*model["ys"]+model["ym"]
    weights = np.asarray(model["weights"])*model["ys"]
    return pd.concat([pd.DataFrame(powers, columns=FEATURES),
                      pd.DataFrame(np.vstack([bias, weights]), columns=THETA)], axis=1)


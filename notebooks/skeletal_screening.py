"""Удаление одной реакции из проверенной модели и независимое сравнение фронтов."""
from concurrent.futures import ThreadPoolExecutor
import shutil

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import yaml

import kinetic_study as k

out = k.out / "skeletal_screening"
out.mkdir(parents=True, exist_ok=True)
output8 = k.d.repo / "data/reduced_eight"
output7 = k.d.repo / "data/reduced_seven"
output7_refit = k.d.repo / "data/reduced_seven_refit"
measures = ["tau", "width", "dTdt_peak", "heat_peak"]
# Рабочие допуски для P90 относительной ошибки, в процентах.
limits = np.array([0.5, 5., 2., 2.])
reference_columns = ["dTdt_K_s", "heat_release_u_W_m3"]
fit_tolerance = 1e-7
score_tolerance = 1e-8
workers = 6


def reference(row):
    peaks = k.reference(row, reference_columns).max().to_numpy()
    metrics = np.r_[row.ignition_time_s, row.front_duration_s, peaks]
    assert np.isfinite(metrics).all() and (metrics > 0).all()
    return metrics


def measure(reactor, row, scale=None, tol=score_tolerance):
    time, temp, dTdt, heat = reactor.run(row, scale, tol)[0][:, :4].T
    rise = row.equilibrium_temperature_K-row.temperature_K
    tau = k.crossing(time, temp, row.temperature_K+100)
    lo, hi = [k.crossing(time, temp, row.temperature_K+level*rise) for level in (.1,.9)]
    width = hi-lo if lo is not None and hi is not None else None
    actual = np.array([tau, width, dTdt.max(), heat.max()], dtype=float)
    return actual, temp[-1]


def compare(reactor, row, target, scale=None):
    status = "ok"
    note = ""
    try:
        actual, final_temp = measure(reactor, row, scale)
        if np.isnan(actual[0]):
            status = "no_ignition"
        elif np.isnan(actual[1]):
            status = "incomplete_front"
    except RuntimeError as exc:
        actual = np.full(4, np.nan)
        status, note = "solver_error", str(exc)
        final_temp = np.nan
    error = 100*abs(actual/target-1)
    result = dict(experiment_id=row.experiment_id, split=row.split, status=status, note=note,
                  final_K=final_temp)
    for name, obs, ref, err in zip(measures, actual, target, error):
        result[f"ref_{name}"] = ref
        result[name] = obs
        result[f"error_{name}"] = err
    return result


def parent_scale(folder):
    model = k.Reactor(folder)
    return {r["id"]: r["forward"]["A"]/k.d.reactions[r["id"]-1]["forward"]["A"]
            for r in model.m.reactions}


def calibrate(reactor, rows, target):
    """Два регуляризованных шага Гаусса — Ньютона с ограничениями."""
    ids = reactor.ids
    h = 0.01
    penalty = 0.025
    weight = 1/(limits/100)
    # Уравниваем относительный вес метрик в долях от выбранного допуска.
    weight /= np.linalg.norm(weight)
    def residual(p):
        scale = dict(zip(ids, np.exp(p)))
        values = np.array([measure(reactor, row, scale, fit_tolerance)[0] for row in rows])
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("В train не определена задержка, ширина или высота пика")
        error = (np.log(values/target)*weight).ravel()/np.sqrt(len(rows))
        return np.r_[error, np.sqrt(penalty)*p]

    # Если исходный вариант гаснет, пробуем два начальных приближения
    # в тех же границах. R10 обеспечивает появление первых радикалов.
    starts = [np.zeros(len(ids))]
    for strength in [.25, .48]:
        starts.append(strength*np.array([1 if j in (1, 2, 3, 10, 11)
                                        else -1 if j in (7, 8, 9) else 0 for j in ids]))
    for trial in starts:
        try:
            r = residual(trial)
            x = trial
            break
        except (RuntimeError, ValueError):
            continue
    else:
        raise ValueError("Ни один из трёх стартов в границах подгонки не дал полный фронт во всех train")
    initial_cost = float(r @ r)
    for _ in range(2):
        columns = []
        for i in range(len(ids)):
            direction = np.eye(len(ids))[i]*h
            try:
                delta = (residual(x+direction)-residual(x-direction))/(2*h)
            except (RuntimeError, ValueError):
                delta = np.r_[np.zeros(len(r)-len(ids)), np.eye(len(ids))[i]*np.sqrt(penalty)]
            columns.append(delta)
        J = np.column_stack(columns)
        delta = lsq_linear(J, -r, bounds=(-.5-x, .5-x)).x
        cost = r @ r
        for shrink in [1., .5, .25]:
            trial = x + shrink*delta
            try:
                new = residual(trial)
            except (RuntimeError, ValueError):
                continue
            if new @ new < cost:
                x, r = trial, new
                break
    return dict(zip(ids, map(float, np.exp(x)))), initial_cost, float(r @ r)


def screen_one(remove, parent, base, train, target_train, val, target_val, dest):
    ids = [j for j in parent if j != remove]
    folder = dest / f"without_R{remove}"
    scale = {j: base[j] for j in ids}
    k.export(folder, ids, scale)
    reactor = k.Reactor(folder)
    status, note = "ok", ""
    before, after = np.nan, np.nan
    try:
        relative, before, after = calibrate(reactor, train, target_train)
        scale = {j: base[j]*relative[j] for j in ids}
        k.export(folder, ids, scale)
        reactor = k.Reactor(folder)
    except (RuntimeError, ValueError) as exc:
        # Записываем и физически не воспламенившиеся смеси, и сбои решателя.
        status, note = "fit_unavailable", str(exc)
    data = pd.DataFrame([compare(reactor, row, target) for row, target in zip(val, target_val)])
    data.to_csv(folder / "validation.csv", index=False)
    p90 = data[[f"error_{name}" for name in measures]].quantile(.9).to_numpy()
    completed = int(data.status.eq("ok").sum())
    record = dict(removed=remove, fit_status=status, note=note, train_before=before, train_after=after,
                  complete=completed, planned=len(data), no_ignition=int(data.status.eq("no_ignition").sum()),
                  solver_error=int(data.status.eq("solver_error").sum()),
                  eligible=(status == "ok" and completed == len(data)),
                  score=float(np.max(p90/limits)) if np.isfinite(p90).all() else np.inf)
    record.update({f"P90_{name}": x for name, x in zip(measures, p90)})
    print(dest.name, f"−R{remove}", f"{completed}/{len(data)}", p90.round(3), flush=True)
    return record


def screen(parent_folder, selected_folder):
    base = parent_scale(parent_folder)
    ids = list(base)
    train = k.cases("train", 16)
    val = k.cases("validation", 64)
    reference_train = np.array([reference(row) for row in train])
    reference_val = np.array([reference(row) for row in val])
    dest = out / str(len(ids)-1)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda j: screen_one(j, ids, base, train, reference_train,
                                                  val, reference_val, dest), ids))
    return choose(rows, dest, selected_folder)


def choose(rows, dest, selected_folder):
    table = pd.DataFrame(rows).sort_values(["eligible", "score", "removed"], ascending=[False,True,True])
    table.to_csv(dest / "selection.csv", index=False)
    best = table.iloc[0]
    if best.eligible:
        source = dest / f"without_R{int(best.removed)}"
        selected_folder.mkdir(exist_ok=True, parents=True)
        for name in ["species.yaml", "reactions.yaml", "initial.yaml"]:
            shutil.copyfile(source / name, selected_folder / name)
        initial = selected_folder / "initial.yaml"
        settings = yaml.safe_load(initial.read_bytes())
        settings["output"]["csv"] = f"output/reduction/skeletal_screening/{dest.name}/single.csv"
        initial.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf8")
    print(table.to_string(index=False), flush=True)
    return best


def run_split(folder, split, label, scale=None):
    reactor = k.Reactor(folder)
    rows = k.cases(split)
    frames = []
    with ThreadPoolExecutor(workers) as pool:
        def task(row):
            return compare(reactor, row, reference(row), scale(row) if scale else None)
        for start in range(0, len(rows), 64):
            chunk = rows[start:start+64]
            frames.extend(pool.map(task, chunk))
            print(label, split, start+len(chunk), flush=True)
    data = pd.DataFrame(frames)
    assert data.experiment_id.is_unique and len(rows) == len(data)
    data.to_csv(out / f"{label}_{split}.csv", index=False)
    return data


def independent(folder, label, scale=None):
    for split in ["test", "boundary"]:
        run_split(folder, split, label, scale)


def dilution_check():
    """Диагностика зависимости A7 от начального разбавления для семи реакций."""
    reactor = k.Reactor(output7)
    train, val = k.cases("train", 16), k.cases("validation", 64)
    target = np.array([reference(row) for row in train])
    x = np.array([(row.x_N2-.325)/.325 for row in train])
    # Даём четырём целевым метрикам равный вес в долях от допуска.
    w = 100/limits
    step = .01
    with ThreadPoolExecutor(workers) as pool:
        def predict(rows, coeff):
            def solve(row):
                log_factor = coeff[0] + coeff[1]*(row.x_N2-.325)/.325
                return measure(reactor, row, {7: np.exp(log_factor)})[0]
            return np.array(list(pool.map(solve, rows)))
        base = predict(train, (0., 0.))
        slope = (np.log(predict(train, (step, 0.))) -
                 np.log(predict(train, (-step, 0.))))/(2*step)
        residual = (np.log(base/target)*w).ravel()
        slope = slope*w
        target_val = np.array([reference(row) for row in val])
        outputs = []
        for label, design in [("constant", np.ones((len(x), 1))),
                              ("linear_N2", np.column_stack([np.ones(len(x)), x]))]:
            J = (slope[:, :, None]*design[:, None, :]).reshape(len(residual), -1)
            regularized = np.vstack([J, np.eye(J.shape[1])])
            rhs = np.r_[-residual, np.zeros(J.shape[1])]
            fit = lsq_linear(regularized, rhs, bounds=(-.1, .1)).x
            coeff = np.r_[fit, 0.] if len(fit) == 1 else fit
            actual = predict(val, coeff)
            error = 100*abs(actual/target_val-1)
            assert np.isfinite(error).all()
            p90 = np.quantile(error, .9, axis=0)
            outputs.append(dict(model=label, intercept=coeff[0], slope=coeff[1],
                                **{f"P90_{name}": q for name,q in zip(measures,p90)}))
    result = pd.DataFrame(outputs)
    result.to_csv(out / "seven_dilution_validation.csv", index=False)
    return result


def evaluate_dilution():
    """Сравниваем замороженные поправки после успешного скрининга validation."""
    fit = pd.read_csv(out / "seven_dilution_validation.csv").set_index("model")
    cols = [f"P90_{name}" for name in measures]
    if not (fit[cols].to_numpy() <= limits).all():
        print("Дополнительная проверка не запущена: одна из поправок не прошла validation")
        return
    const = fit.loc["constant"]
    linear = fit.loc["linear_N2"]
    coefficients = parent_scale(output7)
    coefficients[7] *= float(np.exp(const.intercept))
    k.export(output7_refit, list(coefficients), coefficients)
    path = output7_refit / "initial.yaml"
    settings = yaml.safe_load(path.read_bytes())
    settings["output"]["csv"] = "output/reduction/skeletal_screening/seven_refit.csv"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf8")

    def by_dilution(row):
        z = (row.x_N2-.325)/.325
        return {7: np.exp(linear.intercept+linear.slope*z)}

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(independent, output7_refit, "seven_constant"),
                pool.submit(independent, output7, "seven_linear_N2", by_dilution)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    best8 = screen(k.model, output8)
    if best8.eligible:
        if best8.score <= 1.:
            best7 = screen(output8, output7)
            if best7.eligible:
                independent(output7, "seven")
                dilution_check()
                evaluate_dilution()
        independent(output8, "eight")
    run_split(k.model, "validation", "nine")
    independent(k.model, "nine")

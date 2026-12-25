"""Повторный расчёт G12378 cubic на test без обучения. Запуск из корня проекта."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

import adaptive_kinetics as a

k, p, e = a.k, a.p, a.e
OUT = k.d.repo / "docs" / "g12378"
MAJOR = ("H2", "O2", "H2O")
LIMITS = dict(err_tau=5, err_width=10, err_duration=10, err_T=5, err_major=10,
              err_heat=10, eq_err_K=1)
SEGMENTS = e.s.KEYS[3:11]


def peak_sources(case, m, data, theta):
    """Знаковые вклады в объёмное тепловыделение при собственных максимумах."""
    i = data[:, 3].argmax()
    T, q = data[i, 1], data[i, 3]
    c = data[i, 4:4+len(m.names)]
    h, u, s, _ = m.thermo(T)
    log_kc = -(h[0]-T*s[0]) @ m.nu/(k.R*T) + m.nu.sum(0)*np.log(k.P_STD/(k.R*T))
    params = [e.arrhenius(theta)]
    for r in m.reactions[1:]:
        f = r["forward"]
        params.append([f["A"], f["n"], f["activation_temperature_K"]])
    A, n, Ta = np.asarray(params).T
    rates = A*T**n*np.exp(-Ta/T)*(
        (c[:, None]**m.left).prod(0) - np.exp(-log_kc)*(c[:, None]**m.right).prod(0))
    rates[m.third_body] *= c.sum()
    partial = -(u[0] @ m.nu)*rates
    np.testing.assert_allclose(partial.sum(), q, rtol=1e-8)

    t, _, rates19 = k.d.read_case(case.row)
    np.testing.assert_array_equal(t, case.ref.time_s)
    j = case.ref.heat_release_u_W_m3.to_numpy().argmax()
    T19 = case.ref.temperature_K.iloc[j]
    u19 = p.FULL.thermo(T19)[1][0]
    partial19 = -(u19 @ p.FULL.nu)*rates19[j]
    np.testing.assert_allclose(partial19.sum(), case.target[11], rtol=1e-8)
    kept = [r["id"]-1 for r in m.reactions[1:]]
    results = dict(peak_T_K=T, ref_peak_T_K=T19, peak_s=data[i, 0], ref_peak_s=t[j],
                   G0_pct=100*partial[0]/q,
                   ref_other_pct=100*(partial19.sum()-partial19[kept].sum())/case.target[11])
    # Доля максимальной концентрации H, достигнутая к пику q, и задержка пика H.
    for prefix, time, heat, h_atom in [
        ("", data[:, 0], data[:, 3], data[:, 4+m.names.index("H")]),
        ("ref_", t, case.ref.heat_release_u_W_m3.to_numpy(), case.ref.Y_H.to_numpy())
    ]:
        peak = heat.argmax()
        results[prefix+"H_at_q_pct"] = 100*h_atom[peak]/h_atom.max()
        results[prefix+"H_lag_s"] = time[h_atom.argmax()]-time[peak]
        for pct in (2, 5, 10):
            indices, _ = find_peaks(heat, prominence=heat.max()*pct/100)
            results[prefix+f"peaks_q_{pct}"] = len(indices)
            if pct == 5:
                results[prefix+"later_q_5"] = int((indices > peak).sum())
    return results


def profiles(case, m, data, y, result):
    t, T = data[:, :2].T
    ref = case.ref
    tr = ref.time_s.to_numpy()
    assert tr[0] == t[0] and tr[-1] == t[-1]
    left, right = case.ref_progress[0], case.ref_progress[-1]
    grid = np.unique(np.r_[tr, t, left, right])
    front = (grid >= left) & (grid <= right)
    for key in ("T", *MAJOR, "H", "O", "OH"):
        if key == "T":
            v, vr = T-T[0], ref.temperature_K.to_numpy()-T[0]
        else:
            # При постоянной плотности c_i = rho * Y_i / M_i.
            scale = case.row.density_kg_m3/m.mass[m.names.index(key)]
            v, vr = y[:, m.names.index(key)]*scale, ref["Y_"+key].to_numpy()*scale
        z, zr = np.interp(grid, t, v), np.interp(grid, tr, vr)
        result["err_"+key] = k.relative_l2(grid, z, zr)
        result["front_"+key] = k.relative_l2(grid[front], z[front], zr[front])
        result["max_abs_"+key] = np.max(abs(z-zr))
        result["max_pct_"+key] = 100*np.max(abs(z-zr))/zr.max()
        if key in MAJOR:
            # Состав при одинаковом температурном прогрессе, без ошибки момента прихода.
            model_times = [k.crossing(t, T, level) for level in case.levels]
            diff = np.interp(model_times, t, v)-np.interp(case.ref_progress, tr, vr)
            result["progress_pct_"+key] = 100*np.max(abs(diff))/zr.max()
    result["err_major"] = max(result["err_"+s] for s in MAJOR)
    result["front_major"] = max(result["front_"+s] for s in MAJOR)


def measure(case, solver, theta, diagnostic=False, tol=1e-8):
    row, m = case.row, solver.m
    data = solver.simulate(row, theta, tol=tol)
    result = dict(experiment_id=row.experiment_id, **{f: getattr(row, f) for f in a.FEATURES},
                  **dict(zip(a.THETA, theta)), **e.balances(m, row, data))
    t, T = data[:, :2].T
    y = p.fractions(case, data, m)
    ref = case.ref
    tr = ref.time_s.to_numpy()
    pred = e.characteristics(case, data)
    assert np.all(pred > 0) and np.isfinite(pred).all()
    t90 = pred[1]+pred[2]
    duration = p.relaxation_time(t, T, y, case.eq, t90)
    duration19 = p.relaxation_time(tr, ref.temperature_K.to_numpy(), case.Y19,
                                   case.detail, row.progress_90_s)
    assert duration > 0 and duration19 > 0
    tail = p.area(t, T, y, t90, case.eq)
    parts = p.WEIGHTS*np.log(np.r_[pred/case.target, tail/case.tail])**2
    result.update(loss=parts.sum(), timing=parts[:3].sum(), shape=parts[3:11].sum(),
                  peaks=parts[11:13].sum(), relaxation=parts[13:].sum(),
                  eq_K=case.eq[0], ref_eq_K=case.detail[0], eq_err_K=abs(case.eq[0]-case.detail[0]),
                  eq_residual=max(case.eq[2], case.detail[2]), final_err_K=abs(T[-1]-ref.temperature_K.iloc[-1]),
                  **p.settled(data, m, row.density_kg_m3, case.eq))
    for key, actual, target in zip([*e.s.KEYS, "duration", "relax_T", "relax_Y"],
                                   np.r_[pred, duration, tail], np.r_[case.target, duration19, case.tail]):
        result[key] = actual
        result["ref_"+key] = target
        result["bias_"+key] = 100*(actual/target-1)
        result["err_"+key] = abs(result["bias_"+key])
    profiles(case, m, data, y, result)
    if not diagnostic:
        result.update(peak_sources(case, m, data, theta))
    return result


def summarize(frame):
    rows = []
    for key in [*LIMITS, *["err_"+s for s in (*MAJOR, "H", "O", "OH", "rate", "t10",
                                              "relax_T", "relax_Y", *SEGMENTS)],
                "front_T", "front_major", *["front_"+s for s in MAJOR]]:
        x = frame[key]
        limit = LIMITS.get(key, 10 if key[4:] in MAJOR else None)
        q = x.quantile([.5, .9, .95])
        rows.append(dict(metric=key, n=len(x), unit="K" if key == "eq_err_K" else "%",
                         p50=q[.5], p90=q[.9], p95=q[.95], maximum=x.max(),
                         worst=frame.loc[x.idxmax(), "experiment_id"], limit=limit,
                         within=(x <= limit).sum() if limit else None,
                         passed=q[.9] <= limit if limit else None))
    return pd.DataFrame(rows)


def example_plot(row, solver, theta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = k.reference(row, e.s.FIELDS)
    data = solver.simulate(row, theta)
    t, T, _, q = data[:, :4].T
    u = ref.time_s.to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True)
    signals = [("Температура, К", ref.temperature_K, T),
               ("Тепловыделение, ГВт/м³", ref.heat_release_u_W_m3/1e9, q/1e9)]
    for s, label in [("H2O", "Вода H₂O"), ("H", "Атомарный водород H")]:
        j = solver.m.names.index(s)
        actual = data[:, 4+j]
        target = ref["Y_"+s]*row.density_kg_m3/solver.m.mass[j]
        signals.append((label+", моль/м³", target, actual))
    for ax, (title, target, actual) in zip(axes.flat, signals):
        ax.axvspan(1e6*row.progress_10_s, 1e6*row.progress_90_s, color="#edf1f5")
        ax.plot(u*1e6, target, color="#18547d", lw=2.2, label="Эталон · 19 реакций")
        ax.plot(t*1e6, actual, color="#bf501e", lw=2.1, ls="--", label="G12378 · cubic")
        ax.set_xlim(1e6*(row.progress_10_s-row.front_duration_s),
                    1e6*(row.progress_90_s+row.front_duration_s))
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#cbd4dc", lw=.6)
    for ax in axes[1]:
        ax.set_xlabel("Время от начала опыта, мкс")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(.98, .98))
    fig.suptitle(f"Фронт воспламенения  /  {row.experiment_id}", x=.064, ha="left", weight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96], h_pad=2, w_pad=2)
    fig.savefig(OUT / "front.png", dpi=160)
    plt.close(fig)


def check_resolution(frame):
    """Новые интегрирования обеих схем, без прореживания эталона и смены параметров."""
    solver, full = a.reactor("G12378"), k.Reactor(k.full)
    keys = list(LIMITS)
    by_id = frame.set_index("experiment_id")
    central = ((by_id[keys].rank(pct=True)-.5)**2).sum(axis=1).idxmin()
    selected = set(by_id[keys].idxmax()) | set(by_id.index[:8]) | {central}
    rows = [r for r in k.cases("test") if r.experiment_id in selected]
    assert len(rows) == len(selected)

    def check(row):
        old = by_id.loc[row.experiment_id]
        detailed, _ = full.run(row, tol=1e-9)
        y = detailed[:, 4:4+len(full.m.names)]*full.m.mass/row.density_kg_m3
        ref = pd.DataFrame(np.column_stack([detailed[:, :4], y]), columns=e.s.FIELDS)
        c = SimpleNamespace(row=row, ref=ref, Y19=y)
        c.detail, c.eq = p.equilibrium(c, full.m), p.equilibrium(c, solver.m)
        T0 = row.temperature_K
        c.levels = T0+e.s.PERCENT/100*(c.detail[0]-T0)
        t, T = detailed[:, :2].T
        c.ref_progress = [k.crossing(t, T, level) for level in c.levels]
        c.target = e.characteristics(c, detailed)
        c.tail = p.area(t, T, y, c.ref_progress[-1], c.detail)
        new = measure(c, solver, old[a.THETA].to_numpy(float), diagnostic=True, tol=1e-9)
        return dict(experiment_id=row.experiment_id, **{key: new[key] for key in keys},
                    **{"change_"+key: new[key]-old[key] for key in keys})

    fine = k.parallel(check, rows)
    assert np.isfinite(fine[keys]).all().all()
    fine.to_csv(OUT / "fine.csv", index=False)
    example_plot(next(r for r in rows if r.experiment_id == central), solver,
                 by_id.loc[central, a.THETA].to_numpy(float))


def run():
    solver = a.reactor("G12378")
    model = a.load_models("selected_G12378")["cubic"]
    assert model["family"] == "cubic" and model["degree"] == 3
    assert p.FULL.names == k.d.species and np.array_equal(p.FULL.nu, k.d.nu)
    print("Reading test and computing UV equilibria...", flush=True)
    cases = a.holdout("test")
    ids = [c.row.experiment_id for c in cases]
    assert len(set(ids)) == len(cases) == 512
    assert all(c.row.status == "ok" and c.row.relaxation_status == "verified" for c in cases)
    # holdout использует тот же набор веществ и те же элементные ограничения UV.
    assert solver.m.species == p.mechanism(p.BASE).species
    x = a.input_matrix([c.row for c in cases])
    theta = a.predict(model, x)
    previous = pd.read_parquet(a.OUT / "test_G12378.parquet").query("method == 'cubic'")
    assert len(previous) == 512 and not previous.failed.any()
    previous = previous.set_index("experiment_id", verify_integrity=True).loc[ids]
    np.testing.assert_allclose(theta, previous[a.THETA], atol=1e-12, rtol=1e-12)
    print("Integrating G12378 cubic on 512 mixtures...", flush=True)
    frame = k.parallel(lambda job: measure(job[0], solver, job[1]), zip(cases, theta))
    frame["clipped"] = (theta != a.predict(model, x, clip=False)).any(axis=1)
    frame["within_all"] = frame[list(LIMITS)].le(pd.Series(LIMITS)).all(axis=1)
    assert frame.experiment_id.tolist() == ids and np.isfinite(frame.select_dtypes("number")).all().all()
    keys = ["loss", "timing", "shape", "peaks", "relaxation", "err_T", "err_tau", "err_width",
            "err_duration", "err_heat", "err_rate", "err_t10", "err_relax_T", "err_relax_Y"]
    np.testing.assert_allclose(frame[keys], previous[keys], rtol=1e-8, atol=1e-8)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "test.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    # Диагностика причины ошибок. Метки опыта 15 используют эталон и не являются прогнозом.
    labels = pd.read_parquet(a.OUT / "independent_G12378.parquet")
    assert len(labels) == 64 and labels.split.eq("test").all() and labels.experiment_id.is_unique
    lookup = dict(zip(ids, cases))
    local = k.parallel(lambda job: measure(lookup[job[0]], solver, job[1], diagnostic=True),
                       zip(labels.experiment_id, labels[a.THETA].to_numpy()))
    np.testing.assert_allclose(local.loss, labels.loss, rtol=1e-8, atol=1e-8)
    local["optimizer_status"] = labels.optimizer_status.to_numpy()
    local.to_csv(OUT / "individual64.csv", index=False)
    check_resolution(frame)
    return frame


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

"""Численная сходимость, сводка пилота и ноутбук."""

from pathlib import Path

import nbformat as nbf
import numpy as np
import pyarrow.parquet as pq
import yaml

from .design import convergence_states
from .mechanism import Mechanism
from .physics import crossing, read_trajectory
from .run import atomic_json, load_json


def comparison(coarse, fine, split_indices, ignition_rise):
    time = fine["t"][split_indices]
    delta = {}
    for name, key in (("temperature_K", "temperature"), ("scaled_species", "y"),
                      ("scaled_sources", "source"), ("scaled_rates", "net"), ("scaled_heat", "q_u"),
                      ("scaled_forward", "forward"), ("scaled_reverse", "reverse")):
        coarse_y = coarse[key].reshape(len(coarse["t"]), -1)
        fine_y = fine[key].reshape(len(fine["t"]), -1)
        weights = np.ones(fine_y.shape[1]) if key == "temperature" else np.maximum(
            np.abs(fine_y).max(axis=0), 1e-9)
        differences = [np.max(np.abs(np.interp(time, coarse["t"], coarse_y[:, i])
                                     - fine_y[split_indices, i]))/weights[i]
                       for i in range(fine_y.shape[1])]
        delta[name] = float(max(differences))
    delays = [crossing(state["t"], state["temperature"], state["temperature"][0] + ignition_rise)
              for state in (coarse, fine)]
    delta["relative_ignition"] = (abs(delays[0]/delays[1] - 1)
                                 if all(value is not None and value > 0 for value in delays) else None)
    delta["ignition_class_agrees"] = (delays[0] is None) == (delays[1] is None)
    delta["final_temperature_K"] = float(abs(coarse["temperature"][-1] - fine["temperature"][-1]))
    delta["final_mass_fraction"] = float(np.max(np.abs(coarse["y"][-1] - fine["y"][-1])))
    delta["scaled_rates"] = max(delta["scaled_rates"], delta["scaled_forward"], delta["scaled_reverse"])
    return delta


def assess_convergence(root, cfg, records, convergence_root=None):
    from .publish import saving_points

    source = (convergence_root or root) / "convergence"
    m = Mechanism(*(yaml.safe_load((root / "metadata" / f"{kind}.yaml").read_bytes())
                    for kind in ("species", "reactions")))
    levels = sorted(cfg["convergence"]["rtol"])
    checks = cfg["convergence"]["acceptance"]
    states = convergence_states(cfg, records)
    cache = root / ".convergence_analysis"
    cache.mkdir(exist_ok=True)
    terminal = []
    results = []
    for state in states:
        name = state["experiment_id"]
        paths = {rtol: source / f"rtol-{rtol:.0e}" / name for rtol in levels}
        status = {rtol: load_json(path / "status.json") if (path / "status.json").exists() else {"status": "pending"}
                  for rtol, path in paths.items()}
        terminal.extend(row["status"] for row in status.values())
        cached = cache / f"{name}.json"
        signature = {"runs": list(status.values()), "source": str(source)}
        if cached.exists():
            previous = load_json(cached)
            if previous["signature"] == signature:
                results.extend(previous["results"])
                continue
        reference = next((rtol for rtol in levels if status[rtol]["status"] == "ok"), None)
        if reference is None:
            results.extend(dict(experiment_id=name, rtol=rtol, **row) for rtol, row in status.items())
            continue
        finest = read_trajectory(paths[reference] / "solver.csv", m)
        ids, largest = saving_points(finest, cfg["saving"], factor=0.5)
        nominal, _ = saving_points(finest, cfg["saving"])
        nominal_data = {key: value[nominal] for key, value in finest.items()}
        saving_error = comparison(nominal_data, finest, ids, cfg["diagnostics"]["ignition_temperature_rise_K"])
        cases = []
        for rtol, row in status.items():
            summary = dict(experiment_id=name, rtol=rtol, reference_rtol=reference, status=row["status"],
                           error=row.get("error"), seconds=row.get("seconds"))
            if row["status"] == "ok":
                coarse = finest if rtol == reference else read_trajectory(paths[rtol] / "solver.csv", m)
                summary.update(comparison(coarse, finest, ids, cfg["diagnostics"]["ignition_temperature_rise_K"]))
                summary["passes_comparison"] = rtol != reference and summary["ignition_class_agrees"] and all(
                    summary[key] is None or summary[key] <= limit for key, limit in checks.items())
                summary["saving_error"] = saving_error
                summary["max_native_step_scale"] = largest
                del coarse
            cases.append(summary)
        results.extend(cases)
        atomic_json(cached, dict(signature=signature, results=cases))
        del finest
        print(f"Сходимость: проверено {len(results) // len(levels)}/{len(states)} состояний", flush=True)
    complete = "pending" not in terminal
    accepted = [rtol for rtol in levels[1:] if all(
        row.get("passes_comparison") and row.get("reference_rtol") == levels[0]
        and row["saving_error"]["ignition_class_agrees"] and all(
            row["saving_error"][key] is None or row["saving_error"][key] <= value for key, value in checks.items())
        for row in results if row["rtol"] == rtol)]
    output = dict(complete=complete, passed=complete and bool(accepted),
                  selected_rtol=max(accepted) if complete and accepted else None,
                  requested_states=len(states), levels=levels, source=str(source.relative_to(root)) if
                  source.is_relative_to(root) else str(source), completed_runs=terminal.count("ok"),
                  failed_runs=terminal.count("failed"), pending_runs=terminal.count("pending"), comparisons=results)
    atomic_json(root / "convergence_report.json", output)
    return output


def notebook(path, root):
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Пилот детальной кинетики H₂/O₂/N₂\n"
            "CHEMAR интегрирует кинетику в однородном адиабатическом реакторе постоянного объёма. "
            "Кинетика из `buferk.h2`, термоданные из `species.yaml`. Азот учитывается в термодинамике "
            "и в суммарной концентрации третьего тела. Оценка равновесия решает алгебраическую задачу UV."),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport json\nimport itertools\nimport numpy as np\n"
            "import matplotlib.pyplot as plt\nimport pyarrow.parquet as pq\n"
            f"root = Path({root.name!r})\n"
            "if not (root / 'manifest.json').exists():\n"
            "    root = next(p for p in (Path('.'), Path('datasets/raw')/root) if (p/'manifest.json').exists())\n"
            "experiments = pq.read_table(root/'experiments.parquet').to_pylist()\n"
            "diagnostics = {r['experiment_id']: r for r in pq.read_table(root/'diagnostics.parquet').to_pylist()}\n"
            "verification = pq.read_table(root/'verification.parquet').to_pylist()\n"
            "pilot = [r for r in experiments if r['pilot'] and r['status'] == 'ok']\n"
            "controls = [r for r in experiments if r['split'] == 'controls' and r['status'] == 'ok']\n"
            "def get(row, kind='trajectories'):\n"
            "    return pq.ParquetFile(root/kind/row['split']/(row['experiment_id']+'.parquet')).read()\n"
            "def val(table, key):\n    return table[key].to_numpy()"),
        nbf.v4.new_markdown_cell("## Начальные условия и проекции Соболя"),
        nbf.v4.new_code_cell(
            "axes = ('temperature_K','density_kg_m3','phi','x_N2')\n"
            "fig, plots = plt.subplots(2, 3, figsize=(12,7), layout='constrained')\n"
            "for ax,(x,y) in zip(plots.flat,itertools.combinations(axes,2)):\n"
            "    ax.scatter([r[x] for r in pilot],[r[y] for r in pilot],s=12)\n"
            "    ax.set(xlabel=x,ylabel=y)\n"
            "plt.show()"),
        nbf.v4.new_markdown_cell("## Воспламенение, азот и число сохранённых точек"),
        nbf.v4.new_code_cell(
            "ignited = [r for r in pilot if diagnostics[r['experiment_id']]['ignition_time_s'] is not None]\n"
            "tau = [diagnostics[r['experiment_id']]['ignition_time_s']*1e6 for r in ignited]\n"
            "fig, ax = plt.subplots(1,3,figsize=(13,4),layout='constrained')\n"
            "ax[0].hist(tau,bins=16); ax[0].set_xlabel('Задержка, мкс')\n"
            "ax[1].scatter([r['x_N2'] for r in ignited],tau,s=12); ax[1].set(xlabel='Мольная доля N₂',ylabel='Задержка, мкс')\n"
            "ax[2].hist([r['saved_points'] for r in pilot],bins=16); ax[2].set_xlabel('Число точек')\n"
            "print('Без воспламенения до горизонта:',len(pilot)-len(ignited))\n"
            "plt.show()"),
        nbf.v4.new_markdown_cell("## Траектории и реакционные скорости\nСопоставление контрольных смесей и наиболее разбавленного пилотного случая."),
        nbf.v4.new_code_cell(
            "cases = controls + ([max(pilot,key=lambda r:r['x_N2'])] if pilot else [])\n"
            "fig, ax = plt.subplots(3,2,figsize=(12,10),layout='constrained')\n"
            "for r in cases:\n"
            "    a,b = get(r),get(r,'reaction_rates')\n"
            "    t = 1e6*val(a,'time_s'); label = r['control'] or 'макс. N₂'\n"
            "    ax[0,0].plot(t,val(a,'temperature_K'),label=label)\n"
            "    ax[0,1].plot(t,val(a,'Y_H2O'),label=label)\n"
            "    ax[1,0].plot(t,val(a,'Y_OH'),label=label)\n"
            "    ax[1,1].plot(t,val(a,'source_OH_kg_m3_s'),label=label)\n"
            "    ax[2,0].plot(t,val(b,'reaction_1_net_mol_m3_s'),label=label)\n"
            "    ax[2,1].plot(t,val(a,'heat_release_u_W_m3'),label=label)\n"
            "for panel,title in zip(ax.flat,['Температура, K','Y(H₂O)','Y(OH)','Источник OH, кг/(м³·с)','Реакция 1, моль/(м³·с)','Тепловыделение, Вт/м³']):\n"
            "    panel.set(xscale='symlog',xlabel='Время, мкс',ylabel=title)\n"
            "ax[0,0].legend(fontsize=8)\nplt.show()"),
        nbf.v4.new_code_cell(
            "if cases:\n"
            "    fig, axes = plt.subplots(len(cases),2,figsize=(11,3*len(cases)),squeeze=False,layout='constrained')\n"
            "    for case,(main,radicals) in zip(cases,axes):\n"
            "        curve = get(case); t = 1e6*val(curve,'time_s')\n"
            "        for name in ('H2','O2','H2O','N2'):\n"
            "            main.plot(t,val(curve,'Y_'+name),label=name)\n"
            "        for name in ('H','O','OH','HO2','H2O2'):\n"
            "            radicals.plot(t,val(curve,'Y_'+name),label=name)\n"
            "        for ax in (main,radicals):\n"
            "            ax.set(xscale='symlog',xlabel='Время, мкс',ylabel='Массовая доля'); ax.legend(fontsize=8)\n"
            "        main.set_title(case['control'] or 'Максимальное разбавление пилота')\n"
            "    plt.show()"),
        nbf.v4.new_markdown_cell("## Физические невязки и численная сходимость"),
        nbf.v4.new_code_cell(
            "keys = ('mass_max','energy_max','element_H_max','element_O_max','element_N_max','equation_of_state_max','sources_from_rates_max')\n"
            "for key in keys:\n"
            "    print(key, max((r[key] for r in verification if r.get(key) is not None), default=None))\n"
            "convergence = json.loads((root/'convergence_report.json').read_text(encoding='utf-8'))\n"
            "levels, errors = [], []\n"
            "for level in convergence['levels']:\n"
            "    subset = [r['temperature_K'] for r in convergence['comparisons'] if r['rtol']==level and 'temperature_K' in r and r['rtol']!=r.get('reference_rtol')]\n"
            "    print(level, len(subset), max(subset,default=None))\n"
            "    if subset: levels.append(level); errors.append(max(subset))\n"
            "print('Подтверждение сходимости',convergence['passed'])\n"
            "if levels:\n"
            "    plt.loglog(levels,errors,'o-'); plt.xlabel('rtol'); plt.ylabel('Макс. разность T, K'); plt.show()"),
        nbf.v4.new_markdown_cell("## Время и объём серии\nОценка масштабируется по наблюдаемой производительности пилота."),
        nbf.v4.new_code_cell("json.loads((root/'pilot_report.json').read_text(encoding='utf-8'))"),
    ]
    nbf.write(nb, path)


def summarize(root, cfg):
    from .publish import checkpoint_is_valid
    finished = pq.read_table(root / "experiments.parquet").to_pylist()
    controls = sum(r["split"] == "controls" and r["status"] == "ok" for r in finished)
    required_controls = {"no_nitrogen-00001", "hydrogen_air-00001", "fixed_x_N2-00001"}
    pilot_controls = [r for r in finished if r["experiment_id"] in required_controls and r["status"] == "ok"]
    pilot = [r for r in finished if r["pilot"]]
    valid = [r for r in pilot if r["status"] == "ok"]
    execution = load_json(root / "pilot_execution.json")
    convergence = load_json(root / "convergence_report.json")
    plan = load_json(root / "manifest.json")["planned_counts"]
    size = sum((root / name).stat().st_size for r in valid
               for name in load_json(root / ".checkpoints" / (r["experiment_id"] + ".json"))["files"])
    total = sum(count for split, count in plan.items() if split != "controls")
    ok = len(valid) == cfg["sampling"]["sizes"]["pilot"] and len(pilot_controls) == len(required_controls)
    integrity = all(checkpoint_is_valid(root, load_json(root / ".checkpoints" / (r["experiment_id"] + ".json")))
                    for r in valid + pilot_controls)
    report = dict(passed=ok and integrity and convergence["passed"], pilot_cases=len(pilot), pilot_ok=len(valid),
                  integrity_passed=integrity, control_ok=controls, pilot_bytes=size,
                  mean_integration_seconds=float(np.mean([r["integration_seconds"] for r in valid])) if valid else None,
                  saved_points=sum(r["saved_points"] for r in valid),
                  projected_bytes=int(size*total/len(valid)) if valid else None,
                  estimated_full_wall_seconds=execution["wall_seconds"]*total/execution["planned"],
                  wall_seconds=execution["wall_seconds"], workers=execution["workers"],
                  convergence_passed=convergence["passed"])
    atomic_json(root / "pilot_report.json", report)
    notebook(root / "pilot_analysis.ipynb", root)
    print(report, flush=True)

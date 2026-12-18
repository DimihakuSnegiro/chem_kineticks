"""Publication, quality analysis and convergence via the existing campaign engine.

No kinetics or integrator is implemented here. Convergence runs use generate().
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .config import PARAMETERS, effective_initial, load_yaml
from .storage import atomic_json, read_json, sha256, stream_csv, expected_columns


def records(root, *, plan_path: Path | None = None):
    from .pipeline import read_plan, run_directory
    for experiment in read_plan(root, plan_path=plan_path):
        path = run_directory(root, experiment) / "metadata.json"
        metadata = read_json(path) if path.exists() else dict(status="pending")
        yield experiment, metadata


def trajectory_path(root, experiment):
    return root / "parquet" / experiment["split"] / f"experiment_{experiment['experiment_id']:08d}.parquet"


def values(path):
    table = pq.read_table(path)
    return {name: table[name].to_numpy() for name in table.column_names}


def ignition_time(t, temperature):
    """Diagnostic definition: first crossing T0+400 K, linearly interpolated."""
    target = temperature[0] + 400
    above = np.flatnonzero(temperature >= target)
    if not len(above):
        return None
    i = int(above[0])
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (t[i] - t[i - 1]) * (target - temperature[i - 1]) / (temperature[i] - temperature[i - 1]))


def dynamic_metrics(v, names, options):
    t, temp = v["time_s"], v["temperature_K"]
    c = np.column_stack([v[f"c_{name}_mol_m3"] for name in names])
    dt = np.diff(t)
    jump = np.abs(np.diff(temp))
    span = float(temp.max() - temp[0])
    active = (temp[:-1] >= temp[0] + .1 * span) & (temp[:-1] <= temp[0] + .9 * span)
    transition_steps = int(active.sum()) if span > 400 else 0
    tail = t >= t[-1] * (1 - options.get("tail_fraction", .05))
    temp_tail = float(np.ptp(temp[tail]) / max(1, abs(temp[-1])))
    c_scale = np.maximum(c.max(axis=0), 1e-8)
    c_tail = float(np.max(np.ptp(c[tail], axis=0) / c_scale))
    concentration_jumps = np.max(np.abs(np.diff(c, axis=0)) / c_scale)
    return dict(rows=len(t), dt_min_s=float(dt.min()), dt_median_s=float(np.median(dt)), dt_max_s=float(dt.max()),
                max_temperature_step_K=float(jump.max()), max_peak_scaled_concentration_step=float(concentration_jumps),
                transition_10_90_steps=transition_steps, temperature_rise_K=span,
                ignition_time_s=ignition_time(t, temp),
                tail_temperature_relative_range=temp_tail, tail_concentration_peak_scaled_range=c_tail,
                tail_stationary=bool(temp_tail <= options.get("tail_temperature_relative_limit", 1e-4)
                                     and c_tail <= options.get("tail_concentration_scaled_limit", 1e-4)),
                resolution_passed=bool(span > 400 and jump.max() <= options.get("max_temperature_step_K", 5)
                                       and transition_steps >= options.get("minimum_transition_steps", 100)))


def compare_trajectories(coarse, fine, names):
    """Compare saved piecewise-linear curves on both grids, without extrapolation.

    Phase alignment is a diagnostic only; acceptance uses physical time.
    The finest numerical result is not an exact solution.
    """
    for label, curve in (("coarse", coarse), ("fine", fine)):
        t = np.asarray(curve["time_s"], dtype=float)
        if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError(f"Invalid {label} time grid")
        for key in ["temperature_K", *[f"c_{name}_mol_m3" for name in names]]:
            y = np.asarray(curve[key], dtype=float)
            if y.shape != t.shape or not np.isfinite(y).all():
                raise ValueError(f"Invalid {label} values: {key}")
    tc, tf = np.asarray(coarse["time_s"]), np.asarray(fine["time_s"])
    if tf[0] > tc[0] or tf[-1] < tc[-1]:
        raise ValueError("Convergence reference does not cover coarse trajectory")
    grid = np.union1d(tc, tf[(tf >= tc[0]) & (tf <= tc[-1])])
    ctemp = np.interp(grid, tc, coarse["temperature_K"])
    ftemp = np.interp(grid, tf, fine["temperature_K"])
    error = np.abs(ctemp-ftemp)
    peak = int(np.argmax(error))
    species_errors = {}
    for name in names:
        key = f"c_{name}_mol_m3"
        delta = np.abs(np.interp(grid, tc, coarse[key])-np.interp(grid, tf, fine[key]))
        scale = max(float(np.max(fine[key])), 1e-8)
        species_errors[name] = dict(max_absolute_error_mol_m3=float(delta.max()),
                                   max_peak_scaled_error=float(delta.max())/scale, scale_mol_m3=scale)
    ca, fa = ignition_time(tc, coarse["temperature_K"]), ignition_time(tf, fine["temperature_K"])
    shift = ca-fa if ca is not None and fa is not None else None
    phase_error = None
    if shift is not None:
        valid = (grid-shift >= tf[0]) & (grid-shift <= tf[-1])
        phase_error = float(np.max(np.abs(ctemp[valid]-np.interp(grid[valid]-shift, tf, fine["temperature_K"]))))
    idx = np.unique(np.r_[np.arange(0, len(tf), 2), len(tf)-1])
    reconstruction = float(np.max(np.abs(np.asarray(fine["temperature_K"])-np.interp(tf, tf[idx], np.asarray(fine["temperature_K"])[idx]))))
    return dict(max_temperature_error_K=float(error[peak]), worst_temperature_time_s=float(grid[peak]),
                max_concentration_peak_scaled_error=max((m["max_peak_scaled_error"] for m in species_errors.values()), default=0.0),
                species_errors=species_errors,
                ignition_relative_error=abs(shift)/fa if shift is not None and fa > 0 else None,
                ignition_shift_s=shift, phase_aligned_max_temperature_error_K=phase_error,
                final_temperature_difference_K=float(coarse["temperature_K"][-1]-np.interp(tc[-1],tf,fine["temperature_K"])),
                fine_decimation_reconstruction_error_K=reconstruction,
                reconstruction_note="Diagnostic of saved-grid curvature, not a rigorous continuous interpolation-error bound",
                comparison_grid="union of both saved grids over the coarse horizon; exact maximum for the piecewise-linear curves",
                phase_alignment_used_for_acceptance=False)


def convergence_check(root, cfg):
    from .pipeline import generate
    options = cfg["validation"]
    successful = [(e, m) for e, m in records(root) if m.get("status") == "success"]
    if not successful:
        return dict(passed=False, error="No successful experiments")
    # Control, cold/hot, low/high density, low/high phi, then spread-out IDs.
    chosen = [e for e, _ in successful if e.get("kind") == "main_init_control"]
    pool = [e for e, _ in successful if e not in chosen]
    for key in PARAMETERS:
        for reverse in (False, True):
            if pool:
                candidate = sorted(pool, key=lambda e: e["parameters"][key], reverse=reverse)[0]
                if candidate not in chosen:
                    chosen.append(candidate)
    chosen = chosen[:options.get("subset_size", 5)]
    directory = root / options.get("directory", "convergence_v2")
    directory.mkdir(exist_ok=True)
    base = load_yaml(root / "snapshot/initial.yaml")
    names = [s["name"] for s in load_yaml(root / "snapshot/species.yaml")["species"]]
    levels = []
    for factor in options.get("tolerance_factors", [.1, .01, .001]):
        subcfg = copy.deepcopy(cfg)
        subcfg.update(include_control=False, explicit_design=chosen)
        # Keep nonlinear tolerance and step cap fixed; vary integration-error scales only.
        subcfg["simulation"] = dict(time_end_s=base["time_end_s"], solver={
            "relative_tolerance": base["solver"]["relative_tolerance"] * factor,
            "absolute_tolerance_mol_m3": base["solver"]["absolute_tolerance_mol_m3"] * factor,
            "nonlinear_tolerance": options.get("nonlinear_tolerance", 1e-3),
            "max_step_s": options.get("max_step_s", base["solver"]["max_step_s"]),
        })
        for key in ("max_step_s",):
            subcfg["simulation"]["solver"][key] = float(subcfg["simulation"]["solver"][key])
        level = directory / f"factor_{factor:g}"
        summary, code = generate(level, subcfg, len(chosen), resume=(level / "manifest.json").exists(),
                                 retry_failed=options.get("retry_failed", False), progress=True)
        levels.append((float(factor), level, summary, code))
    complete = [level for level in levels if level[3] == 0 and level[2]["status_counts"].get("success", 0) == len(chosen)]
    failures = []
    for factor, level, summary, code in levels:
        for experiment, metadata in records(level):
            if metadata.get("status") != "success" or metadata.get("export", {}).get("status") == "failed":
                failures.append(dict(factor=factor, experiment_id=experiment["experiment_id"],
                                     status=metadata.get("status"), error=metadata.get("error") or metadata.get("export", {}).get("error", "Incomplete run")))
    if not complete:
        report = dict(passed=False, status="incomplete", error="No complete refinement level",
                      failures=failures, comparisons=[], levels=[dict(factor=f, summary=s, exit_code=c) for f, _, s, c in levels])
        atomic_json(directory / "report.json", report)
        return report
    tight = min(complete, key=lambda level: level[0])
    results = []
    for experiment in chosen:
        reference = values(trajectory_path(tight[1], experiment))
        baseline = compare_trajectories(values(trajectory_path(root, experiment)), reference, names)
        refined = []
        for factor, level, _, _ in complete:
            if factor != tight[0]:
                refined.append(dict(factor=factor, **compare_trajectories(values(trajectory_path(level, experiment)), reference, names)))
        def acceptable(metric):
            return (metric["max_temperature_error_K"] <= options["max_temperature_error_K"]
                    and metric["max_concentration_peak_scaled_error"] <= options["max_concentration_scaled_error"]
                    and metric["ignition_relative_error"] is not None
                    and metric["ignition_relative_error"] <= options["max_ignition_relative_error"])
        decrease = all(m["max_temperature_error_K"] <= baseline["max_temperature_error_K"] * 1.1 + 1e-6
                       and m["max_concentration_peak_scaled_error"] <= baseline["max_concentration_peak_scaled_error"] * 1.1 + 1e-9 for m in refined)
        results.append(dict(experiment_id=experiment["experiment_id"], baseline_to_tight=baseline,
                            refined_to_tight=refined, error_decreased=decrease,
                            passed=bool(acceptable(baseline) and all(acceptable(m) for m in refined) and decrease)))
    complete_success = not failures and all(level[3] == 0 for level in levels)
    passed = complete_success and all(r["passed"] for r in results)
    report = dict(passed=passed, status="within_pairwise_limits" if passed else ("incomplete" if not complete_success else "thresholds_exceeded"),
                  failures=failures, finest_completed_factor=tight[0], selection="control then T/rho/phi extremes, de-duplicated",
                  subset_size=len(chosen), levels=[dict(factor=f, summary=s) for f, _, s, _ in levels],
                  comparisons=results, interpolation="linear outputs on union grid; diagnostic phase alignment excluded from acceptance",
                  independent_controls=dict(nonlinear_tolerance=options.get("nonlinear_tolerance", 1e-3), max_step_s=options.get("max_step_s", base["solver"]["max_step_s"])),
                  note="C++ numerical self-convergence only. Pairwise limits are not a bound against an exact solution. Failed/time-limited runs are incomplete evidence, not a proof of divergence")
    atomic_json(directory / "report.json", report)
    return report


def publish(root, cfg, convergence=None):
    """Revalidate immutable raw data, merge shards in bounded memory, publish indices."""
    from .pipeline import campaign_lock
    started = time.perf_counter()
    with campaign_lock(root):
        manifest = read_json(root / "manifest.json")
        species = load_yaml(root / "snapshot/species.yaml")
        reactions = load_yaml(root / "snapshot/reactions.yaml")
        names = [s["name"] for s in species["species"]]
        columns = expected_columns(species, reactions)
        experiments, failed, checks = [], [], []
        temp = root / "trajectories.parquet.tmp"
        writer = None
        total_rows = 0
        try:
            for experiment, meta in records(root):
                row = dict(experiment_id=experiment["experiment_id"], split=experiment["split"],
                           kind=experiment.get("kind", "lhs"), status=meta.get("status", "pending"),
                           error=meta.get("error", ""), **experiment["parameters"],
                           initial_pressure_Pa=None, initial_specific_internal_energy_J_kg=None,
                           rows=0, accepted_steps=meta.get("accepted_steps", 0), rejected_steps=meta.get("rejected_steps", 0),
                           solver_seconds=float(meta.get("solver_seconds", 0)),
                           initial_mole_fraction_sum=float(sum(experiment["mole_fractions"].values())))
                for name in names:
                    row[f"initial_mole_fraction_{name}"] = float(experiment["mole_fractions"].get(name, 0))
                writing = False
                try:
                    if meta.get("status") != "success":
                        raise ValueError(meta.get("error", "Integration incomplete"))
                    raw = root / meta["csv"]["path"]
                    shard = trajectory_path(root, experiment)
                    if sha256(raw) != meta["csv"]["sha256"] or sha256(shard) != meta.get("export", {}).get("sha256"):
                        raise ValueError("CSV/Parquet checksum mismatch")
                    initial = load_yaml(root / meta["attempt_directory"] / "initial.yaml")
                    diagnostics = stream_csv(raw, initial, experiment, columns, species, cfg["export"])
                    if diagnostics["rows"] != meta["accepted_steps"] + 1:
                        raise ValueError("Missing accepted steps")
                    v = values(shard)
                    row["initial_pressure_Pa"] = float(v["pressure_Pa"][0])
                    row["initial_specific_internal_energy_J_kg"] = float(v["specific_internal_energy_J_kg"][0])
                    row["rows"] = len(v["time_s"])
                    dynamic = dynamic_metrics(v, names, cfg.get("validation", {}))
                    check = dict(experiment_id=experiment["experiment_id"], physical_passed=True,
                                 diagnostics=diagnostics, dynamics=dynamic)
                    parquet = pq.ParquetFile(shard)
                    writing = True
                    for batch in parquet.iter_batches(batch_size=cfg["export"]["row_group_rows"]):
                        table = pa.Table.from_batches([batch])
                        # Global metadata replaces the per-shard experiment metadata.
                        table = table.replace_schema_metadata({b"campaign_id": manifest["campaign_id"].encode(),
                            b"verification": json.dumps(manifest["verification"]).encode()})
                        if writer is None:
                            writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                        writer.write_table(table)
                    total_rows += row["rows"]
                except Exception as exc:
                    if writing:
                        raise  # A partial aggregate must never be published after a write failure.
                    row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    failed.append(dict(experiment_id=row["experiment_id"], split=row["split"], reason=row["error"]))
                    check = dict(experiment_id=row["experiment_id"], physical_passed=False, error=row["error"])
                experiments.append(row)
                checks.append(check)
            if writer is not None:
                writer.close()
                writer = None
                os.replace(temp, root / "trajectories.parquet")
            else:
                # Even an all-failed campaign publishes an empty, typed trajectory file.
                schema = pa.schema([(c, pa.float64()) for c in columns] + [
                    ("experiment_id", pa.int64()), ("row_index", pa.int64()), ("split", pa.string())])
                pq.write_table(pa.Table.from_batches([], schema=schema), temp, compression="zstd")
                os.replace(temp, root / "trajectories.parquet")
        finally:
            if writer is not None:
                writer.close()
            if temp.exists():
                temp.unlink()
        experiment_table = pa.Table.from_pylist(experiments)
        # Avoid inference of null-only columns in failed campaigns; physical scalars are float64.
        for field in experiment_table.schema:
            if (field.name in PARAMETERS or field.name.startswith("initial_") or field.name == "solver_seconds"):
                i = experiment_table.schema.get_field_index(field.name)
                experiment_table = experiment_table.set_column(i, field.name, experiment_table[field.name].cast(pa.float64()))
        pq.write_table(experiment_table, root / "experiments.parquet.tmp", compression="zstd")
        os.replace(root / "experiments.parquet.tmp", root / "experiments.parquet")
        with (root / "failed_experiments.csv.tmp").open("w", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=["experiment_id", "split", "reason"])
            out.writeheader()
            out.writerows(failed)
        os.replace(root / "failed_experiments.csv.tmp", root / "failed_experiments.csv")
        successful = [r for r in checks if r["physical_passed"]]
        report = dict(physical_checks_passed=not failed, successful=len(successful), failed=len(failed),
                      historical_comparison_used=False, solver_reference="cpp_solver",
                      rows=total_rows, experiments=checks, convergence=convergence,
                      temporal_resolution_passed=bool(successful) and all(r["dynamics"]["resolution_passed"] for r in successful),
                      stationary_tail_all=bool(successful) and all(r["dynamics"]["tail_stationary"] for r in successful),
                      tail_note="Small tail changes are a finite-time stationarity diagnostic, not proof of thermodynamic equilibrium",
                      thresholds=dict(mass=1e-8, energy=1e-9, atoms=1e-8, fractions_atol=1e-12,
                                      eos_rtol=1e-12, eos_atol_Pa=1e-8),
                      analysis_seconds=time.perf_counter() - started)
        atomic_json(root / "validation_report.json", report)
        variables = {}
        for c in columns:
            if c.endswith("mol_m3_s"):
                unit = "mol/(m^3*s)"
            elif c.startswith("c_"):
                unit = "mol/m^3"
            elif c.endswith("J_kg_K"):
                unit = "J/(kg*K)"
            elif c.endswith("J_kg"):
                unit = "J/kg"
            elif c.endswith("kg_mol"):
                unit = "kg/mol"
            elif c.endswith("kg_m3"):
                unit = "kg/m^3"
            elif c.endswith("_Pa"):
                unit = "Pa"
            elif c.endswith("_K"):
                unit = "K"
            elif c == "time_s":
                unit = "s"
            else:
                unit = "dimensionless"
            variables[c] = dict(unit=unit, dtype="float64")
        metadata = dict(schema_version=2, campaign_id=manifest["campaign_id"], config=cfg,
                        verification=manifest["verification"], solver_reference="cpp_solver",
                        acceptance_basis="Existing C++ solver accepted per user; numerical convergence assessed separately",
                        reactor="closed homogeneous adiabatic constant-volume; rho and specific internal energy constant",
                        thermo_interpretation="explicit recorded temperature intervals, no historical field-shift compatibility",
                        species_order=names, reaction_count=len(reactions["reactions"]), variables=variables,
                        identifiers=dict(experiment_id="int64 within campaign", row_index="int64, original accepted-step order",
                                         split="train/validation/test by whole LHS experiment; control excluded"),
                        time_grid=manifest["time_grid"], solver_identity=manifest["identity"],
                        no_arrhenius_targets=True,
                        files={name: dict(sha256=sha256(root / name), bytes=(root / name).stat().st_size) for name in (
                            "experiments.parquet", "trajectories.parquet", "failed_experiments.csv", "validation_report.json")})
        atomic_json(root / "metadata.json", metadata)
        return report


def plot_campaign(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 140})
    experiment_table = pq.read_table(root / "experiments.parquet").to_pydict()
    lhs = np.array(experiment_table["kind"]) == "lhs"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, key, label in zip(axes, PARAMETERS, ("Initial temperature [K]", "Initial density [kg/m³]", "Equivalence ratio φ")):
        ax.hist(np.array(experiment_table[key])[lhs], bins=10, color="#3478a8", edgecolor="white")
        ax.set(xlabel=label, ylabel="Experiments")
    fig.tight_layout(); fig.savefig(figures / "initial_distributions.png"); plt.close(fig)
    names = read_json(root / "metadata.json")["species_order"]
    masses = np.array([s["molar_mass_kg_mol"] for s in load_yaml(root / "snapshot/species.yaml")["species"]])
    atoms = np.array([[s["atoms"].get(a, 0) for a in ("H", "O")] for s in load_yaml(root / "snapshot/species.yaml")["species"]])
    fig_tp, ax_tp = plt.subplots(1, 2, figsize=(12, 4))
    fig_c, ax_c = plt.subplots(2, 4, figsize=(14, 7))
    fig_i, ax_i = plt.subplots(1, 3, figsize=(13, 3.8))
    fig_r, ax_r = plt.subplots(1, 2, figsize=(12, 4))
    dynamics = []
    for e, meta in records(root):
        if meta.get("status") != "success":
            continue
        v = values(trajectory_path(root, e))
        t, temp = v["time_s"], v["temperature_K"]
        control = e.get("kind") == "main_init_control"
        color, alpha, width = ("#bb3311", 1, 2) if control else ("#3478a8", .2, .6)
        for ax, key, label in zip(ax_tp, ("temperature_K", "pressure_Pa"), ("Temperature [K]", "Pressure [Pa]")):
            ax.plot(t * 1e6, v[key], color=color, alpha=alpha, lw=width)
            ax.set(xlabel="Time [μs]", ylabel=label, xscale="symlog", xlim=(0, t[-1]*1e6))
        if control:
            for name, ax in zip(names, ax_c.flat):
                ax.plot(t * 1e6, v[f"c_{name}_mol_m3"], color=color)
                ax.set(title=name, xlabel="Time [μs]", ylabel="mol/m³", xscale="symlog")
            dt = np.diff(t)
            ax_r[0].semilogy(t[1:] * 1e6, dt, color=color)
            ax_r[0].set(xlabel="Control time [μs]", ylabel="Accepted outer step [s]", xscale="symlog")
        c = np.column_stack([v[f"c_{n}_mol_m3"] for n in names])
        mass, atom = c @ masses, c @ atoms
        energy = v["specific_internal_energy_J_kg"]
        for ax, err in zip(ax_i, (np.abs(mass/mass[0]-1), np.abs(energy/energy[0]-1), np.max(np.abs(atom/atom[0]-1), axis=1))):
            ax.semilogy(t * 1e6, np.maximum(err, 1e-17), color=color, alpha=alpha, lw=width)
            ax.set(xlabel="Time [μs]", xscale="symlog", ylabel="Relative drift")
        dynamics.append(float(np.max(np.abs(np.diff(temp)))))
    for ax, title in zip(ax_i, ("Mass", "Specific internal energy", "H/O atoms")):
        ax.set_title(title)
    ax_r[1].hist(dynamics, bins=15, color="#3478a8")
    ax_r[1].set(xlabel="Maximum ΔT per saved step [K]", ylabel="Experiments")
    for fig, name in ((fig_tp, "temperature_pressure.png"), (fig_c, "control_concentrations.png"),
                      (fig_i, "invariants.png"), (fig_r, "time_resolution.png")):
        fig.tight_layout(); fig.savefig(figures / name); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    statuses, counts = np.unique(experiment_table["status"], return_counts=True)
    ax.bar(statuses, counts, color="#3478a8"); ax.set_ylabel("Experiments")
    fig.tight_layout(); fig.savefig(figures / "statuses.png"); plt.close(fig)
    return sorted(p.name for p in figures.glob("*.png"))


def notebook(root):
    import nbformat as nbf
    from nbclient import NotebookClient
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
    nb.cells = [nbf.v4.new_markdown_cell("# CHEMAR: experimental pilot analysis\nExisting C++ solver is the accepted modeling baseline. Explicit thermodynamic intervals; Fortran/r1 excluded from acceptance. No fitted or fabricated Arrhenius targets. Control is excluded from train/validation/test."),
                nbf.v4.new_code_cell("from pathlib import Path\nimport sys, json\nROOT = Path.cwd()\nPROJECT = next(p for p in [ROOT, *ROOT.parents] if (p / 'chemar_dataset').is_dir())\nsys.path.insert(0, str(PROJECT))\nimport pyarrow.parquet as pq\nimport pyarrow.dataset as ds\nfrom IPython.display import display, Image\nfrom chemar_dataset.analysis import plot_campaign\nexperiments = pq.read_table(ROOT / 'experiments.parquet').to_pandas()\nexperiments"),
                nbf.v4.new_markdown_cell("## Initial parameter distributions and statuses\n100 LHS experiments, seed 42, plus a separately marked main.init control. The split is by entire experiments."),
                nbf.v4.new_code_cell("display(experiments.groupby(['kind','split','status']).size().to_frame('count'))\nprint('Physical scalar dtypes:', experiments.select_dtypes('float').dtypes)\nfigures = plot_campaign(ROOT)\ndisplay(Image(filename=str(ROOT / 'figures/initial_distributions.png')))\ndisplay(Image(filename=str(ROOT / 'figures/statuses.png')))"),
                nbf.v4.new_markdown_cell("## Full T(t), P(t), and eight control-species concentrations\nBlue: all trajectories; red: main.init initial state. Plots use original saved time points; no dataset resampling."),
                nbf.v4.new_code_cell("display(Image(filename=str(ROOT / 'figures/temperature_pressure.png')))\ndisplay(Image(filename=str(ROOT / 'figures/control_concentrations.png')))"),
                nbf.v4.new_markdown_cell("## Physical invariants, numerical convergence and temporal resolution\nEvery accepted outer step is stored. Internal half steps are not exported by the solver. Stationary tails are a diagnostic, not proof of equilibrium."),
                nbf.v4.new_code_cell("report = json.loads((ROOT / 'validation_report.json').read_text())\ndisplay({k:v for k,v in report.items() if k not in ['experiments','convergence']})\ndisplay(report.get('convergence'))\ndisplay(Image(filename=str(ROOT / 'figures/invariants.png')))\ndisplay(Image(filename=str(ROOT / 'figures/time_resolution.png')))"),
                nbf.v4.new_markdown_cell("## Querying trajectories without loading the whole dataset\nAll physical values are float64. Identifiers are int64; split is string."),
                nbf.v4.new_code_cell("dataset = ds.dataset(ROOT / 'trajectories.parquet', format='parquet')\nprint(dataset.schema)\ncontrol_id = int(experiments.loc[experiments.kind == 'main_init_control','experiment_id'].iloc[0]) if (experiments.kind == 'main_init_control').any() else int(experiments.experiment_id.iloc[0])\ncontrol = dataset.to_table(filter=ds.field('experiment_id') == control_id)\nprint('Control rows:', control.num_rows)\ncontrol.select(['experiment_id','time_s','temperature_K','pressure_Pa']).slice(0, 5).to_pandas()")]
    path = root / "analysis.ipynb"
    nbf.write(nb, path)
    NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}}).execute()
    nbf.write(nb, path)
    return path


def finalize(root, cfg, check_convergence=True, make_notebook=True):
    root = root.resolve()
    convergence = convergence_check(root, cfg) if check_convergence and cfg.get("validation") else None
    report = publish(root, cfg, convergence)
    if make_notebook:
        notebook(root)
    else:
        plot_campaign(root)
    lines = ["# CHEMAR experimental pilot report", "", "Existing C++ solver is the accepted modeling baseline; Fortran/r1 excluded from acceptance. Numerical convergence is reported separately.", "",
             f"Successful: {report['successful']}; failed: {report['failed']}; rows: {report['rows']}.",
             f"Physical checks: {report['physical_checks_passed']}. Temporal resolution: {report['temporal_resolution_passed']}.",
             f"Stationary tails: {report['stationary_tail_all']}. Numerical self-convergence: {convergence.get('passed') if convergence else 'not run'}.", "",
             "No coefficients or source files changed. No Arrhenius targets assigned.",
             "See metadata.json for all configuration, units, hashes and versions; validation_report.json for per-experiment results."]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--skip-convergence", action="store_true")
    parser.add_argument("--skip-notebook", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.campaign / "snapshot/config.yaml")
    report = finalize(args.campaign, cfg, not args.skip_convergence, not args.skip_notebook)
    print(json.dumps({k: report[k] for k in ("successful", "failed", "rows", "physical_checks_passed", "temporal_resolution_passed", "stationary_tail_all")}))


if __name__ == "__main__":
    main()

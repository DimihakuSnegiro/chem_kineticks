"""Гибридная временная сетка, запись Parquet и возобновление генерации."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .mechanism import Mechanism
from .physics import diagnostics, read_trajectory, row_max, verify
from .run import Job, atomic_json, digest, execute, load_json, simulation


def relative_increments(series, absolute, relative):
    scale = absolute + relative*np.maximum(np.abs(series[1:]), np.abs(series[:-1]))
    return np.abs(np.diff(series, axis=0))/scale


def saving_points(data, settings, factor=1.0):
    t = data["t"]
    increments = np.maximum.reduce((
        np.diff(t)/settings["max_interval_s"],
        np.abs(np.diff(data["temperature"]))/settings["temperature_K"],
        row_max(relative_increments(data["y"], settings["mass_fraction_absolute"], settings["mass_fraction_relative"])),
        row_max(relative_increments(data["source"], settings["source_absolute_kg_m3_s"], settings["source_relative"])),
        relative_increments(data["q_u"], settings["heat_absolute_W_m3"], settings["heat_relative"]),
    ))
    cumulative = np.r_[0, np.cumsum(increments/factor)]
    crossed = np.flatnonzero(np.diff(np.floor(cumulative)) > 0) + 1
    # Сохраняем оба конца принятого шага, пересекающего порог.
    anchors = [0, len(t) - 1]
    for key in ("temperature", "dTdt", "q_u", "q_h", "c", "source", "net", "forward", "reverse"):
        anchors.extend(np.ravel(np.argmax(data[key], axis=0)))
        anchors.extend(np.ravel(np.argmin(data[key], axis=0)))
    return np.unique(np.r_[anchors, crossed - 1, crossed]), float(increments.max(initial=0))


def write_parquet(path, table, options):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=options["compression_level"],
                   row_group_size=options["parquet_row_group_rows"])
    if pq.ParquetFile(temporary).metadata.num_rows != table.num_rows:
        raise RuntimeError(f"Неполная запись {path}")
    os.replace(temporary, path)


def save_tables(root, experiment, data, points, m, options):
    experiment_id, split = experiment["experiment_id"], experiment["split"]
    ids = dict(experiment_id=pa.array([experiment_id]*len(points), type=pa.string()),
               point_id=pa.array(np.arange(len(points), dtype=np.int64)))
    thermodynamics = {
        "time_s": "t", "temperature_K": "temperature", "pressure_Pa": "p", "density_kg_m3": "rho",
        "specific_internal_energy_J_kg": "u", "specific_enthalpy_J_kg": "h",
        "specific_entropy_J_kg_K": "entropy", "cp_J_kg_K": "cp", "cv_J_kg_K": "cv",
        "mean_molar_mass_kg_mol": "molar_mass", "dTdt_K_s": "dTdt",
        "heat_release_u_W_m3": "q_u", "heat_release_h_W_m3": "q_h",
    }
    trajectory = {name: data[key][points] for name, key in thermodynamics.items()}
    trajectory["accepted_step_id"] = points.astype(np.int64)
    for i, name in enumerate(m.names):
        trajectory.update({f"Y_{name}": data["y"][points, i], f"X_{name}": data["x"][points, i],
                           f"c_{name}_mol_m3": data["c"][points, i],
                           f"source_{name}_kg_m3_s": data["source"][points, i],
                           f"dYdt_{name}_s_inv": data["dYdt"][points, i]})
    rates = {}
    for j, reaction in enumerate(m.reactions):
        key = f"reaction_{reaction['id']}"
        for direction in ("forward", "reverse", "net"):
            rates[f"{key}_{direction}_mol_m3_s"] = data[direction][points, j]
        if m.third_body[j]:
            rates[f"{key}_M_eff_mol_m3"] = data["M"][points]
    paths = {}
    for name, columns in (("trajectories", trajectory), ("reaction_rates", rates)):
        relative = Path(name) / split / f"{experiment_id}.parquet"
        path = root / relative
        write_parquet(path, pa.table({**ids, **columns}), options)
        paths[relative.as_posix()] = digest(path)
    return paths


@dataclass
class Publication:
    job: Job
    root: Path
    options: dict


def checkpoint_is_valid(root, checkpoint):
    if checkpoint.get("status") != "ok" or len(checkpoint.get("files", {})) != 2:
        return False
    for name, checksum in checkpoint["files"].items():
        path = root / name
        if not path.is_file() or digest(path) != checksum:
            return False
        if pq.ParquetFile(path).metadata.num_rows != checkpoint["experiment"]["saved_points"]:
            return False
    return True


def process(item):
    job, root, cfg = item.job, item.root, item.options
    experiment_id = job.experiment["experiment_id"]
    checkpoint = root / ".checkpoints" / (experiment_id + ".json")
    if checkpoint.exists() and checkpoint_is_valid(root, load_json(checkpoint)):
        return "ok"
    m = Mechanism(*(yaml.safe_load((job.inputs / f"{kind}.yaml").read_bytes())
                    for kind in ("species", "reactions")))
    wall = perf_counter()
    stats = dict(job.experiment)
    check, diagnostic, files = {}, {}, {}
    status, error = "failed", None
    try:
        elapsed, attempts = 0.0, []
        for horizon in job.horizons:
            csv, seconds = simulation(job, horizon)
            elapsed += seconds
            data = read_trajectory(csv, m)
            if data["t"][0] != 0 or data["t"][-1] != horizon:
                raise ValueError("Неполная временная траектория")
            diagnostic = diagnostics(data, m, cfg["diagnostics"])
            check = verify(data, m, cfg["verification"])
            attempts.append(horizon)
            if not check["passed"] or diagnostic["relaxation_status"] == "verified":
                break

        log = (job.directory / "solver.log").read_text(encoding="utf-8", errors="replace")
        counts = re.search(r"Принято шагов: (\d+), отклонено: (\d+)", log)
        accepted, rejected = map(int, counts.groups()) if counts else (len(data["t"]) - 1, None)
        points, max_increment = saving_points(data, cfg["saving"])
        stats.update(p0_Pa=float(data["p"][0]), accepted_steps=accepted, rejected_steps=rejected,
                     horizon_s=horizon, horizons_attempted_s=attempts,
                     relative_tolerance=float(job.options["relative_tolerance"]),
                     absolute_tolerance_mol_m3=float(job.options["absolute_tolerance_mol_m3"]),
                     nonlinear_tolerance=float(job.options["nonlinear_tolerance"]),
                     integration_seconds=elapsed, saved_points=len(points),
                     largest_step_to_saving_scale=max_increment,
                     max_saved_time_interval_s=float(np.diff(data["t"][points]).max(initial=0)))
        for key, value in {**job.template["solver"], **job.options}.items():
            stats[key] = value
        stats["thermodynamics_sha256"] = digest(job.inputs / "species.yaml")
        stats["mechanism_sha256"] = digest(job.inputs / "reactions.yaml")
        for i, species in enumerate(m.names):
            stats[f"X0_{species}"] = float(data["x"][0, i])
            stats[f"Y0_{species}"] = float(data["y"][0, i])
        if check["passed"]:
            files = save_tables(root, job.experiment, data, points, m, cfg["execution"])
            status = "ok"
        else:
            error = "Нарушен допуск физической проверки"
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, pa.ArrowException) as exc:
        error = str(exc)
    stats.update(status=status, error=error, pipeline_seconds=perf_counter() - wall)
    result = dict(status=status, experiment=stats, diagnostics=diagnostic, verification=check, files=files)
    atomic_json(checkpoint, result)
    if status == "ok":
        # solver.csv is an internal spool; the immutable raw samples are in Parquet.
        (job.directory / "solver.csv").unlink()
    return status


def horizons(settings):
    end, maximum = settings["time_end_s"], settings["maximum_time_s"]
    schedule = [end]
    while end < maximum:
        end = min(maximum, end*settings["extension_factor"])
        schedule.append(end)
    return schedule


@contextmanager
def publication_lock(root, name=".publication.lock"):
    # OS releases the advisory lock when a process exits, including cancellation.
    with (root / name).open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def metadata_table(rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    columns = {}
    for key in names:
        values = [row.get(key) for row in rows]
        if all(value is None for value in values):
            arrow_type = pa.string() if key in ("error", "control") else pa.int64() if key == "rejected_steps" else pa.float64()
            columns[key] = pa.array(values, type=arrow_type)
        else:
            columns[key] = pa.array(values)
    return pa.table(columns)


def finish_tables(root, cfg, planned):
    records = [load_json(root / ".checkpoints" / (row["experiment_id"] + ".json"))
               for row in planned if (root / ".checkpoints" / (row["experiment_id"] + ".json")).is_file()]
    for name in ("experiment", "diagnostics", "verification"):
        table = metadata_table([dict(item[name], experiment_id=item["experiment"]["experiment_id"],
                                     split=item["experiment"]["split"]) for item in records])
        file = "experiments" if name == "experiment" else name
        write_parquet(root / f"{file}.parquet", table, cfg["execution"])
    return records


def run_stage(command, root, cfg, records, workers):
    from .report import assess_convergence, summarize
    with publication_lock(root):
        if command == "report":
            summarize(root, cfg)
            return
        report_path = root / "convergence_report.json"
        report = load_json(report_path) if report_path.exists() else assess_convergence(root, cfg, records)
        if not report["complete"]:
            raise RuntimeError("Сначала завершите исследование сходимости и выполните check-convergence")
        options = cfg["integration"]["solver"].copy()
        if report.get("selected_solver"):
            options.update(report["selected_solver"])
        elif report["selected_rtol"] is not None:
            ratio = options["absolute_tolerance_mol_m3"]/options["relative_tolerance"]
            options["relative_tolerance"] = report["selected_rtol"]
            options["absolute_tolerance_mol_m3"] = ratio*report["selected_rtol"]
        if command == "full" and (not report["passed"] or not (root / "pilot_report.json").exists()
                                  or not load_json(root / "pilot_report.json")["passed"]):
            raise RuntimeError("Полная серия требует успешной сходимости и верифицированного пилота")
        controls = [r for r in records if r["split"] == "controls"]
        if command == "pilot":
            selected = [r for r in records if r["pilot"]]
            selected += [r for r in controls if r["split_index"] == 1 and
                         r["control"] in ("no_nitrogen", "hydrogen_air", "fixed_x_N2")]
        elif command == "controls":
            selected = controls
        else:
            selected = [record for record in records if record["split"] != "controls"]
        (root / ".checkpoints").mkdir(exist_ok=True)
        execution_path = root / f"{command}_execution.json"
        manifest_path = root / "manifest.json"
        aggregate_files = ("experiments.parquet", "diagnostics.parquet", "verification.parquet")
        pending = []
        for record in selected:
            checkpoint = root / ".checkpoints" / (record["experiment_id"] + ".json")
            if not checkpoint.exists() or not checkpoint_is_valid(root, load_json(checkpoint)):
                pending.append(record)
        pilot_outputs_ready = command != "pilot" or all(
            (root / name).is_file() for name in ("pilot_report.json", "pilot_analysis.ipynb"))
        if not pending and pilot_outputs_ready and execution_path.exists() and all(
                (root / name).is_file() for name in aggregate_files):
            manifest = load_json(manifest_path)
            published = manifest.get("published_sha256", {})
            if command != "full" or (manifest.get("published_stage") == "full" and all(
                    published.get(name) == digest(root / name) for name in (*aggregate_files, "convergence_report.json"))):
                print(f"Проверено готовых экспериментов: {len(selected)}. Повторных расчётов нет.", flush=True)
                return
        jobs = [Publication(Job(root / ".work" / r["experiment_id"], root / "metadata",
                                cfg["initial"], r, cfg["inputs"]["solver"], cfg["execution"]["timeout_s"],
                                options, horizons(cfg["integration"])), root, cfg) for r in pending]
        start = perf_counter()
        execute(process, jobs, workers)
        wall = perf_counter() - start
        finished = finish_tables(root, cfg, records)
        selected_ids = {record["experiment_id"] for record in selected}
        finished = [record for record in finished if record["experiment"]["experiment_id"] in selected_ids]
        historical_time = sum(r["experiment"]["pipeline_seconds"] for r in finished)/workers
        if not pending and execution_path.is_file():
            historical_time = load_json(execution_path)["wall_seconds"]
        atomic_json(execution_path,
                    dict(planned=len(selected), ok=sum(r["status"] == "ok" for r in finished),
                         wall_seconds=wall if len(pending) == len(selected) else max(wall, historical_time),
                         invocation_seconds=wall, recalculated=len(pending), workers=workers,
                         integration=options))
        manifest = load_json(manifest_path)
        manifest["effective_integrator"] = {**cfg["initial"]["solver"], **options}
        manifest["published_stage"] = command
        manifest["published_sha256"] = {
            key: digest(root / key) for key in (*aggregate_files, "convergence_report.json")
        }
        atomic_json(manifest_path, manifest)
        if (root / "pilot_execution.json").is_file():
            summarize(root, cfg)

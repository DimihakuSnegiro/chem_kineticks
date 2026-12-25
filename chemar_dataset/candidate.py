"""Сравнение θ-методов с одними физическими входами на 32 состояниях."""

from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

import yaml

from .design import convergence_states
from .mechanism import Mechanism
from .physics import read_trajectory, verify
from .publish import saving_points
from .report import comparison
from .run import Job, atomic_json, digest, execute, load_json, simulation


@dataclass
class Candidate:
    job: Job
    source: Path
    cfg: dict
    reference_rtol: float


def passes(result, tolerances):
    return result["ignition_class_agrees"] and all(
        result[key] is None or result[key] <= limit for key, limit in tolerances.items())


def acceptable_candidate(record, tolerances):
    # Критерии применяются к публикуемому режиму и чувствительности к
    # ужесточению на том же методе. Сверка двух эталонов хранится отдельно.
    return record["status"] == "ok" and all(record["physics"]) and all(
        passes(record[key], tolerances) for key in ("against_reference", "within_candidate", "saving_error"))


def compare_candidate(task):
    cfg, job = task.cfg, task.job
    reference_status = load_json(task.source / "status.json")
    reference_file = task.source / "solver.csv"
    output = job.directory / "status.json"
    if output.exists():
        previous = load_json(output)
        if previous["status"] == "ok" and previous["reference_sha256"] == reference_status.get("sha256"):
            return "ok"
    job.directory.mkdir(parents=True, exist_ok=True)
    name = job.experiment["experiment_id"]
    current = dict(experiment_id=name, status="failed", reference_sha256=reference_status.get("sha256"))
    try:
        if reference_status["status"] != "ok" or digest(reference_file) != reference_status["sha256"]:
            raise ValueError("Недействительный строгий эталон")
        m = Mechanism(*(yaml.safe_load((job.inputs / f"{kind}.yaml").read_bytes())
                        for kind in ("species", "reactions")))
        candidate = cfg["convergence"]["candidate"]
        tolerance = cfg["integration"]["solver"]
        ratio = tolerance["absolute_tolerance_mol_m3"]/tolerance["relative_tolerance"]
        cases, seconds = [], []
        for rtol in (candidate["rtol"], candidate["check_rtol"]):
            options = {**tolerance, "theta": candidate["theta"], "relative_tolerance": rtol,
                       "absolute_tolerance_mol_m3": rtol*ratio}
            run = replace(job, directory=job.directory / f"rtol-{rtol:.0e}", options=options)
            path, duration = simulation(run, job.horizons[0])
            cases.append(read_trajectory(path, m))
            seconds.append(duration)
        base, tighter = cases
        fine = read_trajectory(reference_file, m)
        points, _ = saving_points(fine, cfg["saving"], factor=0.5)
        temp_points, _ = saving_points(tighter, cfg["saving"], factor=0.5)
        nominal, _ = saving_points(base, cfg["saving"])
        dense, _ = saving_points(base, cfg["saving"], factor=0.5)
        target = cfg["diagnostics"]["ignition_temperature_rise_K"]
        tolerances = cfg["convergence"]["acceptance"]
        agreement = comparison(base, fine, points, target)
        refined = comparison(tighter, fine, points, target)
        paired = comparison(base, tighter, temp_points, target)
        retention = comparison({key: array[nominal] for key, array in base.items()}, base, dense, target)
        physical = [verify(case, m, cfg["verification"])["passed"] for case in cases]
        current.update(status="ok", theta=candidate["theta"], rtol=candidate["rtol"],
                       reference_rtol=task.reference_rtol, check_rtol=candidate["check_rtol"],
                       seconds=seconds, physics=physical,
                       against_reference=agreement, tighter_against_reference=refined,
                       within_candidate=paired, saving_error=retention, **agreement)
        current["passes_comparison"] = acceptable_candidate(current, tolerances)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        current["error"] = str(error)
    atomic_json(output, current)
    return current["status"]


def calibrate(root, cfg, records, source, workers=None):
    reference_rtol = min(cfg["convergence"]["rtol"])
    settings = cfg["integration"]
    candidates = cfg["convergence"]["candidate"]
    jobs = []
    for row in convergence_states(cfg, records):
        name = row["experiment_id"]
        job = Job(root / "convergence_candidate" / name, root / "metadata", cfg["initial"], row,
                  cfg["inputs"]["solver"], cfg["execution"]["timeout_s"], {}, [settings["time_end_s"]])
        reference = source / "convergence" / f"rtol-{reference_rtol:.0e}" / name
        jobs.append(Candidate(job, reference, cfg, reference_rtol))
    execute(compare_candidate, jobs, workers or candidates["workers"])
    results = [load_json(item.job.directory / "status.json") for item in jobs]
    for record in results:
        record["passes_comparison"] = acceptable_candidate(record, cfg["convergence"]["acceptance"])
    accepted = all(row.get("passes_comparison", False) for row in results)
    integration = settings["solver"]
    ratio = integration["absolute_tolerance_mol_m3"]/integration["relative_tolerance"]
    selected = dict(theta=candidates["theta"], relative_tolerance=candidates["rtol"],
                    absolute_tolerance_mol_m3=candidates["rtol"]*ratio)
    report = dict(complete=True, passed=accepted, selected_rtol=candidates["rtol"] if accepted else None,
                  selected_solver=selected if accepted else None, requested_states=len(results),
                  levels=[reference_rtol, candidates["check_rtol"], candidates["rtol"]],
                  source=str(source), comparisons=results, method="theta_candidate",
                  completed_runs=sum(r["status"] == "ok" for r in results),
                  failed_runs=sum(r["status"] != "ok" for r in results))
    atomic_json(root / "convergence_report.json", report)
    print(f"Принятые по всем критериям состояния: {sum(r.get('passes_comparison', False) for r in results)}/{len(results)}",
          flush=True)

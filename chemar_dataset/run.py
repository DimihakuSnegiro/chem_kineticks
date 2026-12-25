"""Изолированные вызовы CHEMAR с контрольными суммами и контрольными точками."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import yaml

from .design import mole_fractions


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(stream)


def hash_stream(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1048576), b""):
        sha.update(block)
    return sha.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Job:
    directory: Path
    inputs: Path
    template: dict
    experiment: dict
    solver: str
    timeout: float
    options: dict
    horizons: list


def simulation(job, time_end):
    directory = job.directory
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("reactions.yaml", "species.yaml"):
        shutil.copyfile(job.inputs / name, directory / name)
    template = dict(job.template)
    row = job.experiment
    template.update(temperature_K=row["temperature_K"], density_kg_m3=row["density_kg_m3"],
                    mole_fractions=mole_fractions(row["phi"], row["x_N2"]),
                    time_end_s=time_end, reverse_rates="thermodynamic",
                    solver={**template["solver"], **job.options},
                    output=dict(csv="solver.csv", save_every=1))
    (directory / "initial.yaml").write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    csv = directory / "solver.csv"
    report = directory / "solver.log"
    start = perf_counter()
    with report.open("wb") as log:
        result = subprocess.run([job.solver, str(directory)], cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, timeout=job.timeout, check=False)
    seconds = perf_counter() - start
    if result.returncode or not csv.is_file():
        raise RuntimeError(report.read_text(encoding="utf-8", errors="replace").strip())
    return csv, seconds


def completed(path, data_file):
    if not path.is_file() or not data_file.is_file():
        return False
    status = load_json(path)
    return status.get("status") == "ok" and status.get("sha256") == digest(data_file)


def convergence_job(job):
    result_path = job.directory / "status.json"
    csv = job.directory / "solver.csv"
    if completed(result_path, csv):
        return "ok"
    try:
        csv, seconds = simulation(job, job.horizons[0])
        atomic_json(result_path, dict(status="ok", seconds=seconds, sha256=digest(csv)))
        return "ok"
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        atomic_json(result_path, dict(status="failed", error=str(error)))
        return "failed"


def execute(worker, jobs, workers):
    if not jobs:
        return
    if workers < 1:
        raise ValueError("Число рабочих процессов должно быть положительным")
    counts = Counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        tasks = [executor.submit(worker, job) for job in jobs]
        for count, task in enumerate(as_completed(tasks), start=1):
            counts[task.result()] += 1
            if count % 8 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)}: {counts['ok']} готово, {counts['failed']} ошибок", flush=True)

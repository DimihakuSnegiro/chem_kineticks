"""Isolated solver processes, durable checkpoints, bounded submission and resume."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import platform
import time

from tqdm import tqdm
import yaml

from .config import PARAMETERS, design, initial_for_run, load_yaml, validate_reference_gate, effective_initial
from .storage import atomic_json, expected_columns, read_json, sha256, stream_csv

_CONTEXT = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def campaign_lock(root: Path):
    """An OS lock survives stale lock files and releases on process death."""
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / ".generator.lock").open("a+b")
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise ValueError(f"Another generator is using {root}") from exc
    try:
        yield
    finally:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def identity(cfg: dict, count: int) -> dict:
    return {
        "schema_version": 1, "count": count, "seed": cfg["seed"],
        "purpose": cfg["purpose"], "sampling": cfg["sampling"],
        "mechanism_sha256": cfg.get("mechanism_sha256", {}),
        "split_fractions": cfg.get("split_fractions", dict(train=.8, validation=.1, test=.1)),
        "include_control": cfg.get("include_control", False), "explicit_design": cfg.get("explicit_design"),
        "simulation": cfg.get("simulation", {}), "verification": cfg.get("verification", {}),
        "validation": cfg.get("validation", {}),
        "files": {key: sha256(Path(cfg[key])) for key in (
            "initial_yaml", "species_yaml", "reactions_yaml", "solver_executable")},
        "solver_sources": {p.relative_to(Path(__file__).resolve().parents[1]).as_posix(): sha256(p)
                           for p in sorted((Path(__file__).resolve().parents[1] / "src").glob("*")) if p.is_file()},
        "generator": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "versions": {name: importlib.metadata.version(name) for name in (
            "numpy", "scipy", "PyYAML", "pyarrow", "tqdm")},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "machine": platform.machine()},
    }


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare(root: Path, cfg: dict, count: int, resume: bool) -> dict:
    validate_reference_gate(cfg)
    signature = identity(cfg, count)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError("Output already contains a campaign; use --resume or a new --output")
        manifest = read_json(manifest_path)
        if manifest["identity"] != signature:
            raise ValueError("Resume identity mismatch: count, seed, ranges, inputs, executable, generator or package versions changed")
        for filename, digest in manifest["snapshot_sha256"].items():
            if sha256(root / "snapshot" / filename) != digest:
                raise ValueError(f"Campaign snapshot changed: {filename}")
        if sha256(root / "plan.jsonl") != manifest["plan_sha256"]:
            raise ValueError("Campaign plan was modified or truncated")
        return manifest
    if resume:
        raise ValueError("No manifest found to resume; use a new campaign output directory")
    if any(path.name != ".generator.lock" for path in root.iterdir()):
        raise ValueError("New campaign output must be empty")
    snapshot = root / "snapshot"
    snapshot.mkdir()
    for key in ("initial", "species", "reactions"):
        shutil.copy2(cfg[key + "_yaml"], snapshot / (key + ".yaml"))
    (snapshot / "initial.yaml").write_text(yaml.safe_dump(effective_initial(cfg), sort_keys=False), encoding="utf-8")
    (snapshot / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    records = design(cfg, count)
    temporary = root / "plan.jsonl.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / "plan.jsonl")
    manifest = {
        "schema_version": 1, "created_utc": utc_now(), "identity": signature,
        "total_experiments": len(records), "lhs_experiments": count,
        "campaign_id": fingerprint(signature), "plan_sha256": sha256(root / "plan.jsonl"),
        "snapshot_sha256": {p.relative_to(snapshot).as_posix(): sha256(p) for p in sorted(snapshot.rglob("*")) if p.is_file()},
        "planned_split_counts": dict(Counter(record["split"] for record in records)),
        "sampling_method": "scipy.stats.qmc.LatinHypercube; uniform linear marginals; scrambled",
        "parameter_order": list(PARAMETERS),
        "composition_definition": "phi=(x_H2/x_O2)/2; H2/O2 only; all other initial species zero; no N2",
        "solver_reference": "cpp_solver", "historical_comparison_used": False,
        "verification": cfg.get("verification", {}),
        "time_grid": "Every accepted outer solver step (save_every=1), including t=0 and time_end_s; no interpolation. Internal half steps are not exposed by CHEMAR.",
        "numerical_settings": load_yaml(snapshot / "initial.yaml")["solver"],
        "solver_executable": cfg["solver_executable"],
    }
    atomic_json(manifest_path, manifest)
    return manifest


def read_plan(root: Path, *, plan_path: Path | None = None):
    """Read the campaign's plan or an explicitly supplied archived split."""
    path = root / "plan.jsonl" if plan_path is None else plan_path
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def run_directory(root: Path, experiment: dict) -> Path:
    return root / "runs" / f"{experiment['experiment_id']:08d}"


def checkpoint(root: Path, experiment: dict, metadata: dict) -> None:
    if metadata.get("attempt_directory"):
        atomic_json(root / metadata["attempt_directory"] / "metadata.json", metadata)
    atomic_json(run_directory(root, experiment) / "metadata.json", metadata)


def invalidate_parquet(root: Path, experiment: dict) -> None:
    path = root / "parquet" / experiment["split"] / f"experiment_{experiment['experiment_id']:08d}.parquet"
    if path.exists():
        # Keep an obsolete shard outside the dataset tree for inspection.
        quarantine = root / "quarantine"
        quarantine.mkdir(exist_ok=True)
        os.replace(path, quarantine / f"{path.stem}_{time.time_ns()}.invalid")


def export_experiment(context: dict, experiment: dict, metadata: dict) -> dict:
    root = Path(context["root"])
    started = time.perf_counter()
    csv_path = root / metadata["csv"]["path"]
    destination = root / "parquet" / experiment["split"] / f"experiment_{experiment['experiment_id']:08d}.parquet"
    previous = metadata.get("export", {})
    if (previous.get("status") == "success" and previous.get("options") == context["export_options"]
            and destination.is_file() and sha256(destination) == previous.get("sha256")):
        return {"exported": False, "export_seconds": 0.0}
    try:
        provenance = {
            "campaign_id": context["campaign_id"], "experiment_id": experiment["experiment_id"],
            "split": experiment["split"], "csv_sha256": metadata["csv"]["sha256"],
            "time_grid": "original accepted outer steps, no interpolation",
            "solver_numeric_type": "float64", "parameters": experiment["parameters"],
        }
        initial = load_yaml(root / metadata["attempt_directory"] / "initial.yaml")
        stream_csv(csv_path, initial, experiment, context["columns"], context["species"],
                   context["export_options"], destination, provenance)
        metadata["export"] = {
            "status": "success", "path": destination.relative_to(root).as_posix(),
            "sha256": sha256(destination), "bytes": destination.stat().st_size,
            "compression": "zstd", "options": context["export_options"],
            "finished_utc": utc_now(), "seconds": time.perf_counter() - started,
        }
        checkpoint(root, experiment, metadata)
        return {"exported": True, "export_seconds": time.perf_counter() - started}
    except Exception as exc:
        invalidate_parquet(root, experiment)
        metadata["export"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "finished_utc": utc_now()}
        checkpoint(root, experiment, metadata)
        return {"exported": False, "export_failed": True, "export_seconds": time.perf_counter() - started}


def process_experiment(context: dict, experiment: dict, retry_failed: bool, do_export: bool, export_only: bool) -> dict:
    root = Path(context["root"])
    directory = run_directory(root, experiment)
    metadata_path = directory / "metadata.json"
    metadata = None
    recovery_reason = None
    if metadata_path.exists():
        try:
            metadata = read_json(metadata_path)
        except (ValueError, OSError) as exc:
            recovery_reason = f"Unreadable checkpoint: {exc}"
    if metadata and metadata.get("status") == "success":
        path = root / metadata["csv"]["path"]
        if path.is_file() and sha256(path) == metadata["csv"]["sha256"]:
            result = {"status": "success", "simulated": False, "solver_seconds": 0.0}
            if do_export:
                result.update(export_experiment(context, experiment, metadata))
            return result
        recovery_reason = "Successful CSV is missing or its SHA256 changed"
        invalidate_parquet(root, experiment)
        metadata["status"] = "invalid"
        metadata["error"] = recovery_reason
        checkpoint(root, experiment, metadata)
    if export_only:
        return {"status": metadata.get("status", "pending") if metadata else "pending", "simulated": False}
    if metadata and metadata.get("status") == "failed" and not retry_failed:
        return {"status": "failed", "simulated": False}
    directory.mkdir(parents=True, exist_ok=True)
    attempts = directory / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt_number = max((int(path.name) for path in attempts.iterdir() if path.is_dir() and path.name.isdigit()), default=0) + 1
    attempt = attempts / f"{attempt_number:04d}"
    attempt.mkdir()
    metadata = {
        **experiment, "campaign_id": context["campaign_id"], "status": "running",
        "attempt": attempt_number, "attempt_directory": attempt.relative_to(root).as_posix(),
        "started_utc": utc_now(), "timeout_s": context["timeout_s"],
        "command": [context["executable"], "."], "cwd": attempt.relative_to(root).as_posix(),
    }
    if recovery_reason:
        metadata["recovery_reason"] = recovery_reason
    checkpoint(root, experiment, metadata)
    started = time.perf_counter()
    solver_seconds = 0.0
    try:
        for name in ("species.yaml", "reactions.yaml"):
            # Private files also make each attempt independently rerunnable.
            shutil.copy2(root / "snapshot" / name, attempt / name)
        initial = initial_for_run(context["initial"], experiment)
        (attempt / "initial.yaml").write_text(yaml.safe_dump(initial, allow_unicode=True, sort_keys=False), encoding="utf-8")
        metadata["input_sha256"] = {name: sha256(attempt / name) for name in ("initial.yaml", "species.yaml", "reactions.yaml")}
        checkpoint(root, experiment, metadata)
        child_environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess_started = time.perf_counter()
        try:
            with (attempt / "stdout.log").open("wb") as stdout, (attempt / "stderr.log").open("wb") as stderr:
                completed = subprocess.run(
                    [context["executable"], "."], cwd=attempt, stdout=stdout, stderr=stderr,
                    timeout=context["timeout_s"], check=False, env=child_environment,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                )
        finally:
            solver_seconds = time.perf_counter() - subprocess_started
        metadata["returncode"] = completed.returncode
        if completed.returncode != 0:
            raise RuntimeError(f"Solver exited with code {completed.returncode}; see stderr.log")
        csv_path = attempt / "trajectory.csv"
        diagnostics = stream_csv(csv_path, initial, experiment, context["columns"], context["species"], context["export_options"])
        stdout = (attempt / "stdout.log").read_text(encoding="utf-8", errors="replace")
        steps = re.search(r"Принято шагов:\s*(\d+), отклонено:\s*(\d+)", stdout)
        if steps is None:
            raise ValueError("Missing accepted/rejected step counts in solver stdout")
        accepted, rejected = map(int, steps.groups())
        if diagnostics["rows"] != accepted + 1:
            raise ValueError("CSV does not contain every accepted outer step")
        metadata.update(status="success", accepted_steps=accepted, rejected_steps=rejected, diagnostics=diagnostics)
        metadata["csv"] = {"path": csv_path.relative_to(root).as_posix(), "sha256": sha256(csv_path), "bytes": csv_path.stat().st_size}
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        invalidate_parquet(root, experiment)
    metadata.update(finished_utc=utc_now(), solver_seconds=solver_seconds, attempt_seconds=time.perf_counter() - started)
    checkpoint(root, experiment, metadata)
    result = {"status": metadata["status"], "simulated": True, "solver_seconds": solver_seconds}
    if metadata["status"] == "success" and do_export:
        result.update(export_experiment(context, experiment, metadata))
    return result


def initialize_worker(context: dict):
    global _CONTEXT
    _CONTEXT = context
    # Ctrl+C is handled by the coordinator, which drains only the bounded queue.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def worker(experiment: dict, retry_failed: bool, do_export: bool, export_only: bool) -> dict:
    # A worker can outlive an abruptly killed coordinator. A per-trajectory OS
    # lock keeps a resumed coordinator from competing with that old worker.
    directory = run_directory(Path(_CONTEXT["root"]), experiment)
    try:
        with campaign_lock(directory):
            try:
                return process_experiment(_CONTEXT, experiment, retry_failed, do_export, export_only)
            except Exception as exc:
                # Includes setup/file errors before the subprocess is launched.
                # One broken experiment must not stop other independent jobs.
                error = f"{type(exc).__name__}: {exc}"
                try:
                    path = directory / "metadata.json"
                    try:
                        metadata = read_json(path) if path.exists() else {}
                    except (ValueError, OSError):
                        metadata = {}
                    metadata.update(**experiment, status="failed", error=error, finished_utc=utc_now())
                    invalidate_parquet(Path(_CONTEXT["root"]), experiment)
                    checkpoint(Path(_CONTEXT["root"]), experiment, metadata)
                except Exception as checkpoint_error:
                    error += f"; checkpoint error: {checkpoint_error}"
                return {"status": "failed", "simulated": False, "worker_error": error}
    except ValueError as exc:
        if str(exc).startswith("Another generator is using"):
            return {"status": "busy", "simulated": False}
        raise


def summarize(root: Path, manifest: dict) -> dict:
    counts = Counter()
    split_counts = {name: Counter() for name in ("train", "validation", "test", "control")}
    rows = raw_bytes = parquet_bytes = 0
    export_failures = exported = 0
    solver_seconds = 0.0
    for experiment in read_plan(root):
        path = run_directory(root, experiment) / "metadata.json"
        try:
            metadata = read_json(path) if path.exists() else {}
        except (ValueError, OSError):
            metadata = {"status": "invalid"}
        status = metadata.get("status", "pending")
        counts[status] += 1
        split_counts[experiment["split"]][status] += 1
        solver_seconds += metadata.get("solver_seconds", 0.0)
        if status == "success":
            rows += metadata["diagnostics"]["rows"]
            raw_bytes += metadata["csv"]["bytes"]
            if metadata.get("export", {}).get("status") == "success":
                exported += 1
                parquet_bytes += metadata["export"]["bytes"]
            elif metadata.get("export", {}).get("status") == "failed":
                export_failures += 1
    return {
        "campaign_id": manifest["campaign_id"], "updated_utc": utc_now(),
        "experiments": manifest.get("total_experiments", manifest["identity"]["count"]), "status_counts": dict(counts),
        "planned_split_counts": manifest["planned_split_counts"],
        "actual_split_status_counts": {name: dict(values) for name, values in split_counts.items()},
        "successful_rows": rows, "successful_csv_bytes": raw_bytes,
        "exported_trajectories": exported, "export_failures": export_failures,
        "parquet_bytes": parquet_bytes, "latest_attempt_solver_seconds_total": solver_seconds,
    }


def generate(root: Path, cfg: dict, count: int, *, resume=False, retry_failed=False,
             do_export=True, export_only=False, progress=True) -> tuple[dict, int]:
    root = root.resolve()
    with campaign_lock(root):
        manifest = prepare(root, cfg, count, resume)
        total = manifest.get("total_experiments", count)
        species = load_yaml(root / "snapshot" / "species.yaml")
        reactions = load_yaml(root / "snapshot" / "reactions.yaml")
        context = {
            "root": str(root), "campaign_id": manifest["campaign_id"],
            "executable": cfg["solver_executable"], "initial": load_yaml(root / "snapshot" / "initial.yaml"),
            "species": species, "columns": expected_columns(species, reactions),
            "export_options": cfg["export"], "timeout_s": cfg["execution"]["timeout_s"],
        }
        workers = cfg["execution"]["workers"]
        started = time.perf_counter()
        session = {"started_utc": utc_now(), "workers": workers, "timeout_s": context["timeout_s"],
                   "resume": resume, "retry_failed": retry_failed, "export_only": export_only,
                   "simulations": 0, "successful_simulations": 0, "solver_seconds": 0.0,
                   "exports": 0, "export_seconds": 0.0, "processed": 0}
        session["busy_trajectories"] = 0
        session["worker_errors"] = 0
        iterator = iter(read_plan(root))
        interrupted = False
        infrastructure_error = None
        # Set before spawning Python workers to avoid a BLAS pool per worker.
        environment_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        previous_environment = {key: os.environ.get(key) for key in environment_keys}
        os.environ.update({key: "1" for key in environment_keys})
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=initialize_worker, initargs=(context,))
        pending = {}
        bar = tqdm(total=total, desc="CHEMAR trajectories", unit="traj", disable=not progress)
        try:
            def account(result):
                session["processed"] += 1
                session["busy_trajectories"] += int(result["status"] == "busy")
                session["worker_errors"] += int("worker_error" in result)
                if result.get("simulated"):
                    session["simulations"] += 1
                    session["solver_seconds"] += result.get("solver_seconds", 0.0)
                    session["successful_simulations"] += int(result["status"] == "success")
                session["exports"] += int(result.get("exported", False))
                session["export_seconds"] += result.get("export_seconds", 0.0)
                bar.update(1)
                bar.set_postfix(new=session["simulations"], ok=session["successful_simulations"], refresh=False)

            def fill_queue():
                while len(pending) < 2 * workers:
                    experiment = next(iterator, None)
                    if experiment is None:
                        break
                    future = pool.submit(worker, experiment, retry_failed, do_export, export_only)
                    pending[future] = experiment

            fill_queue()
            while pending:
                finished, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    pending.pop(future)
                    result = future.result()
                    account(result)
                fill_queue()
        except KeyboardInterrupt:
            interrupted = True
            tqdm.write("Stopping submission; waiting for the bounded set of in-flight jobs. Resume with --resume.")
        except Exception as exc:
            infrastructure_error = f"{type(exc).__name__}: {exc}"
        finally:
            for future in pending:
                future.cancel()
            # Running jobs retain ownership of their files until they exit.
            pool.shutdown(wait=True, cancel_futures=True)
            for future in pending:
                if not future.cancelled():
                    try:
                        account(future.result())
                    except Exception as exc:
                        infrastructure_error = f"{type(exc).__name__}: {exc}"
            bar.close()
            for key, value in previous_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        session.update(finished_utc=utc_now(), wall_seconds=time.perf_counter() - started, interrupted=interrupted)
        session["simulations_per_wall_second"] = session["simulations"] / max(session["wall_seconds"], 1e-12)
        session["mean_solver_seconds"] = session["solver_seconds"] / session["simulations"] if session["simulations"] else None
        if infrastructure_error:
            session["infrastructure_error"] = infrastructure_error
        summary = summarize(root, manifest)
        summary["last_session"] = session
        atomic_json(root / "summary.json", summary)
        session_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + f"_{os.getpid()}.json"
        atomic_json(root / "sessions" / session_name, session)
        success = summary["status_counts"].get("success", 0) == total
        exports_complete = not do_export or summary["exported_trajectories"] == total
        exit_code = 130 if interrupted else (0 if success and exports_complete and not infrastructure_error else 1)
        return summary, exit_code

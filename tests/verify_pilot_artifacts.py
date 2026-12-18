"""Audit an already generated pilot; never launches or changes numerical runs.

Adds a review of completed convergence levels even if a tighter level timed out.
Run: python tests/verify_pilot_artifacts.py
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chemar_dataset.analysis import records, trajectory_path, values, compare_trajectories, notebook
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "datasets/raw/dataset_pilot_42"
PILOT_PLAN = ROOT / "datasets/splits/dataset_pilot_42/plan.jsonl"
FROZEN_SOLVER = ROOT / "models/archive/frozen_cpp/chemar.exe"


def verify(root, refresh_notebook=False, *, write=False, plan_path=None):
    root = root.resolve()
    archived = root == PILOT
    if archived and (write or refresh_notebook):
        raise ValueError("Copy the archive to a separate campaign before regenerating reports")
    if archived and plan_path is None:
        plan_path = PILOT_PLAN
    metadata = read_json(root / "metadata.json")
    # Verify the checksums published by the original finalizer before adding review fields.
    for filename, description in metadata["files"].items():
        assert sha256(root / filename) == description["sha256"], filename
    experiments = pq.read_table(root / "experiments.parquet")
    assert experiments.num_rows == 101
    assert Counter(experiments["split"].to_pylist()) == dict(train=80, validation=10, test=10, control=1)
    assert set(experiments["status"].to_pylist()) == {"success"}
    assert set(experiments["experiment_id"].to_pylist()) == set(range(101))
    parquet = pq.ParquetFile(root / "trajectories.parquet")
    for field in parquet.schema_arrow:
        if field.name not in ("experiment_id", "row_index", "split"):
            assert field.type == pa.float64(), field
    expected = {e["experiment_id"]: e for e, _ in records(root, plan_path=plan_path)}
    counts, times, indices = Counter(), {}, {}
    for batch in parquet.iter_batches(batch_size=8192):
        data = batch.to_pydict()
        for name, column in zip(batch.schema.names, batch.columns):
            if pa.types.is_floating(column.type):
                assert np.isfinite(column.to_numpy()).all(), name
        for experiment_id, row_index, t, split in zip(data["experiment_id"], data["row_index"], data["time_s"], data["split"]):
            assert split == expected[experiment_id]["split"]
            assert row_index == indices.get(experiment_id, -1) + 1
            assert t > times.get(experiment_id, -1)
            counts[experiment_id] += 1
            times[experiment_id], indices[experiment_id] = t, row_index
    assert sum(counts.values()) == 633093
    for e, m in records(root, plan_path=plan_path):
        assert counts[e["experiment_id"]] == m["accepted_steps"] + 1
        assert times[e["experiment_id"]] == .001
    # Dataset acceptance uses the recorded C++ YAML/binary hashes only.
    # Historical Fortran/r1 are archived and are not read by this verifier.
    input_files = {f"{name}_yaml": root / "snapshot" / f"{name}.yaml"
                   for name in ("species", "reactions", "initial")}
    if archived:
        # The snapshot initial has campaign-specific time and tolerance overrides.
        input_files["initial_yaml"] = ROOT / "data/reference/initial.yaml"
    input_files["solver_executable"] = FROZEN_SOLVER if archived else Path(metadata["config"]["solver_executable"])
    for key, path in input_files.items():
        assert sha256(path) == metadata["solver_identity"]["files"][key], path
    # Preserve and explicitly report every failed verification run too.
    failures, available = [], []
    names = metadata["species_order"]
    for level in sorted((root / "convergence").glob("factor_*")):
        factor = float(level.name.split("_", 1)[1])
        for e, m in records(level):
            if m["status"] != "success":
                failures.append(dict(experiment_id=e["experiment_id"], factor=factor,
                                     status=m["status"], reason=m.get("error", "incomplete"),
                                     metadata_path=(level / "runs" / f"{e['experiment_id']:08d}" / "metadata.json").relative_to(root).as_posix()))
            else:
                available.append(dict(experiment_id=e["experiment_id"], factor=factor,
                                      **compare_trajectories(values(trajectory_path(root, e)), values(trajectory_path(level, e)), names)))
    report = read_json(root / "validation_report.json")
    report["convergence"]["available_comparisons_to_nominal"] = available
    report["convergence"]["failed_verification_experiments"] = failures
    report["convergence"]["note"] = "Overall convergence remains unsuccessful; completed 0.1 comparisons are not an estimate against an exact solution. The 0.01 runs timed out. No acceptance thresholds changed."
    report["artifact_checks"] = dict(passed=True, experiments=101, rows=sum(counts.values()),
                                    source_hashes_unchanged=True, solver_and_input_hashes_unchanged=True,
                                    physical_float64=True, finite=True, complete_accepted_steps=True,
                                    split_leakage=False, verifier_sha256=sha256(Path(__file__)))
    if not (write or refresh_notebook):
        print(report["artifact_checks"])
        return report
    with (root / "convergence/failed_experiments.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["experiment_id", "factor", "status", "reason", "metadata_path"])
        writer.writeheader()
        writer.writerows(failures)
    atomic_json(root / "validation_report.json", report)
    atomic_json(root / "convergence/report.json", report["convergence"])
    metadata["files"]["validation_report.json"] = dict(sha256=sha256(root / "validation_report.json"), bytes=(root / "validation_report.json").stat().st_size)
    metadata["files"]["convergence/report.json"] = dict(sha256=sha256(root / "convergence/report.json"), bytes=(root / "convergence/report.json").stat().st_size)
    metadata["files"]["convergence/failed_experiments.csv"] = dict(sha256=sha256(root / "convergence/failed_experiments.csv"), bytes=(root / "convergence/failed_experiments.csv").stat().st_size)
    metadata["artifact_review"] = dict(script="tests/verify_pilot_artifacts.py", sha256=sha256(Path(__file__)))
    atomic_json(root / "metadata.json", metadata)
    if refresh_notebook:
        notebook(root)
    print(report["artifact_checks"])
    print("Completed convergence comparisons:", available)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, nargs="?", default=PILOT)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--write", action="store_true", help="Update report files in a new campaign")
    parser.add_argument("--refresh-notebook", action="store_true")
    args = parser.parse_args()
    verify(args.campaign, args.refresh_notebook, write=args.write, plan_path=args.plan)

"""Run CHEMAR and compare with r1 using the WRITE(16,1012) layout.

The raw reference is never interpolated or rewritten. Only the solver's
adaptive trajectory is linearly evaluated at reference times, without extrapolation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .config import load_yaml
from .legacy import NAMES, number, audit
from .storage import atomic_json, sha256

# Broad enough for a different integration scheme, not for different physics.
# Absolute floors include r1's E12.5 print rounding and trace-species values.
TOLERANCES = {
    "temperature_K": (1e-3, 0.02), "pressure_Pa": (1e-3, 1.0),
    "density_kg_m3": (1e-5, 1e-10),
    "specific_enthalpy_J_kg": (1e-3, 10.0),
    "specific_internal_energy_J_kg": (1e-3, 10.0),
    "specific_entropy_J_kg_K": (1e-3, 0.1),
    "mean_molar_mass_kg_mol": (1e-3, 1e-8),
    **{f"c_{name}_mol_m3": (1e-3, 1e-7) for name in NAMES},
}


def read_reference(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 22:
            raise ValueError("r1 must have 12 reals, KEYER, KM, and 8 ALF values")
        row = [number(token) for token in fields]
        if row[13] != 8 or row[12] != int(row[12]) or row[12] < 0:
            raise ValueError("Invalid r1 KEYER/KM fields")
        rows.append(row)
    values = np.array(rows, dtype=float)
    if len(rows) < 2 or values[0, 0] != 0 or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("Invalid or truncated reference time grid")
    if np.any(values[:, 4] <= 0) or np.any(values[:, 14:] < 0):
        raise ValueError("Invalid reference density/composition")
    result = {"time_s": values[:, 0]}
    for name, index in (("pressure_Pa", 2), ("temperature_K", 3), ("density_kg_m3", 4),
                        ("specific_enthalpy_J_kg", 7), ("specific_internal_energy_J_kg", 8),
                        ("specific_entropy_J_kg_K", 9), ("mean_molar_mass_kg_mol", 10)):
        result[name] = values[:, index]
    # ALF=x_i/VM [mol/kg], NOT mole fractions and NOT mol/m^3.
    for j, name in enumerate(NAMES):
        result[f"c_{name}_mol_m3"] = values[:, 14 + j] * values[:, 4]
    return result


def compare(reference, csv_path):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields is None or len(set(fields)) != len(fields):
            raise ValueError("Invalid solver CSV header")
        missing = set(reference) - set(fields)
        if missing:
            raise ValueError(f"Solver CSV missing {sorted(missing)}")
        rows = [[float(row[name]) for name in reference] for row in reader]
    array = np.array(rows)
    if len(rows) < 2 or not np.isfinite(array).all() or np.any(np.diff(array[:, 0]) <= 0):
        raise ValueError("Invalid solver trajectory")
    times = reference["time_s"]
    if array[0, 0] > times[0] or array[-1, 0] < times[-1]:
        raise ValueError("Solver trajectory does not cover reference; extrapolation forbidden")
    metrics, aligned = {}, {"time_s": times.tolist()}
    for index, name in enumerate(reference):
        if name == "time_s":
            continue
        predicted = np.interp(times, array[:, 0], array[:, index])
        expected = reference[name]
        rtol, atol = TOLERANCES[name]
        error = np.abs(predicted - expected)
        scaled = error / (atol + rtol * np.abs(expected))
        worst = int(np.argmax(scaled))
        metrics[name] = dict(passed=bool(np.all(scaled <= 1)), rtol=rtol, atol=atol,
                             max_absolute_error=float(error.max()), max_tolerance_ratio=float(scaled.max()),
                             worst_time_s=float(times[worst]),
                             initial_solver=float(predicted[0]), initial_reference=float(expected[0]),
                             final_solver=float(predicted[-1]), final_reference=float(expected[-1]))
        aligned[name + "_reference"] = expected.tolist()
        aligned[name + "_solver"] = predicted.tolist()
    return dict(passed=all(v["passed"] for v in metrics.values()), rows=len(times), metrics=metrics,
                interpolation="linear solver CSV -> reference times; no extrapolation"), aligned


def run(executable, data, source, output):
    executable, data, source, output = (p.resolve() for p in (executable, data, source, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Reference output must be empty (preserve previous reports)")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(passed=False, executable_sha256=sha256(executable),
                  input_sha256={key: sha256(data / key) for key in ("species.yaml", "reactions.yaml", "initial.yaml")},
                  source_sha256={p.name: sha256(p) for p in source.iterdir() if p.is_file()})
    try:
        source_audit = audit(source, data)
        report["source_audit"] = source_audit
        if not source_audit["matches"]:
            raise ValueError("Input YAMLs do not match supplied source mechanism/initial state")
        species = load_yaml(data / "species.yaml")["species"]
        if [s["name"] for s in species] != NAMES:
            raise ValueError("Reference requires the original ordered 8 species, without N2")
        reference = read_reference(source / "r1.txt")
        initial = load_yaml(data / "initial.yaml")
        if reference["time_s"][-1] != initial["time_end_s"] or len(reference["time_s"]) != 101:
            raise ValueError("r1 time coverage/count differs from main.init NNN/DLX")
        initial["output"] = dict(csv="trajectory.csv", save_every=1)
        import yaml
        with tempfile.TemporaryDirectory(prefix="chemar_reference_") as temporary:
            work = Path(temporary)
            for key in ("species.yaml", "reactions.yaml"):
                shutil.copy2(data / key, work / key)
                shutil.copy2(data / key, output / key)
            (work / "initial.yaml").write_text(yaml.safe_dump(initial), encoding="utf-8")
            shutil.copy2(work / "initial.yaml", output / "initial.yaml")
            completed = subprocess.run([str(executable), "."], cwd=work, capture_output=True, timeout=120)
            (output / "stdout.log").write_bytes(completed.stdout)
            (output / "stderr.log").write_bytes(completed.stderr)
            report["returncode"] = completed.returncode
            if completed.returncode != 0:
                raise ValueError(f"Solver returned {completed.returncode}; see stderr.log")
            shutil.copy2(work / "trajectory.csv", output / "trajectory.csv")
        comparison, aligned = compare(reference, output / "trajectory.csv")
        report.update(comparison)
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(aligned)
            writer.writerows(zip(*aligned.values()))
    except Exception as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
    atomic_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/reference"))
    parser.add_argument("--source", type=Path, default=Path("reference/original"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.executable, args.data, args.source, args.output)
    print(json.dumps(dict(passed=report["passed"], report=str(args.output / "report.json"),
                          failed_columns=[k for k, v in report.get("metrics", {}).items() if not v["passed"]],
                          error=report.get("error")), ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

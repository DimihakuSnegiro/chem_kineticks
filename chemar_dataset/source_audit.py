"""Покомпонентная сходимость на объединении принятых временных сеток."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from .mechanism import Mechanism
from .physics import crossing, read_trajectory
from .run import atomic_json, digest, execute, load_json


METRICS = ("concentrations", "molar_sources", "heat_u", "heat_h",
           "forward_rates", "reverse_rates", "net_rates")


def signal_error(time, base_time, base, reference_time, reference):
    # Разность двух линейных интерполянтов достигает максимума в узле
    # объединённой сетки. Оба исходных ряда остаются без изменений.
    values = np.interp(time, base_time, base)
    expected = np.interp(time, reference_time, reference)
    difference = np.abs(values - expected)
    i = int(difference.argmax())
    peak = float(np.max(np.abs(reference)))
    maximum = float(difference[i])
    return {
        "absolute_error": maximum,
        "reference_peak": peak,
        "relative_to_peak": maximum / peak if peak else None,
        "time_s": float(time[i]),
        "candidate_value": float(values[i]),
        "reference_value": float(expected[i]),
    }


def compare_signals(base, reference, mechanism, ignition_rise):
    t, ref_t = base["t"], reference["t"]
    if t[0] != ref_t[0] or t[-1] != ref_t[-1]:
        raise ValueError("Траектории должны покрывать одинаковый интервал")
    time = np.union1d(t, ref_t)
    result = {}
    for name, field in zip(METRICS, ("c", "source", "q_u", "q_h", "forward", "reverse", "net")):
        a, b = base[field], reference[field]
        if field == "source":
            a, b = a / mechanism.mass, b / mechanism.mass
        if a.ndim == 1:
            result[name] = signal_error(time, t, a, ref_t, b)
            continue
        labels = mechanism.names if field in ("c", "source") else [str(r["id"]) for r in mechanism.reactions]
        result[name] = {label: signal_error(time, t, a[:, i], ref_t, b[:, i])
                        for i, label in enumerate(labels)}
    a, b = (crossing(row["t"], row["temperature"], row["temperature"][0] + ignition_rise)
            for row in (base, reference))
    result["ignition"] = {
        "candidate_s": a, "reference_s": b,
        "absolute_error_s": abs(a - b) if a is not None and b is not None else None,
        "relative_error": abs(a / b - 1) if a is not None and b is not None and b > 0 else None,
        "class_agrees": (a is None) == (b is None),
    }
    return result


@dataclass
class AuditCase:
    root: Path
    source: Path
    name: str
    rtol: float
    finer: float
    strict: float
    ignition_rise: float


def audit_case(case):
    m = Mechanism(*(yaml.safe_load((case.root / "metadata" / f"{kind}.yaml").read_bytes())
                    for kind in ("species", "reactions")))
    candidate = case.root / "convergence_candidate" / case.name
    strict = case.source / "convergence" / f"rtol-{case.strict:.0e}" / case.name
    paths = [candidate / f"rtol-{case.rtol:.0e}" / "solver.csv",
             candidate / f"rtol-{case.finer:.0e}" / "solver.csv", strict / "solver.csv"]
    hashes = [digest(path) for path in paths]
    if hashes[2] != load_json(strict / "status.json")["sha256"]:
        raise ValueError(f"Нарушена целостность эталона: {case.name}")
    output = case.root / "source_audit_cases" / f"{case.name}.json"
    fingerprint = {"inputs": hashes, "ignition_rise_K": case.ignition_rise}
    if output.is_file() and load_json(output).get("fingerprint") == fingerprint:
        return "ok"
    base = read_trajectory(paths[0], m)
    result = {}
    for label, path in zip(("same_theta_tighter", "strict_reference"), paths[1:]):
        reference = read_trajectory(path, m)
        result[label] = compare_signals(base, reference, m, case.ignition_rise)
        del reference
    atomic_json(output, dict(experiment_id=case.name, fingerprint=fingerprint, **result))
    return "ok"


def peak_by_signal(cases, dimension):
    first = cases[0][1][dimension]
    if "reference_peak" in first:
        return worst([(id_, values[dimension]) for id_, values in cases])
    return {label: worst([(id_, values[dimension][label]) for id_, values in cases]) for label in first}


def worst(rows):
    def score(row):
        metrics = row[1]
        relative = metrics["relative_to_peak"]
        return relative if relative is not None else float("inf") if metrics["absolute_error"] else 0

    id_, metrics = max(rows, key=score)
    absolute_id, absolute = max(rows, key=lambda row: row[1]["absolute_error"])
    return dict(experiment_id=id_, **metrics,
                worst_absolute_error=absolute["absolute_error"], worst_absolute_experiment_id=absolute_id)


def passing(metric, limit):
    relative = metric["relative_to_peak"]
    return relative <= limit if relative is not None else metric["absolute_error"] == 0


def find_convergence_source(recorded):
    recorded = Path(recorded)
    if (recorded / "convergence").is_dir():
        return recorded
    archived = Path(__file__).resolve().parents[1] / "archive" / "chemar_convergence" / recorded.name
    if (archived / "convergence").is_dir():
        return archived
    raise FileNotFoundError(f"Исходные расчёты сходимости не найдены: {recorded}")


def audit_sources(root, cfg, workers):
    report_path = root / "convergence_report.json"
    pilot = load_json(report_path)
    if not pilot["passed"] or pilot["method"] != "theta_candidate":
        raise ValueError("Покомпонентная проверка требует откалиброванного пилота")
    checks = cfg["convergence"]["acceptance"]
    levels = cfg["convergence"]["candidate"]
    source = find_convergence_source(pilot["source"])
    jobs = [AuditCase(root, source, row["experiment_id"], levels["rtol"],
                      levels["check_rtol"], min(cfg["convergence"]["rtol"]),
                      cfg["diagnostics"]["ignition_temperature_rise_K"]) for row in pilot["comparisons"]]
    output = root / "source_audit_cases"
    output.mkdir(exist_ok=True)
    execute(audit_case, jobs, workers)
    cases = [load_json(output / f"{job.name}.json") for job in jobs]
    conservation_path = root / "verification.parquet"
    conservation = pq.read_table(conservation_path).to_pylist()
    limits = {"concentrations": checks["scaled_species"], "molar_sources": checks["scaled_sources"],
              "heat_u": checks["scaled_heat"], "heat_h": checks["scaled_heat"],
              **{name: checks["scaled_rates"] for name in METRICS[-3:]}}
    keys = ("mass", "energy", "element_H", "element_O", "element_N", "nitrogen_source")
    summary = {
        "comparison_count": len(cases),
        "scaling": "max absolute difference / max absolute reference value, per signal and experiment",
        "units": dict(concentrations="mol/m³", molar_sources="mol/(m³·s)", heat_u="W/m³", heat_h="W/m³",
                      forward_rates="mol/(m³·s)", reverse_rates="mol/(m³·s)", net_rates="mol/(m³·s)"),
        "limits": limits,
        "convergence_report_sha256": digest(report_path),
        "verification_parquet_sha256": digest(conservation_path),
        "physical_checks": {
            "experiments": len(conservation),
            "passed": sum(row["passed"] for row in conservation),
            "maxima": {key: max(row[key + "_max"] for row in conservation) for key in keys},
        },
        "comparisons": {},
    }
    for label in ("same_theta_tighter", "strict_reference"):
        comparison = [(case["experiment_id"], case[label]) for case in cases]
        signals = {key: peak_by_signal(comparison, key) for key in METRICS}
        passes = all(passing(metric, limits[key]) for key, data in signals.items()
                     for metric in ([data] if "reference_peak" in data else data.values()))
        ignition = [(id_, values["ignition"]) for id_, values in comparison]
        categories_match = all(row["class_agrees"] for _, row in ignition)
        id_, delay = max(ignition, key=lambda row: row[1]["relative_error"] or 0)
        passes &= categories_match and (delay["relative_error"] or 0) <= checks["relative_ignition"]
        summary["comparisons"][label] = dict(
            passed=passes, signals=signals,
            ignition=dict(experiment_id=id_, all_classes_match=categories_match, **delay))
    summary["passed"] = (bool(cases) and all(row["passed"] for row in conservation)
                         and all(row["passed"] for row in summary["comparisons"].values()))
    atomic_json(root / "source_audit.json", summary)
    print(f"Покомпонентный аудит: {summary['passed']}, начальных состояний: {len(cases)}", flush=True)

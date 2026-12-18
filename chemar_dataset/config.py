"""Configuration and Latin hypercube design; no solver numerics live here."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import qmc
import yaml

PARAMETERS = ("temperature_K", "density_kg_m3", "equivalence_ratio")
SPLITS = ("train", "validation", "test")


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, (str, int, float, bool, type(None))):
            raise ValueError("YAML mapping keys must be scalars")
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def load_yaml(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            value = yaml.load(stream, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def load_config(path: Path) -> dict:
    path = path.resolve()
    cfg = load_yaml(path)
    if type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema_version")
    if cfg.get("purpose") not in ("dataset", "reference_smoke", "experimental_dataset"):
        raise ValueError("purpose must be dataset, reference_smoke or experimental_dataset")
    for key in ("initial_yaml", "species_yaml", "reactions_yaml", "solver_executable"):
        requested = cfg[key]
        if key == "solver_executable" and os.environ.get("CHEMAR_EXECUTABLE"):
            requested = os.environ["CHEMAR_EXECUTABLE"]
            if not Path(requested).is_absolute():
                raise ValueError("CHEMAR_EXECUTABLE must be an absolute path")
        candidate = (path.parent / requested).resolve()
        if key == "solver_executable" and os.name == "nt" and not candidate.suffix and not candidate.is_file():
            candidate = candidate.with_suffix(".exe")
        if not candidate.is_file():
            raise ValueError(f"File not found: {candidate}")
        cfg[key] = str(candidate)
    ranges = cfg.get("sampling", {}).get("ranges", {})
    if set(ranges) != set(PARAMETERS):
        raise ValueError(f"sampling.ranges must contain exactly {PARAMETERS}")
    for name in PARAMETERS:
        entry = ranges[name]
        if not isinstance(entry, dict) or entry.get("bounds") is None:
            raise ValueError(f"Set scientifically justified sampling.ranges.{name}.bounds and source")
        bounds = entry["bounds"]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"{name}.bounds must be [lower, upper]")
        lo, hi = [finite_number(x, name) for x in bounds]
        if lo > hi:
            raise ValueError(f"Invalid bounds for {name}")
        if not isinstance(entry.get("source"), str) or not entry["source"].strip():
            raise ValueError(f"Document the physical basis in {name}.source")
        entry["bounds"] = [lo, hi]
    for name in PARAMETERS:
        if ranges[name]["bounds"][0] <= 0:
            raise ValueError(f"{name} must be positive")
    if cfg["purpose"] == "dataset" and all(e["bounds"][0] == e["bounds"][1] for e in ranges.values()):
        raise ValueError("At least one dataset parameter must vary")
    cfg["seed"] = cfg.get("seed", 20261215)
    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int) or cfg["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    execution = cfg.setdefault("execution", {})
    execution["workers"] = positive_integer(execution.get("workers", 6), "workers")
    timeout = execution.get("timeout_s")
    if timeout is not None and finite_number(timeout, "timeout_s") <= 0:
        raise ValueError("timeout_s must be positive or null")
    execution["timeout_s"] = timeout
    export = cfg.setdefault("export", {})
    for key, default in (("csv_block_bytes", 4 * 1024**2), ("row_group_rows", 8192)):
        export[key] = positive_integer(export.get(key, default), key)
    for name, count in cfg.get("profiles", {}).items():
        positive_integer(count, f"profiles.{name}")
    splits = cfg.setdefault("split_fractions", dict(train=.8, validation=.1, test=.1))
    if set(splits) != set(SPLITS) or any(finite_number(v, "split") < 0 for v in splits.values()) or not math.isclose(sum(splits.values()), 1):
        raise ValueError("split_fractions must contain train/validation/test summing to one")
    simulation = cfg.get("simulation", {})
    if set(simulation) - {"time_end_s", "solver"}:
        raise ValueError("simulation supports time_end_s and solver overrides only")
    if "time_end_s" in simulation and finite_number(simulation["time_end_s"], "time_end_s") <= 0:
        raise ValueError("time_end_s must be positive")
    initial = load_yaml(Path(cfg["initial_yaml"]))
    if initial.get("mode") != "constant_density_energy":
        raise ValueError("Only constant_density_energy is supported")
    if finite_number(initial.get("time_end_s"), "time_end_s") <= 0:
        raise ValueError("time_end_s must be positive")
    if not isinstance(initial.get("solver"), dict):
        raise ValueError("Initial YAML must contain solver settings")
    species = load_yaml(Path(cfg["species_yaml"]))["species"]
    if not {"H2", "O2"}.issubset({s["name"] for s in species}):
        raise ValueError("The composition parameterization requires H2, O2")
    if any("N" in s["atoms"] for s in species) or "N2" in initial.get("mole_fractions", {}):
        raise ValueError("Nitrogen is not authorized; use the original eight-species mechanism")
    tmin = max(s["thermo"][0]["T_min"] for s in species)
    tmax = min(s["thermo"][-1]["T_max"] for s in species)
    lo, hi = ranges["temperature_K"]["bounds"]
    if lo < tmin or hi > tmax:
        raise ValueError(f"Initial temperatures must lie in the common thermo domain [{tmin}, {tmax}] K")
    validate_reference_gate(cfg)
    return cfg


def composition(phi: float) -> dict[str, float]:
    """phi = (x_H2 / x_O2) / 2; no diluent or nitrogen is introduced."""
    if not math.isfinite(phi) or phi <= 0:
        raise ValueError("equivalence_ratio must be finite and positive")
    values = np.array([phi / (phi + 0.5), 0.5 / (phi + 0.5)], dtype=np.float64)
    values /= values.sum(dtype=np.float64)
    return dict(zip(("H2", "O2"), map(float, values)))


def validate_reference_gate(cfg):
    """Compatibility name: validate C++ inputs only; no Fortran/r1 dependency."""
    from .storage import sha256
    if cfg.get("verification", {}).get("baseline", "cpp_solver") != "cpp_solver":
        raise ValueError("The accepted modeling baseline is cpp_solver")
    species = load_yaml(Path(cfg["species_yaml"]))["species"]
    names = [s["name"] for s in species]
    if names != ["H2", "OH", "H2O", "O2", "H2O2", "HO2", "H", "O"]:
        raise ValueError("Expected the ordered eight-species C++ mechanism without nitrogen")
    if len(load_yaml(Path(cfg["reactions_yaml"]))["reactions"]) != 19:
        raise ValueError("Expected 19 reactions")
    for name, expected in cfg.get("mechanism_sha256", {}).items():
        if name not in ("species_yaml", "reactions_yaml") or sha256(Path(cfg[name])) != expected:
            raise ValueError(f"C++ input checksum mismatch: {name}")


def split_labels(count: int, seed: int, fractions=None) -> np.ndarray:
    """Largest-remainder rounding; separate RNG from the LHS design."""
    fractions = fractions or dict(train=.8, validation=.1, test=.1)
    quotas = np.array([fractions[name] for name in SPLITS]) * count
    sizes = np.floor(quotas).astype(int)
    order = np.argsort(-(quotas - sizes), kind="stable")
    sizes[order[:count - int(sizes.sum())]] += 1
    labels = np.repeat(SPLITS, sizes)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    return labels[rng.permutation(count)]


def design(cfg: dict, count: int) -> list[dict]:
    positive_integer(count, "experiments")
    if cfg.get("explicit_design") is not None:
        if len(cfg["explicit_design"]) != count:
            raise ValueError("explicit_design length differs from count")
        return copy.deepcopy(cfg["explicit_design"])
    seed = cfg["seed"]
    # Keep the design dimension and parameter order explicit and recorded.
    unit = qmc.LatinHypercube(d=len(PARAMETERS), seed=seed).random(n=count)
    ranges = cfg["sampling"]["ranges"]
    lower = np.array([ranges[name]["bounds"][0] for name in PARAMETERS])
    upper = np.array([ranges[name]["bounds"][1] for name in PARAMETERS])
    samples = lower + (upper - lower) * unit  # also permits fixed smoke conditions
    labels = split_labels(count, seed, cfg.get("split_fractions"))
    records = []
    for index, row in enumerate(samples):
        parameters = dict(zip(PARAMETERS, map(float, row)))
        records.append({
            "experiment_id": index, "split": str(labels[index]),
            "parameters": parameters,
            "mole_fractions": composition(row[2]),
        })
    if cfg.get("include_control", False):
        template = load_yaml(Path(cfg["initial_yaml"]))
        q = template["mole_fractions"]
        records.append(dict(experiment_id=count, split="control", kind="main_init_control",
                            parameters=dict(temperature_K=template["temperature_K"], density_kg_m3=template["density_kg_m3"],
                                            equivalence_ratio=q["H2"] / q["O2"] / 2),
                            mole_fractions={k: v / sum(q.values()) for k, v in q.items()}))
    return records


def effective_initial(cfg):
    initial = copy.deepcopy(load_yaml(Path(cfg["initial_yaml"])))
    changes = cfg.get("simulation", {})
    if "time_end_s" in changes:
        initial["time_end_s"] = changes["time_end_s"]
    for key, value in changes.get("solver", {}).items():
        if key not in initial["solver"]:
            raise ValueError(f"Unknown solver override: {key}")
        initial["solver"][key] = value
    return initial


def initial_for_run(template: dict, experiment: dict) -> dict:
    initial = copy.deepcopy(template)
    for key in PARAMETERS[:2]:
        initial[key] = experiment["parameters"][key]
    initial["mole_fractions"] = experiment["mole_fractions"]
    # Output cadence only: integration settings are copied without modification.
    initial["output"] = {**initial.get("output", {}), "csv": "trajectory.csv", "save_every": 1}
    return initial

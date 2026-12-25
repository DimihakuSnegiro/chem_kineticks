"""CLI пайплайна эталонной детальной кинетики."""

import argparse
from collections import Counter
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess

import yaml

from .design import configuration, convergence_states, design
from .mechanism import Mechanism, load_mechanism
from .run import Job, atomic_json, convergence_job, digest, execute, load_json


def prepare(config_path, root):
    cfg = configuration(config_path)
    source = config_path.parent.parent
    original = yaml.safe_load(config_path.read_bytes())
    manifest = dict(version=cfg["version"], configuration=original,
                    solver_commit=subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"],
                                                          text=True).strip(),
                    solver_sources={str(path.relative_to(source)): digest(path)
                                    for path in sorted((source / "src").glob("*")) if path.is_file()},
                    input_sha256={key: digest(Path(value)) for key, value in cfg["inputs"].items()},
                    software={name: version(name) for name in ("numpy", "scipy", "pyarrow", "PyYAML")},
                    python=platform.python_version())
    records = design(cfg)
    manifest["planned_counts"] = dict(Counter(row["split"] for row in records))
    manifest["pilot_count"] = cfg["sampling"]["sizes"]["pilot"]
    manifest["model"] = {
        "reactor": "constant_density_energy",
        "kinetics": "buferk.h2, исходные направления, A и n; activation_temperature_K = E/8.3144",
        "thermodynamics": "Неизменённая data/species.yaml для всех веществ",
        "third_body": "Правило FIMBR: sum(c_i) для всех веществ, включая N2; индивидуальных эффективностей нет",
        "reverse": "thermodynamic",
        "equilibrium": "UV, идеальный газ, те же термоданные",
        "storage": "float64, Parquet Zstandard, SI в именах столбцов",
    }
    metadata = root / "metadata"
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = load_json(manifest_path)
        for key, value in manifest.items():
            if previous.get(key) != value:
                raise ValueError(f"Существующий запуск отличается по {key}; используйте новый каталог")
        for name, checksum in previous["converted_sha256"].items():
            if digest(metadata / name) != checksum:
                raise ValueError(f"Нарушена целостность метаданных: {name}")
    else:
        metadata.mkdir(parents=True, exist_ok=True)
        species, reactions = load_mechanism(cfg["inputs"])
        mechanism = Mechanism(species, reactions)
        shutil.copyfile(cfg["inputs"]["species"], metadata / "species.yaml")
        (metadata / "reactions.yaml").write_text(yaml.safe_dump(reactions, sort_keys=False), encoding="utf-8")
        for role in ("legacy_species", "legacy_reactions", "initial_template"):
            target = metadata / (role + Path(cfg["inputs"][role]).suffix)
            shutil.copyfile(cfg["inputs"][role], target)
        shutil.copyfile(config_path, metadata / "configuration.yaml")
        atomic_json(metadata / "plan.json", records)
        atomic_json(metadata / "thermo_audit.json", mechanism.thermo_audit())
        atomic_json(metadata / "stoichiometry.json",
                    dict(species=mechanism.names, elements=list("HON"),
                         reaction_ids=[r["id"] for r in mechanism.reactions],
                         atom_matrix=mechanism.atoms.tolist(), stoichiometric_matrix=mechanism.nu.tolist()))
        manifest["species_order"] = mechanism.names
        manifest["reaction_order"] = [r["id"] for r in mechanism.reactions]
        manifest["converted_sha256"] = {path.name: digest(path) for path in metadata.iterdir() if path.is_file()}
        atomic_json(manifest_path, manifest)
    cfg["initial"] = yaml.safe_load(Path(cfg["inputs"]["initial_template"]).read_bytes())
    detailed = load_json(manifest_path)
    if "units" not in detailed:
        detailed["units"] = dict(time="s", temperature="K", density="kg/m³", pressure="Pa",
                                 concentration="mol/m³", composition="1",
                                 mass_source="kg/(m³·s)", reaction_rate="mol/(m³·s)",
                                 heat_release="W/m³", cp_cv="J/(kg·K)", specific_energy="J/kg",
                                 temperature_rate="K/s", mass_fraction_rate="1/s", molar_mass="kg/mol")
        atomic_json(manifest_path, detailed)
    return cfg, records


def convergence(root, cfg, records, workers):
    settings = cfg["integration"]
    options = settings["solver"]
    ratio = options["absolute_tolerance_mol_m3"] / options["relative_tolerance"]
    jobs = []
    for rtol in cfg["convergence"]["rtol"]:
        for state in convergence_states(cfg, records):
            case = root / "convergence" / f"rtol-{rtol:.0e}" / state["experiment_id"]
            jobs.append(Job(case, root / "metadata", cfg["initial"], state, cfg["inputs"]["solver"],
                            cfg["execution"]["timeout_s"], {**options, "relative_tolerance": rtol,
                            "absolute_tolerance_mol_m3": rtol*ratio}, [settings["time_end_s"]]))
    execute(convergence_job, jobs, workers)


def equivalent_convergence(root, other):
    if root == other:
        return None
    a, b = (load_json(path / "manifest.json") for path in (root, other))
    for key in ("sampling", "integration", "convergence"):
        left = {k: v for k, v in a["configuration"][key].items() if k != "candidate"}
        right = {k: v for k, v in b["configuration"][key].items() if k != "candidate"}
        if left != right:
            raise ValueError(f"Несовместимая конфигурация исследования сходимости: {key}")
    for key in ("legacy_reactions", "initial_template", "solver"):
        if a["input_sha256"][key] != b["input_sha256"][key]:
            raise ValueError(f"Несовместимые входы исследования сходимости: {key}")
    if a["solver_sources"] != b["solver_sources"]:
        raise ValueError("Исследование сходимости рассчитано другой версией исходников")
    first, second = (yaml.safe_load((path / "metadata" / "species.yaml").read_bytes())
                     for path in (root, other))
    for data in (first, second):
        for species in data["species"]:
            for interval in species["thermo"]:
                # b[0] не читается ни в одной формуле thermo() решателя.
                interval["coefficients"][0] = 0.0
    if first != second:
        raise ValueError("Термоданные в исследовании сходимости не эквивалентны")
    return other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "convergence", "check-convergence", "calibrate", "pilot", "audit-sources",
                                            "controls", "full", "report"))
    parser.add_argument("--config", type=Path, default=Path("configs/hydrogen_oxygen_nitrogen.yaml"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--convergence-from", type=Path,
                        help="Проверить ранее рассчитанное исследование с эквивалентными входами")
    parser.add_argument("--confirm-full", action="store_true")
    args = parser.parse_args()
    if args.command == "full" and not args.confirm_full:
        parser.error("Полная серия требует отдельного подтверждения --confirm-full")
    root = args.root.resolve()
    # Prevent a BLAS or Arrow pool in each simulation worker from multiplying CPU contention.
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from .publish import publication_lock
    root.mkdir(parents=True, exist_ok=True)
    with publication_lock(root, ".metadata.lock"):
        cfg, records = prepare(args.config.resolve(), root)
    workers = args.workers if args.workers is not None else cfg["execution"]["workers"]
    if args.command == "convergence":
        with publication_lock(root):
            convergence(root, cfg, records, workers)
    elif args.command == "check-convergence":
        from .report import assess_convergence
        other = equivalent_convergence(root, args.convergence_from.resolve()) if args.convergence_from else None
        with publication_lock(root):
            result = assess_convergence(root, cfg, records, other)
        print({key: result[key] for key in ("complete", "passed", "selected_rtol", "failed_runs")})
    elif args.command == "calibrate":
        if not args.convergence_from:
            parser.error("Калибровка требует исходную таблицу сходимости --convergence-from")
        from .candidate import calibrate
        other = equivalent_convergence(root, args.convergence_from.resolve()) or root
        with publication_lock(root):
            calibrate(root, cfg, records, other, args.workers)
    elif args.command == "audit-sources":
        from .source_audit import audit_sources
        with publication_lock(root):
            audit_sources(root, cfg, args.workers or cfg["convergence"]["candidate"]["workers"])
    elif args.command != "plan":
        from .publish import run_stage
        run_stage(args.command, root, cfg, records, workers)
    else:
        print(dict(Counter(row["split"] for row in records)))


if __name__ == "__main__":
    main()

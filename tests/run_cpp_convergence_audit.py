"""Controlled reruns through the existing generator; C++ is the only solver.

This driver does not modify any original campaign or scientific inputs.
"""
import argparse
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chemar_dataset.config import load_config
from chemar_dataset.pipeline import generate, read_plan
from chemar_dataset.storage import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "datasets/raw/dataset_pilot_42"
PILOT_PLAN = ROOT / "datasets/splits/dataset_pilot_42/plan.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=PILOT)
    parser.add_argument("--plan", type=Path, help="Override the source campaign's split file")
    parser.add_argument("--output", type=Path, default=ROOT / "output/dataset_convergence_audit")
    parser.add_argument("--suite", choices=["ladder", "nonlinear", "step", "strict_cap"], default="ladder")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/dataset_pilot.yaml")
    cfg.update(include_control=False)
    ids = [100, 39, 72, 57, 29]
    plan_path = args.plan or (PILOT_PLAN if args.source.resolve() == PILOT else None)
    experiments = {e["experiment_id"]: e for e in read_plan(args.source, plan_path=plan_path)}
    cfg["explicit_design"] = [experiments[i] for i in ids]
    cfg["execution"].update(workers=5, timeout_s=120)
    if args.suite == "ladder":
        cases = [(f"rtol_{r:g}_nl_0.001", dict(relative_tolerance=r,
                    absolute_tolerance_mol_m3=r*1e-5, nonlinear_tolerance=1e-3)) for r in (1e-6, 1e-7, 1e-8, 1e-9)]
    elif args.suite == "nonlinear":
        cfg["explicit_design"] = [experiments[39], experiments[100]]
        cfg["execution"]["workers"] = 2
        cases = [(f"rtol_1e-8_nl_{n:g}", dict(relative_tolerance=1e-8,
                     absolute_tolerance_mol_m3=1e-13, nonlinear_tolerance=n)) for n in (1e-4, 1e-5)]
    elif args.suite == "strict_cap":
        cfg["explicit_design"] = [experiments[39], experiments[100]]
        cfg["execution"]["workers"] = 2
        cases = [("rtol_1e-8_nl_0.001_cap_1e-7", dict(relative_tolerance=1e-8,
                    absolute_tolerance_mol_m3=1e-13, nonlinear_tolerance=1e-3, max_step_s=1e-7))]
    else:
        cfg["explicit_design"] = [experiments[39], experiments[100]]
        cfg["execution"]["workers"] = 2
        cases = [(f"rtol_1e-7_maxstep_{h:g}", dict(relative_tolerance=1e-7,
                    absolute_tolerance_mol_m3=1e-12, nonlinear_tolerance=1e-3, max_step_s=h)) for h in (1e-6, 1e-7)]
    hashes = {str(p): sha256(p) for p in [Path(cfg["solver_executable"]),
              *(ROOT / "src").glob("*"), *(ROOT / "include").glob("*"),
              *(ROOT / "data/reference").glob("*.yaml")] if p.is_file()}
    reports = []
    for label, settings in cases:
        candidate = copy.deepcopy(cfg)
        candidate["simulation"] = dict(time_end_s=.001, solver={"max_step_s": 1e-6, **settings})
        root = args.output / args.suite / label
        result, code = generate(root, candidate, len(candidate["explicit_design"]),
                                resume=(root/"manifest.json").exists(), progress=True)
        reports.append(dict(case=label, settings=settings, summary=result, exit_code=code))
        atomic_json(args.output / f"{args.suite}_runs.json", dict(runs=reports, immutable_sha256=hashes))
    assert all(sha256(Path(p)) == digest for p, digest in hashes.items())


if __name__ == "__main__":
    main()

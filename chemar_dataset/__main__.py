from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, positive_integer
from .pipeline import generate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate independent CHEMAR trajectories with Latin hypercube initial conditions.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/dataset.yaml")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated campaign directory")
    parser.add_argument("--profile", default="trial", help="Experiment count profile from YAML (default: trial)")
    parser.add_argument("--experiments", type=int, help="Override profile count")
    parser.add_argument("--workers", type=int, help="Independent processes; default 6 in supplied configs")
    parser.add_argument("--seed", type=int, help="Nonnegative random seed")
    parser.add_argument("--timeout", type=float, help="Per-solver wall time limit in seconds")
    parser.add_argument("--resume", action="store_true", help="Verify campaign identity and continue interrupted jobs")
    parser.add_argument("--retry-failed", action="store_true", help="Also retry failed simulations; requires --resume")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-export", action="store_true", help="Keep raw CSV and metadata only")
    mode.add_argument("--export-only", action="store_true", help="With --resume, export existing successes without starting solver")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--finalize", action="store_true", help="Publish consolidated Parquet, physical checks, convergence, plots and executed notebook")
    args = parser.parse_args(argv)
    if (args.retry_failed or args.export_only) and not args.resume:
        parser.error("--retry-failed and --export-only require --resume")
    try:
        cfg = load_config(args.config)
        if args.workers is not None:
            cfg["execution"]["workers"] = positive_integer(args.workers, "workers")
        if args.seed is not None:
            if args.seed < 0:
                raise ValueError("seed must be nonnegative")
            cfg["seed"] = args.seed
        if args.timeout is not None:
            import math
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError("timeout must be finite and positive")
            cfg["execution"]["timeout_s"] = args.timeout
        count = args.experiments if args.experiments is not None else cfg.get("profiles", {}).get(args.profile)
        positive_integer(count, "experiments (select an existing --profile or set --experiments)")
        summary, exit_code = generate(
            args.output, cfg, count, resume=args.resume, retry_failed=args.retry_failed,
            do_export=not args.no_export, export_only=args.export_only, progress=not args.no_progress,
        )
        if args.finalize and exit_code != 130:
            if args.no_export:
                raise ValueError("--finalize requires Parquet export")
            from .analysis import finalize
            validation = finalize(args.output, cfg)
            summary["validation"] = {k: validation[k] for k in ("physical_checks_passed", "temporal_resolution_passed", "stationary_tail_all")}
            summary["validation"]["convergence_passed"] = (validation.get("convergence") or {}).get("passed")
            if not validation["physical_checks_passed"]:
                exit_code = 1
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

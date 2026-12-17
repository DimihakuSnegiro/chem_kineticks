"""CTest regression entry point. A known mismatch is a FAILURE, never an xfail."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chemar_dataset.reference import run

parser = argparse.ArgumentParser()
parser.add_argument("--executable", type=Path, required=True)
parser.add_argument("--output-root", type=Path, required=True)
args = parser.parse_args()
args.output_root.mkdir(parents=True, exist_ok=True)
output = Path(tempfile.mkdtemp(prefix="r1_", dir=args.output_root))
report = run(args.executable, ROOT / "data/reference", ROOT / "reference/original", output)
print(f"Reference report: {output / 'report.json'}")
if report.get("error"):
    print(report["error"])
for name, metric in report.get("metrics", {}).items():
    print(f"{'PASS' if metric['passed'] else 'FAIL'} {name}: max abs={metric['max_absolute_error']:.9g}, "
          f"error/tolerance={metric['max_tolerance_ratio']:.9g}, t={metric['worst_time_s']:.9g}")
sys.exit(0 if report["passed"] else 1)

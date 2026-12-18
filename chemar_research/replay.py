"""Run the frozen worst-case diagnostic using a disposable, ordinary workspace."""

import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .archive import connect
from .paths import DATABASE, ROOT, archive_path


def worst_boundary() -> dict:
    """Replay the stored diagnostic without running the solver or fitting."""
    blind = "dataset_chemar_blind_v1"
    bundle = ROOT / "models/archive" / blind / "frozen_ml_m21.zip"
    with connect() as db:
        (case_id,) = db.execute(
            "SELECT experiment_id FROM blind_case_errors WHERE cohort='boundary' "
            "ORDER BY front_T_K_mae DESC, experiment_id ASC LIMIT 1"
        ).fetchone()
    with TemporaryDirectory(prefix="chemar-frozen-") as folder, ZipFile(bundle) as frozen:
        work = Path(folder)

        def destination(name: str) -> Path:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
                raise ValueError(f"Invalid frozen archive member: {name}")
            path = work.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            return path

        protocol = json.loads(frozen.read("freeze.json"))
        for name in protocol["files"]:
            with frozen.open(name) as source, destination(name).open("wb") as target:
                shutil.copyfileobj(source, target)
        for module in (ROOT / "chemar_research/frozen").glob("*/*.py"):
            target = destination(f"scripts/{module.name}")
            if not target.exists():
                shutil.copyfile(module, target)
        for name in (
            "output/dataset_chemar_arrhenius_v1/coefficients.json",
            "output/dataset_chemar_m21_v1/selection.json",
            *(f"output/{blind}/{filename}" for filename in (
                "freeze.json", "plan.json", "preregistered.json", "predictions.joblib",
                f"reference_profiles/{case_id:04}.npz",
            )),
        ):
            shutil.copyfile(archive_path(name), destination(name))
        shutil.copyfile(bundle, destination(f"output/{blind}/frozen_ml_m21.zip"))
        shutil.copyfile(DATABASE, destination("notebooks/chemar_results.sqlite"))
        program = (
            "import json, sys; sys.path.insert(0, 'scripts'); "
            "from chemar_blind_case_audit import audit_worst; "
            "print(json.dumps(audit_worst()[1], ensure_ascii=True))"
        )
        process = subprocess.run([sys.executable, "-c", program], cwd=work, check=True,
                                 capture_output=True, text=True, encoding="utf-8")
        return json.loads(process.stdout)

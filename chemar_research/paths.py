"""Canonical locations and translation of names recorded in scientific archives."""

from functools import lru_cache
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "datasets/processed/chemar_results.sqlite"


@lru_cache(maxsize=1)
def _relocations() -> dict[str, str]:
    entries = json.loads((ROOT / "docs/layout_aliases.json").read_text(encoding="utf-8"))
    return {entry["alias"]: entry["canonical"] for entry in entries}


def archive_path(name: str | PurePosixPath) -> Path:
    """Resolve a recorded repository-relative name, including nested relocations."""
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"Expected a repository-relative archive path: {name}")
    relocations = _relocations()
    while True:
        for parent in (path, *path.parents):
            target = relocations.get(parent.as_posix())
            if target:
                path = PurePosixPath(target) / path.relative_to(parent)
                break
        else:
            return ROOT.joinpath(*path.parts)

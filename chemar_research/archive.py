"""Read the canonical SQLite catalogue and verify the migration checkpoint."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import sqlite3
from typing import TYPE_CHECKING, Iterator
from zlib import decompress

from .paths import DATABASE, ROOT, archive_path

if TYPE_CHECKING:
    import pandas as pd


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open the published results without permitting database writes."""
    connection = sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        yield connection
    finally:
        connection.close()


def table(name: str) -> pd.DataFrame:
    """Read a named results table from the central catalogue."""
    import pandas as pd

    with connect() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
            raise KeyError(name)
        quoted = name.replace('"', '""')
        return pd.read_sql_query(f'SELECT * FROM "{quoted}"', db)


def trajectory(dataset: str, experiment_id: int) -> pd.DataFrame:
    """Return time (s), temperature (K), pressure (Pa), and concentrations (mol/m³)."""
    import numpy as np
    import pandas as pd

    with connect() as db:
        item = db.execute('SELECT data FROM trajectories WHERE dataset=? AND experiment_id=?',
                          (dataset, experiment_id)).fetchone()
        if item is None:
            raise KeyError((dataset, experiment_id))
        (columns,) = db.execute("SELECT json FROM documents WHERE name='trajectory_columns'").fetchone()
    values = np.load(BytesIO(decompress(item[0])), allow_pickle=False)
    return pd.DataFrame(values, columns=json.loads(columns))


def verify_checkpoint() -> list[str]:
    """Return paths whose bytes differ from the pre-migration snapshot."""
    snapshot = json.loads((ROOT / 'docs/reorganization_checkpoint.json').read_text(encoding='utf-8'))
    changed = []
    for path, expected in snapshot['paths_sha256'].items():
        file = archive_path(path)
        if not file.is_file():
            changed.append(path)
            continue
        digest = sha256()
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            changed.append(path)
    return changed

"""Construct and compare the experimental continuous CHEMAR thermodynamic table."""

from copy import deepcopy
from decimal import Decimal, localcontext
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from chemar_dataset.config import composition, load_yaml

from .archive import table
from .paths import ROOT

REFERENCE = ROOT / "data/reference"
CONTINUOUS = ROOT / "data/thermo_continuous/species.yaml"
R = 8.3144


def branch_values(interval: dict, temperature: float) -> tuple[Decimal, Decimal]:
    """Evaluate h [J/mol] and s [J/(mol K)] on an explicit branch at T [K]."""
    with localcontext() as ctx:
        ctx.prec = 45
        b = [Decimal(str(value)) for value in interval["coefficients"]]
        x = Decimal(str(temperature)) / 10000
        h = b[2] - b[3] - 10000 * b[7] + 10000 * (
            b[5] * x - 2 * b[6] / x + b[8] * x**2 + 2 * b[9] * x**3 + 3 * b[10] * x**4
        )
        s = b[4] + b[5] + b[5] * x.ln() - b[6] / x**2 + 2 * b[8] * x + 3 * b[9] * x**2 + 4 * b[10] * x**3
        return h, s


def continuous_table(source: dict) -> dict:
    """Match h and s from the lower branch using integration constants b4 and b7."""
    candidate = deepcopy(source)
    with localcontext() as ctx:
        ctx.prec = 45
        for species in candidate["species"]:
            branches = species["thermo"]
            for left, right in zip(branches, branches[1:]):
                join = right["T_min"]
                h_left, s_left = branch_values(left, join)
                h_right, s_right = branch_values(right, join)
                b = right["coefficients"]
                b[4] = float(Decimal(str(b[4])) + s_left - s_right)
                b[7] = float(Decimal(str(b[7])) + (h_right - h_left) / 10000)
    return candidate


def continuity_audit(source: dict, candidate: dict) -> tuple[pd.DataFrame, float]:
    """Return join jumps and the minimum species cv over the common domain."""
    assert candidate == continuous_table(source)
    rows = []
    minimum_cv = np.inf
    lo = max(s["thermo"][0]["T_min"] for s in candidate["species"])
    hi = min(s["thermo"][-1]["T_max"] for s in candidate["species"])
    for old, new in zip(source["species"], candidate["species"], strict=True):
        for index, (before, after) in enumerate(zip(old["thermo"], new["thermo"], strict=True)):
            a, z = max(lo, after["T_min"]) / 10000, min(hi, after["T_max"]) / 10000
            if a <= z:
                b = after["coefficients"]
                roots = np.roots([36*b[10], 12*b[9], 2*b[8], 0, 0, -4*b[6]])
                x = np.array([a, z, *(r.real for r in roots if abs(r.imag) < 1e-10 and a < r.real < z)])
                cv = b[5] + 2*b[6]/x**2 + 2*b[8]*x + 6*b[9]*x**2 + 12*b[10]*x**3 - R
                minimum_cv = min(minimum_cv, cv.min())
            if index:
                join = after["T_min"]
                row = {"species": old["name"], "join_K": join}
                for label, species in (("original", old), ("continuous", new)):
                    h0, s0 = branch_values(species["thermo"][index - 1], join)
                    h1, s1 = branch_values(species["thermo"][index], join)
                    row[f"dh_{label}_J_mol"] = float(h1 - h0)
                    row[f"ds_{label}_J_mol_K"] = float(s1 - s0)
                rows.append(row)
    return pd.DataFrame(rows), float(minimum_cv)


def control_states() -> list[tuple[str, dict]]:
    """Use the reference case and temperature extremes of the 12 fixed D4 states."""
    template = load_yaml(REFERENCE / "initial.yaml")
    chosen = table("initial_states").query("dataset == 'D4' and selected_12 == 1")
    assert len(chosen) == 12
    chosen = chosen.sort_values(["temperature_K", "experiment_id"])
    experiments = [("reference_1100", template)]
    for row in (chosen.iloc[0], chosen.iloc[-1]):
        initial = deepcopy(template)
        initial.update(temperature_K=float(row.temperature_K), density_kg_m3=float(row.density_kg_m3),
                       mole_fractions=composition(float(row.equivalence_ratio)))
        experiments.append((f"D4_{int(row.experiment_id)}", initial))
    return experiments


def run_case(initial: dict, thermo: Path, solver: Path, probe: Path | None = None) -> pd.DataFrame:
    """Run one isolated comparison case or call the native inversion-only probe."""
    with TemporaryDirectory(prefix="chemar-thermo-") as folder:
        work = Path(folder)
        shutil.copyfile(thermo, work / "species.yaml")
        shutil.copyfile(REFERENCE / "reactions.yaml", work / "reactions.yaml")
        with (work / "initial.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(initial, stream, sort_keys=False)
        binary = solver if probe is None else probe
        result = subprocess.run([str(binary.resolve()), "."], cwd=work, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=150)
        if result.returncode:
            raise RuntimeError(f"{binary.name} failed ({result.returncode}): {result.stderr}")
        if probe is not None:
            from io import StringIO

            return pd.read_csv(StringIO(result.stdout))
        return pd.read_csv(work / initial["output"]["csv"])

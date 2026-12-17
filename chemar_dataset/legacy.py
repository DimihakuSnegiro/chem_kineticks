"""Strict adapter for the supplied CHEMAR files, not a general CHEMKIN reader.

Only the observed 8-species H/O variant is supported. See docs/REFERENCE_AUDIT.md
for the discrepancy between its thermo records and the supplied Fortran READ.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from decimal import Decimal
import json
from pathlib import Path
import shlex

import numpy as np
import yaml

from .config import load_yaml
from .storage import atomic_json, sha256

R = 8.3144
NAMES = ["H2", "OH", "H2O", "O2", "H2O2", "HO2", "H", "O"]


def number(token):
    value = float(token.replace("D", "E").replace("d", "e"))
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite legacy value: {token}")
    return value


def record(line, count):
    values = line.split()
    if len(values) != count:
        raise ValueError(f"Expected {count} fields, got {len(values)}: {line}")
    return [number(v) for v in values]


def read_species(path):
    lines = iter(path.read_text(encoding="utf-8-sig").splitlines())
    if next(lines).split() != ["8", "2"]:
        raise ValueError("Only supplied bufermm variant (8 species, 2 elements) is supported")
    entries = []
    for expected in NAMES:
        fields = shlex.split(next(lines))
        if len(fields) != 3 or fields[1].strip() != expected:
            raise ValueError(f"Unexpected species header/order: {fields}")
        atoms = record(next(lines), 2)
        if any(v < 0 or int(v) != v for v in atoms):
            raise ValueError("Invalid H/O atom counts")
        header = record(next(lines), 3)
        count = int(next(lines).strip())
        if count not in (1, 2):
            raise ValueError("Unsupported thermo interval count")
        intervals = []
        for _ in range(count):
            values = record(next(lines), 10)
            if not 0 < values[8] < values[9]:
                raise ValueError("Invalid thermo bounds")
            # b[0] has no counterpart and is unused by the C++ evaluator.
            intervals.append(dict(T_min=values[8], T_max=values[9],
                                  coefficients=[0.0, *header, *values[:8]]))
        entries.append(dict(name=expected, legacy_id=int(fields[0]),
                            molar_mass_kg_mol=number(fields[2]) * 1e-3,
                            atoms={a: int(v) for a, v in zip(("H", "O"), atoms) if v},
                            thermo=intervals))
    if any(line.strip() for line in lines):
        raise ValueError("Unexpected trailing thermo records")
    return dict(model="Glushko_Gurvich", species=entries)


def read_reactions(path, species):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if int(lines[0].split()[0]) != 19 or len(lines[1:]) != 19:
        raise ValueError("Expected exactly 19 reaction records")
    index = {s["legacy_id"]: s["name"] for s in species["species"]}
    entries = []
    for j, line in enumerate(lines[1:], 1):
        fields = line.split("<", 1)[0].split()
        if len(fields) != 13:
            raise ValueError(f"Reaction {j}: expected 8 integer fields and 5 numeric fields")
        kind, flag, *slots = map(int, fields[:8])
        if kind not in (4, 7, 8) or flag != 0:
            raise ValueError(f"Unsupported reaction type/flag {kind}/{flag}")
        left, right = slots[:3], slots[3:]
        body = -1 in slots
        if body and (left.count(-1) != 1 or right.count(-1) != 1):
            raise ValueError("Unbalanced third body")
        def side(values):
            return dict(Counter(index[v] for v in values if v not in (0, -1)))
        a, n, e, t1, t2 = map(number, fields[8:])
        item = dict(id=j, legacy_type=kind, reactants=side(left), products=side(right),
                    reversible=True, forward=dict(A=a, n=n, activation_temperature_K=e / R),
                    legacy_activation_energy_J_mol=e,
                    legacy_trailing_values=[t1, t2])
        if body:
            item["third_body"] = dict(default_efficiency=1.0, efficiencies={})
        entries.append(item)
    return dict(units="SI_mol_m_s_K", source_file="buferk.h2", reactions=entries)


def read_initial(path, species, template):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if lines[0].strip() != "0":
        raise ValueError("Only fresh legacy calculations (INIW=0) supported")
    fields = shlex.split(lines[4])
    if len(fields) != 7 or int(fields[3]) != 3:
        raise ValueError("Expected UU,P,T,IPR,output,NNN,DLX with IPR=3")
    if lines[5].split() != NAMES:
        raise ValueError("main.init species order differs from bufermm")
    q = np.array(record(lines[6], 8))
    if np.any(q < 0) or q.sum() <= 0:
        raise ValueError("Invalid initial composition")
    x = q / q.sum()
    masses = np.array([s["molar_mass_kg_mol"] for s in species["species"]])
    p, t = number(fields[1]), number(fields[2])
    count, interval = int(fields[5]), number(fields[6])
    if min(p, t, count, interval) <= 0:
        raise ValueError("Invalid initial P,T or output schedule")
    result = copy.deepcopy(template)
    result.update(mode="constant_density_energy", temperature_K=t,
                  density_kg_m3=p * float(x @ masses) / (R * t),
                  mole_fractions=dict(zip(NAMES, map(float, x))),
                  time_end_s=float(count * Decimal(fields[6].replace("D", "E").replace("d", "e"))),
                  reverse_rates="thermodynamic")
    result["output"] = dict(csv="trajectory.csv", save_every=1)
    return result


def documents(source, template):
    species = read_species(source / "bufermm.h2")
    return dict(species=species, reactions=read_reactions(source / "buferk.h2", species),
                initial=read_initial(source / "main.init", species, template))


def audit(source, data):
    original = documents(source, load_yaml(data / "initial.yaml"))
    current = {key: load_yaml(data / f"{key}.yaml") for key in original}
    differences = []
    a = original["species"]["species"]
    b = current["species"]["species"]
    if [s["name"] for s in a] != [s["name"] for s in b]:
        differences.append(dict(field="species_order", expected=[s["name"] for s in a], actual=[s["name"] for s in b]))
    for expected in a:
        found = next((s for s in b if s["name"] == expected["name"]), None)
        if found is None:
            differences.append(dict(field=f"species.{expected['name']}", error="missing"))
            continue
        for key in ("legacy_id", "atoms", "molar_mass_kg_mol"):
            if found.get(key) != expected[key]:
                differences.append(dict(field=f"{expected['name']}.{key}", expected=expected[key], actual=found.get(key)))
        # Exact supplied decimals; skip only b[0], absent from this file and unused.
        exp = [(p["T_min"], p["T_max"], p["coefficients"][1:]) for p in expected["thermo"]]
        got = [(p["T_min"], p["T_max"], p["coefficients"][1:]) for p in found["thermo"]]
        if exp != got:
            differences.append(dict(field=f"{expected['name']}.thermo", expected=exp, actual=got))
    ra, rb = original["reactions"]["reactions"], current["reactions"]["reactions"]
    if len(ra) != len(rb):
        differences.append(dict(field="reaction_count", expected=len(ra), actual=len(rb)))
    if current["reactions"].get("units") != original["reactions"]["units"]:
        differences.append(dict(field="reaction_units", error="not SI_mol_m_s_K"))
    for j, (expected, found) in enumerate(zip(ra, rb), 1):
        for key in ("reactants", "products", "reversible", "forward", "third_body"):
            if found.get(key) != expected.get(key):
                differences.append(dict(field=f"reaction.{j}.{key}", expected=expected.get(key), actual=found.get(key)))
    for key in ("mode", "temperature_K", "density_kg_m3", "mole_fractions", "time_end_s", "reverse_rates"):
        if current["initial"].get(key) != original["initial"][key]:
            differences.append(dict(field=f"initial.{key}", expected=original["initial"][key], actual=current["initial"].get(key)))
    return dict(matches=not differences, differences=differences,
                source_sha256={p.name: sha256(p) for p in sorted(source.iterdir()) if p.is_file()},
                yaml_sha256={p.name: sha256(p) for p in sorted(data.glob("*.yaml"))},
                interpretation="10-field thermo records; opaque eighth interval value retained, unused by C++",
                ambiguities=["Fortran VVODD reads 9 values from 10-field thermo rows; last temperature is discarded",
                             "Last two reaction fields are not read by VVODR; their meaning is not established",
                             "b[0] absent and unused; purpose of eighth interval value unresolved; retained but unused by C++",
                             "NNN/DLX define output times, not the internal integration step"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reference/original"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("output/reference_audit.json"))
    parser.add_argument("--convert-to", type=Path)
    args = parser.parse_args(argv)
    if args.convert_to:
        args.convert_to.mkdir(parents=True, exist_ok=True)
        for key, value in documents(args.source, load_yaml(args.data / "initial.yaml")).items():
            target = args.convert_to / f"{key}.yaml"
            if target.exists():
                raise ValueError(f"Refusing to overwrite {target}")
            target.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    report = audit(args.source, args.data)
    atomic_json(args.report, report)
    print(json.dumps(dict(matches=report["matches"], differences=len(report["differences"]), report=str(args.report))))
    return 0 if report["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

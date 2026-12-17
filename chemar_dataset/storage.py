"""Bounded-memory CSV validation and lossless float64 Parquet export."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def expected_columns(species: dict, reactions: dict) -> list[str]:
    names = [entry["name"] for entry in species["species"]]
    columns = ["time_s", "temperature_K", "pressure_Pa", "density_kg_m3",
               "specific_enthalpy_J_kg", "specific_internal_energy_J_kg",
               "specific_entropy_J_kg_K", "mean_molar_mass_kg_mol"]
    columns += [f"c_{name}_mol_m3" for name in names]
    columns += [f"mole_fraction_{name}" for name in names]
    columns += [f"mass_fraction_{name}" for name in names]
    columns += [f"reaction_{index}_{direction}_mol_m3_s"
                for index in range(1, len(reactions["reactions"]) + 1)
                for direction in ("forward", "reverse", "net")]
    return columns


def stream_csv(path: Path, initial: dict, experiment: dict, columns: list[str],
               species: dict, options: dict, destination: Path | None = None,
               provenance: dict | None = None) -> dict:
    """Never resample, interpolate, truncate, or collect a whole trajectory."""
    with path.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream), [])
    if header != columns or len(set(header)) != len(header):
        raise ValueError(f"Unexpected or incomplete CSV schema: {path}")
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=options["csv_block_bytes"], use_threads=False),
        convert_options=pacsv.ConvertOptions(
            column_types={name: pa.float64() for name in columns}, null_values=[]),
    )
    names = [entry["name"] for entry in species["species"]]
    masses = np.array([entry["molar_mass_kg_mol"] for entry in species["species"]])
    elements = sorted({a for entry in species["species"] for a in entry["atoms"]})
    atoms = np.array([[entry["atoms"].get(a, 0) for a in elements] for entry in species["species"]])
    rows = 0
    previous_time = -1.0
    initial_energy = None
    initial_atoms = None
    max_mass_error = max_energy_error = max_atom_error = 0.0
    max_eos_error = max_density_error = max_fraction_error = 0.0
    atom_errors = {name: 0.0 for name in elements}
    final_temperature = final_pressure = None
    writer = None
    temporary = None
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".parquet.tmp")
    try:
        for batch in reader:
            if batch.num_rows == 0:
                continue
            arrays = {}
            for name, column in zip(columns, batch.columns):
                if column.null_count:
                    raise ValueError(f"Null CSV value in {name}")
                values = column.to_numpy(zero_copy_only=False)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite CSV value in {name}")
                arrays[name] = values
            time = arrays["time_s"]
            if time[0] <= previous_time or np.any(np.diff(time) <= 0):
                raise ValueError("CSV time must be strictly increasing across all batches")
            concentration = np.column_stack([arrays[f"c_{name}_mol_m3"] for name in names])
            if np.any(concentration < 0):
                raise ValueError("Negative CSV concentration")
            if np.any(arrays["temperature_K"] <= 0) or np.any(arrays["pressure_Pa"] <= 0):
                raise ValueError("Nonpositive CSV temperature/pressure")
            expected_pressure = 8.3144 * arrays["temperature_K"] * concentration.sum(axis=1)
            max_eos_error = max(max_eos_error, float(np.max(np.abs(arrays["pressure_Pa"] / expected_pressure - 1))))
            if not np.allclose(arrays["pressure_Pa"], expected_pressure, rtol=1e-12, atol=1e-8):
                raise ValueError("CSV violates ideal gas law")
            density = concentration @ masses
            energy = arrays["specific_internal_energy_J_kg"] * density
            atom_totals = concentration @ atoms
            if rows == 0:
                if time[0] != 0 or arrays["temperature_K"][0] != initial["temperature_K"]:
                    raise ValueError("CSV initial state does not match input")
                fractions = np.array([initial["mole_fractions"].get(name, 0.0) for name in names])
                expected = fractions * initial["density_kg_m3"] / np.dot(fractions, masses)
                if not np.allclose(concentration[0], expected, rtol=1e-13, atol=1e-14):
                    raise ValueError("CSV initial concentrations do not match input")
                initial_energy = energy[0]
                initial_atoms = atom_totals[0].copy()
            if np.any(arrays["density_kg_m3"] != initial["density_kg_m3"]):
                raise ValueError("CSV density changed in constant-density mode")
            max_density_error = max(max_density_error, float(np.max(np.abs(arrays["density_kg_m3"] / initial["density_kg_m3"] - 1))))
            for prefix in ("mole_fraction_", "mass_fraction_"):
                fractions = np.column_stack([arrays[prefix + name] for name in names])
                max_fraction_error = max(max_fraction_error, float(np.max(np.abs(fractions.sum(axis=1) - 1))))
                if np.any(fractions < 0) or not np.allclose(fractions.sum(axis=1), 1.0, rtol=0, atol=1e-12):
                    raise ValueError(f"Invalid CSV {prefix} normalization")
                expected_fractions = (concentration / concentration.sum(axis=1)[:, None] if prefix == "mole_fraction_"
                                      else concentration * masses / density[:, None])
                if not np.allclose(fractions, expected_fractions, rtol=1e-12, atol=1e-14):
                    raise ValueError(f"CSV {prefix} inconsistent with concentrations")
            max_mass_error = max(max_mass_error, float(np.max(np.abs(density / initial["density_kg_m3"] - 1))))
            max_energy_error = max(max_energy_error, float(np.max(np.abs(energy - initial_energy)) / max(1, abs(initial_energy))))
            max_atom_error = max(max_atom_error, float(np.max(np.abs(atom_totals - initial_atoms) / np.maximum(1, np.abs(initial_atoms)))))
            for j, element in enumerate(elements):
                atom_errors[element] = max(atom_errors[element], float(np.max(np.abs(atom_totals[:, j] - initial_atoms[j])) / max(1, abs(initial_atoms[j]))))
            if max_mass_error > 1e-8 or max_energy_error > 1e-9 or max_atom_error > 1e-8:
                raise ValueError("CSV violates mass/energy/atom conservation thresholds")
            if destination is not None:
                table = pa.Table.from_batches([batch])
                table = table.append_column("experiment_id", pa.array(np.full(batch.num_rows, experiment["experiment_id"], dtype=np.int64)))
                table = table.append_column("row_index", pa.array(np.arange(rows, rows + batch.num_rows, dtype=np.int64)))
                table = table.append_column("split", pa.array([experiment["split"]] * batch.num_rows, type=pa.string()))
                metadata = {b"chemar": json.dumps(provenance or {}, sort_keys=True).encode("utf-8")}
                table = table.replace_schema_metadata(metadata)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd", use_dictionary=["split"])
                writer.write_table(table, row_group_size=options["row_group_rows"])
            rows += batch.num_rows
            previous_time = float(time[-1])
            final_temperature = float(arrays["temperature_K"][-1])
            final_pressure = float(arrays["pressure_Pa"][-1])
        if rows < 2 or previous_time != initial["time_end_s"]:
            raise ValueError("CSV is empty, truncated, or did not reach time_end_s")
        if writer is not None:
            writer.close()
            writer = None
            os.replace(temporary, destination)
        return {
            "rows": rows, "solver_columns": len(columns), "final_time_s": previous_time,
            "final_temperature_K": final_temperature, "final_pressure_Pa": final_pressure,
            "max_relative_mass_error": max_mass_error,
            "max_scaled_energy_error": max_energy_error,
            "max_scaled_atom_error": max_atom_error,
            "max_scaled_atom_errors": atom_errors,
            "max_relative_eos_error": max_eos_error,
            "max_relative_density_error": max_density_error,
            "max_fraction_normalization_error": max_fraction_error,
            "all_finite": True, "nonnegative_concentrations": True,
            "strictly_increasing_time": True,
        }
    finally:
        reader.close()
        if writer is not None:
            writer.close()
        if temporary is not None and temporary.exists():
            temporary.unlink()

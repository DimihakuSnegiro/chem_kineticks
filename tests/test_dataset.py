"""Run: python -m unittest discover -s tests -p test_dataset.py -v

Synthetic ranges and synthetic CSV values below are algorithm fixtures, not
scientifically proposed training domains. Integration tests use the repo state.
"""

from collections import Counter
import copy
import csv
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from chemar_dataset.config import PARAMETERS, composition, design, initial_for_run, load_config, load_yaml, split_labels, validate_reference_gate
from chemar_dataset.pipeline import campaign_lock, export_experiment, generate, prepare, process_experiment, read_plan
from chemar_dataset.storage import atomic_json, expected_columns, read_json, sha256, stream_csv

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = ROOT / "build-cpp17" / ("chemar.exe" if __import__("os").name == "nt" else "chemar")


def reference_config():
    return load_config(ROOT / "configs" / "dataset_smoke.yaml")


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = reference_config()
        self.cfg["purpose"] = "dataset"
        # Synthetic numerical fixtures; not a physical recommendation.
        for name, bounds in zip(PARAMETERS, ([1000, 1200], [0.1, 0.2], [0.5, 2])):
            self.cfg["sampling"]["ranges"][name] = {"bounds": bounds, "source": "synthetic algorithm fixture"}

    def test_lhs_strata_normalization_and_composition_parameterization(self):
        records = design(self.cfg, 100)
        for name in PARAMETERS:
            low, high = self.cfg["sampling"]["ranges"][name]["bounds"]
            values = np.array([r["parameters"][name] for r in records])
            strata = np.floor((values - low) / (high - low) * 100).astype(int)
            np.testing.assert_array_equal(np.sort(strata), np.arange(100))
        for record in records:
            x = record["mole_fractions"]
            self.assertAlmostEqual(sum(x.values()), 1.0, places=15)
            self.assertTrue(all(0 <= value <= 1 for value in x.values()))
            self.assertAlmostEqual(x["H2"] / x["O2"] / 2, record["parameters"]["equivalence_ratio"], places=14)
            self.assertNotIn("N2", x)

    def test_seed_and_independent_splits(self):
        first = design(self.cfg, 100)
        self.assertEqual(first, design(self.cfg, 100))
        self.cfg["seed"] += 1
        self.assertNotEqual(first, design(self.cfg, 100))
        for count in (100, 10000, 50000):
            self.assertEqual(Counter(split_labels(count, 42)), {"train": int(count * .8), "validation": int(count * .1), "test": int(count * .1)})
        for count in range(1, 15):
            self.assertEqual(len(split_labels(count, 42)), count)

    def test_reference_and_solver_settings_unchanged(self):
        cfg = reference_config()
        template = load_yaml(Path(cfg["initial_yaml"]))
        before = copy.deepcopy(template)
        record = design(cfg, 1)[0]
        generated = initial_for_run(template, record)
        self.assertEqual(template, before)
        self.assertEqual(generated["solver"], template["solver"])
        self.assertEqual(generated["time_end_s"], template["time_end_s"])
        self.assertEqual(generated["reverse_rates"], template["reverse_rates"])
        self.assertEqual(generated["output"], {"csv": "trajectory.csv", "save_every": 1})
        total = sum(template["mole_fractions"].values())
        for name, value in template["mole_fractions"].items():
            self.assertAlmostEqual(generated["mole_fractions"].get(name, 0), value / total, places=15)
        self.assertAlmostEqual(sum(composition(1.0).values()), 1.0)

    def test_configuration_rejects_unjustified_or_nonphysical_ranges(self):
        with self.assertRaisesRegex(ValueError, "scientifically justified"):
            load_config(ROOT / "configs" / "dataset.yaml")
        mutations = [
            lambda c: c["sampling"]["ranges"]["temperature_K"].update(bounds=[499, 1100]),
            lambda c: c["sampling"]["ranges"]["density_kg_m3"].update(bounds=[-1, .2]),
            lambda c: c["sampling"]["ranges"]["equivalence_ratio"].update(bounds=[float("nan"), 2]),
            lambda c: c["sampling"]["ranges"]["equivalence_ratio"].update(source=""),
            lambda c: c["sampling"]["ranges"].update(nitrogen_mole_fraction={"bounds": [0, .5], "source": "not authorized"}),
            lambda c: c.update(seed=-1),
            lambda c: c["execution"].update(workers=0),
            lambda c: c["sampling"]["ranges"]["temperature_K"].update(bounds=[1200, 1100]),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            for mutate in mutations:
                candidate = copy.deepcopy(self.cfg)
                mutate(candidate)
                path.write_text(yaml.safe_dump(candidate), encoding="utf-8")
                with self.subTest(config=candidate), self.assertRaises(ValueError):
                    load_config(path)

    def test_cpp_input_pin_and_no_historical_dependency(self):
        self.cfg["reference_report"] = "nonexistent_r1_report.json"
        validate_reference_gate(self.cfg)
        self.cfg["mechanism_sha256"]["reactions_yaml"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            validate_reference_gate(self.cfg)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cfg = reference_config()
        self.experiment = design(self.cfg, 1)[0]
        self.initial = initial_for_run(load_yaml(Path(self.cfg["initial_yaml"])), self.experiment)
        self.species = load_yaml(Path(self.cfg["species_yaml"]))
        self.columns = expected_columns(self.species, load_yaml(Path(self.cfg["reactions_yaml"])))
        self.options = {"csv_block_bytes": 4096, "row_group_rows": 7}
        self.path = self.root / "synthetic.csv"
        names = [s["name"] for s in self.species["species"]]
        mass = np.array([s["molar_mass_kg_mol"] for s in self.species["species"]])
        x = np.array([self.initial["mole_fractions"].get(n, 0) for n in names])
        c = x * self.initial["density_kg_m3"] / np.dot(x, mass)
        w = c * mass / np.dot(c, mass)
        rows = []
        for index in range(129):
            row = dict.fromkeys(self.columns, 0.0)
            row.update(time_s=self.initial["time_end_s"] * (index / 128)**2,
                       temperature_K=self.initial["temperature_K"], density_kg_m3=self.initial["density_kg_m3"],
                       pressure_Pa=8.3144 * self.initial["temperature_K"] * c.sum(), specific_internal_energy_J_kg=892837.0)
            row.update({f"c_{n}_mol_m3": float(v) for n, v in zip(names, c)})
            row.update({f"mole_fraction_{n}": float(v) for n, v in zip(names, x)})
            row.update({f"mass_fraction_{n}": float(v) for n, v in zip(names, w)})
            rows.append([row[name] for name in self.columns])
        self.values = np.array(rows)
        self.write_csv()

    def tearDown(self):
        self.temporary.cleanup()

    def write_csv(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.columns)
            writer.writerows(self.values)

    def read(self, destination=None):
        return stream_csv(self.path, self.initial, self.experiment, self.columns, self.species, self.options, destination)

    def test_multibatch_lossless_float64_export_and_adaptive_grid(self):
        destination = self.root / "trajectory.parquet"
        diagnostics = self.read(destination)
        self.assertEqual(diagnostics["rows"], len(self.values))
        table = pq.read_table(destination)
        for index, name in enumerate(self.columns):
            self.assertEqual(table.schema.field(name).type, pa.float64())
            np.testing.assert_array_equal(table[name].to_numpy(), self.values[:, index])
        np.testing.assert_array_equal(table["row_index"].to_numpy(), np.arange(len(self.values)))
        self.assertEqual(set(table["split"].to_pylist()), {self.experiment["split"]})
        parquet = pq.ParquetFile(destination)
        self.assertGreater(parquet.num_row_groups, 1)
        for group in range(parquet.num_row_groups):
            self.assertLessEqual(parquet.metadata.row_group(group).num_rows, 7)
            self.assertEqual(parquet.metadata.row_group(group).column(0).compression, "ZSTD")

    def test_corruption_rejected_and_partial_export_never_published(self):
        for kind in ("nonfinite", "null", "repeated_time", "truncated", "wrong_density", "wrong_initial", "negative", "wrong_pressure", "wrong_fractions", "energy_drift"):
            with self.subTest(kind=kind):
                original = self.values.copy()
                if kind == "nonfinite":
                    self.values[-1, -1] = np.nan
                elif kind == "repeated_time":
                    self.values[-1, 0] = self.values[-2, 0]
                elif kind == "truncated":
                    self.values = self.values[:-1]
                elif kind == "wrong_density":
                    self.values[-1, 3] = .5
                elif kind == "wrong_initial":
                    self.values[0, 1] = 1200
                elif kind == "negative":
                    self.values[-1, self.columns.index("c_H2_mol_m3")] = -1
                elif kind == "wrong_pressure":
                    self.values[-1, self.columns.index("pressure_Pa")] *= 2
                elif kind == "wrong_fractions":
                    a = self.columns.index("mole_fraction_H2")
                    b = self.columns.index("mole_fraction_O2")
                    self.values[-1, a], self.values[-1, b] = self.values[-1, b], self.values[-1, a]
                elif kind == "energy_drift":
                    self.values[-1, self.columns.index("specific_internal_energy_J_kg")] *= 1.01
                self.write_csv()
                if kind == "null":
                    text = self.path.read_text(encoding="utf-8")
                    lines = text.splitlines()
                    lines[-1] = lines[-1].rsplit(",", 1)[0] + ","
                    self.path.write_text("\n".join(lines), encoding="utf-8")
                destination = self.root / "bad.parquet"
                with self.assertRaises((ValueError, pa.ArrowInvalid)):
                    self.read(destination)
                self.assertFalse(destination.exists())
                self.assertFalse(destination.with_suffix(".parquet.tmp").exists())
                self.values = original

    def test_incomplete_schema_rejected(self):
        self.path.write_text("time_s,temperature_K\n0,1100\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schema"):
            self.read()


@unittest.skipUnless(EXECUTABLE.is_file(), "Build CHEMAR before integration tests")
class SolverIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.cfg = reference_config()
        initial = load_yaml(Path(self.cfg["initial_yaml"]))
        initial["time_end_s"] = 1e-7  # short integration fixture, same method and reference state
        self.input = self.base / "initial.yaml"
        self.input.write_text(yaml.safe_dump(initial), encoding="utf-8")
        self.cfg["initial_yaml"] = str(self.input)
        self.cfg["execution"]["workers"] = 2
        self.root = self.base / "campaign"

    def tearDown(self):
        self.temporary.cleanup()

    def test_parallel_resume_export_repair_and_no_cross_trajectory_leak(self):
        original_hashes = {p.name: sha256(p) for p in (ROOT / "data").glob("*.yaml")}
        summary, code = generate(self.root, self.cfg, 20, do_export=False, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["planned_split_counts"], {"train": 16, "validation": 2, "test": 2})
        plan = list(read_plan(self.root))
        paths = []
        for experiment in plan:
            metadata = read_json(self.root / "runs" / f"{experiment['experiment_id']:08d}" / "metadata.json")
            paths.append(metadata["csv"]["path"])
            self.assertEqual(metadata["diagnostics"]["rows"], metadata["accepted_steps"] + 1)
        self.assertEqual(len(set(paths)), 20)
        hashes = [sha256(self.root / path) for path in paths]
        summary, code = generate(self.root, self.cfg, 20, resume=True, export_only=True, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["last_session"]["simulations"], 0)
        self.assertEqual(summary["exported_trajectories"], 20)
        self.assertEqual(hashes, [sha256(self.root / path) for path in paths])
        self.assertEqual(original_hashes, {p.name: sha256(p) for p in (ROOT / "data").glob("*.yaml")})
        # A missing shard is rebuilt, with no solver rerun.
        shard = next((self.root / "parquet").rglob("*.parquet"))
        shard.unlink()
        summary, code = generate(self.root, self.cfg, 20, resume=True, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["last_session"]["simulations"], 0)
        self.assertEqual(summary["last_session"]["exports"], 1)
        # One interrupted checkpoint is recomputed into a new attempt only.
        meta_path = self.root / "runs" / "00000000" / "metadata.json"
        meta = read_json(meta_path)
        meta["status"] = "running"
        atomic_json(meta_path, meta)
        summary, code = generate(self.root, self.cfg, 20, resume=True, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["last_session"]["simulations"], 1)
        self.assertEqual(read_json(meta_path)["attempt"], 2)
        # A modified raw CSV causes a new simulation and quarantine of its shard.
        metadata = read_json(meta_path)
        with (self.root / metadata["csv"]["path"]).open("a", encoding="utf-8") as stream:
            stream.write("corruption\n")
        summary, code = generate(self.root, self.cfg, 20, resume=True, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["last_session"]["simulations"], 1)
        self.assertEqual(read_json(meta_path)["attempt"], 3)
        self.assertTrue(list((self.root / "quarantine").iterdir()))
        changed = copy.deepcopy(self.cfg)
        changed["seed"] += 1
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            generate(self.root, changed, 20, resume=True, progress=False)
        with self.assertRaisesRegex(ValueError, "already contains"):
            generate(self.root, self.cfg, 20, progress=False)

    def test_timeout_failure_skip_and_retry(self):
        self.cfg["execution"]["timeout_s"] = 1e-12
        summary, code = generate(self.root, self.cfg, 2, progress=False)
        self.assertEqual(code, 1)
        self.assertEqual(summary["status_counts"], {"failed": 2})
        metadata = read_json(self.root / "runs" / "00000000" / "metadata.json")
        self.assertIn("TimeoutExpired", metadata["error"])
        self.cfg["execution"]["timeout_s"] = 120
        summary, code = generate(self.root, self.cfg, 2, resume=True, progress=False)
        self.assertEqual(code, 1)
        self.assertEqual(summary["last_session"]["simulations"], 0)
        summary, code = generate(self.root, self.cfg, 2, resume=True, retry_failed=True, progress=False)
        self.assertEqual(code, 0)
        self.assertEqual(summary["status_counts"], {"success": 2})

    def test_single_solver_error_isolated_from_other_experiments(self):
        self.root.mkdir()
        manifest = prepare(self.root, self.cfg, 2, False)
        species = load_yaml(Path(self.cfg["species_yaml"]))
        context = {"root": str(self.root), "campaign_id": manifest["campaign_id"],
                   "executable": self.cfg["solver_executable"], "initial": load_yaml(self.input),
                   "species": species, "columns": expected_columns(species, load_yaml(Path(self.cfg["reactions_yaml"]))),
                   "export_options": self.cfg["export"], "timeout_s": 120}
        experiments = list(read_plan(self.root))
        with patch("chemar_dataset.pipeline.subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
            result = process_experiment(context, experiments[0], False, True, False)
        self.assertEqual(result["status"], "failed")
        result = process_experiment(context, experiments[1], False, True, False)
        self.assertEqual(result["status"], "success")
        # Export errors do not convert a successful numerical calculation to failure.
        meta_path = self.root / "runs" / "00000001" / "metadata.json"
        metadata = read_json(meta_path)
        (self.root / metadata["export"]["path"]).unlink()
        with patch("chemar_dataset.pipeline.stream_csv", side_effect=OSError("synthetic export error")):
            result = export_experiment(context, experiments[1], metadata)
        self.assertTrue(result["export_failed"])
        self.assertEqual(read_json(meta_path)["status"], "success")
        self.assertEqual(read_json(meta_path)["export"]["status"], "failed")
        result = process_experiment(context, experiments[1], False, True, False)
        self.assertEqual(result["status"], "success")
        self.assertFalse(result["simulated"])
        self.assertTrue(result["exported"])

    def test_plan_integrity_and_exclusive_lock(self):
        self.root.mkdir()
        prepare(self.root, self.cfg, 1, False)
        with campaign_lock(self.root):
            with self.assertRaisesRegex(ValueError, "Another generator"):
                with campaign_lock(self.root):
                    self.fail("Concurrent campaign lock unexpectedly acquired")
        with (self.root / "plan.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(ValueError, "plan was modified"):
            prepare(self.root, self.cfg, 1, True)


if __name__ == "__main__":
    unittest.main()

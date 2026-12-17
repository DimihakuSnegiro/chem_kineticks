from collections import Counter
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chemar_dataset.config import load_config, design, validate_reference_gate
from chemar_dataset.pipeline import generate
from chemar_dataset.storage import read_json
from chemar_dataset.analysis import publish, compare_trajectories, dynamic_metrics

ROOT = Path(__file__).resolve().parents[1]


class PilotContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/dataset_pilot.yaml")

    def test_authorized_interpretation_lhs_and_separate_control(self):
        samples = design(self.cfg, 100)
        self.assertEqual(len(samples), 101)
        self.assertEqual(Counter(e["split"] for e in samples), dict(train=80, validation=10, test=10, control=1))
        for key in ("temperature_K", "density_kg_m3", "equivalence_ratio"):
            lo, hi = self.cfg["sampling"]["ranges"][key]["bounds"]
            strata = [int((e["parameters"][key]-lo)/(hi-lo)*100) for e in samples[:-1]]
            self.assertEqual(sorted(strata), list(range(100)))
        self.assertEqual(samples, design(self.cfg, 100))
        for e in samples:
            phi = e["parameters"]["equivalence_ratio"]
            self.assertAlmostEqual(e["mole_fractions"]["H2"], 2*phi/(1+2*phi), places=15)
            self.assertNotIn("N2", e["mole_fractions"])
        self.assertEqual(samples[-1]["parameters"]["temperature_K"], 1100)
        self.assertAlmostEqual(samples[-1]["parameters"]["density_kg_m3"], .18)
        bad = copy.deepcopy(self.cfg)
        bad["verification"]["baseline"] = "historical_fortran"
        with self.assertRaises(ValueError):
            validate_reference_gate(bad)

    def test_consolidation_preserves_precision_ids_and_records_failure(self):
        cfg = self.cfg
        cfg["simulation"]["time_end_s"] = 1e-7
        cfg["execution"]["workers"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            summary, code = generate(root, cfg, 4, progress=False)
            self.assertEqual(code, 0)
            self.assertEqual(summary["experiments"], 5)
            report = publish(root, cfg)
            self.assertTrue(report["physical_checks_passed"])
            self.assertFalse(report["temporal_resolution_passed"])  # No ignition in short fixture.
            experiments = pq.read_table(root / "experiments.parquet")
            trajectories = pq.read_table(root / "trajectories.parquet")
            self.assertEqual(experiments.num_rows, 5)
            self.assertEqual(set(trajectories["experiment_id"].to_pylist()), set(range(5)))
            for field in trajectories.schema:
                if field.name not in ("experiment_id", "row_index", "split"):
                    self.assertEqual(field.type, pa.float64())
            initial_t = experiments["temperature_K"].to_pylist()
            for i in range(5):
                mask = trajectories["experiment_id"].to_numpy() == i
                self.assertEqual(trajectories["temperature_K"].to_numpy()[mask][0], initial_t[i])
            self.assertEqual(read_json(root / "metadata.json")["solver_reference"], "cpp_solver")
            # A corrupt successful raw output is excluded and registered, never silently removed.
            meta = read_json(root / "runs/00000000/metadata.json")
            with (root / meta["csv"]["path"]).open("a") as stream:
                stream.write("corruption\n")
            report = publish(root, cfg)
            self.assertEqual(report["failed"], 1)
            self.assertIn("checksum mismatch", (root / "failed_experiments.csv").read_text())
            self.assertNotIn(0, pq.read_table(root / "trajectories.parquet")["experiment_id"].to_pylist())

    def test_convergence_detects_temperature_and_ignition_error(self):
        v = dict(time_s=np.linspace(0, .001, 1001), temperature_K=np.linspace(1100, 3100, 1001), c_H2_mol_m3=np.linspace(10, 1, 1001))
        self.assertEqual(compare_trajectories(v, v, ["H2"])["max_temperature_error_K"], 0)
        changed = {k: values.copy() for k, values in v.items()}
        changed["temperature_K"] += np.linspace(0, 100, 1001)
        check = compare_trajectories(v, changed, ["H2"])
        self.assertEqual(check["max_temperature_error_K"], 100)
        self.assertGreater(check["ignition_relative_error"], .01)


if __name__ == "__main__":
    unittest.main()

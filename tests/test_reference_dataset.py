from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from chemar_dataset.design import configuration, convergence_states, design, mole_fractions, sobol_points
from chemar_dataset.mechanism import Mechanism, R, load_mechanism, read_species
from chemar_dataset.physics import crossing
from chemar_dataset.publish import Publication, checkpoint_is_valid, process, saving_points
from chemar_dataset.run import Job, load_json
from chemar_dataset.source_audit import passing, signal_error
from chemar_dataset.verify_release import read_tables, verify_trajectory
from chemar_dataset.__main__ import prepare


ROOT = Path(__file__).resolve().parents[1]


class ReferenceDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = configuration(ROOT / "configs/hydrogen_oxygen_nitrogen.yaml")
        cls.species, cls.reactions = load_mechanism(cls.cfg["inputs"])
        cls.m = Mechanism(cls.species, cls.reactions)

    def test_counts_and_nested_sobol(self):
        records = design(self.cfg)
        training = [row for row in records if row["split"] == "train"]
        self.assertEqual(len(training), 2048)
        self.assertEqual(sum(row["pilot"] for row in records), 128)
        self.assertEqual(sum(row["split"] == "validation" for row in records), 512)
        self.assertEqual(sum(row["split"] == "test" for row in records), 512)
        self.assertEqual(sum(row["split"] == "boundary" for row in records), 544)
        self.assertEqual(len(convergence_states(self.cfg, records)), 32)
        settings = self.cfg["sampling"]
        axis = ("temperature_K", "density_kg_m3", "phi", "x_N2")
        limits = np.array([settings["bounds"][key] for key in axis])
        for size in settings["train_prefixes"]:
            np.testing.assert_array_equal(
                np.array([[row[key] for key in axis] for row in training[:size]]),
                sobol_points(size, settings["seeds"]["train"], limits),
            )

    def test_exact_reaction_parameters_and_legacy_third_body(self):
        self.assertEqual(len(self.m.reactions), 19)
        self.assertEqual([r["id"] for r in self.m.reactions if "third_body" in r], [5, 6, 7, 8, 9, 15])
        self.assertEqual(self.m.reactions[0]["forward"], {
            "A": 2.46e8, "n": 0.0, "activation_temperature_K": 64726.48/R,
        })
        self.assertEqual(self.m.reactions[6]["reactants"], {"O": 1, "H": 1})
        self.assertLess(self.m.reactions[6]["forward"]["activation_temperature_K"], 0)
        np.testing.assert_array_equal(self.m.atoms.T @ self.m.nu, 0)
        np.testing.assert_array_equal(self.m.nu[self.m.names.index("N2")], 0)

    def test_thermodynamics_and_source_equivalence(self):
        legacy = read_species(ROOT / "bufermm.h2")["species"]
        for old, current in zip(legacy, self.species["species"]):
            for key in ("name", "atoms", "molar_mass_kg_mol", "legacy_id"):
                self.assertEqual(old[key], current[key])
            for a, b in zip(old["thermo"], current["thermo"]):
                self.assertEqual(a["coefficients"][1:], b["coefficients"][1:])
                self.assertEqual((a["T_min"], a["T_max"]), (b["T_min"], b["T_max"]))
        thermo = self.m.thermo_audit()
        self.assertGreater(thermo["minimum_sampled_cv_J_mol_K"], 0)
        n2 = next(row for row in thermo["joins"] if row["species"] == "N2")
        self.assertAlmostEqual(n2["delta_h_J_mol"], -0.003418, places=10)
        t = 1100.0
        h, u, s, cp = self.m.thermo(t)
        dh = (self.m.thermo(t + .01)[0] - self.m.thermo(t - .01)[0])/.02
        ds = (self.m.thermo(t + .01)[2] - self.m.thermo(t - .01)[2])/.02
        np.testing.assert_allclose(u, h - R*t)
        np.testing.assert_allclose(dh, cp, rtol=1e-7)
        np.testing.assert_allclose(ds, cp/t, rtol=1e-7)

    def test_composition_crossings_and_sampling(self):
        x = mole_fractions(1.1, 0.45)
        self.assertAlmostEqual(sum(x.values()), 1)
        self.assertAlmostEqual(x["H2"]/(2*x["O2"]), 1.1)
        self.assertEqual(crossing(np.array([0, 2]), np.array([1, 5]), 3), 1)
        self.assertIsNone(crossing(np.array([0, 2]), np.array([1, 5]), 6))
        data = {"t": np.arange(9)*1e-7, "temperature": np.ones(9)*1100,
                "dTdt": np.zeros(9), "q_u": np.zeros(9), "q_h": np.zeros(9)}
        for field in ("y", "c", "source", "forward", "reverse", "net"):
            data[field] = np.zeros((9, 2))
        data["source"][5, 0] = 2
        points, _ = saving_points(data, self.cfg["saving"])
        self.assertTrue({0, 5, 8}.issubset(set(points)))

    def test_solver_parquet_and_resume(self):
        with TemporaryDirectory(prefix="chemar-pipeline-test-") as directory:
            root = Path(directory).resolve()
            cfg, records = prepare(ROOT / "configs/hydrogen_oxygen_nitrogen.yaml", root)
            state = records[0]
            (root / ".checkpoints").mkdir()
            options = cfg["integration"]["solver"] | {"relative_tolerance": 1e-6, "absolute_tolerance_mol_m3": 1e-9}
            job = Job(root / "solver", root / "metadata", cfg["initial"], state, cfg["inputs"]["solver"],
                      60, options, [1e-5])
            item = Publication(job, root, cfg)
            self.assertEqual(process(item), "ok")
            path = root / ".checkpoints" / (state["experiment_id"] + ".json")
            checkpoint = load_json(path)
            self.assertTrue(checkpoint_is_valid(root, checkpoint))
            self.assertTrue(checkpoint["verification"]["passed"])
            self.assertEqual(checkpoint["experiment"]["horizon_s"], 1e-5)
            trajectory, rates = read_tables(root, checkpoint["experiment"], checkpoint)
            self.assertTrue(verify_trajectory(trajectory, rates, checkpoint["experiment"],
                                              self.m, cfg["verification"])["passed"])
            check_mtime = path.stat().st_mtime_ns
            self.assertEqual(process(item), "ok")
            self.assertEqual(path.stat().st_mtime_ns, check_mtime)

    def test_source_error_includes_narrow_peak_and_zero_reference(self):
        base_t = np.array([0.0, 1.0, 1.01, 2.0])
        reference_t = np.array([0.0, 1.01, 2.0])
        time = np.union1d(base_t, reference_t)
        computed = signal_error(time, base_t, [0, 3, 0, 0], reference_t, [0, 1, 0])
        self.assertEqual(computed["time_s"], 1)
        self.assertGreater(computed["relative_to_peak"], 2)
        missing = signal_error(time, base_t, [0, 3, 0, 0], reference_t, [0, 0, 0])
        self.assertIsNone(missing["relative_to_peak"])
        self.assertFalse(passing(missing, 0.02))


if __name__ == "__main__":
    unittest.main()

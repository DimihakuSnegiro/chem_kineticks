"""Contract tests for supplied legacy files; no reference trajectory is fabricated."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chemar_dataset.config import load_yaml, load_config
from chemar_dataset.legacy import NAMES, audit, documents, read_species
from chemar_dataset.reference import compare, read_reference

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reference" / "original"
DATA = ROOT / "data" / "reference"


class OriginalContractTests(unittest.TestCase):
    def test_exact_original_transfer_and_old_yaml_mismatch(self):
        self.assertTrue(audit(SOURCE, DATA)["matches"])
        report = audit(SOURCE, ROOT / "data")
        self.assertFalse(report["matches"])
        self.assertIn("reaction_count", [d["field"] for d in report["differences"]])
        converted = documents(SOURCE, load_yaml(DATA / "initial.yaml"))
        self.assertEqual([s["name"] for s in converted["species"]["species"]], NAMES)
        self.assertEqual(len(converted["reactions"]["reactions"]), 19)
        self.assertEqual(converted["reactions"]["reactions"][0]["forward"]["activation_temperature_K"], 64726.48 / 8.3144)
        self.assertEqual(converted["reactions"]["reactions"][4]["third_body"]["default_efficiency"], 1)
        initial = converted["initial"]
        self.assertAlmostEqual(initial["density_kg_m3"], .18, places=12)
        self.assertEqual(initial["time_end_s"], .0001)
        self.assertNotIn("N2", initial["mole_fractions"])

    def test_r1_layout_units_and_coverage(self):
        reference = read_reference(SOURCE / "r1.txt")
        self.assertEqual(len(reference["time_s"]), 101)
        self.assertEqual(reference["temperature_K"][-1], 3444.10)
        self.assertAlmostEqual(reference["c_H2_mol_m3"][0], 55.5161 * .18)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trajectory.csv"
            def write(values):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(values)
                    writer.writerows(zip(*values.values()))
            write(reference)
            self.assertTrue(compare(reference, path)[0]["passed"])
            changed = copy.deepcopy(reference)
            changed["temperature_K"][10] += 100
            write(changed)
            result, _ = compare(reference, path)
            self.assertFalse(result["passed"])
            self.assertFalse(result["metrics"]["temperature_K"]["passed"])
            write({k: v[:-1] for k, v in reference.items()})
            with self.assertRaisesRegex(ValueError, "cover reference"):
                compare(reference, path)

    def test_unsupported_or_corrupted_formats_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "thermo.h2"
            text = (SOURCE / "bufermm.h2").read_text()
            path.write_text(text.replace("8   2", "9   2", 1))
            with self.assertRaises(ValueError):
                read_species(path)
            path = Path(temporary) / "r1.txt"
            text = (SOURCE / "r1.txt").read_text()
            path.write_text(text + "# ignored comments\n1 2 3\n")
            with self.assertRaises(ValueError):
                read_reference(path)

    def test_duplicate_yaml_keys_and_unapproved_nitrogen_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.yaml"
            path.write_text("seed: 1\nseed: 2\n")
            with self.assertRaisesRegex(ValueError, "Duplicate YAML key"):
                load_yaml(path)
            cfg = load_config(ROOT / "configs/dataset_smoke.yaml")
            cfg["species_yaml"] = str(ROOT / "data/species.yaml")
            cfg["initial_yaml"] = str(ROOT / "data/initial.yaml")
            import yaml
            path = Path(temporary) / "nitrogen.yaml"
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "Nitrogen is not authorized"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()

"""Comparison fixtures are numerical curves, not alternative chemistry solvers."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from chemar_dataset.analysis import compare_trajectories, convergence_check
from chemar_dataset.storage import read_json


def curve(t, temperature):
    return dict(time_s=np.array(t, dtype=float), temperature_K=np.array(temperature, dtype=float),
                c_H2_mol_m3=np.ones(len(t)))


class ConvergenceTests(unittest.TestCase):
    def test_union_grid_captures_peak_missed_by_one_sided_comparison(self):
        a = curve([0, 1], [1100, 1100])
        b = curve([0, .5, 1], [1100, 1200, 1100])
        report = compare_trajectories(a, b, ["H2"])
        self.assertEqual(report["max_temperature_error_K"], 100)
        self.assertEqual(report["worst_temperature_time_s"], .5)

    def test_phase_alignment_does_not_replace_physical_time_error(self):
        a = curve([0, .3, .5, 1], [1100, 1100, 2100, 2100])
        b = curve([0, .4, .6, 1], [1100, 1100, 2100, 2100])
        report = compare_trajectories(a, b, ["H2"])
        self.assertAlmostEqual(report["ignition_shift_s"], -.1)
        self.assertAlmostEqual(report["max_temperature_error_K"], 500)
        self.assertLess(report["phase_aligned_max_temperature_error_K"], 1e-10)
        self.assertFalse(report["phase_alignment_used_for_acceptance"])

    def test_invalid_grids_nonfinite_and_extrapolation_rejected(self):
        good = curve([0, 1], [1100, 1200])
        for bad in (curve([0, 0], [1100, 1200]), curve([0, 1], [1100, np.nan])):
            with self.assertRaises(ValueError):
                compare_trajectories(good, bad, ["H2"])
        with self.assertRaisesRegex(ValueError, "cover"):
            compare_trajectories(good, curve([0, .9], [1100, 1200]), ["H2"])

    def test_timeout_is_incomplete_and_available_comparisons_are_retained(self):
        e = dict(experiment_id=0, kind="main_init_control", parameters=dict(temperature_K=1100, density_kg_m3=.18, equivalence_ratio=1), split="control")
        successful = (e, dict(status="success"))
        failure = (e, dict(status="failed", error="TimeoutExpired"))
        calls = []
        def run(root, cfg, count, **kwargs):
            calls.append(cfg)
            success = len(calls) == 1
            return dict(status_counts={"success" if success else "failed": 1}), 0 if success else 1
        def stored(root):
            return iter([failure if root.name == "factor_0.01" else successful])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "snapshot").mkdir()
            (root / "snapshot/initial.yaml").write_text(yaml.safe_dump(dict(time_end_s=.001, solver=dict(relative_tolerance=1e-6, absolute_tolerance_mol_m3=1e-11, nonlinear_tolerance=1e-5, max_step_s=1e-6))))
            (root / "snapshot/species.yaml").write_text(yaml.safe_dump(dict(species=[dict(name="H2")])))
            cfg = dict(validation=dict(subset_size=1, tolerance_factors=[.1,.01], max_temperature_error_K=5,
                       max_concentration_scaled_error=.01, max_ignition_relative_error=.005), simulation={})
            v = curve([0, .0005, .001], [1100,1600,2100])
            with patch("chemar_dataset.pipeline.generate", side_effect=run), patch("chemar_dataset.analysis.records", side_effect=stored), patch("chemar_dataset.analysis.values", return_value=v):
                report = convergence_check(root, cfg)
            self.assertFalse(report["passed"])
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(len(report["comparisons"]), 1)
            self.assertEqual(report["failures"][0]["error"], "TimeoutExpired")
            self.assertEqual(read_json(root/"convergence_v2/report.json")["status"], "incomplete")
            self.assertEqual(calls[0]["simulation"]["solver"]["nonlinear_tolerance"], calls[1]["simulation"]["solver"]["nonlinear_tolerance"])
            self.assertEqual(calls[0]["simulation"]["solver"]["max_step_s"], calls[1]["simulation"]["solver"]["max_step_s"])


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import json
import tempfile
import unittest

from fermat_optics.api import make_config, run_case, save_case, resolution_scan


class UnifiedAPITests(unittest.TestCase):
    def test_conflicting_h_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            make_config("mirror", h=0.5, cell_size=1.0)
        with self.assertRaises(ValueError):
            run_case("mirror", make_config("mirror"), h=0.5, cell_size=1.0)

    def test_override_does_not_modify_original_config(self):
        original = make_config("mirror", q=1)
        run = run_case("mirror", original, q=3)
        self.assertEqual(original.interior_points_per_side, 1)
        self.assertEqual(run.config.interior_points_per_side, 3)
        self.assertIs(run.config.domain, original.domain)

    def test_record_keeps_graph_path_and_metric(self):
        run = run_case("flat", q=1)
        with tempfile.TemporaryDirectory() as folder:
            save_case("flat", run, folder)
            record = json.loads((Path(folder) / "flat.json").read_text())
        self.assertEqual(record["path"], [list(point) for point in run.path_points])
        self.assertEqual(record["metrics"]["numerical_optical_path"], run.solution.optical_path)

    def test_separate_resolution_sweeps_keep_other_parameter_fixed(self):
        config = make_config("mirror", h=1.0, q=1)
        rows = resolution_scan("mirror", config, h_values=(0.5,), q_values=(3,))
        self.assertEqual([(row["sweep"], row["h"], row["q"]) for row in rows],
                         [("h", 0.5, 1), ("q", 1.0, 3)])


if __name__ == "__main__":
    unittest.main()

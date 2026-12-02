import math
import unittest

from fermat_optics.geometry import Rectangle
from fermat_optics.problems.plane_mirror import (
    PlaneMirrorConfig,
    run_plane_mirror,
)


class PlaneMirrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = run_plane_mirror()

    def test_legacy_configuration_is_reproduced_without_duplicate_edges(self) -> None:
        run = self.baseline
        metrics = run.metrics

        self.assertEqual(metrics.graph_nodes, 917)
        self.assertEqual(metrics.numerical_contact, (-0.375, 0.0))
        self.assertTrue(
            math.isclose(metrics.numerical_optical_path, 8.610664161238, abs_tol=1e-11)
        )
        self.assertTrue(math.isclose(metrics.analytic_contact[0], -0.2, abs_tol=1e-14))
        self.assertEqual(metrics.mirror_contact_count, 1)
        self.assertEqual(metrics.duplicate_chords_removed, 3132)
        self.assertEqual(metrics.graph_edges, 22660)
        self.assertGreaterEqual(metrics.signed_optical_path_error, -1e-12)
        self.assertTrue(
            math.isclose(
                run.mesh.graph.path_cost(run.solution.path),
                metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )

    def test_reported_local_angle_uses_actual_terminal_edges(self) -> None:
        metrics = self.baseline.metrics
        self.assertTrue(
            math.isclose(metrics.macro_angle_residual_deg, 2.8649589692, abs_tol=1e-8)
        )
        self.assertTrue(
            math.isclose(metrics.local_angle_residual_deg, 4.9697407281, abs_tol=1e-8)
        )

    def test_off_lattice_physical_endpoints_are_supported(self) -> None:
        run = run_plane_mirror(
            PlaneMirrorConfig(
                source=(-3.13, 2.07),
                target=(4.08, 2.91),
                domain=Rectangle(-6.0, 7.0, 0.0, 4.0),
                cell_size=1.0,
                interior_points_per_side=3,
            )
        )
        self.assertEqual(run.metrics.mirror_contact_count, 1)
        self.assertGreaterEqual(run.metrics.signed_optical_path_error, -1e-12)

    def test_invalid_source_side_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PlaneMirrorConfig(source=(-2.0, -1.0))

    def test_nonconforming_mirror_row_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "main-lattice row"):
            PlaneMirrorConfig(mirror_y=0.3)


if __name__ == "__main__":
    unittest.main()

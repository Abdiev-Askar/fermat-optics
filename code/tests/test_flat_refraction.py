import math
import unittest

from fermat_optics.analysis import snell_law_residual
from fermat_optics.geometry import (
    Rectangle,
    continuous_horizontal_refraction_point,
)
from fermat_optics.problems.flat_refraction import (
    FlatRefractionConfig,
    run_flat_refraction,
)


class FlatRefractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = run_flat_refraction()

    def test_continuous_reference_satisfies_snell_law(self) -> None:
        config = self.baseline.config
        contact = continuous_horizontal_refraction_point(
            config.source,
            config.target,
            config.interface_y,
            config.source_index,
            config.target_index,
        )
        _, _, _, residual = snell_law_residual(
            config.source,
            contact,
            config.target,
            (0.0, 1.0),
            config.source_index,
            config.target_index,
        )
        self.assertLess(residual, 2e-14)

    def test_signed_tangential_residual_detects_reversed_direction(self) -> None:
        _, _, _, residual = snell_law_residual(
            before=(-1.0, 1.0),
            contact=(0.0, 0.0),
            after=(-1.0, -1.0),
            normal=(0.0, 1.0),
            index_before=1.0,
            index_after=1.0,
        )
        self.assertTrue(math.isclose(residual, math.sqrt(2.0), abs_tol=1e-14))

    def test_graph_path_has_one_interface_contact_and_respects_lower_bound(self) -> None:
        run = self.baseline
        metrics = run.metrics
        run.mesh.graph.validate()
        self.assertEqual(metrics.interface_contact_count, 1)
        self.assertGreaterEqual(metrics.signed_optical_path_error, -1e-12)
        self.assertTrue(
            math.isclose(
                run.mesh.graph.path_cost(run.solution.path),
                metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )

    def test_baseline_is_reproducible(self) -> None:
        metrics = self.baseline.metrics
        self.assertEqual(metrics.graph_nodes, 1729)
        self.assertEqual(metrics.graph_edges, 44852)
        self.assertEqual(metrics.duplicate_chords_removed, 6732)
        self.assertEqual(metrics.numerical_contact, (1.75, 0.0))
        self.assertTrue(
            math.isclose(
                metrics.continuous_contact[0],
                1.6730462391354561,
                abs_tol=2e-14,
            )
        )
        self.assertTrue(
            math.isclose(
                metrics.numerical_optical_path,
                10.788814202142705,
                abs_tol=2e-12,
            )
        )

    def test_equal_indices_reduce_to_straight_line_crossing(self) -> None:
        run = run_flat_refraction(
            FlatRefractionConfig(
                source=(-2.0, 2.0),
                target=(2.0, -2.0),
                domain=Rectangle(-3.0, 3.0, -3.0, 3.0),
                index_above=1.0,
                index_below=1.0,
                cell_size=1.0,
                interior_points_per_side=3,
            )
        )
        self.assertTrue(math.isclose(run.metrics.continuous_contact[0], 0.0, abs_tol=1e-14))
        self.assertTrue(math.isclose(run.metrics.numerical_contact[0], 0.0, abs_tol=1e-14))
        self.assertLess(abs(run.metrics.relative_optical_path_error), 1e-13)

    def test_reciprocity_under_endpoint_reversal(self) -> None:
        forward = self.baseline
        config = forward.config
        reverse = run_flat_refraction(
            FlatRefractionConfig(
                source=config.target,
                target=config.source,
                interface_y=config.interface_y,
                domain=config.domain,
                cell_size=config.cell_size,
                interior_points_per_side=config.interior_points_per_side,
                index_above=config.index_above,
                index_below=config.index_below,
            )
        )
        self.assertTrue(
            math.isclose(
                forward.metrics.numerical_optical_path,
                reverse.metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )
        self.assertEqual(forward.metrics.numerical_contact, reverse.metrics.numerical_contact)

    def test_invalid_interface_geometries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "opposite"):
            FlatRefractionConfig(target=(4.0, 3.0))
        with self.assertRaisesRegex(ValueError, "main-lattice row"):
            FlatRefractionConfig(interface_y=0.3)
        with self.assertRaisesRegex(ValueError, "Cell size"):
            FlatRefractionConfig(cell_size=0.0)


if __name__ == "__main__":
    unittest.main()

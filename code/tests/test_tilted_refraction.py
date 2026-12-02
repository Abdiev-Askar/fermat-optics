import math
import unittest

from fermat_optics.geometry import Rectangle
from fermat_optics.problems.flat_refraction import (
    FlatRefractionConfig,
    run_flat_refraction,
)
from fermat_optics.problems.tilted_refraction import (
    TiltedRefractionConfig,
    run_tilted_refraction,
)


class TiltedRefractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = run_tilted_refraction()

    def test_rotated_continuous_reference_is_preserved(self) -> None:
        run = self.baseline
        expected = run.config.interface.from_local((1.6730462391354561, 0.0))
        self.assertTrue(
            math.isclose(run.metrics.continuous_contact[0], expected[0], abs_tol=2e-13)
        )
        self.assertTrue(
            math.isclose(run.metrics.continuous_contact[1], expected[1], abs_tol=2e-13)
        )
        self.assertTrue(
            math.isclose(
                run.metrics.continuous_optical_path,
                10.778053561035906,
                abs_tol=2e-12,
            )
        )

    def test_cut_cell_ray_is_physical_and_quantitatively_accurate(self) -> None:
        run = self.baseline
        metrics = run.metrics
        run.mesh.graph.validate()
        self.assertGreater(metrics.conforming_cut_cells, 0)
        self.assertEqual(metrics.interface_contact_count, 1)
        self.assertGreaterEqual(metrics.signed_optical_path_error, -1e-12)
        self.assertLess(abs(metrics.relative_optical_path_error), 1e-3)
        self.assertLess(metrics.contact_error, 0.08)
        self.assertLess(metrics.macro_snell_residual_normalized, 0.02)
        self.assertTrue(
            math.isclose(
                run.mesh.graph.path_cost(run.solution.path),
                metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )

    def test_no_graph_edge_crosses_without_an_interface_node(self) -> None:
        run = self.baseline
        interface = run.config.interface
        for node_id, neighbors in enumerate(run.mesh.graph.adjacency):
            first_distance = interface.signed_distance(run.mesh.graph.points[node_id])
            for edge in neighbors:
                second_distance = interface.signed_distance(
                    run.mesh.graph.points[edge.target]
                )
                self.assertFalse(
                    first_distance > 1e-10 and second_distance < -1e-10
                )
                self.assertFalse(
                    first_distance < -1e-10 and second_distance > 1e-10
                )

    def test_horizontal_limit_reproduces_stage_two(self) -> None:
        domain = Rectangle(-6.0, 7.0, -4.0, 4.0)
        horizontal = run_flat_refraction(FlatRefractionConfig(domain=domain))
        conforming = run_tilted_refraction(
            TiltedRefractionConfig(
                interface_angle_deg=0.0,
                domain=domain,
            )
        )

        self.assertEqual(conforming.mesh.conforming_cut_cells, 0)
        self.assertEqual(conforming.metrics.numerical_contact, horizontal.metrics.numerical_contact)
        self.assertTrue(
            math.isclose(
                conforming.metrics.numerical_optical_path,
                horizontal.metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )
        self.assertEqual(conforming.metrics.graph_nodes, horizontal.metrics.graph_nodes)
        self.assertEqual(conforming.metrics.graph_edges, horizontal.metrics.graph_edges)

    def test_reciprocity_under_endpoint_reversal(self) -> None:
        forward = self.baseline
        reverse = run_tilted_refraction(
            TiltedRefractionConfig(
                source_local=forward.config.target_local,
                target_local=forward.config.source_local,
            )
        )

        self.assertTrue(
            math.isclose(
                reverse.metrics.numerical_optical_path,
                forward.metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )
        self.assertTrue(
            math.isclose(
                reverse.metrics.continuous_optical_path,
                forward.metrics.continuous_optical_path,
                rel_tol=2e-13,
            )
        )
        self.assertEqual(
            reverse.metrics.numerical_contact,
            forward.metrics.numerical_contact,
        )
        self.assertEqual(reverse.metrics.interface_contact_count, 1)


if __name__ == "__main__":
    unittest.main()

import math
import json
from dataclasses import replace
import unittest

from fermat_optics.analysis import snell_law_residual
from fermat_optics.geometry import (
    Circle, Rectangle, NoStationaryCircleRayError,
    continuous_circle_refraction_point, continuous_circle_refraction_points,
)
from fermat_optics.problems.curved_refraction import (
    CurvedRefractionConfig,
    run_curved_refraction,
)


class CircleGeometryTests(unittest.TestCase):
    def test_user_tangent_minimum_is_not_accepted_as_a_ray(self) -> None:
        circle = Circle((0.2, -0.1), 2.35)
        for a, b, na, nb in [((-1, 4), (2, 1), 1, 1.5),
                              ((2, 1), (-1, 4), 1.5, 1)]:
            with self.subTest(source=a):
                self.assertEqual(continuous_circle_refraction_points(a, b, circle, na, nb), ())
                with self.assertRaises(NoStationaryCircleRayError):
                    continuous_circle_refraction_point(a, b, circle, na, nb)

    def test_invisible_global_minimum_does_not_hide_a_normal_ray(self) -> None:
        points = continuous_circle_refraction_points((-3, 0), (0.9, 0), Circle((0, 0), 1), 1, 1.5)
        self.assertEqual(len(points), 1)
        self.assertLess(math.dist(points[0], (-1, 0)), 1e-12)

    def test_all_three_stationary_rays_are_retained(self) -> None:
        circle = Circle((0, 0), 1)
        points = continuous_circle_refraction_points((-5, 0), (0.5, 0), circle, 1, 3)
        self.assertEqual(len(points), 3)
        self.assertTrue(any(p[1] > 0.8 for p in points))
        self.assertTrue(any(p[1] < -0.8 for p in points))
        for point in points:
            self.assertTrue(circle.outside_chord_is_admissible((-5, 0), point))
            residual = snell_law_residual((-5, 0), point, (0.5, 0), circle.normal(point), 1, 3)[3]
            self.assertLess(residual, 2e-12)

    def test_stationary_caustic_contact_without_a_sign_change_is_retained(self) -> None:
        target = (0.6107378504985606, 0.013658884059692178)
        expected = (math.cos(2.8), math.sin(2.8))
        points = continuous_circle_refraction_points((-5, 0), target, Circle((0, 0), 1), 1, 3)
        self.assertTrue(any(math.dist(p, expected) < 1e-7 for p in points))
        self.assertEqual(len(points), 2)

    def test_inverse_point_squared_equation_degeneracy_keeps_normal_ray(self) -> None:
        points = continuous_circle_refraction_points((2, 0), (0.5, 0), Circle((0, 0), 1), 1, 2)
        self.assertEqual(len(points), 1)
        self.assertLess(math.dist(points[0], (1, 0)), 1e-12)

    def test_segment_circle_intersections_are_exact_and_ordered(self) -> None:
        circle = Circle((0.0, 0.0), 1.0)
        parameters = circle.segment_intersection_parameters((-2.0, 0.0), (2.0, 0.0))
        self.assertEqual(len(parameters), 2)
        self.assertTrue(math.isclose(parameters[0], 0.25, abs_tol=1e-14))
        self.assertTrue(math.isclose(parameters[1], 0.75, abs_tol=1e-14))

    def test_continuous_circle_minimum_satisfies_local_snell_law(self) -> None:
        config = CurvedRefractionConfig()
        contact = continuous_circle_refraction_point(
            config.source,
            config.target,
            config.interface,
            config.source_index,
            config.target_index,
        )
        _, _, _, residual = snell_law_residual(
            config.source,
            contact,
            config.target,
            config.interface.normal(contact),
            config.source_index,
            config.target_index,
        )
        self.assertLess(abs(config.interface.signed_distance(contact)), 2e-13)
        self.assertLess(residual, 2e-12)
        self.assertTrue(
            config.interface.outside_chord_is_admissible(config.source, contact)
        )


class CurvedRefractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = run_curved_refraction()

    def test_baseline_graph_path_is_quantitatively_close_to_stationary_ray(self) -> None:
        run = self.baseline
        metrics = run.metrics
        self.assertEqual(metrics.comparison_status, "reference_available")
        self.assertEqual(metrics.stationary_ray_count, 1)
        run.mesh.graph.validate()
        self.assertGreater(metrics.conforming_cut_cells, 0)
        self.assertGreater(metrics.rejected_interface_chords, 0)
        self.assertEqual(metrics.interface_contact_count, 1)
        self.assertGreaterEqual(metrics.signed_optical_path_error, -1e-12)
        self.assertLess(metrics.relative_optical_path_error, 1.5e-3)
        self.assertLess(metrics.contact_error, 0.03)
        self.assertLess(metrics.macro_snell_residual_normalized, 0.01)
        self.assertTrue(
            math.isclose(
                run.mesh.graph.path_cost(run.solution.path),
                metrics.numerical_optical_path,
                rel_tol=2e-13,
            )
        )

    def test_no_graph_edge_jumps_across_or_secretly_cuts_the_circle(self) -> None:
        run = self.baseline
        interface = run.config.interface
        tolerance = 1e-9
        for node_id, neighbors in enumerate(run.mesh.graph.adjacency):
            first = run.mesh.graph.points[node_id]
            first_distance = interface.signed_distance(first)
            for edge in neighbors:
                second = run.mesh.graph.points[edge.target]
                second_distance = interface.signed_distance(second)
                self.assertFalse(
                    first_distance > tolerance and second_distance < -tolerance
                )
                self.assertFalse(
                    first_distance < -tolerance and second_distance > tolerance
                )
                if (
                    first_distance >= -tolerance
                    and second_distance >= -tolerance
                    and (first_distance > tolerance or second_distance > tolerance)
                ):
                    self.assertTrue(
                        interface.outside_chord_is_admissible(
                            first,
                            second,
                            tolerance=tolerance,
                        )
                    )

    def test_reciprocity_under_endpoint_reversal(self) -> None:
        forward = self.baseline
        config = forward.config
        reverse = run_curved_refraction(
            CurvedRefractionConfig(
                source=config.target,
                target=config.source,
                circle_center=config.circle_center,
                circle_radius=config.circle_radius,
                domain=config.domain,
                cell_size=config.cell_size,
                interior_points_per_side=config.interior_points_per_side,
                index_outside=config.index_outside,
                index_inside=config.index_inside,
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
        self.assertEqual(reverse.metrics.numerical_contact, forward.metrics.numerical_contact)
        self.assertEqual(reverse.metrics.interface_contact_count, 1)

    def test_user_geometry_has_no_fake_reference_or_error_metrics(self) -> None:
        run = run_curved_refraction(replace(
            CurvedRefractionConfig(), source=(-1, 4), target=(2, 1),
            domain=Rectangle(-4, 5, -4, 6), interior_points_per_side=20,
        ))
        m = run.metrics
        self.assertEqual(m.comparison_status, "no_stationary_ray")
        self.assertEqual(m.stationary_ray_count, 0)
        for name in ("continuous_contact", "continuous_optical_path", "contact_error",
                     "signed_optical_path_error", "relative_optical_path_error",
                     "exact_incidence_deg", "approximate_path_hausdorff",
                     "macro_snell_residual_normalized"):
            self.assertIsNone(getattr(m, name), name)
        self.assertAlmostEqual(m.numerical_optical_path, 4.577210337058684, places=10)
        self.assertEqual(m.interface_contact_count, 1)
        json.dumps(m.as_dict(), allow_nan=False)

    def test_existing_stationary_ray_does_not_validate_a_cheaper_graph_detour(self) -> None:
        run = run_curved_refraction(CurvedRefractionConfig(
            source=(-3, 0), target=(0.99, 0), circle_center=(0, 0), circle_radius=1,
            domain=Rectangle(-4, 2, -2, 2), cell_size=0.25, interior_points_per_side=7,
        ))
        self.assertGreater(run.metrics.stationary_ray_count, 0)
        self.assertIn(run.metrics.comparison_status, (
            "outside_branch_not_visible", "graph_cost_below_stationary_reference",
        ))
        self.assertLess(run.metrics.graph_reference_opl_difference, 0.0)
        self.assertIsNone(run.metrics.relative_optical_path_error)

    def test_equal_indices_continuous_limit_is_a_straight_ray(self) -> None:
        config = CurvedRefractionConfig(index_inside=1.0)
        contact = continuous_circle_refraction_point(
            config.source,
            config.target,
            config.interface,
            config.source_index,
            config.target_index,
        )
        direction = (
            config.target[0] - config.source[0],
            config.target[1] - config.source[1],
        )
        relative = (
            contact[0] - config.source[0],
            contact[1] - config.source[1],
        )
        cross = direction[0] * relative[1] - direction[1] * relative[0]
        self.assertLess(abs(cross), 2e-12)


if __name__ == "__main__":
    unittest.main()

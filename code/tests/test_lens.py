import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fermat_optics.lens_geometry import ParabolicLens
from fermat_optics.lens_reference import lens_stationary_hessian
from fermat_optics.problems.lens_transmission import LensConfig, run_lens
from fermat_optics.weights import RegionInterfaceOpticalWeight


class LensGeometryTests(unittest.TestCase):
    def test_exact_integral_and_reversal(self):
        lens = ParabolicLens()
        weight = RegionInterfaceOpticalWeight(1., 1.5, lens)
        self.assertAlmostEqual(weight((0., -5.), (0., 8.)), 16.)
        self.assertAlmostEqual(weight((0., 8.), (0., -5.)), 16.)
        self.assertAlmostEqual(weight((-5., 0.), (5., 0.)), 13.)

    def test_hidden_crossings_and_tangent_contact_are_rejected(self):
        lens = ParabolicLens()
        self.assertFalse(lens.chord_is_admissible((-4., 0.), (4., 0.), 1))
        self.assertFalse(lens.chord_is_admissible((-2., 3.), (2., 3.), 1))
        self.assertTrue(lens.chord_is_admissible((-2., 4.), (2., 4.), 1))
        concave = ParabolicLens(kind='biconcave')
        self.assertFalse(concave.chord_is_admissible((-2., 3.04), (2., 3.04), -1))

    def test_reference_hessian_against_independent_finite_differences(self):
        lens = ParabolicLens(curvature=.25)
        z = np.array([-.5, .2])
        A, B = np.array([-1., -5.]), np.array([1., 8.])
        def objective(v):
            P, Q = np.array(lens.point_at(v[0], 'lower')), np.array(lens.point_at(v[1], 'upper'))
            return np.linalg.norm(P-A)+1.5*np.linalg.norm(Q-P)+np.linalg.norm(B-Q)
        e = 2e-4
        numerical = np.zeros((2, 2))
        for i in range(2):
            u = np.eye(2)[i]*e
            numerical[i, i] = (objective(z+u)-2*objective(z)+objective(z-u))/e**2
        u, v = np.eye(2)*e
        numerical[0, 1] = numerical[1, 0] = (objective(z+u+v)-objective(z+u-v)-objective(z-u+v)+objective(z-u-v))/(4*e**2)
        path = (A, lens.point_at(z[0], 'lower'), lens.point_at(z[1], 'upper'), B)
        np.testing.assert_allclose(lens_stationary_hessian(path, lens, 1, 1.5), numerical, atol=3e-7)


class LensPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regular = run_lens(LensConfig())

    def test_equal_indices_give_straight_axis(self):
        r = run_lens(replace(LensConfig(), source=(0., -5.), target=(0., 8.),
                             index_inside=1., interior_points_per_side=3), with_reference=False)
        self.assertAlmostEqual(r.metrics['numerical_optical_path'], 13., places=10)
        self.assertTrue(all(abs(x) < 1e-10 for x, y in r.path_points))
        self.assertEqual(len(r.metrics['transitions']), 2)

    def test_regular_path_and_exactly_two_contacts(self):
        r = self.regular
        self.assertEqual(r.metrics['route_class'], 'two_smooth_refractions')
        self.assertEqual(len(r.metrics['contacts']), 2)
        self.assertEqual(r.metrics['comparison_status'], 'same_route_class_comparison')
        self.assertGreaterEqual(r.metrics['relative_optical_path_error'], 0.)
        self.assertLess(r.metrics['relative_optical_path_error'], .002)
        self.assertAlmostEqual(r.solution.optical_path, r.mesh.graph.path_cost(r.path))

    def test_no_retained_graph_edge_has_a_hidden_contact(self):
        graph, lens = self.regular.mesh.graph, self.regular.config.interface
        for u, neighbors in enumerate(graph.adjacency):
            for edge in neighbors:
                v, weight = edge.target, edge.weight
                if v <= u: continue
                length = math.dist(graph.points[u], graph.points[v])
                roots = lens.segment_intersection_parameters(graph.points[u], graph.points[v])
                self.assertFalse(any(1e-8/length < t < 1-1e-8/length for t in roots))
                self.assertGreater(weight, 0.)

    def test_reference_does_not_select_or_change_graph_path(self):
        with patch('fermat_optics.lens_reference.lens_stationary_references', side_effect=AssertionError('Reference called')):
            r = run_lens(LensConfig(), with_reference=False)
        self.assertEqual(r.path_points, self.regular.path_points)
        self.assertEqual(r.metrics['numerical_optical_path'], self.regular.metrics['numerical_optical_path'])

    def test_boundary_minimum_is_not_reported_as_successful_ray(self):
        r = run_lens(replace(LensConfig(), curvature=.25))
        self.assertEqual(r.metrics['comparison_status'], 'below_found_stationary_branch')
        self.assertLess(r.metrics['graph_reference_relative_gap'], 0)
        self.assertIsNone(r.metrics['relative_optical_path_error'])
        self.assertEqual(r.metrics['reference_type'], 'saddle')

    def test_free_boundary_gliding_is_detected(self):
        r = run_lens(replace(LensConfig(), index_inside=3., mode='free', interior_points_per_side=3))
        self.assertEqual(r.metrics['route_class'], 'additional_boundary_contacts')
        self.assertGreater(r.metrics['boundary_gliding_length'], 0.)
        self.assertIsNone(r.metrics['relative_optical_path_error'])

    def test_q_changes_common_graph_resolution(self):
        coarse = run_lens(replace(LensConfig(), interior_points_per_side=1), with_reference=False)
        self.assertLess(coarse.mesh.graph.node_count, self.regular.mesh.graph.node_count)
        self.assertGreaterEqual(coarse.metrics['numerical_optical_path']+1e-10,
                                self.regular.metrics['numerical_optical_path'])


if __name__ == '__main__':
    unittest.main()

from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from fermat_optics.geometry import Rectangle
from fermat_optics.parabola_geometry import ParabolicInterface
from fermat_optics.parabola_reference import stationary_parabola_references, parabola_fermat_values
from fermat_optics.problems.parabolic_refraction import ParabolicRefractionConfig, run_parabolic_refraction
from fermat_optics.weights import RegionInterfaceOpticalWeight


class ParabolaGeometryTests(unittest.TestCase):
    def test_exact_segment_integrals_and_reversal(self):
        weight = RegionInterfaceOpticalWeight(1., 1.5, ParabolicInterface())
        self.assertAlmostEqual(weight((0., 3.), (0., -1.)), 4.5)
        self.assertAlmostEqual(weight((-2., 1.), (2., 1.)), 5.)
        self.assertAlmostEqual(weight((2., 1.), (-2., 1.)), 5.)

    def test_hidden_crossing_and_tangency(self):
        curve = ParabolicInterface()
        self.assertEqual(curve.segment_intersection_parameters((-2., 1.), (2., 1.)), (.25, .75))
        self.assertFalse(curve.chord_is_admissible((-2., 1.), (2., 1.), -1))
        self.assertFalse(curve.chord_is_admissible((-1., 0.), (1., 0.), -1))
        self.assertTrue(curve.chord_is_admissible((-1., -1.), (1., -1.), -1))

    def test_two_disconnected_pieces_in_one_rectangle(self):
        curve = ParabolicInterface()
        pieces = curve.parameter_intervals(Rectangle(-2, 2, 1, 2))
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(pieces[0][0], -math.sqrt(2))
        self.assertAlmostEqual(pieces[1][1], math.sqrt(2))
        points = curve.points_in_rectangle(Rectangle(-2, 2, 1, 2), 4)
        self.assertEqual(len(points), 10)
        self.assertTrue(all(1-1e-10 <= y <= 2+1e-10 for x, y in points))


class ParabolaReferenceTests(unittest.TestCase):
    def test_constructed_snell_ray_with_shift_and_negative_curvature(self):
        for a in (1., -0.5, 0.):
            curve = ParabolicInterface(a, (.2, .3))
            P = curve.point_at(.4)
            normal = curve.normal(P)
            slope = curve.slope_at(P[0]); norm = math.hypot(1., slope)
            tangent = (1/norm, slope/norm)
            s1 = math.sin(math.radians(25)); s2 = s1/1.5
            incoming = tuple(s1*t-math.sqrt(1-s1*s1)*n for t, n in zip(tangent, normal))
            outgoing = tuple(s2*t-math.sqrt(1-s2*s2)*n for t, n in zip(tangent, normal))
            A = tuple(p-.3*s for p, s in zip(P, incoming))
            B = tuple(p+.25*s for p, s in zip(P, outgoing))
            refs = stationary_parabola_references(A, B, curve, 1., 1.5, Rectangle(-2, 2, -2, 2))
            match = min(refs, key=lambda r: math.dist(r['contact'], P))
            self.assertLess(math.dist(match['contact'], P), 1e-8)
            self.assertAlmostEqual(match['opl'], .3+1.5*.25, places=10)

    def test_repeated_stationary_root(self):
        refs = stationary_parabola_references((0, 1), (0, -1), ParabolicInterface(), 3, 1, Rectangle(-2, 2, -2, 4))
        match = min(refs, key=lambda r: abs(r['contact'][0]))
        self.assertLess(abs(match['contact'][0]), 1e-9)
        self.assertEqual(match['stationary_type'], 'degenerate')

    def test_visibility_endpoint_is_not_a_stationary_ray(self):
        refs = stationary_parabola_references((0, 1), (2, 3.8), ParabolicInterface(), 1.5, 1, Rectangle(-4, 4, -3, 12))
        self.assertEqual(refs, ())

    def test_both_minimum_and_maximum_retained(self):
        refs = stationary_parabola_references((-1, 2), (3, -1.5), ParabolicInterface(), 1.5, 1, Rectangle(-4, 4, -3, 12))
        self.assertEqual({r['stationary_type'] for r in refs}, {'local_minimum', 'local_maximum'})
        for r in refs: self.assertLess(r['snell_residual_normalized'], 1e-9)


class ParabolaPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.baseline = run_parabolic_refraction()

    def test_baseline_contacts_cost_and_independent_reference(self):
        r = self.baseline
        self.assertEqual(r.metrics['comparison_status'], 'same_route_class_comparison')
        self.assertEqual(r.metrics['contact_count'], 1)
        self.assertEqual(r.metrics['crossing_count'], 1)
        self.assertGreaterEqual(r.metrics['relative_optical_path_error'], 0)
        self.assertLess(r.metrics['relative_optical_path_error'], .002)
        self.assertAlmostEqual(r.mesh.graph.path_cost(r.path), r.solution.optical_path, places=11)

    def test_graph_edges_have_no_hidden_contacts(self):
        graph, curve = self.baseline.mesh.graph, self.baseline.config.interface
        graph.validate()
        for u, neighbors in enumerate(graph.adjacency):
            for e in neighbors:
                if e.target <= u: continue
                p, q = graph.points[u], graph.points[e.target]
                eps = 1e-8/math.dist(p, q)
                self.assertFalse(any(eps < t < 1-eps for t in curve.segment_intersection_parameters(p, q)))

    def test_reference_cannot_modify_graph_solution(self):
        with patch('fermat_optics.parabola_reference.stationary_parabola_references', side_effect=AssertionError('called')):
            result = run_parabolic_refraction(with_reference=False)
        self.assertEqual(result.path_points, self.baseline.path_points)
        self.assertEqual(result.metrics['numerical_optical_path'], self.baseline.metrics['numerical_optical_path'])

    def test_equal_indices_straight_path(self):
        c = replace(ParabolicRefractionConfig(), source=(0., 3.), target=(0., -1.), index_below=1., interior_points_per_side=3)
        r = run_parabolic_refraction(c)
        self.assertAlmostEqual(r.metrics['numerical_optical_path'], 4.)
        self.assertTrue(all(abs(x) < 1e-10 for x, y in r.path_points))
        self.assertEqual(r.metrics['contact_count'], 1)

    def test_free_mode_and_reciprocity(self):
        free = run_parabolic_refraction(replace(ParabolicRefractionConfig(), mode='free'))
        reverse = run_parabolic_refraction(replace(ParabolicRefractionConfig(), source=(3., -1.5), target=(-3., 10.)))
        self.assertAlmostEqual(free.metrics['numerical_optical_path'], self.baseline.metrics['numerical_optical_path'])
        self.assertAlmostEqual(reverse.metrics['numerical_optical_path'], self.baseline.metrics['numerical_optical_path'])
        self.assertLess(math.dist(reverse.references[0]['contact'], self.baseline.references[0]['contact']), 1e-9)

    def test_missing_reference_is_reported_without_fake_error(self):
        r = run_parabolic_refraction(replace(ParabolicRefractionConfig(), source=(0, 1), target=(2, 3.8), index_above=1.5, index_below=1))
        self.assertEqual(r.metrics['comparison_status'], 'stationary_reference_not_found')
        self.assertIsNone(r.metrics['relative_optical_path_error'])
        self.assertTrue(r.path_points)


if __name__ == '__main__': unittest.main()

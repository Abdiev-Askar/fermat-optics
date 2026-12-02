import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fermat_optics.prism_geometry import PrismBoundary
from fermat_optics.prism_reference import prism_fermat_values
from fermat_optics.problems.prism_transmission import PrismTransmissionConfig, run_prism_transmission
from fermat_optics.weights import RegionInterfaceOpticalWeight
from fermat_optics.analysis import snell_law_residual


class GeneralPrismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regular = run_prism_transmission()
        cls.vertex = run_prism_transmission(PrismTransmissionConfig(source=(-5., 1.), target=(0., -3.)))

    def test_exact_split_weight_and_reciprocity(self):
        p = PrismBoundary(((0., 0.), (0., 2.), (2., 0.)))
        w = RegionInterfaceOpticalWeight(1., 1.5, p)
        a, b = (-1., .5), (3., .5)
        self.assertAlmostEqual(w(a, b), 2.5+1.5*1.5, places=12)
        self.assertEqual(w(a, b), w(b, a))
        self.assertEqual(p.segment_intersection_parameters(a, b), (.25, .625))

    def test_hidden_crossings_touches_and_face_gliding_rejected(self):
        p = PrismBoundary(((0., 0.), (0., 2.), (2., 0.)))
        self.assertFalse(p.chord_is_admissible((-1., .5), (3., .5), 1))
        self.assertFalse(p.chord_is_admissible((-1., 1.), (1., 3.), 1))
        self.assertFalse(p.chord_is_admissible((0., .2), (0., 1.5), 0))
        self.assertTrue(p.chord_is_admissible((-.5, 1.), (0., 1.), 1))

    def test_exit_through_base_with_independent_snell_reference(self):
        r = self.regular
        self.assertEqual(r.selected_faces, (0, 2))
        self.assertEqual(r.metrics['comparison_status'], 'same_route_class_comparison')
        self.assertEqual(r.metrics['contact_count'], 2)
        self.assertLess(r.metrics['relative_optical_path_error'], .01)
        self.assertGreaterEqual(r.metrics['relative_optical_path_error'], -1e-12)
        ray = r.references[0]
        a,p,q,b = ray['path']
        for before, contact, after, face, n1, n2 in ((a,p,q,0,1.,1.5),(p,q,b,2,1.5,1.)):
            residual = snell_law_residual(before, contact, after, r.config.interface.normals[face], n1,n2)[3]
            self.assertLess(residual, 1e-9)

    def test_general_prism_reciprocity(self):
        r = self.regular
        reverse = run_prism_transmission(replace(r.config, source=r.config.target, target=r.config.source))
        self.assertEqual(reverse.selected_faces, tuple(reversed(r.selected_faces)))
        self.assertAlmostEqual(r.solution.optical_path, reverse.solution.optical_path, places=11)
        self.assertAlmostEqual(r.references[0]['opl'], reverse.references[0]['opl'], places=11)

    def test_original_left_right_continuous_reference_preserved(self):
        r = run_prism_transmission(PrismTransmissionConfig(source=(-5., 1.), target=(5., .3)))
        self.assertEqual(r.selected_faces, (0, 1))
        self.assertAlmostEqual(r.references[0]['opl'], 10.998718872498332, places=11)

    def test_lower_left_external_target(self):
        r = run_prism_transmission(PrismTransmissionConfig(source=(3., 5.), target=(-3., -4.)))
        self.assertEqual(r.selected_faces, (1, 2))
        self.assertEqual(r.metrics['comparison_status'], 'same_route_class_comparison')

    def test_vertex_minimum_is_not_a_physical_reference(self):
        r = self.vertex
        self.assertIsNotNone(r.solution)
        self.assertEqual(r.metrics['comparison_status'], 'boundary_minimum')
        self.assertEqual(r.references, ())
        self.assertIsNone(r.metrics['relative_optical_path_error'])
        self.assertTrue(all(c['status'] == 'boundary_minimum' for c in r.reference_checks))

    def test_same_visible_face_is_reported_without_crashing(self):
        r = run_prism_transmission(PrismTransmissionConfig(source=(-5., 1.), target=(-5., 2.)))
        self.assertIsNone(r.solution)
        self.assertEqual(r.path_points, ())
        self.assertEqual(r.metrics['comparison_status'], 'no_distinct_visible_face_pair')
        self.assertIsNone(r.metrics['numerical_optical_path'])

    def test_minimum_over_all_visible_pairs(self):
        r = run_prism_transmission(PrismTransmissionConfig(source=(-3., 6.), target=(3., -2.)))
        self.assertGreater(len(r.pair_solutions), 1)
        self.assertEqual(r.solution.optical_path, min(s.optical_path for _,s in r.pair_solutions))

    def test_optical_hessian_matches_finite_difference(self):
        r = self.regular
        args = (r.config.source, r.config.target, r.config.interface, (0,2), 1.,1.5)
        z = np.array([.4, .6]); step = 1e-5
        _, g, hessian = prism_fermat_values(z, *args)
        numerical = np.column_stack([(prism_fermat_values(z+step*np.eye(2)[i], *args)[1]-
                      prism_fermat_values(z-step*np.eye(2)[i], *args)[1])/(2*step) for i in range(2)])
        np.testing.assert_allclose(hessian, numerical, rtol=1e-7, atol=1e-7)
        derivative = [(prism_fermat_values(z+step*np.eye(2)[i], *args)[0]-
                       prism_fermat_values(z-step*np.eye(2)[i], *args)[0])/(2*step) for i in range(2)]
        np.testing.assert_allclose(g, derivative, rtol=1e-7, atol=1e-7)

    def test_all_used_edges_obey_material_and_contact_order(self):
        for r in (self.regular, self.vertex):
            p = r.config.interface
            r.mesh.graph.validate()
            for ids, side in zip(r.solution.segment_paths, (1,-1,1)):
                for u,v in zip(ids, ids[1:]):
                    self.assertTrue(p.chord_is_admissible(r.mesh.graph.points[u], r.mesh.graph.points[v], side, 1e-10))
            contacts = [p.tags(point, 1e-8) for point in r.path_points if p.tags(point, 1e-8)]
            self.assertEqual(contacts, [(r.selected_faces[0],), (r.selected_faces[1],)])

    def test_graph_has_no_dependency_on_reference(self):
        with patch('fermat_optics.prism_reference.prism_stationary_references', side_effect=AssertionError('must not run')):
            r = run_prism_transmission(self.regular.config, with_reference=False)
        self.assertEqual(r.path_points, self.regular.path_points)
        self.assertEqual(r.solution.optical_path, self.regular.solution.optical_path)

    def test_equal_indices_reproduce_a_straight_continuous_ray(self):
        c = PrismTransmissionConfig(source=(-5., 1.), target=(5., .3), index_inside=1.)
        r = run_prism_transmission(c)
        self.assertAlmostEqual(r.references[0]['opl'], math.dist(c.source,c.target), places=11)

    def test_vertex_order_is_geometric_not_left_right_semantics(self):
        c = self.regular.config
        r = run_prism_transmission(replace(c, vertices=tuple(reversed(c.vertices))))
        self.assertAlmostEqual(r.solution.optical_path, self.regular.solution.optical_path, places=11)
        self.assertAlmostEqual(r.references[0]['opl'], self.regular.references[0]['opl'], places=11)

    def test_inside_and_boundary_endpoints_rejected(self):
        for point in ((0.,1.),(0.,3.)):
            with self.assertRaises(ValueError):
                PrismTransmissionConfig(target=point)


if __name__ == '__main__':
    unittest.main()

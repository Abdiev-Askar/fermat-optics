import json
import math
import unittest
from dataclasses import replace

from fermat_optics.geometry import Circle
from fermat_optics.sphere_reference import sphere_transmission_rays, sphere_stationarity
from fermat_optics.problems.sphere_transmission import (
    SphereTransmissionConfig, run_sphere_transmission, sphere_summary,
)


class SphereReferenceTests(unittest.TestCase):
    def test_diameter_solution_and_other_stationary_rays(self):
        rays = sphere_transmission_rays((-4,0),(4,0),Circle((0,0),2),1,1.5)
        self.assertEqual(len(rays),3)
        self.assertAlmostEqual(rays[0].optical_path,10.0,places=12)
        self.assertLess(math.dist(rays[0].entry,(-2,0)),1e-11)
        self.assertAlmostEqual(rays[1].optical_path,61/6,places=11)
        for ray in rays:
            self.assertLess(ray.stationarity_residual,1e-10)

    def test_equal_indices_straight_path(self):
        a,b=(-4,1),(4,0)
        rays=sphere_transmission_rays(a,b,Circle((0,0),2),1,1)
        self.assertEqual(len(rays),1)
        self.assertAlmostEqual(rays[0].optical_path,math.dist(a,b),places=11)

    def test_original_geometry_reference_is_stable_under_refinement_and_reversal(self):
        circle=Circle((0,0),2)
        forward=sphere_transmission_rays((-4,1),(4,0),circle,1,1.5)
        fine=sphere_transmission_rays((-4,1),(4,0),circle,1,1.5,samples=8193)
        reverse=sphere_transmission_rays((4,0),(-4,1),circle,1,1.5)
        self.assertEqual(len(forward),1)
        self.assertEqual(len(fine),len(forward))
        self.assertEqual(len(reverse),len(forward))
        self.assertLess(math.dist(fine[0].entry,forward[0].entry),1e-10)
        self.assertLess(math.dist(reverse[0].exit,forward[0].entry),1e-10)
        self.assertAlmostEqual(forward[0].optical_path,10.734974321231645,places=10)


class SphereTraversalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=SphereTransmissionConfig(source=(-2.6,.3),target=(2.6,0))
        cls.baseline=run_sphere_transmission(cls.config)

    def test_three_regions_two_contacts_and_cost_accounting(self):
        r=self.baseline; m=r.metrics; c=r.config.interface
        r.graph.validate()
        self.assertEqual(m['entry_contact_count'],1)
        self.assertEqual(m['exit_contact_count'],1)
        self.assertTrue(m['distinct_contacts'])
        self.assertAlmostEqual(sum(m['segment_optical_paths']),m['numerical_optical_path'],places=11)
        for j, ids in enumerate(r.solution.segment_paths):
            points=[r.graph.points[u] for u in ids]
            for p in points:
                self.assertGreaterEqual(c.signed_distance(p),-1e-9) if j!=1 else self.assertLessEqual(c.signed_distance(p),1e-9)
            if j!=1:
                for a,b in zip(points,points[1:]): self.assertTrue(c.outside_chord_is_admissible(a,b))
        json.dumps(sphere_summary(r),allow_nan=False)

    def test_regular_case_has_a_reference_and_small_opl_error(self):
        m=self.baseline.metrics
        self.assertEqual(m['comparison_status'],'reference_available')
        self.assertLess(abs(m['relative_optical_path_error']),0.01)
        for ray in self.baseline.references:
            residual=sphere_stationarity(self.config.source,self.config.target,ray.entry,ray.exit,
                                        self.config.interface,1,1.5)
            self.assertLess(max(map(abs,residual)),1e-10)

    def test_reverse_traversal_preserves_cost(self):
        reverse=run_sphere_transmission(replace(self.config,source=self.config.target,target=self.config.source))
        self.assertAlmostEqual(reverse.metrics['numerical_optical_path'],self.baseline.metrics['numerical_optical_path'],places=10)
        self.assertAlmostEqual(reverse.metrics['continuous_optical_path'],self.baseline.metrics['continuous_optical_path'],places=10)

    def test_original_points_do_not_mislabel_a_boundary_minimum_as_a_ray(self):
        run=run_sphere_transmission(SphereTransmissionConfig())
        self.assertEqual(run.metrics['comparison_status'],'graph_cost_below_stationary_reference')
        self.assertLess(run.metrics['graph_reference_opl_difference'],0)
        self.assertIsNone(run.metrics['relative_optical_path_error'])
        self.assertIsNone(run.metrics['entry_contact_error'])

    def test_endpoints_must_be_outside(self):
        with self.assertRaises(ValueError): SphereTransmissionConfig(source=(0,0))


if __name__=='__main__':
    unittest.main()

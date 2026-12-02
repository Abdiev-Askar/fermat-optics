import math
import unittest
from dataclasses import replace

import numpy as np

from fermat_optics.problems.sphere_transmission import SphereTransmissionConfig, run_sphere_transmission
from fermat_optics.sphere_tools import sphere_continuous_envelope, sphere_diagnostic_record


class SphereDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = SphereTransmissionConfig(source=(-3., 1.), target=(3., -2.))
        cls.example = run_sphere_transmission(cls.config)
        cls.path_before = cls.example.solution.path
        cls.data = sphere_diagnostic_record(cls.example, profile_points=129, entry_samples=601)

    @classmethod
    def tearDownClass(cls):
        del cls.example, cls.path_before, cls.data

    def test_red_points_are_the_solver_functional_and_do_not_change_path(self):
        old = {s.second_surface_node: (s.first_surface_node, s.value)
               for s in self.example.solution.second_surface_functional}
        new = {s['exit_node']: (s['entry_node'], s['graph_opl'])
               for s in self.data['diagnostic']['graph_samples']}
        self.assertEqual(old, new)
        self.assertEqual(self.path_before, self.example.solution.path)
        self.assertEqual(min(s[1] for s in new.values()), self.example.solution.optical_path)

    def test_continuous_profile_is_below_discrete_costs(self):
        for s in self.data['diagnostic']['graph_samples']:
            self.assertLessEqual(s['continuous_envelope_opl'], s['straight_opl_at_same_contacts']+1e-8)
            self.assertLessEqual(s['straight_opl_at_same_contacts'], s['graph_opl']+1e-9)

    def test_independent_entry_refinement_is_stable_for_problem_case(self):
        beta = math.acos(self.config.radius/math.dist(self.config.target, self.config.center))
        angles = np.linspace(-beta, beta, 31)
        coarse = sphere_continuous_envelope(self.config, angles, 601)
        fine = sphere_continuous_envelope(self.config, angles, 2401)
        np.testing.assert_allclose(coarse['opl'], fine['opl'], rtol=0, atol=2e-10)

    def test_equal_indices_recover_straight_diameter_cost(self):
        config = replace(self.config, source=(-4., 0.), target=(4., 0.), index_inside=1.)
        data = sphere_continuous_envelope(config, [0.], 129)
        self.assertAlmostEqual(data['opl'][0], 8., places=11)
        self.assertFalse(data['degenerate_limit'][0])

    def test_overlapping_visibility_explicitly_reports_coincident_limit(self):
        config = replace(self.config, source=(-4., 0.), target=(-5., 0.))
        data = sphere_continuous_envelope(config, [0.], 129)
        self.assertTrue(data['degenerate_limit'][0])
        self.assertAlmostEqual(data['opl'][0], 5., places=11)

    def test_tangent_example_retains_nonstationary_minimum_and_all_found_rays(self):
        d = self.data['diagnostic']
        self.assertEqual(self.example.metrics['comparison_status'], 'graph_cost_below_stationary_reference')
        self.assertLess(d['exit_visibility_margin_deg'], 1e-7)
        self.assertGreater(max(abs(v) for v in d['straight_contact_stationarity']), .01)
        self.assertEqual(len(d['stationary_markers']), len(self.example.references))
        self.assertEqual(len(d['stationary_markers']), 3)


if __name__ == '__main__':
    unittest.main()

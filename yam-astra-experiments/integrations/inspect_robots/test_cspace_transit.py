"""Offline checks for the provisional transit search and dense acceptance."""

import unittest

import astra_run  # Loads the vendored policy imports for planned_motion.
import numpy as np

from cspace_transit import plan_transit


class TransitTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([-.4, 0., 0., 0., 0., 0., .8])
        self.goal = self.start.copy()
        self.goal[0] = .4
        self.low = np.array([-1., -1., -.05, -.05, -.05, -.05, 0.])
        self.high = -self.low
        self.high[-1] = 1.

    @staticmethod
    def rectangle_clear(path):
        return not np.any(np.all(np.abs(path[:, :2]) <= .16, axis=1))

    def plan(self, checker, *, search=True, max_steps=5400):
        return plan_transit(self.start, self.goal, self.low, self.high, checker,
                            search=search, seed=3, max_steps=max_steps)

    def test_finds_and_retimes_repeatable_detour(self):
        plan = self.plan(self.rectangle_clear)
        self.assertEqual(plan.evidence['status'], 'detour')
        self.assertFalse(plan.evidence['direct_clear'])
        self.assertTrue(self.rectangle_clear(np.vstack((self.start, plan.waypoints))))
        self.assertLessEqual(plan.evidence['route_segments'], plan.evidence['raw_segments'])
        np.testing.assert_array_equal(plan.waypoints[-1], self.goal)
        np.testing.assert_array_equal(plan.waypoints, self.plan(self.rectangle_clear).waypoints)
        increments = np.diff(np.vstack((self.start, plan.waypoints)), axis=0)
        self.assertLessEqual(np.max(np.abs(increments[:, :6])), .003 + 1e-9)
        np.testing.assert_array_equal(plan.waypoints[:, 6], np.full(len(plan.waypoints), .8))
        self.assertTrue(np.all((plan.waypoints >= self.low) & (plan.waypoints <= self.high)))

    def test_direct_only_refuses_the_same_obstacle(self):
        plan = self.plan(self.rectangle_clear, search=False)
        self.assertIsNone(plan.waypoints)
        self.assertEqual(plan.evidence['status'], 'direct_blocked')
        self.assertEqual(plan.evidence['edge_checks'], 0)

    def test_screening_edges_cannot_bypass_the_dense_check(self):
        def only_screening_paths_clear(path):
            return len(path) < 90 and self.rectangle_clear(path)

        plan = self.plan(only_screening_paths_clear)
        self.assertIsNone(plan.waypoints)
        self.assertEqual(plan.evidence['status'], 'detour_failed_dense_check')

    def test_preserves_direct_fast_path_and_enforces_step_budget(self):
        clear = lambda path: True
        direct = self.plan(clear)
        self.assertEqual(direct.evidence['status'], 'direct')
        self.assertEqual(direct.evidence['edge_checks'], 0)
        blocked = self.plan(clear, max_steps=1)
        self.assertIsNone(blocked.waypoints)
        self.assertEqual(blocked.evidence['status'], 'step_budget_exceeded')

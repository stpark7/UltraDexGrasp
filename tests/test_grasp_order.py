import random
import unittest
from pathlib import Path

import numpy as np

from isaacexec.ostbit import collision_boxes
from planner.pickplace_planner import rank_grasps
from ultradexgrasp.core.config import load_config
from ultradexgrasp.pipeline.sampling import sample_place_xy


class GraspOrderTest(unittest.TestCase):
    def test_worst_residual_wins_over_mean_and_ties_remain_stable(self):
        errors = np.array([[0., .30], [.20, .20], [.20, .18], [.08, .10]])
        indices, scores = rank_grasps(errors)
        np.testing.assert_array_equal(indices, [3, 1, 2, 0])
        np.testing.assert_allclose(scores[indices], [.10, .20, .20, .30])
        np.testing.assert_array_equal(rank_grasps(errors, 'descending')[0], [0, 1, 2, 3])

    def test_invalid_residuals_do_not_shift_source_indices(self):
        errors = np.array([[np.nan, 0.], [.5, .1], [np.inf, .2], [-np.inf, .1], [.2, .1]])
        indices, scores = rank_grasps(errors)
        np.testing.assert_array_equal(indices, [4, 1])
        np.testing.assert_allclose(scores[indices], [.2, .5])
        with self.assertRaises(ValueError):
            rank_grasps(errors, 'unknown')

    def test_default_uses_all_seeds_and_original_squeeze(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'config/pickplace.yaml')
        planner = config['planner']
        for key in ('grasp_top_n', 'grasp_final_top_n', 'num_plans'):
            self.assertIsNone(planner[key])
        self.assertEqual(planner['pregrasp_distance'], .10)
        self.assertEqual(planner['squeeze_scale_candidates'], [1.0])
        errors = np.arange(planner['num_grasp'], dtype=float)[::-1, None]
        indices, _ = rank_grasps(errors, planner['grasp_error_order'])
        np.testing.assert_array_equal(indices, np.arange(199, -1, -1))

    def test_tray_and_sampled_target_move_together(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'config/pickplace.yaml')
        tray = config['sim']['tray']
        vertices = [(-.03, -.04, 0), (.06, .04, .08)]

        def sample():
            return sample_place_xy(config, vertices, 1., [0, 0, 0, 1, 0, 0, 0], random.Random(11))

        moved = sample()
        floor, _ = collision_boxes(tray['center_xy'])['floor']
        np.testing.assert_allclose(floor[:2], [.50, -.225])
        tray['center_xy'] = [.55, -.225]
        np.testing.assert_allclose(np.subtract(moved, sample()), [-.05, 0])

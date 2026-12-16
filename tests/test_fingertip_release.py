import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from isaacexec.ostbit import FLOOR_HEIGHT, RELEASE_GAP
from planner.fingertip_collision import FingertipCollision
from planner.pickplace_planner import PickPlacePlanner
from ultradexgrasp.core.config import load_config


ROOT = Path(__file__).resolve().parents[1]
RELEASE_FAILURE = 'audit_s6_release_world_collision'


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.p = PickPlacePlanner.__new__(PickPlacePlanner)
        self.p.config = load_config(ROOT / 'config/pickplace.yaml')

    def test_retry_same_grasp_once_and_restore_next_gap(self):
        failure = {'ok': False, 'reason': RELEASE_FAILURE}
        self.p._plan_stages = Mock(side_effect=[failure, failure.copy(), {'ok': True}])
        failed = self.p._plan_candidate(6, deadline=np.inf)
        self.assertFalse(failed['ok'])
        self.assertTrue(failed['release_retried'])
        self.assertEqual(failed['release_gap'], .018)
        normal = self.p._plan_candidate(7, deadline=np.inf)
        self.assertEqual(normal['release_gap'], .008)
        self.assertEqual(self.p._plan_stages.call_args_list, [
            call(6, release_gap=.008), call(6, release_gap=.018), call(7, release_gap=.008)])

    def test_only_tray_release_world_failure_can_retry(self):
        for reason, tray, retry, deadline in [
            ('audit_s6_release_self_collision', True, .018, np.inf),
            ('audit_s5_lower_world_collision', True, .018, np.inf),
            ('audit_s2_squeeze_self_collision', True, .018, np.inf),
            (RELEASE_FAILURE, False, .018, np.inf),
            (RELEASE_FAILURE, True, None, np.inf),
            (RELEASE_FAILURE, True, .018, 0),
        ]:
            with self.subTest(reason=reason, tray=tray, retry=retry, deadline=deadline):
                self.p.config['sim']['tray'] = tray
                self.p.config['planner']['release_retry_gap'] = retry
                self.p._plan_stages = Mock(return_value={'ok': False, 'reason': reason})
                result = self.p._plan_candidate(3, deadline=deadline)
                self.assertFalse(result.get('release_retried'))
                self.p._plan_stages.assert_called_once_with(3, release_gap=RELEASE_GAP if tray else None)

    def test_retry_raises_lower_and_retreat_without_changing_commands(self):
        self.p._plan_arm_stage = Mock(return_value=np.zeros((3, 6)))
        self.p._audit_stage_path = Mock(side_effect=[None] * 6 + [RELEASE_FAILURE] + [None] * 8)
        data = np.zeros((1, 1, 3, 19))
        poses = np.tile([0., 0., 1., 1., 0., 0., 0.], (1, 3, 1))
        scene = dict(T_world_base=np.eye(4), place_xy=[.5, 0])
        result = self.p._plan_candidate(0, data, poses, np.zeros(6), poses[0, 0], scene,
                                        {}, {}, None, None, Mock(), None, deadline=np.inf)
        self.assertTrue(result['ok'] and result['release_retried'])
        goals = [c.args[1] for c in self.p._plan_arm_stage.call_args_list]
        self.assertAlmostEqual(goals[4][2], 1 + FLOOR_HEIGHT + .008)
        self.assertAlmostEqual(goals[-2][2], 1 + FLOOR_HEIGHT + .018)
        self.assertAlmostEqual(goals[-1][2], goals[-2][2] + self.p.config['planner']['retreat_height'])
        np.testing.assert_array_equal(np.unique(result['stage_ids']), np.arange(8))
        self.assertEqual(len(result['stage_ids']), sum(result['stage_lengths'].values()))


class FingertipTest(unittest.TestCase):
    def test_hull_pairs_preserve_ignored_neighbors_and_world_spheres(self):
        config = load_config(ROOT / 'config/pickplace.yaml')
        self.assertEqual(config['planner']['fingertip_self_collision'], 'convex_hull')
        names = ['right_hand_' + d + '_link2' for d in ('thumb_rota', 'index_rota', 'mid', 'ring', 'pinky')]
        config = dict(collision_link_names=['link5', *names], collision_spheres={'link5': [1]},
                      self_collision_ignore={names[2]: [names[1]]}, ee_link='right_hand_link')
        with patch('planner.fingertip_collision._load_hulls', return_value=dict.fromkeys(names)):
            checker = FingertipCollision(config, '', '', np.eye(3))
        self.assertEqual(len(checker.pairs), 9)
        self.assertNotIn((names[1], names[2]), checker.pairs)
        checker.configure(config, audit=False)
        self.assertNotIn('link_names', config)
        self.assertEqual(config['collision_spheres'], {'link5': [1]})
        self.assertNotIn('link5', config['self_collision_ignore'])
        self.assertIn(names[1], config['self_collision_ignore'][names[0]])

    def test_sphere_and_hull_hits_are_combined_per_frame(self):
        p = PickPlacePlanner.__new__(PickPlacePlanner)
        p.robot_world = Mock()
        p.robot_world.get_self_collision_distance.return_value = torch.tensor([0., 1., 0.])
        p.fingertip_collision = Mock()
        p.fingertip_collision.collides.return_value = np.array([True, False, False])
        self.assertEqual(p._self_collision_mask(Mock()).tolist(), [True, True, False])

    def test_actual_convex_distance_and_link_order(self):
        try:
            import coal
        except ImportError:
            self.skipTest('Run in the bodex environment for Coal geometry checks')
        checker = FingertipCollision.__new__(FingertipCollision)
        checker.hulls = {'a': coal.Box(10., 10., 10.), 'b': coal.Box(10., 10., 10.)}
        checker.pairs = [('a', 'b')]
        poses = torch.zeros((3, 3, 3))
        poses[:, 2, 0] = torch.tensor([.020, .009, .012])
        state = SimpleNamespace(link_names=['b', 'palm', 'a'], links_position=poses,
                                links_quaternion=torch.tensor([1., 0., 0., 0.]).repeat(3, 3, 1))
        self.assertEqual(checker.collides(state).tolist(), [False, True, False])

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch

from isaacexec.robot_const import RB5_ARM_JOINT_ORDER, XHAND_RIGHT_DEFAULT_JOINT_ORDER, XHAND_RIGHT_HOME_JOINT
from planner.pickplace_planner import PickPlacePlanner
from ultradexgrasp.pipeline.collector import execute_grasp


class SqueezeTest(unittest.TestCase):
    def test_contact_path_and_execution_are_independent(self):
        p = PickPlacePlanner.__new__(PickPlacePlanner)
        p.config = {'planner': dict(squeeze_collision_pose='contact', lift_height=.15,
                                    place_hover=.02, retreat_height=.12), 'sim': {'control_hz': 30}}
        p._audit_stage_path = Mock(return_value=None)
        p._plan_arm_stage = Mock(return_value=np.zeros((3, 6)))
        data = np.zeros((1, 1, 3, 19))
        data[0, 0, :, 7:] = np.array([.5, .6, .7])[:, None]
        poses = np.tile([0., 0., 1., 1., 0., 0., 0.], (1, 3, 1))
        scene = dict(T_world_base=np.eye(4), place_xy=[.5, 0])
        for policy in ('contact', 'command'):
            with self.subTest(policy=policy):
                p.config['planner']['squeeze_collision_pose'] = policy
                p._audit_stage_path.reset_mock()
                p._plan_arm_stage.reset_mock()
                result = p._plan_stages(0, data, poses, np.zeros(6), poses[0, 0], scene,
                                        {}, {}, None, None, Mock(), None)
                self.assertTrue(result['ok'])
                target = .6 if policy == 'contact' else .7
                audits = [c.args[3] for c in p._audit_stage_path.call_args_list]
                np.testing.assert_allclose(audits[0][0], XHAND_RIGHT_HOME_JOINT)
                np.testing.assert_allclose(audits[2][0], .5)
                for stage in range(2, 6):
                    np.testing.assert_allclose(audits[stage][-1], target)
                    np.testing.assert_allclose(result['hand_q'][result['stage_ids'] == stage][-1], .7)
                for call in p._plan_arm_stage.call_args_list[2:5]:
                    np.testing.assert_allclose(call.args[2], target)
                np.testing.assert_allclose(audits[6][0], target)
                np.testing.assert_allclose(audits[6][-1], audits[0][-1])
                np.testing.assert_allclose(result['key_hand_q'][2], .7)
                np.testing.assert_allclose(result['hand_q'][result['stage_ids'] == 6][0],
                                           .7 + (audits[0][-1] - .7) / 23)

    def test_audit_uses_observations_in_urdf_axes_and_curobo_order(self):
        p = PickPlacePlanner.__new__(PickPlacePlanner)
        p.torch = torch
        p.tensor_args = Mock()
        p.tensor_args.to_device.side_effect = lambda tensor: tensor
        p.robot_world = Mock()
        p.robot_world.get_self_collision_distance.return_value = torch.tensor([[0.], [.004], [0.]])
        p.hand_default_2_rw = list(reversed(range(12)))
        arm = np.arange(18, dtype=np.float32).reshape(3, 6)
        hand = np.arange(36, dtype=np.float32).reshape(3, 12)
        with TemporaryDirectory() as directory:
            file = Path(directory) / 'episode.npz'
            np.savez(file, arm_q=arm, hand_q=hand, arm_joint_names=RB5_ARM_JOINT_ORDER,
                     hand_joint_names=XHAND_RIGHT_DEFAULT_JOINT_ORDER, action=np.zeros((3, 18)))
            self.assertEqual(p.audit_recording(file), dict(ok=True, frames=3, collision_frames=1, first_frame=1))
            observed = p.robot_world.get_kinematics.call_args.args[0].numpy()
            expected = hand.copy()
            expected[:, 3] *= -1
            np.testing.assert_array_equal(observed, np.column_stack((arm, expected[:, ::-1])))
            with np.load(file) as saved:
                np.testing.assert_array_equal(saved['hand_q'], hand)
            p.robot_world.get_self_collision_distance.return_value = torch.tensor([0., float('nan'), 0.])
            with self.assertRaisesRegex(ValueError, 'Invalid cuRobo'):
                p.audit_recording(file)

    def test_observed_collision_rejects_staged_success(self):
        scene = dict(object_pose_world=[0, 0, 0, 1, 0, 0, 0], object_dir='obj',
                     scale=.1, collision_approximation='convexHull', place_xy=[0, 0])
        execw = Mock()
        execw.call.side_effect = [dict(ok=True, settled=True, object_pose_world=scene['object_pose_world']),
                                  dict(ok=True, success=True, num_frames=2)]
        planw = Mock()
        planw.call.return_value = dict(ok=True, frames=2, collision_frames=1, first_frame=1)
        self.assertEqual(execute_grasp(execw, {'plan_path': 'test'}, 0, scene, 'tmp', .005, .08,
                                       audit_worker=planw), 'observed_self_collision')
        planw.call.assert_called_once_with({'op': 'audit_recording', 'episode_path': 'tmp/g00/episode.npz'})

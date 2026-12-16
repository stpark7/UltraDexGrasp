import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from isaacexec.worker import do_execute


class BowlCarryTest(unittest.TestCase):
    def run_grasp(self, *, slip=0., code='ycb_bowl', mid_height=.15):
        # The bowl lands at the target even if it slips away on the last lower command.
        stage = np.array([0, 3, 4, 4, 5, 6, 6, 8])
        bowl = np.zeros((len(stage), 7))
        bowl[:, 3] = 1
        bowl[:, 2] = [0, 0, .15, mid_height, .15, .02, 0, 0]
        wrist = bowl.copy()
        wrist[:, 0] = .1
        # Rigid 90 degree rotation around the bowl, then a slip and a normal retreat.
        wrist[3:5, :2] = [0, .1]
        wrist[3:5, 3:] = [2**-.5, 0, 0, 2**-.5]
        wrist[5, 2] += slip
        wrist[6:, 2] += .2
        rec = Mock(buf=dict(object_pose=bowl, wrist_pose=wrist, stage_ids=stage))
        rec.__len__ = lambda _: len(stage)
        rec.save.return_value = {}
        info = dict(obj0=bowl[0], final=bowl[-1], final_vel=np.zeros(6),
                    max_z_rise=.15, moved_early=False, steps_executed=7)
        cfg = dict(pickplace=dict(place_tol_xy=.04, lift_success_thresh=.08,
                                  max_carry_drift_by_code={'ycb_bowl': .03}))
        with TemporaryDirectory() as tmp, patch('isaacexec.worker.execute_plan', return_value=(rec, info)):
            path = tmp + '/plan.npz'
            np.savez(path, arm_q=[], hand_q=[], stage_ids=stage)
            cmd = dict(plan_npz=path, place_xy=[0, 0], out_dir=tmp)
            result = do_execute(Mock(init_qpos=[[]], control_hz=30, object_code=code), cmd, cfg)
        self.assertEqual(rec.save.called, result['success'])
        return result

    def test_accidental_landing_does_not_hide_lost_grasp(self):
        result = self.run_grasp(slip=.08)
        self.assertTrue(result['placed'])
        self.assertFalse(result['success'])
        self.assertAlmostEqual(result['carry']['max_drift_m'], .08)

    def test_hand_rotation_and_post_release_motion_are_not_slip(self):
        result = self.run_grasp()
        self.assertTrue(result['success'])
        self.assertAlmostEqual(result['carry']['max_drift_m'], 0.)

    def test_unconfigured_objects_keep_old_criteria(self):
        result = self.run_grasp(slip=.08, code='ycb_mug')
        self.assertTrue(result['success'])
        self.assertNotIn('carry', result)

    def test_transient_height_loss_even_when_no_slip(self):
        result = self.run_grasp(mid_height=.06)
        self.assertFalse(result['success'])
        self.assertAlmostEqual(result['carry']['max_drift_m'], 0.)
        self.assertAlmostEqual(result['carry']['min_transport_rise_m'], .06)


class BowlPlannerTest(unittest.TestCase):
    def test_profile_only_matches_calibrated_bowl(self):
        from planner.bowl import use_bowl_profile
        scene = dict(object_dir='/tmp/ycb_bowl', object_scale=.1183,
                     object_pose_world=[0, 0, .87, 1, 0, 0, 0])
        cfg = {'bowl_grasp': 'deep'}
        self.assertTrue(use_bowl_profile(cfg, scene))
        self.assertFalse(use_bowl_profile({}, scene))
        self.assertFalse(use_bowl_profile(cfg, dict(scene, object_scale=.08)))
        self.assertFalse(use_bowl_profile(cfg, dict(scene, object_dir='/tmp/ycb_mug')))
        self.assertFalse(use_bowl_profile(cfg, dict(scene, object_pose_world=[0, 0, 1, 0, 1, 0, 0])))

    def test_opposing_fingers_below_rim_on_every_yaw(self):
        from planner.bowl import bowl_candidates
        from scipy.spatial.transform import Rotation
        from xml.etree import ElementTree
        from pathlib import Path
        from isaacexec.robot_const import XHAND_RIGHT_DEFAULT_JOINT_ORDER

        # Independent FK of the fingertip sphere centers in the original hand frame.
        path = Path(__file__).resolve().parents[1] / 'asset/curobo_rb5/bodex_xhand_wrist_calibration.urdf'
        if not path.is_file():
            self.skipTest('requires planner assets')
        center = np.array([.3, -.55, .87438])
        poses, angles = bowl_candidates(center, 200)
        self.assertGreaterEqual(len(np.unique(angles)), 8)
        self.assertEqual(poses.shape, (len(angles), 1, 3, 19))
        self.assertTrue(np.isfinite(poses).all())
        contact = poses[:, 0, 1].astype(float)
        tf = {'base': (contact[:, :3] - center,
                       Rotation.from_quat(contact[:, 3:7], scalar_first=True).as_matrix())}
        for joint in ElementTree.parse(path).findall('joint'):
            parent = joint.find('parent').get('link')
            if parent not in tf:
                continue
            origin = joint.find('origin')
            p, r = tf[parent]
            p = p + r @ np.fromstring(origin.get('xyz'), sep=' ')
            r = r @ Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
            if joint.get('type') == 'revolute':
                i = XHAND_RIGHT_DEFAULT_JOINT_ORDER.index(joint.get('name'))
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                r = r @ Rotation.from_rotvec(contact[:, 7 + i, None] * axis).as_matrix()
            tf[joint.find('child').get('link')] = p, r
        for digit in ('thumb_rota', 'index_rota', 'mid', 'ring', 'pinky'):
            p, r = tf[f'right_hand_{digit}_link2']
            thumb = digit == 'thumb_rota'
            tip = p + r @ ([.032, 0, -.002] if thumb else [0, .001, -.035])
            depth = .029378 - tip[:, 2]
            radius = np.linalg.norm(tip[:, :2], axis=1)
            self.assertTrue((depth > .012).all(), (digit, depth))
            self.assertTrue((radius > .075).all() if thumb else (radius < .070).all())
        self.assertEqual(len(bowl_candidates(center, 1)[0]), 1)

    def test_uncapped_plans_stay_in_the_calibrated_right_arm_sector(self):
        from planner.bowl import bowl_candidates
        poses, angles = bowl_candidates(np.zeros(3), 200)
        self.assertEqual(len(angles), len(set(angles)))
        self.assertTrue(np.all((95 <= angles) & (angles <= 200)))
        azimuth = np.rad2deg(np.arctan2(poses[:, 0, 1, 1], poses[:, 0, 1, 0])) % 360
        np.testing.assert_allclose(azimuth, angles, atol=2.)

    def test_transport_rejects_midpath_flip_despite_matching_endpoints(self):
        from planner.bowl import wrist_path_ok
        start = [1., 0, 0, 0]
        self.assertFalse(wrist_path_ok([start, [0, 0, 0, 1], start]))
        self.assertTrue(wrist_path_ok([start, [-1, 0, 0, 0], start]))
        self.assertFalse(wrist_path_ok([start, [np.nan, 0, 0, 1], start]))

    def test_lateral_detour_while_closing_is_rejected(self):
        from planner.bowl import close_path_ok
        self.assertTrue(close_path_ok([[0, 0, 0], [.01, 0, .06], [0, 0, .1]]))
        self.assertFalse(close_path_ok([[0, 0, 0], [.032, 0, .06], [0, 0, .1]]))
        self.assertFalse(close_path_ok([[0, 0, 0], [0, 0, .13], [0, 0, .1]]))

    def test_release_clears_lip_without_full_thumb_sweep(self):
        from unittest.mock import Mock
        from planner.pickplace_planner import PickPlacePlanner
        from planner.bowl import bowl_candidates
        p = PickPlacePlanner.__new__(PickPlacePlanner)
        p.config = {'planner': dict(bowl_grasp='deep', lift_height=.15, place_hover=.02,
                                    retreat_height=.12, squeeze_collision_pose='contact')}
        p.tensor_args = Mock()
        p._plan_arm_stage = Mock(return_value=np.zeros((3, 6)))
        p._audit_stage_path = Mock(return_value=None)
        scene = dict(object_dir='ycb_bowl', object_scale=.1183, object_pose_world=[0, 0, 1, 1, 0, 0, 0],
                     T_world_base=np.eye(4), place_xy=[.5, 0])
        data, _ = bowl_candidates(np.array([0, 0, 1]), 1)
        poses = data[:, 0, :, :7]
        with patch.dict('sys.modules', {'curobo.rollout.cost.pose_cost': Mock()}):
            result = p._plan_stages(0, data, poses, np.zeros(6), np.array(scene['object_pose_world']),
                                    scene, {}, {}, None, None, Mock(), None)
        pre, grasp, squeeze = result['key_hand_q']
        released = result['hand_q'][result['stage_ids'] == 6][-1]
        np.testing.assert_allclose(released, grasp + .2 * (pre - grasp), atol=1e-6)
        np.testing.assert_allclose(result['hand_q'][-1], released)
        np.testing.assert_allclose(result['hand_q'][result['stage_ids'] == 5][-1], squeeze)
        self.assertFalse(np.allclose(released, grasp))
        self.assertTrue(result['hand_q'][0, 3] > 0)

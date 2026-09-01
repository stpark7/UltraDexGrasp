import types
import unittest

import numpy as np

from planner.pickplace_planner import PickPlacePlanner, XHAND_HOME


class Placeholder:
    pass


class FakePlanConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class StagePolicyHarness:
    def __init__(self, fail_plan_indices=(), audit_failure=None):
        self.planner = PickPlacePlanner.__new__(PickPlacePlanner)
        self.planner.config = {
            'planner': {
                'lift_height': 0.15,
                'place_hover': 0.02,
                'retreat_height': 0.12,
                'near_table_collision_activation_distance': 0.001,
            },
        }
        self.planner._last_status = 'fake_failure'
        self.plan_calls = []
        self.audit_calls = []
        self.fail_plan_indices = set(fail_plan_indices)
        self.audit_failure = audit_failure

        def fake_plan(planner, start_q, goal_pq, hand_lock_q, world_dict,
                      Pose, JointState, plan_cfg, WorldConfig,
                      collision_activation_distance=None):
            call_index = len(self.plan_calls)
            call = {
                'index': call_index,
                'start_q': np.asarray(start_q, dtype=float).copy(),
                'goal_pq': np.asarray(goal_pq, dtype=float).copy(),
                'hand_lock_q': np.asarray(hand_lock_q, dtype=float).copy(),
                'world': world_dict,
                'activation': collision_activation_distance,
            }
            self.plan_calls.append(call)
            if call_index in self.fail_plan_indices:
                return None
            start = call['start_q']
            delta = 0.01 * (call_index + 1)
            return np.stack([start + delta, start + 2.0 * delta])

        def fake_audit(planner, stage_id, stage_name, arm_q, hand_q,
                       world_dict, WorldConfig):
            call = {
                'stage_id': stage_id,
                'stage_name': stage_name,
                'arm_q': np.asarray(arm_q, dtype=float).copy(),
                'hand_q': np.asarray(hand_q, dtype=float).copy(),
                'world': world_dict,
            }
            self.audit_calls.append(call)
            if self.audit_failure and stage_id == self.audit_failure[0]:
                return self.audit_failure[1]
            return None

        self.planner._plan_arm_stage = types.MethodType(fake_plan, self.planner)
        self.planner._audit_stage_path = types.MethodType(fake_audit, self.planner)

        self.world_with_obj = {
            'mesh': {'object': {}},
            'cuboid': {'table': {}},
        }
        self.world_table_only = {'cuboid': {'table': {}}}
        self.data_all = np.zeros((1, 1, 3, 19), dtype=float)
        self.data_all[0, 0, 0, 7:] = 0.30
        self.data_all[0, 0, 1, 7:] = 0.60
        self.data_all[0, 0, 2, 7:] = 0.80
        self.expected_key_qposes = self.data_all[0, 0, :, 7:].copy()
        more_open = np.where(
            np.abs(XHAND_HOME) < np.abs(self.expected_key_qposes[1]),
            XHAND_HOME,
            self.expected_key_qposes[1],
        )
        self.expected_key_qposes[1] = self.expected_key_qposes[0]
        self.expected_key_qposes[0] = (
            self.expected_key_qposes[1]
            - (self.expected_key_qposes[1] - more_open) * 2 / 3
        )
        self.key_pose_base = np.zeros((1, 3, 7), dtype=float)
        self.key_pose_base[..., 3] = 1.0
        self.start_arm_q = np.zeros(6, dtype=float)
        self.obj_pose_w = np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0])
        self.scene = {
            'T_world_base': np.eye(4),
            'place_xy': [0.2, -0.1],
        }

    def run(self):
        return self.planner._plan_stages(
            0,
            self.data_all,
            self.key_pose_base,
            self.start_arm_q,
            self.obj_pose_w,
            self.scene,
            self.world_with_obj,
            self.world_table_only,
            Placeholder,
            Placeholder,
            FakePlanConfig,
            Placeholder,
        )

    def audit_for(self, stage_id):
        return next(call for call in self.audit_calls if call['stage_id'] == stage_id)


class PickPlaceStagePolicyTest(unittest.TestCase):
    def test_approach_failure_makes_one_pick_world_attempt_and_no_audit(self):
        harness = StagePolicyHarness(fail_plan_indices={0})

        result = harness.run()

        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'plan_s0_approach')
        self.assertEqual(len(harness.plan_calls), 1)
        self.assertIs(harness.plan_calls[0]['world'], harness.world_with_obj)
        self.assertEqual(harness.audit_calls, [])

    def test_close_uses_table_world_and_audits_actual_hand_motion(self):
        harness = StagePolicyHarness()

        result = harness.run()

        self.assertTrue(result['ok'])
        close_plan = harness.plan_calls[1]
        close_audit = harness.audit_for(1)
        self.assertIs(close_plan['world'], harness.world_table_only)
        self.assertAlmostEqual(close_plan['activation'], 0.001)
        np.testing.assert_allclose(
            close_plan['hand_lock_q'], harness.expected_key_qposes[0])
        np.testing.assert_allclose(
            close_audit['hand_q'][0], harness.expected_key_qposes[0])
        np.testing.assert_allclose(
            close_audit['hand_q'][-1], harness.expected_key_qposes[1])
        self.assertEqual(len(close_audit['arm_q']), len(close_audit['hand_q']))

    def test_squeeze_audits_grasp_to_squeeze_with_stationary_arm(self):
        harness = StagePolicyHarness()

        result = harness.run()

        squeeze = harness.audit_for(2)
        self.assertIs(squeeze['world'], harness.world_table_only)
        np.testing.assert_allclose(
            squeeze['arm_q'],
            np.tile(squeeze['arm_q'][0], (len(squeeze['arm_q']), 1)),
        )
        np.testing.assert_allclose(
            squeeze['hand_q'][0], harness.expected_key_qposes[1])
        np.testing.assert_allclose(
            squeeze['hand_q'][-1], harness.expected_key_qposes[2])
        self.assertEqual(len(squeeze['arm_q']), len(squeeze['hand_q']))

    def test_lift_failure_has_one_table_attempt_locked_at_squeeze(self):
        harness = StagePolicyHarness(fail_plan_indices={2})

        result = harness.run()

        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'plan_s3_lift')
        self.assertEqual(len(harness.plan_calls), 3)
        lift_call = harness.plan_calls[2]
        self.assertIs(lift_call['world'], harness.world_table_only)
        self.assertAlmostEqual(lift_call['activation'], 0.001)
        expected_squeeze = harness.data_all[0, 0, 2, 7:]
        np.testing.assert_allclose(lift_call['hand_lock_q'], expected_squeeze)

    def test_stage_audit_failure_is_returned_before_next_stage(self):
        reason = 'audit_s1_close_world_collision'
        harness = StagePolicyHarness(audit_failure=(1, reason))

        result = harness.run()

        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], reason)
        self.assertEqual(len(harness.plan_calls), 2)
        self.assertEqual([call['stage_id'] for call in harness.audit_calls], [0, 1])


if __name__ == '__main__':
    unittest.main()

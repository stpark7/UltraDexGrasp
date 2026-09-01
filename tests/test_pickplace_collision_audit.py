import unittest

import numpy as np
import torch

from planner.pickplace_planner import PickPlacePlanner


class FakeWorldConfig:
    @staticmethod
    def from_dict(world):
        return world


class FakeTensorArgs:
    @staticmethod
    def to_device(value):
        return value


class FakeRobotWorld:
    def __init__(self):
        self.updated_world = None
        self.last_q = None
        self.clear_count = 0
        self.world_value = 0.0
        self.self_value = 0.0

    def clear_world_cache(self):
        self.clear_count += 1

    def update_world(self, world):
        self.updated_world = world

    def get_world_self_collision_distance_from_joints(self, q):
        self.last_q = q.detach().cpu().clone()
        count = len(q)
        world = torch.full((count,), self.world_value, dtype=torch.float32)
        self_collision = torch.full((count,), self.self_value, dtype=torch.float32)
        return world, self_collision


class PickPlaceCollisionAuditTest(unittest.TestCase):
    def setUp(self):
        self.planner = PickPlacePlanner.__new__(PickPlacePlanner)
        self.planner.config = {
            'planner': {
                'collision_audit_max_joint_step': 0.02,
            },
        }
        self.planner.torch = torch
        self.planner.tensor_args = FakeTensorArgs()
        self.planner.robot_world = FakeRobotWorld()
        self.planner.hand_default_2_rw = list(range(12))
        self.table_world = {
            'cuboid': {
                'table': {
                    'dims': [3.0, 3.0, 0.2],
                    'pose': [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                },
            },
        }
        self.arm = np.zeros((2, 6), dtype=float)
        self.hand = np.zeros((2, 12), dtype=float)
        self.hand[1, 0] = 0.05

    def audit(self, stage_id=2, stage_name='squeeze'):
        return self.planner._audit_stage_path(
            stage_id,
            stage_name,
            self.arm,
            self.hand,
            self.table_world,
            FakeWorldConfig,
        )

    def test_queries_dense_combined_18dof_path_in_requested_world(self):
        reason = self.audit()

        self.assertIsNone(reason)
        self.assertGreater(self.planner.robot_world.last_q.shape[0], len(self.arm))
        self.assertEqual(self.planner.robot_world.last_q.shape[1], 18)
        self.assertIs(self.planner.robot_world.updated_world, self.table_world)
        self.assertEqual(self.planner.robot_world.clear_count, 1)

    def test_world_collision_returns_stage_specific_reason(self):
        self.planner.robot_world.world_value = 0.001

        reason = self.audit(stage_id=1, stage_name='close')

        self.assertEqual(reason, 'audit_s1_close_world_collision')

    def test_self_collision_returns_stage_specific_reason(self):
        self.planner.robot_world.self_value = 0.001

        reason = self.audit()

        self.assertEqual(reason, 'audit_s2_squeeze_self_collision')

    def test_world_collision_takes_precedence(self):
        self.planner.robot_world.world_value = 0.001
        self.planner.robot_world.self_value = 0.001

        reason = self.audit(stage_id=3, stage_name='lift')

        self.assertEqual(reason, 'audit_s3_lift_world_collision')

    def test_rejects_empty_world_audit(self):
        with self.assertRaisesRegex(ValueError, 'world_dict'):
            self.planner._audit_stage_path(
                1,
                'close',
                self.arm,
                self.hand,
                None,
                FakeWorldConfig,
            )


if __name__ == '__main__':
    unittest.main()


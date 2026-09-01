import json
import os
import unittest

import numpy as np
import yaml

from planner.pickplace_planner import PickPlacePlanner, mat_to_pq, pq_to_mat


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPISODE_DIR = os.path.join(
    REPO_ROOT,
    'outputs',
    'pickplace',
    'batch1_20260828',
    'core_bowl_12ddb18397a816c8948bef6886fb4ac',
    'ep00',
    'g00',
)


@unittest.skipUnless(
    os.environ.get('RUN_CUROBO_GPU_REGRESSION') == '1',
    'set RUN_CUROBO_GPU_REGRESSION=1 for real cuRobo regression',
)
class RecordedBowlCollisionGpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(REPO_ROOT, 'config', 'pickplace.yaml')) as f:
            cls.config = yaml.safe_load(f)
        cls.planner = PickPlacePlanner(cls.config, repo_root=REPO_ROOT)

        with open(os.path.join(EPISODE_DIR, 'meta.json')) as f:
            cls.meta = json.load(f)
        cls.plan = np.load(os.path.join(EPISODE_DIR, 'plan.npz'))

        table_height = float(cls.config['sim']['table_height'])
        table_world_pose = np.array(
            [0.55, 0.0, table_height - 0.1, 1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        T_world_base = np.asarray(cls.meta['T_world_base'], dtype=float).reshape(4, 4)
        table_base_pose = mat_to_pq(np.linalg.inv(T_world_base) @ pq_to_mat(table_world_pose))
        cls.world_table_only = {
            'cuboid': {
                'table': {
                    'dims': [3.0, 3.0, 0.2],
                    'pose': table_base_pose.tolist(),
                },
            },
        }

        from curobo.geom.types import WorldConfig
        cls.WorldConfig = WorldConfig

    @classmethod
    def tearDownClass(cls):
        cls.plan.close()

    def test_old_successful_bowl_close_is_rejected_by_new_audit(self):
        stage_ids = self.plan['stage_ids']
        close_indices = np.flatnonzero(stage_ids == 1)
        self.assertGreater(len(close_indices), 0)
        source_index = int(close_indices[0]) - 1
        self.assertGreaterEqual(source_index, 0)

        close_arm = np.vstack([
            self.plan['arm_q'][source_index],
            self.plan['arm_q'][close_indices],
        ])
        close_hand = np.vstack([
            self.plan['hand_q'][source_index],
            self.plan['hand_q'][close_indices],
        ])
        reason = self.planner._audit_stage_path(
            1,
            'close',
            close_arm,
            close_hand,
            self.world_table_only,
            self.WorldConfig,
        )

        self.assertEqual(reason, 'audit_s1_close_world_collision')


if __name__ == '__main__':
    unittest.main()


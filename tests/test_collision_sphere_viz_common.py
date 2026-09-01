import unittest

import numpy as np

from tools.collision_sphere_viz_common import (
    assemble_joint_frames,
    orbit_camera_poses,
    transform_sphere_centers,
    validate_sphere_frames,
)


class CommonTest(unittest.TestCase):
    def test_assemble_joint_frames_uses_names(self):
        out = assemble_joint_frames(
            np.array([[1.0, 2.0]]),
            np.array([[3.0, 4.0]]),
            ["a1", "a0"],
            ["h1", "h0"],
            ["a0", "a1", "h0", "h1"],
        )
        np.testing.assert_allclose(out, [[2.0, 1.0, 4.0, 3.0]])

    def test_validate_sphere_frames_requires_86_positive_spheres(self):
        good = np.ones((2, 86, 4), dtype=np.float32)
        validate_sphere_frames(good)
        with self.assertRaisesRegex(ValueError, "expected 86"):
            validate_sphere_frames(good[:, :-1])
        good[0, 0, 3] = 0.0
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_sphere_frames(good)

    def test_transform_applies_base_then_display_offset(self):
        spheres = np.array([[[1.0, 0.0, 0.0, 0.2]]])
        T = np.eye(4)
        T[:3, 3] = [0.0, 2.0, 3.0]
        out = transform_sphere_centers(spheres, T, [10.0, 0.0, 0.0])
        np.testing.assert_allclose(out[0, 0], [11.0, 2.0, 3.0, 0.2])

    def test_orbit_is_closed_and_looks_at_center(self):
        pos, quat = orbit_camera_poses(241, [0.55, 0.0, 0.9], 2.4, 1.4)
        np.testing.assert_allclose(pos[0], pos[-1], atol=1e-6)
        self.assertEqual(quat.shape, (241, 4))
        np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-6)

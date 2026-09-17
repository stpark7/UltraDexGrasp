"""선속도 기준점 변환 (episode.lin_vel_at_origin) 단위 테스트.

PhysX 는 pose 를 바디 원점으로, 선속도를 COM 기준으로 준다. 기록 시점에 선속도를 pose 와 같은 점으로
되돌리는 것이 vel_reference = 'link_origin' 규약이고, 그 수식이 여기서 검증된다.
tools/replay_episode.py 의 데이터측 검사(wrist/tcp 강체 관계)와 같은 항등식을 쓴다.
"""
import unittest

import numpy as np

from isaacexec.episode import VEL_REFERENCE, lin_vel_at_origin


def quat_z(theta):
    """z축 회전 쿼터니언 (wxyz)."""
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])


class LinVelAtOriginTest(unittest.TestCase):
    def test_no_rotation_is_identity(self):
        """각속도가 0이면 COM 이 어디 있든 두 점의 속도가 같다."""
        v = lin_vel_at_origin([0.3, -0.2, 0.1], [0, 0, 0], quat_z(0.7), [0.05, -0.02, 0.09])
        np.testing.assert_allclose(v, [0.3, -0.2, 0.1])

    def test_com_at_origin_is_identity(self):
        """COM 이 바디 원점이면 회전해도 변환이 없다."""
        v = lin_vel_at_origin([0.3, -0.2, 0.1], [1.0, 2.0, -3.0], quat_z(0.7), [0, 0, 0])
        np.testing.assert_allclose(v, [0.3, -0.2, 0.1])

    def test_pure_spin_about_body_origin(self):
        """원점 고정 회전: COM 은 w x r 로 움직이고 원점 속도는 0 이어야 한다."""
        w = np.array([0.0, 0.0, 2.0])
        com_local = np.array([0.1, 0.0, 0.0])
        v_com = np.cross(w, com_local)                      # 단위 쿼터니언이라 로컬 = 월드
        v = lin_vel_at_origin(v_com, w, [1, 0, 0, 0], com_local)
        np.testing.assert_allclose(v, [0, 0, 0], atol=1e-12)

    def test_rotation_is_applied_to_com_offset(self):
        """COM 오프셋은 링크 로컬 값이므로 바디 자세로 회전시켜 써야 한다."""
        w = np.array([0.0, 0.0, 1.0])
        com_local = np.array([0.1, 0.0, 0.0])
        # 바디가 z로 +90° 돌아 있으면 COM 은 월드 +y 쪽에 있다 → w x r_world = (-0.1, 0, 0)
        v = lin_vel_at_origin([0, 0, 0], w, quat_z(np.pi / 2), com_local)
        np.testing.assert_allclose(v, [0.1, 0.0, 0.0], atol=1e-12)

    def test_round_trip(self):
        """역변환(부호 반전)으로 COM 속도를 정확히 복원할 수 있다 — 정보 손실이 없다."""
        rng = np.random.default_rng(0)
        for _ in range(20):
            v_com = rng.normal(size=3)
            w = rng.normal(size=3)
            com_local = rng.normal(size=3) * 0.1
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            v_origin = lin_vel_at_origin(v_com, w, q, com_local)
            back = lin_vel_at_origin(v_origin, -w, q, com_local)
            np.testing.assert_allclose(back, v_com, atol=1e-12)

    def test_rigid_pair_identity_holds_only_at_origins(self):
        """replay_episode 의 검사 근거: 한 강체 위 두 링크의 '원점' 속도는
        v_a - v_b = w x (p_a - p_b) 를 만족한다. COM 기준 값으로는 만족하지 않는다."""
        rng = np.random.default_rng(1)
        w = np.array([0.0, 0.0, 3.0])
        q = quat_z(0.0)
        p_a, p_b = np.array([0.5, 0.2, 1.0]), np.array([0.5, 0.2 + 0.0669, 1.0])
        com_a, com_b = np.array([0.01, -0.02, 0.05]), np.array([0.0, 0.03, -0.01])
        v_ref = rng.normal(size=3)                           # 강체 기준점 속도
        # 각 링크 COM 의 월드 속도 (PhysX 가 주는 값)
        v_com_a = v_ref + np.cross(w, p_a + com_a)
        v_com_b = v_ref + np.cross(w, p_b + com_b)
        lhs_com = v_com_a - v_com_b
        rhs = np.cross(w, p_a - p_b)
        self.assertGreater(np.linalg.norm(lhs_com - rhs), 1e-3)   # COM 기준이면 어긋난다
        v_a = lin_vel_at_origin(v_com_a, w, q, com_a)
        v_b = lin_vel_at_origin(v_com_b, w, q, com_b)
        np.testing.assert_allclose(v_a - v_b, rhs, atol=1e-12)    # 원점 기준이면 정확히 성립

    def test_vel_reference_constant(self):
        self.assertEqual(VEL_REFERENCE, 'link_origin')


if __name__ == '__main__':
    unittest.main()

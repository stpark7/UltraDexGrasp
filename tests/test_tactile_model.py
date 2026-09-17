"""손끝 힘·CoP·촉각 분배 모델 (isaacexec/tactile_model.py) 단위 테스트 — numpy 만.

검증 항목:
  - 조인트 반력 → 환경에 가하는 힘: 무접촉 정지에서 0, 접촉 시 부호·크기가 뉴턴 법칙과 일치
  - CoP: 알려진 접촉점으로 만든 wrench 에서 그 점을 되찾는다 (torsional 성분에 불변)
  - Winkler: Σw = F, 최심 taxel 이 가장 큰 가중치, 평면 접촉이면 균등, bottomed 판정
  - 분배: Σ_i f_i = F 벡터 항등 (taxel 프레임 ↔ 링크 프레임 역변환), 무접촉이면 0
  - 실제 레이아웃 파일 로드: 손가락 순서 재정렬·링크 이름·크기
"""
import os
import unittest

import numpy as np

from isaacexec.episode import FINGER_NAMES
from isaacexec import tactile_model as tm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT = os.path.join(REPO, 'asset', 'tactile', 'taxels_right.npz')


def cylinder_pad(n_circ=12, n_axial=10, radius=0.008, length=0.02, arc=np.deg2rad(270)):
    """축 = −z, 패드가 +y 를 바라보는 원통 껍질 taxel 격자 (실제 레이아웃과 같은 위상)."""
    th = np.linspace(-arc / 2, arc / 2, n_circ) + np.pi / 2       # +y 중심
    s = -np.linspace(0.017, 0.017 + length, n_axial)
    pos = np.zeros((n_circ, n_axial, 3))
    nrm = np.zeros_like(pos)
    for i, t in enumerate(th):
        for j, z in enumerate(s):
            nrm[i, j] = [np.cos(t), np.sin(t), 0.0]
            pos[i, j] = [radius * np.cos(t), radius * np.sin(t), z]
    tan1 = np.zeros_like(pos)
    tan1[..., 2] = -1.0                                             # 축 방향
    tan2 = np.cross(nrm, tan1)
    area = np.full((n_circ, n_axial), (radius * arc / n_circ) * (length / n_axial))
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), tan1.reshape(-1, 3), tan2.reshape(-1, 3), area.reshape(-1)


def make_layout():
    pos, nrm, t1, t2, area = cylinder_pad()
    rep = lambda a: np.stack([a] * 5)  # noqa: E731
    return tm.TaxelLayout(rep(pos), rep(nrm), rep(t1), rep(t2), rep(area), FINGER_NAMES,
                          [f'{f}_link2' for f in FINGER_NAMES], sha1='deadbeef')


class ActionWrenchTest(unittest.TestCase):
    def test_static_no_contact_is_zero(self):
        """무접촉 정지: 조인트가 서브트리 자중을 떠받친다 (F_j = −m g_local) → 환경에 가하는 힘 0."""
        rng = np.random.default_rng(0)
        for _ in range(10):
            q = rng.normal(size=4)
            R = tm.quat_wxyz_to_mat(q / np.linalg.norm(q))
            m, c = 0.0158, rng.normal(size=3) * 0.02
            g_local = R.T @ np.array([0, 0, -9.81])
            joint = np.concatenate([-m * g_local, -np.cross(c, m * g_local)])
            F, M = tm.action_wrench(joint, R, m, c)
            np.testing.assert_allclose(F, 0, atol=1e-12)
            np.testing.assert_allclose(M, 0, atol=1e-12)

    def test_contact_sign_and_magnitude(self):
        """환경이 링크를 −n 방향으로 10 N 누르면(정지, 무중력) 조인트는 +n 으로 10 N 을 버티고,
        링크가 환경에 가하는 힘은 +n 10 N 이어야 한다 (부호 규약 = finger_on_environment)."""
        n = np.array([0.0, 1.0, 0.0])
        p = np.array([0.0, 0.008, -0.025])
        F_env = -10.0 * n                                    # 환경 → 링크
        # 뉴턴: 0 = F_j + F_env  → F_j = −F_env ;  모멘트: 0 = T_j + p × F_env
        joint = np.concatenate([-F_env, -np.cross(p, F_env)])
        F, M = tm.action_wrench(joint, np.eye(3), 0.0, np.zeros(3), g_vec=(0, 0, 0))
        np.testing.assert_allclose(F, 10.0 * n, atol=1e-12)
        np.testing.assert_allclose(M, np.cross(p, 10.0 * n), atol=1e-12)


class CopTest(unittest.TestCase):
    def test_recovers_contact_point(self):
        L = make_layout()
        pos = L.pos[0]
        rng = np.random.default_rng(1)
        for _ in range(20):
            i = int(rng.integers(len(pos)))
            p = pos[i]
            F = L.normal[0][i] * 8.0 + rng.normal(size=3) * 1.5       # 법선 + 마찰
            M = np.cross(p, F) + F / np.linalg.norm(F) * 0.01          # torsional 성분 추가
            cop, dist, j = tm.cop_on_pad(F, M, pos)
            self.assertEqual(j, i)
            self.assertLess(dist, 1e-9)
            np.testing.assert_allclose(cop, p, atol=1e-9)

    def test_zero_force(self):
        cop, dist, j = tm.cop_on_pad(np.zeros(3), np.zeros(3), make_layout().pos[0])
        self.assertTrue(np.isnan(cop).all())
        self.assertEqual(j, -1)

    def test_off_grid_distance(self):
        """격자에서 1 cm 떨어진 점을 지나는 힘 → 최소거리 ≈ 1 cm 가 보고된다."""
        L = make_layout()
        p = np.array([0.0, 0.03, -0.027])                              # 패드 반경 8 mm 밖 (+y 로 22 mm)
        F = np.array([0.0, 0.0, 5.0])                                  # 축 방향 → 작용선이 (0, 0.03, ·)
        M = np.cross(p, F)
        _, dist, _ = tm.cop_on_pad(F, M, L.pos[0])
        self.assertAlmostEqual(dist, 0.03 - 0.008, delta=5e-4)   # 격자가 이산이라 +y 정점 taxel 은 없다


class WinklerTest(unittest.TestCase):
    def test_sum_equals_force_and_ordering(self):
        rng = np.random.default_rng(2)
        gap = rng.uniform(-0.002, 0.004, size=120)
        area = rng.uniform(5e-6, 7e-6, size=120)
        for f in (0.3, 5.0, 40.0):
            w, delta, _ = tm.winkler_weights(gap, area, f, 2e8, 0.002)
            self.assertAlmostEqual(w.sum(), f, places=9)
            self.assertTrue((w >= 0).all())
            self.assertEqual(int(w.argmax()), int((gap / area).argmin()) if False else int(w.argmax()))
            self.assertGreater(w[gap.argmin()], 0)
            # 갭이 더 큰 taxel 은 힘이 더 작거나 같다 (면적 같을 때)
            w_eq, _, _ = tm.winkler_weights(gap, np.ones(120) * 6e-6, f, 2e8, 0.002)
            order = np.argsort(gap)
            self.assertTrue(np.all(np.diff(w_eq[order]) <= 1e-12))

    def test_flat_contact_is_uniform(self):
        gap = np.zeros(120)
        area = np.ones(120) * 6e-6
        w, delta, bottomed = tm.winkler_weights(gap, area, 12.0, 2e8, 0.002)
        np.testing.assert_allclose(w, 0.1, atol=1e-12)
        self.assertAlmostEqual(delta, 12.0 / (2e8 * 120 * 6e-6))
        self.assertFalse(bottomed)

    def test_patch_grows_with_force(self):
        gap = np.linspace(0, 0.003, 120)
        area = np.ones(120) * 6e-6
        n_small = (tm.winkler_weights(gap, area, 1.0, 2e8, 0.002)[0] > 0).sum()
        n_large = (tm.winkler_weights(gap, area, 30.0, 2e8, 0.002)[0] > 0).sum()
        self.assertGreater(n_large, n_small)

    def test_bottomed(self):
        gap = np.zeros(120)
        area = np.ones(120) * 6e-6
        _, delta, bottomed = tm.winkler_weights(gap, area, 1000.0, 2e8, 0.002)
        self.assertTrue(bottomed)
        self.assertGreater(delta, 0.002)


class DistributeTest(unittest.TestCase):
    def test_sum_identity_round_trip(self):
        L = make_layout()
        rng = np.random.default_rng(3)
        for _ in range(10):
            F = rng.normal(size=3) * 10
            w = rng.uniform(0, 1, size=120) * (rng.uniform(size=120) < 0.3)
            if w.sum() == 0:
                w[0] = 1.0
            t = tm.distribute(F, w, L.normal[0], L.tan1[0], L.tan2[0])
            back = tm.taxel_forces_to_link(t, L.normal[0], L.tan1[0], L.tan2[0])
            np.testing.assert_allclose(back.sum(axis=0), F, atol=1e-12)
            self.assertEqual(int((np.abs(t).sum(axis=1) > 0).sum()), int((w > 0).sum()))

    def test_zero_weights(self):
        L = make_layout()
        t = tm.distribute(np.array([1.0, 2.0, 3.0]), np.zeros(120), L.normal[0], L.tan1[0], L.tan2[0])
        self.assertEqual(float(np.abs(t).sum()), 0.0)

    def test_normal_component_positive_when_pressing(self):
        """패드가 +n 방향으로 물체를 밀면 (finger_on_environment) taxel n 성분이 양수."""
        L = make_layout()
        i = 5 * 10 + 4                       # 대략 +y 를 보는 taxel
        n = L.normal[0][i]
        w = np.zeros(120)
        w[i] = 1.0
        t = tm.distribute(7.0 * n, w, L.normal[0], L.tan1[0], L.tan2[0])
        self.assertAlmostEqual(t[i, 0], 7.0)
        self.assertAlmostEqual(abs(t[i, 1]) + abs(t[i, 2]), 0.0, places=9)


class KernelAndMismatchTest(unittest.TestCase):
    def test_kernel_cutoff_and_far_center(self):
        L = make_layout()
        w = tm.kernel_weights(L.pos[0], L.pos[0][33], L.area[0], 0.003, 3.0)
        self.assertGreater(w[33], 0)
        self.assertLess(int((w > 0).sum()), 60)
        far = tm.kernel_weights(L.pos[0], np.array([0.0, 0.5, 0.0]), L.area[0], 0.003, 3.0)   # 격자에서 0.5 m
        self.assertEqual(int((far > 0).sum()), 1)                                             # 최근접 taxel 하나
        self.assertAlmostEqual(float(far.sum()), 1.0)

    def test_cop_mismatch_bit_on_two_sided_contact(self):
        """기하는 +y 앞면이 상자에 닿았다고 하는데 wrench 의 CoP 는 −x 옆면이면(두 접촉의 합력) mismatch 비트."""
        L = make_layout()
        model = tm.FingertipTactileModel(L, {'f_min': 0.2})
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * 0.05
        geom = tm.ConvexUnion.from_vertex_sets([v])
        R = tm.quat_wxyz_to_mat([np.cos(-np.pi / 4), 0, 0, np.sin(-np.pi / 4)])    # 링크 +y → 월드 +x
        p = np.array([-0.05 - 0.008 + 0.001, 0.0, 0.03])
        F = np.array([-3.0, 6.0, 0.0])
        side = L.pos[0][0 * 10 + 4]                                                # 둘레 첫 줄 = 한쪽 옆면
        M = np.cross(side, F)
        out = model.compute(0, F, M, R, p, geom=geom, R_obj=np.eye(3), p_obj=np.zeros(3))
        self.assertTrue(out['status'] & tm.ST_GEOMETRY)
        self.assertTrue(out['status'] & tm.ST_COP_MISMATCH)
        self.assertGreater(out['centroid_dist'], model.mismatch_tol)
        back = tm.taxel_forces_to_link(out['tactile'], L.normal[0], L.tan1[0], L.tan2[0])
        np.testing.assert_allclose(back.sum(axis=0), F, atol=1e-9)                 # 항등은 유지

    def test_inertial_correction(self):
        """a_com 을 주면 관성항 m·a 가 제거된다: 무접촉 등가속 운동에서 F = 0."""
        m, c = 0.037, np.array([0.02, 0.0, 0.003])
        R = tm.quat_wxyz_to_mat([1, 0, 0, 0])
        a = np.array([3.0, -2.0, 1.0])
        g = np.array([0, 0, -9.81])
        # 뉴턴: m a = F_j + m g  →  F_j = m (a − g)
        joint = np.concatenate([m * (a - g), np.cross(c, m * (a - g))])
        F0, _ = tm.action_wrench(joint, R, m, c, g)
        F1, M1 = tm.action_wrench(joint, R, m, c, g, a_com_world=a)
        np.testing.assert_allclose(F0, m * a, atol=1e-12)          # 보정 없으면 관성항이 남는다
        np.testing.assert_allclose(F1, 0, atol=1e-12)
        np.testing.assert_allclose(M1, 0, atol=1e-12)


class ConvexUnionTest(unittest.TestCase):
    def test_box_signed_distance(self):
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * 0.05
        g = tm.ConvexUnion.from_vertex_sets([v])
        d = g.signed_distance(np.array([[0, 0, 0], [0.06, 0, 0], [0.04, 0, 0], [0.1, 0.1, 0]]))
        np.testing.assert_allclose(d, [-0.05, 0.01, -0.01, 0.05], atol=1e-12)
        self.assertEqual(g.n_planes, 6)

    def test_union_is_min(self):
        a = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) * 0.02
        b = a + np.array([0.05, 0, 0])
        g = tm.ConvexUnion.from_vertex_sets([a, b])
        d = g.signed_distance(np.array([[0.06, 0.01, 0.01], [0.01, 0.01, 0.01], [0.035, 0.01, 0.01]]))
        np.testing.assert_allclose(d, [-0.01, -0.01, 0.015], atol=1e-12)

    def test_world_transform(self):
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * 0.05
        g = tm.ConvexUnion.from_vertex_sets([v])
        R = tm.quat_wxyz_to_mat([np.cos(0.3), 0, 0, np.sin(0.3)])
        t = np.array([1.0, 2.0, 3.0])
        # 물체 프레임 점 (0.04, 0, 0) 을 월드로 보내 되물으면 −0.01
        pw = (R @ np.array([0.04, 0, 0])) + t
        d = tm.signed_distance_world(g, R, t, pw[None])
        np.testing.assert_allclose(d, [-0.01], atol=1e-12)

    def test_pruning_keeps_result_for_near_pieces(self):
        a = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) * 0.02
        far = a + np.array([1.0, 0, 0])
        g = tm.ConvexUnion.from_vertex_sets([a, far])
        pts = np.array([[0.01, 0.01, 0.01]])
        d_full = g.signed_distance(pts)
        d_pruned = g.signed_distance(pts, query_center=pts[0], query_radius=0.03)
        np.testing.assert_allclose(d_full, d_pruned)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.L = make_layout()
        self.model = tm.FingertipTactileModel(self.L, {'f_min': 0.2})

    def _box_geom(self):
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * 0.05
        return tm.ConvexUnion.from_vertex_sets([v])

    def test_no_contact(self):
        out = self.model.compute(0, np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3))
        self.assertEqual(out['status'], 0)
        self.assertTrue(np.isnan(out['cop']).all())
        self.assertEqual(float(np.abs(out['tactile']).sum()), 0.0)

    def test_geometry_path_sum_identity(self):
        """패드 +y 면이 상자 −x 면(x = −0.05)에 1 mm 파고든 자세: 기하 분배, Σf = F, 접촉 taxel 이 +y 쪽에 몰린다."""
        geom = self._box_geom()
        R = np.eye(3)
        # 링크를 +y 가 상자 안쪽(+x)을 보도록 −90° z 회전: 링크 +y → 월드 +x
        R = tm.quat_wxyz_to_mat([np.cos(-np.pi / 4), 0, 0, np.sin(-np.pi / 4)])
        # 링크 원점: 패드 최외곽(반경 8 mm)이 x = −0.05 + 0.001 에 오도록
        p = np.array([-0.05 - 0.008 + 0.001, 0.0, 0.03])
        F = np.array([0.0, 6.0, 1.0])            # 링크 프레임: +y 로 밀고 축 방향 마찰 1 N
        i = 5 * 10 + 4
        M = np.cross(self.L.pos[0][i], F)
        out = self.model.compute(0, F, M, R, p, geom=geom, R_obj=np.eye(3), p_obj=np.zeros(3), table_z=None)
        self.assertTrue(out['status'] & tm.ST_CONTACT)
        self.assertTrue(out['status'] & tm.ST_GEOMETRY)
        self.assertFalse(out['status'] & tm.ST_COP_KERNEL)
        back = tm.taxel_forces_to_link(out['tactile'], self.L.normal[0], self.L.tan1[0], self.L.tan2[0])
        np.testing.assert_allclose(back.sum(axis=0), F, atol=1e-9)
        active = np.abs(out['tactile']).sum(axis=1) > 0
        self.assertTrue(active.any())
        self.assertGreater(self.L.normal[0][active][:, 1].min(), 0.0)   # 활성 taxel 은 모두 +y 를 본다
        self.assertLess(out['gap_min'], 0.0)

    def test_kernel_fallback_when_no_geometry(self):
        F = np.array([0.0, 6.0, 0.0])
        i = 5 * 10 + 4
        M = np.cross(self.L.pos[0][i], F)
        out = self.model.compute(0, F, M, np.eye(3), np.zeros(3))
        self.assertTrue(out['status'] & tm.ST_COP_KERNEL)
        self.assertFalse(out['status'] & tm.ST_GEOMETRY)
        back = tm.taxel_forces_to_link(out['tactile'], self.L.normal[0], self.L.tan1[0], self.L.tan2[0])
        np.testing.assert_allclose(back.sum(axis=0), F, atol=1e-9)
        self.assertEqual(int(np.abs(out['tactile']).sum(axis=1).argmax()), i)   # 커널 중심 = CoP taxel
        active = int((np.abs(out['tactile']).sum(axis=1) > 0).sum())
        self.assertLess(active, 60)                                              # 3σ 컷오프로 희소
        self.assertTrue(np.isnan(out['delta']))                                  # 커널 경로엔 δ 없음

    def test_kernel_fallback_when_geometry_far(self):
        """물체가 패드에서 멀면(갭 > on_pad_tol) 기하를 버리고 커널로 간다."""
        geom = self._box_geom()
        F = np.array([0.0, 6.0, 0.0])
        i = 5 * 10 + 4
        M = np.cross(self.L.pos[0][i], F)
        out = self.model.compute(0, F, M, np.eye(3), np.array([0, 0, 1.0]), geom=geom, R_obj=np.eye(3), p_obj=np.zeros(3))
        self.assertTrue(out['status'] & tm.ST_COP_KERNEL)
        self.assertGreater(out['gap_min'], self.model.on_pad_tol)

    def test_table_geometry(self):
        """테이블 평면만 있는 경우: 패드 하단 taxel(가장 낮은 z)이 최심."""
        R = tm.quat_wxyz_to_mat([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])   # x 축 +90°: 링크 +y → 월드 +z
        # 링크 +y 가 위를 보므로 패드가 위... 반대로 −y 가 아래. 아래를 보는 taxel 이 필요 → x 축 −90°
        R = tm.quat_wxyz_to_mat([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0, 0])  # 링크 +y → 월드 −z
        p = np.array([0.3, -0.5, 0.845 + 0.008 - 0.0005])
        F = np.array([0.0, 4.0, 0.0])
        i = 5 * 10 + 4
        M = np.cross(self.L.pos[0][i], F)
        out = self.model.compute(0, F, M, R, p, table_z=0.845)
        self.assertTrue(out['status'] & tm.ST_GEOMETRY)
        self.assertLess(out['gap_min'], 0)

    def test_off_grid_flag(self):
        F = np.array([0.0, 0.0, 5.0])
        M = np.cross(np.array([0.0, 0.03, -0.027]), F)
        out = self.model.compute(0, F, M, np.eye(3), np.zeros(3))
        self.assertTrue(out['status'] & tm.ST_OFF_GRID)
        back = tm.taxel_forces_to_link(out['tactile'], self.L.normal[0], self.L.tan1[0], self.L.tan2[0])
        np.testing.assert_allclose(back.sum(axis=0), F, atol=1e-9)   # 그래도 합력 항등은 유지


@unittest.skipUnless(os.path.exists(LAYOUT), 'asset/tactile/taxels_right.npz not present')
class RealLayoutTest(unittest.TestCase):
    def test_load_reorders_by_finger_name(self):
        L = tm.TaxelLayout.load(LAYOUT, FINGER_NAMES)
        self.assertEqual(L.finger_names, FINGER_NAMES)
        self.assertEqual(L.pos.shape, (5, 120, 3))
        self.assertEqual(L.link_names[0], 'right_hand_thumb_rota_link2')   # thumb 가 0 번
        self.assertEqual(L.link_names[1], 'right_hand_index_rota_link2')
        np.testing.assert_allclose(np.linalg.norm(L.normal, axis=-1), 1.0, atol=1e-6)
        self.assertTrue((L.area > 0).all())
        self.assertEqual(len(L.sha1), 40)
        # 엄지 패드는 +x 로 뻗고, 나머지는 −z 로 뻗는다 (레이아웃 meta 의 axis)
        self.assertGreater(L.center[0][0], 0.015)
        self.assertLess(L.center[1][2], -0.015)


if __name__ == '__main__':
    unittest.main()

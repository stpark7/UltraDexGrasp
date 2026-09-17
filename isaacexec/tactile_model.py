"""손끝 접촉력 + 120 taxel 촉각 모델 — 순수 numpy (Isaac 무관; isaac601 의 PickPlaceEnv.get_state 와 bodex 의 tests 가 공용).

물리 출처: 손가락 원위지(link2)의 incoming joint 반력. PhysX `get_measured_joint_forces()` 는 부모가 조인트를 통해
자식(link2 서브트리 = link2 + tip + rotaback_link2)에 가하는 6D wrench 를 자식 링크 원점·자식 프레임으로 준다.
서브트리에 작용하는 외력은 그 조인트 반력, 중력, 접촉력뿐이므로 뉴턴 법칙으로 접촉 wrench 가 정확히 나온다:

    F_env→link = Σ m a − m g − F_j   ⇒   손끝이 환경에 가하는 힘  F = F_j + m g_local  (− Σ m a, 무시)
    M(원점 기준)                          M = T_j + c × (m g_local)      c = 서브트리 COM (링크 프레임)

관성항 Σ m a 는 뺄 수 없어(가속도 미기록) 무시한다 — 상한 m·|a| ≈ 0.016 kg × 10 m/s² = 0.16 N (엄지 0.35 N).
이 경로는 법선 + 마찰을 모두 담는다. 반면 PhysX 접촉 리포트/텐서 net force 는 법선만이고 SDF 패드 쌍의 마찰 앵커가
0 으로 나와(2026-09-15 실측, 마찰/법선 1.6e-4) 물체 힘평형이 7~37 N 모자랐다 — 그래서 fingertip_force 의 출처를 바꿨다.

부호 규약 (fingertip_force, tactile_force 공통): **손끝이 환경(물체·테이블)에 가하는 힘**. 링크 프레임.
taxel 로컬 성분 [n, t1, t2] 에서 n 성분은 누를 때 양수(패드 바깥 법선 방향으로 민다). 실센서식 "센서가 받는 힘" 은 부호만 반전.

압력중심(CoP): wrench (F, M) 의 작용선 p(t) = F×M/|F|² + t·F̂ 가 패드(taxel 격자) 와 만나는 점 — 격자에서 작용선에
가장 가까운 taxel 을 찾아 그 taxel 의 작용선 위 수선의 발. 격자에서 off_grid_tol 이상 떨어지면 OFF_GRID.

촉각 분배: 합력 F 를 taxel 로 나눈다. Σ_i f_i = F 가 항등(벡터, 링크 프레임).
  기본 — 침투 기하(Winkler 탄성기초): 각 taxel 의 물체/테이블 부호거리 d_i 를 최심 taxel 기준 상대 갭 g_i = d_i − d_min
  으로 놓고(강체 침투 깊이는 기준 자세로 흡수, δ 언더플로 없음) k Σ A_i max(0, δ − g_i) = |F| 로 δ 를 풀어
  w_i = k A_i max(0, δ − g_i). d_min > on_pad_tol 이면 기하를 못 믿으므로
  대체 — CoP 커널: w_i = A_i exp(−|p_i − cop|²/2σ²).
  f_i = (w_i/Σw)·F, 저장은 taxel 프레임 성분 [f_i·n_i, f_i·t1_i, f_i·t2_i].
물체 기하 = 콜라이더 근사에 대응하는 볼록 조각들의 합집합(convexDecomposition → coacd 조각, convexHull → simplified 헐)의
부호거리 min_pieces max_planes(n·p − o). PhysX 가 실제로 cook 한 헐과 mm 단위 차이가 있지만 상대 갭이 이를 흡수한다.
"""
import hashlib

import numpy as np

N_TAXELS = 120
TAXEL_GRID = (12, 10)      # (둘레 circ, 축 axial) — 평탄화 index = circ*10 + axial
TACTILE_SIGN = 'finger_on_environment'   # episode.npz tactile_sign 값

# tactile_status 비트
ST_CONTACT = 1        # |F| >= f_min (아래 비트는 이 비트가 설 때만 의미)
ST_GEOMETRY = 2       # 분배 가중치 = 침투 기하(Winkler)
ST_COP_KERNEL = 4     # 분배 가중치 = CoP 커널 (기하 없음/불신)
ST_BOTTOMED = 8       # Winkler δ > skin_h (전 taxel 이 바닥까지 눌림 — 가중치는 그대로 유효)
ST_OFF_GRID = 16      # 작용선이 모든 taxel 에서 off_grid_tol 이상 떨어짐 (돔 끝·손가락 옆면 접촉)
ST_COP_MISMATCH = 32  # 기하 패치 중심과 CoP 가 cop_mismatch_tol 이상 떨어짐 = 한 링크에 접촉이 둘 이상(물체+테이블, 손잡이 양면 등)
                      #   → 합력은 맞지만 단일 압력중심이 없고, 촉각 분배 크기에 패드 밖 접촉분이 섞여 있다
STATUS_BITS = {'contact': ST_CONTACT, 'geometry': ST_GEOMETRY, 'cop_kernel': ST_COP_KERNEL,
               'bottomed': ST_BOTTOMED, 'off_grid': ST_OFF_GRID, 'cop_mismatch': ST_COP_MISMATCH}

DEFAULT_CFG = {
    'skin_k': 2.0e8,        # Pa/m — 탄성기초 강성 (E≈0.5 MPa 실리콘 / 2.5 mm). 패치 크기만 정한다
    'skin_h': 0.002,        # m — 스킨 두께 (δ 상한 판정)
    'on_pad_tol': 0.004,    # m — 최심 taxel 이 이보다 멀면 기하 분배를 버리고 CoP 커널. coacd 조각 vs PhysX cook 헐 오프셋
                            #     실측 +1.1~2.9 mm (ycb_mug, 2026-09-17) 를 덮는 값
    'f_min': 0.3,           # N — 이하면 무접촉 (CoP NaN, 촉각 0). 관성항 잔차(엄지 ≤ 0.25 N) 위
    'off_grid_tol': 0.003,  # m — 작용선-격자 거리 상한 (격자 위 접촉 실측 p90 1.3 mm)
    'kernel_sigma': 0.003,  # m — CoP 커널 폭 (taxel 간격 ≈ 2.2~3.6 mm)
    'kernel_cutoff_sigma': 3.0,   # 커널을 이 σ 배수 밖에서 0 으로 잘라 희소하게 유지
    'cop_mismatch_tol': 0.006,    # m — 기하 패치 중심 vs CoP 거리가 넘으면 ST_COP_MISMATCH
    'inertial_correction': True,  # PhysX 링크 가속도(COM)로 Σ m a 항 제거 (get_link_accelerations)
}


def quat_wxyz_to_mat(q):
    """단위 쿼터니언 (w,x,y,z) → 3×3 회전행렬 (p_world = R @ p_local)."""
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------------------------------------
# 레이아웃
# ---------------------------------------------------------------------------------------------

class TaxelLayout:
    """asset/tactile/taxels_right.npz (5,12,10,·) → FINGER_NAMES 순서로 재정렬한 (5,120,·) 배열.

    npz 키: pos/normal/tan1/tan2 (5,12,10,3) 링크(link2) 로컬 m, area (5,12,10) m², finger_order (5,) 파일의 손가락 순서,
    link_prims (5,) 링크 이름. 파일 순서는 [index mid ring pinky thumb] 로 파이프라인 FINGER_NAMES 와 다르므로 이름으로 맞춘다.
    """

    def __init__(self, pos, normal, tan1, tan2, area, finger_names, link_names, sha1='', source=''):
        self.pos = np.asarray(pos, dtype=np.float64).reshape(len(finger_names), -1, 3)
        self.normal = np.asarray(normal, dtype=np.float64).reshape(self.pos.shape)
        self.tan1 = np.asarray(tan1, dtype=np.float64).reshape(self.pos.shape)
        self.tan2 = np.asarray(tan2, dtype=np.float64).reshape(self.pos.shape)
        self.area = np.asarray(area, dtype=np.float64).reshape(self.pos.shape[:2])
        self.finger_names = list(finger_names)
        self.link_names = list(link_names)
        self.sha1 = sha1
        self.source = source
        if self.pos.shape[1] != N_TAXELS:
            raise ValueError(f'taxel layout: expected {N_TAXELS} taxels per finger, got {self.pos.shape[1]}')
        # 반경 (CoP 탐색·조각 가지치기용)
        self.center = self.pos.mean(axis=1)                                     # (5,3)
        self.radius = np.linalg.norm(self.pos - self.center[:, None], axis=-1).max(axis=1)  # (5,)

    @classmethod
    def load(cls, path, finger_names):
        with open(path, 'rb') as f:
            raw = f.read()
        sha1 = hashlib.sha1(raw).hexdigest()
        d = np.load(path, allow_pickle=False)
        order = [str(s) for s in d['finger_order']]
        idx = []
        for f in finger_names:
            if f not in order:
                raise ValueError(f'taxel layout {path}: finger {f!r} missing (has {order})')
            idx.append(order.index(f))
        idx = np.asarray(idx)
        links = [str(s) for s in d['link_prims']]
        return cls(d['pos'][idx], d['normal'][idx], d['tan1'][idx], d['tan2'][idx], d['area'][idx],
                   finger_names, [links[i] for i in idx], sha1=sha1, source=path)

    def meta(self):
        return {'source': self.source, 'sha1': sha1_short(self.sha1), 'n_taxels': N_TAXELS,
                'grid_circ_axial': list(TAXEL_GRID), 'flatten': 'index = circ*10 + axial',
                'finger_names': self.finger_names, 'link_names': self.link_names,
                'frame': 'link2(원위지) 로컬 m — pos/normal/tan1/tan2, area m²',
                'sensing_area_cm2': [round(float(a) * 1e4, 3) for a in self.area.sum(axis=1)]}


def sha1_short(s):
    return s[:12] if s else ''


# ---------------------------------------------------------------------------------------------
# 물체/테이블 기하
# ---------------------------------------------------------------------------------------------

class ConvexUnion:
    """볼록 조각 합집합의 부호거리 (조각 프레임). planes: [(normals (K,3) 단위, offsets (K,))] 로 n·p − o ≤ 0 이 내부."""

    def __init__(self, pieces, source='hull'):
        self.pieces = []
        for n, o in pieces:
            n = np.asarray(n, dtype=np.float64)
            o = np.asarray(o, dtype=np.float64)
            self.pieces.append((n, o))
        self.source = source
        self.centers = np.zeros((len(self.pieces), 3))
        self.radii = np.zeros(len(self.pieces))

    @classmethod
    def from_vertex_sets(cls, vertex_sets, source='hull'):
        """정점 집합(각 (V,3)) 마다 scipy ConvexHull → 평면. 조각 중심/반경(가지치기용)도 저장."""
        from scipy.spatial import ConvexHull
        pieces, centers, radii = [], [], []
        for v in vertex_sets:
            v = np.asarray(v, dtype=np.float64)
            hull = ConvexHull(v)
            eq = hull.equations                      # n·x + b <= 0 inside, |n| = 1
            n = eq[:, :3]
            o = -eq[:, 3]
            # 중복 평면 제거 (수치 잡음)
            key = np.round(np.concatenate([n, o[:, None]], axis=1), 6)
            _, uniq = np.unique(key, axis=0, return_index=True)
            n, o = n[np.sort(uniq)], o[np.sort(uniq)]
            pieces.append((n, o))
            c = v[hull.vertices].mean(axis=0)
            centers.append(c)
            radii.append(np.linalg.norm(v[hull.vertices] - c, axis=1).max())
        obj = cls(pieces, source=source)
        obj.centers = np.asarray(centers).reshape(-1, 3)
        obj.radii = np.asarray(radii)
        return obj

    @property
    def n_planes(self):
        return int(sum(len(o) for _, o in self.pieces))

    def signed_distance(self, points, query_center=None, query_radius=None):
        """points (N,3) 조각 프레임 → (N,) 부호거리 (내부 음수). 조각 밖에서는 최대평면거리 = 실제 거리의 하한(근처에서 정확)."""
        p = np.asarray(points, dtype=np.float64)
        d = np.full(len(p), np.inf)
        for i, (n, o) in enumerate(self.pieces):
            if query_center is not None:
                if np.linalg.norm(self.centers[i] - query_center) > self.radii[i] + query_radius + 0.02:
                    continue
            di = (p @ n.T - o).max(axis=1)
            np.minimum(d, di, out=d)
        return d

    def meta(self):
        return {'source': self.source, 'n_pieces': len(self.pieces), 'n_planes': self.n_planes}


def signed_distance_world(geom, R_obj, p_obj, points_world, query_center_world=None, query_radius=None):
    """월드 점 → 물체 프레임으로 옮겨 ConvexUnion 부호거리. R_obj/p_obj = 물체 pose (p_w = R p_o + t)."""
    q = (np.asarray(points_world) - p_obj) @ R_obj          # = R^T (p - t)
    qc = None if query_center_world is None else (np.asarray(query_center_world) - p_obj) @ R_obj
    return geom.signed_distance(q, qc, query_radius)


# ---------------------------------------------------------------------------------------------
# wrench → 손끝 힘 / CoP
# ---------------------------------------------------------------------------------------------

def subtree_mass_com(masses, com_positions_link):
    """서브트리 (질량 m_i, 링크 프레임 COM 위치 c_i) → (m_sub, c_sub)."""
    m = np.asarray(masses, dtype=np.float64)
    c = np.asarray(com_positions_link, dtype=np.float64).reshape(-1, 3)
    ms = float(m.sum())
    if ms <= 0:
        return 0.0, np.zeros(3)
    return ms, (m[:, None] * c).sum(axis=0) / ms


def action_wrench(joint_wrench, R_link, m_sub, com_sub_local, g_vec=(0.0, 0.0, -9.81), a_com_world=None):
    """incoming joint 반력 (부모→자식, 자식 원점·자식 프레임) → 링크가 환경에 가하는 (F, M) (링크 원점·링크 프레임).

    F = F_j + m (g − a)_local,  M = T_j + c × (m (g − a)_local).  무접촉 정지 시 F_j = −m g_local 이라 F = 0, M = 0.
    a_com_world: 서브트리 COM 의 월드 선가속도 (PhysX get_link_accelerations, 없으면 관성항 무시 — 상한 m·|a|).
    """
    jw = np.asarray(joint_wrench, dtype=np.float64)
    R = np.asarray(R_link, dtype=np.float64)
    eff = np.asarray(g_vec, dtype=np.float64)
    if a_com_world is not None:
        eff = eff - np.asarray(a_com_world, dtype=np.float64)
    mg = m_sub * (R.T @ eff)
    return jw[:3] + mg, jw[3:] + np.cross(np.asarray(com_sub_local, dtype=np.float64), mg)


def cop_on_pad(F, M, taxel_pos):
    """작용선 ∩ 패드. 반환 (cop (3,), 작용선-격자 최소거리 m, 가장 가까운 taxel index). |F|=0 이면 (nan, inf, -1)."""
    F = np.asarray(F, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    f2 = float(F @ F)
    if f2 <= 0:
        return np.full(3, np.nan), np.inf, -1
    fhat = F / np.sqrt(f2)
    p0 = np.cross(F, M) / f2                      # 작용선 위 원점 최근접점
    rel = np.asarray(taxel_pos, dtype=np.float64) - p0
    t = rel @ fhat                                # 각 taxel 의 작용선 위 수선의 발 파라미터
    perp = rel - t[:, None] * fhat
    dist = np.linalg.norm(perp, axis=1)
    i = int(dist.argmin())
    return p0 + t[i] * fhat, float(dist[i]), i


# ---------------------------------------------------------------------------------------------
# 분배 가중치
# ---------------------------------------------------------------------------------------------

def winkler_weights(gap, area, f_total, k, h):
    """상대 갭 g_i = gap − min(gap) 에 대해 k Σ A_i max(0, δ − g_i) = f_total 을 푼다 (정렬 closed form).

    반환 (w (N,) = taxel 별 힘 N, δ m, bottomed bool). 가중치 합 = f_total (f_total > 0, k > 0 일 때).
    """
    gap = np.asarray(gap, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    g = gap - gap.min()
    order = np.argsort(g, kind='stable')
    gs, As = g[order], area[order]
    cumA = np.cumsum(As)
    cumAg = np.cumsum(As * gs)
    target = f_total / k
    # m 개 taxel 만 눌린 상태에서 δ 가 g_(m+1) 에 닿기 직전 힘/k = g_(m+1)·S_A(m) − S_Ag(m)
    cap = gs[1:] * cumA[:-1] - cumAg[:-1]        # m = 1..N-1
    reach = np.flatnonzero(cap >= target)
    m = int(reach[0]) + 1 if reach.size else len(gs)
    delta = (target + cumAg[m - 1]) / cumA[m - 1]
    w = k * area * np.maximum(0.0, delta - g)
    return w, float(delta), bool(delta > h)


def kernel_weights(taxel_pos, center, area, sigma, cutoff_sigma=3.0):
    """CoP 중심 가우시안 (cutoff_sigma·σ 밖은 0). 격자에서 먼 중심이면 가장 가까운 taxel 하나만 남긴다."""
    d2 = ((np.asarray(taxel_pos) - np.asarray(center)) ** 2).sum(axis=1)
    w = np.asarray(area) * np.exp(-0.5 * d2 / (sigma * sigma))
    w = np.where(d2 <= (cutoff_sigma * sigma) ** 2, w, 0.0)
    if w.sum() <= 0:
        w = np.zeros_like(w)
        w[int(d2.argmin())] = 1.0
    return w


def distribute(F, weights, normal, tan1, tan2):
    """f_i = (w_i/Σw)·F 를 taxel 프레임 성분 [n, t1, t2] 로. 반환 (N,3). Σw = 0 이면 0."""
    w = np.asarray(weights, dtype=np.float64)
    s = float(w.sum())
    out = np.zeros((len(w), 3))
    if s <= 0:
        return out
    f = (w / s)[:, None] * np.asarray(F, dtype=np.float64)[None, :]   # (N,3) 링크 프레임
    out[:, 0] = (f * normal).sum(axis=1)
    out[:, 1] = (f * tan1).sum(axis=1)
    out[:, 2] = (f * tan2).sum(axis=1)
    return out


def taxel_forces_to_link(tactile, normal, tan1, tan2):
    """(N,3) taxel 성분 → (N,3) 링크 프레임 벡터 (검증용 역변환)."""
    t = np.asarray(tactile, dtype=np.float64)
    return t[:, :1] * normal + t[:, 1:2] * tan1 + t[:, 2:3] * tan2


# ---------------------------------------------------------------------------------------------
# 손가락 하나의 전체 계산
# ---------------------------------------------------------------------------------------------

class FingertipTactileModel:
    """레이아웃 + 설정을 들고 손가락별 (F, M, 링크 pose, 기하) → 손끝 힘/CoP/촉각 을 계산한다. 상태 없음(순수 함수)."""

    def __init__(self, layout, cfg=None):
        self.layout = layout
        c = dict(DEFAULT_CFG)
        c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_CFG})
        self.cfg = c
        self.skin_k = float(c['skin_k'])
        self.skin_h = float(c['skin_h'])
        self.on_pad_tol = float(c['on_pad_tol'])
        self.f_min = float(c['f_min'])
        self.off_grid_tol = float(c['off_grid_tol'])
        self.sigma = float(c['kernel_sigma'])
        self.cutoff = float(c['kernel_cutoff_sigma'])
        self.mismatch_tol = float(c['cop_mismatch_tol'])
        self.inertial = bool(c['inertial_correction'])

    def empty(self):
        return {'force': np.zeros(3), 'cop': np.full(3, np.nan), 'tactile': np.zeros((N_TAXELS, 3)),
                'status': 0, 'delta': np.nan, 'gap_min': np.nan, 'line_dist': np.nan, 'centroid_dist': np.nan}

    def compute(self, fi, F, M, R_link, p_link, geom=None, R_obj=None, p_obj=None, table_z=None):
        """fi 손가락 index. F/M 링크 프레임(원점 기준). R_link/p_link 링크 world pose. geom: ConvexUnion(물체 프레임) 또는 None."""
        F = np.asarray(F, dtype=np.float64)
        fmag = float(np.linalg.norm(F))
        out = self.empty()
        out['force'] = F
        if not np.isfinite(fmag) or fmag < self.f_min:
            return out
        status = ST_CONTACT
        L = self.layout
        pos = L.pos[fi]
        cop, line_dist, _ = cop_on_pad(F, M, pos)
        out['cop'], out['line_dist'] = cop, line_dist
        if line_dist > self.off_grid_tol:
            status |= ST_OFF_GRID
        # 기하: taxel 월드 위치 → 물체/테이블 부호거리
        gap = None
        if geom is not None or table_z is not None:
            pw = pos @ R_link.T + p_link
            gap = np.full(N_TAXELS, np.inf)
            if geom is not None:
                cw = L.center[fi] @ R_link.T + p_link
                gap = np.minimum(gap, signed_distance_world(geom, R_obj, p_obj, pw, cw, L.radius[fi]))
            if table_z is not None:
                gap = np.minimum(gap, pw[:, 2] - table_z)
            out['gap_min'] = float(gap.min())
        if gap is not None and np.isfinite(gap.min()) and gap.min() <= self.on_pad_tol:
            w, delta, bottomed = winkler_weights(gap, L.area[fi], fmag, self.skin_k, self.skin_h)
            status |= ST_GEOMETRY | (ST_BOTTOMED if bottomed else 0)
            out['delta'] = delta
            # 기하 패치 중심 vs 작용선 CoP — 둘이 멀면 한 링크에 접촉이 둘 이상(단일 압력중심 없음)
            centroid = (w[:, None] * pos).sum(axis=0) / max(float(w.sum()), 1e-12)
            dc = float(np.linalg.norm(centroid - cop))
            out['centroid_dist'] = dc
            if dc > self.mismatch_tol:
                status |= ST_COP_MISMATCH
        else:
            w = kernel_weights(pos, cop, L.area[fi], self.sigma, self.cutoff)
            status |= ST_COP_KERNEL
        out['tactile'] = distribute(F, w, L.normal[fi], L.tan1[fi], L.tan2[fi])
        out['status'] = int(status)
        return out

    def meta(self):
        return dict(self.cfg, sign=TACTILE_SIGN, status_bits=STATUS_BITS,
                    force_model='F = F_joint + m_sub (g - a_com)_local (link2 incoming joint reaction; a_com from PhysX '
                                'link accelerations when inertial_correction)',
                    cop='line of action of (F, M) ∩ taxel grid (nearest taxel foot point)',
                    distribution='winkler(relative gap, k, h) if deepest taxel within on_pad_tol else gaussian kernel at CoP; '
                                 'Σ_i f_i = F exactly (link frame)')

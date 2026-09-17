"""손목·플랜지 wrench 와 손끝 접촉력의 물리 일관성 검사 — numpy(+yaml) 만, Isaac·cuRobo 불필요.

  /usr/bin/python3 -m tools.check_ft_physics datasets/raw/<run> [--json out.json]
  /usr/bin/python3 -m tools.check_ft_physics datasets/raw/<run>/<object>/ep00/g00 --explain Perricone
  /usr/bin/python3 -m tools.check_ft_physics --self-test [dir]     # 합성 에피소드로 검사기 자체를 검증

판정 라인: 'FT_PHYSICS RESULT: PASS k/n' 또는 'FT_PHYSICS RESULT: FAIL k/n (failed: …)'. n = 판정 가능한 검사 수
(pass=None 인 정보·결론 불가 항목은 뺀다). 파일은 --json 을 줄 때만 쓴다(데이터셋 폴더에는 아무것도 쓰지 않는다).

채널 규약 (isaacexec/episode.py SPEC, isaacexec/pickplace_env.py get_state):
  wrist_wrench (T,6)      right_hand_link 로컬. tcp→손 고정조인트 반력 = 부모가 자식에 가하는 힘·토크, 기준점 손 링크 원점
  tcp_wrench   (T,6)      tcp 로컬. link6→tcp 반력, 기준점 tcp 원점. 지탱 질량 = 손 + tcp
  fingertip_force (T,5,3) world. 손가락별 link2+tip 이 받는 net contact force (손바닥·link1 접촉은 기록 안 됨)
  *_pose (T,7) world 위치 + wxyz,  *_vel (T,6) world [선 3, 각 3] PhysX 순간값
로봇 중력 on/off: run 의 robot_cfg.json(right_arm.gravity) → config.yaml(sim.gravity, 옛 disable_robot_gravity) 순.
질량: robot_cfg right_arm.hand_mass_kg / tcp_mass_kg (옛 run 은 없음 → 아래 FALLBACK, 출처를 출력), 물체는 데모 meta
object_physics.mass.

측정 시점 — pick_place_v0 실측으로 확인한 사실이자 임계값의 근거:
  - 모든 값은 20 Hz 제어 스텝의 마지막 물리 서브스텝 직후 순간값이다. 팔은 50 ms 마다 바뀌는 계단 목표를 위치 PD
    (τ = kd/kp = 0.05 s) 로 쫓으므로 샘플 시점엔 늘 감속 중(a ≈ -v/τ; 등속 구간에서 순간 속도 ≈ 평균 속도의 0.58배)이다.
    그래서 등속 이동 중에도 손목 힘은 속도 반대 방향으로 ≈ m·|v|/τ 가 찍히고, *_vel 의 50 ms 중앙차분(스텝 평균
    가속도 ≈ 0)은 이를 못 본다. → 준정적 = 중앙차분 가속도가 작고 **순간 속도도** 작은 프레임(QS_*).
    무접촉 손목 힘은 F - m_hand·g·ẑ ≈ -k·v + [ω]×R_wrist·c (k, c 를 run 의 무접촉 프레임에서 최소제곱; '자유 손 모델').
  - 파지 중 물체·손가락은 서브스텝 채터 때문에 object_vel / hand_qd 순간값이 비물리적이다(물체 각속도 1~12 rad/s,
    손가락 관절 속도가 max_velocity 에 붙음). 물체 운동은 object_pose 유한차분으로 판단한다.

  - ft_validate_0915(중력 on) 실측: *_vel 선속도는 링크 원점이 아니라 PhysX 바디 질량중심 속도다(V1: 손-tcp 강체 관계가
    원점 오프셋 0.0669 m 가 아니라 0.090 m 레버로 R²=1.000000). 녹화 wrist_pose 회전은 USD right_hand_link 프레임으로
    URDF/cuRobo right_hand_link(meta grasp_keyframes 의 wrist_pose_world) 와 상수 180° 다르다(K1). wrench 는 녹화 프레임 기준.

검사:
  W1  [wrist]  정지(손목·tcp·손가락)·무접촉 프레임: world 로 돌린 손목 힘 = (0,0,+m_hand·g) ±2 %·2° (중력 off 면 < 0.1 N).
               여러 손목 자세에서, 켤레 회전·무회전·부호 반전 가설로도 계산해 프레임 버그를 가려낼 수 있었는지 같이 본다
  W1t [tcp]    같은 프레임: world tcp 힘 = (m_hand + m_tcp)·g ±2 %·2°
  W1c [wrist]  (중력 on) 정지 토크 = (R c) × F: 자세마다 하나의 c 로 맞는지(토크 프레임) + c 가 URDF 손 COM 과 1 cm 안인지(기준점)
  K1  [cross]  녹화 tcp/wrist pose vs URDF FK — F1b·W1c 가 URDF 체인으로 손 링크를 복원해도 되는지의 전제
  W1b [wrist]  무접촉 이동 프레임: 자유 손 모델 R² (올바른 회전 vs 켤레 회전) — 중력과 무관한 프레임 검사
  W2  [tcp]    tcp 링크 뉴턴 방정식 F_tcp - F_wrist = m_tcp·(a_tcp - g_vec) (world): 준정적 판정 + 전체 잔차 분포
               (a_tcp = tcp_vel 중앙차분 / 계단 모델 -v/τ 두 가지)
  W2b [tcp]    토크 전달 τ_tcp - τ_wrist - (p_wrist - p_tcp)×F_wrist ≈ r_com×m_tcp(a-g): 기준점=자식 원점 규약 검사
  W3  [cross]  들어 올린 준정적(|v_z|·|a_z|·|ω| 작음) 파지 프레임: F_wrist_z - m_hand·g(on) - 자유 손 모델 = m_obj·g ±0.15 N,
               데모별 (|ω| 게이트 대신 모델 예측으로 넓힌 프레임은 정보용 열)
  V1  [cross]  손 = tcp 고정: v_wrist - v_tcp = ω × R_tcp d 가 상수 d 로 맞는지 (*_vel 선속도 기준점 보고)
  W3d [cross]  (중력 on) 힘 비율 M = m_tcp (F_w·D)/|D|², D = F_tcp - F_wrist: 무접촉 = m_hand(보정), transport 파지 = m_hand + m_obj.
               속도 모델이 필요 없어 이동 중 프레임을 모두 쓴다 (중력 off 면 D ≈ 0 이라 조건 불량 → W3 사용)
  O1  [cross]  물체 중력 on 증거 (W3d/W3 비율 + 리셋 때 스폰 높이→정착 낙하; 스폰 meta 는 작업 폴더에서도 찾음)
  F1  [fingertip] approach/retreat/settle 손끝 힘 0 (아니면 테이블·물체 접촉 후보 목록), lower 끝 증가량(정보)
  F1b [fingertip] 모든 스테이지: tcp_pose + hand_q → URDF FK → cuRobo 충돌구의 테이블 여유. 손가락 힘 > 0.5 N 인데 그 손가락
               원위 구가 테이블 평면에 닿는(여유 ≤ 0) 프레임이 없어야 한다 (구는 링크 메시를 포함하도록 맞춘 것이라 여유 > 0 이면
               그 형상의 테이블 접촉은 배제; Isaac 콜라이더 자체는 바이너리 USD 라 오프라인으로 못 읽음). --table-z 로 음성 대조
  F2  [fingertip] 준정적 파지 Σ손끝 z vs -m_obj·g — 손바닥 접촉이 빠져 결론 불가, 수치만 (pass=None)
  F3  [fingertip] hand_tau vs max_effort(포화)·URDF effort, 손가락 속도 포화, 손끝 힘 피크가 테이블 가압과 겹치는지
  X1  [cross]  손목 힘 최대치 설명(스테이지·선행 채널·물체 속도) + 스테이지/상태별 손목 힘 분해 (pass=None)
"""
import argparse
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.episode import FINGER_NAMES, STAGE_NAMES  # noqa: E402  (numpy 만)
from tools.replay_episode import find_episode_dirs, find_run_dir, quat_angle, report_dir_for, write_report  # noqa: E402

G = 9.81
ZHAT = np.array([0.0, 0.0, 1.0])
# robot_cfg 에 질량이 없는 옛 run(중력 도입 전) 용: tools/gravity_ft_spike 2026-09-02 실측 PhysX 런타임 질량
HAND_MASS_FALLBACK_KG = 1.1146   # right_hand* 서브트리 합 (정지 wrist 10.9339 N)
TCP_MASS_FALLBACK_KG = 0.3467    # tcp 링크(F/T 커플러, USD 질량 0 → 콜라이더 부피로 파생)
TAU_DRIVE_FALLBACK_S = 0.05
TABLE_Z_FALLBACK = 0.845
NEED_KEYS = ('stage_id', 'wrist_pose', 'tcp_pose', 'wrist_vel', 'tcp_vel', 'wrist_wrench', 'tcp_wrench', 'object_pose')

# ---------------- 임계값 (근거는 docstring '측정 시점') ----------------
FREE_TIP_N = 0.05       # 손끝 무접촉
TIP_CONTACT_N = 0.5     # F1 '접촉'
QS_V = 0.005            # m/s: 샘플 시점 감속 |a| ≈ v/τ ≤ 0.1 m/s² → 손 관성 ≤ 0.11 N (손 자중의 1 %)
QS_W = 0.05             # rad/s: 회전 감속 × COM 오프셋(≈0.1 m) → ≤ 0.06 N
QS_A = 0.1              # m/s²  *_vel 중앙차분
QS_ALPHA = 0.5          # rad/s²
QS_QD = 0.05            # rad/s: W1 은 손가락도 멈춰 있어야 한다(릴리즈 직후 손가락 0.2 rad/s 로 열리면 손목에 ≈0.2 N)
OBJ_QS_V = 0.01         # m/s   물체 pose 유한차분 수직 속도 (파지 안에서 미끄러지는 중이면 제외)
MOVING_V = 0.05         # m/s   W1b '이동' 프레임
W1_REL, W1_ANG_DEG, W1_OFF_N = 0.02, 2.0, 0.1
FRAC_OK = 0.95          # 프레임 단위 판정의 통과 비율
ORIENT_SEP_DEG = 15.0   # W1 '서로 다른 손목 자세' 군집 간격
W1B_MIN_N, W1B_R2, W1B_R2_MARGIN = 30, 0.8, 0.3
W2_TOL_N, W2_TOL_REL = 0.05, 0.02
W2B_TOL_NM, W2B_TOL_REL, W2B_COM_BOUND_M = 0.02, 0.02, 0.05
LIFT_OFF_M = 0.03       # 물체가 초기 z 보다 이만큼 높으면 '들림' (테이블과 떨어짐)
ON_TABLE_M = 0.003      # 초기 z 에서 이 이내면 '테이블 위'
MODEL_GATE_N = 0.1      # W3: |ω| 게이트 대신 자유 손 모델 예측 |F_z| 이 이보다 작으면 준정적으로 인정
MODEL_MIN_R2 = 0.9
W3_TOL_N = 0.15         # QS_V·QS_W 가 허용하는 손 관성 상한(≈0.11 + 0.06 N) 과 같은 크기
W3_MIN_N = 3
FRAC_DEMO_OK = 0.8      # W3 run 판정: 판정 가능한 데모 중 허용오차 안 비율
SAT_FRAC = 0.98         # 포화 = 한계의 98 % 이상
SPIKE_MIN_N = 3.0
W1C_TOL_NM, W1C_TOL_REL = 0.02, 0.02   # 정지 토크 = (R c) x F 잔차 (W2b 와 같은 크기)
W1C_COM_TOL_M = 0.01    # 토크로 맞춘 손 COM vs URDF 손 COM (URDF 관성 원점 + PhysX 질량; 기준점 오류는 6.7 cm)
W3D_MIN_D_N = 1.0       # W3d: |F_tcp - F_wrist| 가 이보다 작으면 비율 추정 안 함 (중력 off 정지 ≈ 0 → 조건 불량)
W3D_CAL_REL = 0.01      # W3d: 무접촉 프레임 지탱 질량 중앙값 = m_hand ±1 %
V1_MIN_W = 0.05         # rad/s: V1 강체 속도 검사에 쓰는 tcp 각속도 하한
V1_R2 = 0.999
F1B_NEAR_M = 0.005      # F1b: 손끝 힘 > 0.5 N 인데 원위 링크 충돌구가 테이블에서 5 mm 안이면 이벤트로 나열


# ---------------- 수학 ----------------

def quat_to_mat(q):
    """(…,4) wxyz → (…,3,3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def axis_angle_quat(axis, deg):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    h = np.deg2rad(deg) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * axis])


def rot(R, v):
    return np.einsum('...ij,...j->...i', R, v)


def rot_inv(R, v):
    return np.einsum('...ji,...j->...i', R, v)


def vnorm(v):
    return np.linalg.norm(v, axis=-1)


def skew(v):
    o = np.zeros(v.shape[:-1] + (3, 3))
    o[..., 0, 1], o[..., 0, 2], o[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    o[..., 1, 0], o[..., 2, 0], o[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return o


def ddt(x, dt):
    return np.gradient(x, dt, axis=0) if len(x) > 2 else np.zeros_like(x)


def angle_to(v, ref):
    c = (v @ ref) / np.maximum(vnorm(v) * np.linalg.norm(ref), 1e-12)
    return np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0)))


def stats(x):
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return {'n': 0}
    return {'n': int(x.size), 'median': float(np.median(x)), 'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def fs(s, unit='N', nd=3):
    if not s.get('n'):
        return 'n=0'
    return f"n={s['n']} med={s['median']:.{nd}f} p95={s['p95']:.{nd}f} max={s['max']:.{nd}f} {unit}"


def first_true(mask):
    i = np.flatnonzero(mask)
    return int(i[0]) if i.size else None


def split_runs(idx):
    if idx.size == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def pearson(a, b):
    if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def free_hand_design(V, W, R):
    """자유 손 모델 설계행렬 (n,3,4): F ≈ -k·v + [ω]× R c  (계단 PD 감속의 선형·회전 항)."""
    return np.concatenate([-V[:, :, None], np.einsum('nij,njk->nik', skew(W), R)], axis=2)


def fit_free_hand(F, V, W, R):
    if len(F) < W1B_MIN_N:
        return None
    A = free_hand_design(V, W, R)
    x, *_ = np.linalg.lstsq(A.reshape(-1, 4), F.reshape(-1), rcond=None)
    res = F - np.einsum('nip,p->ni', A, x)
    r2 = 1.0 - float(np.sum(res ** 2)) / max(float(np.sum(F ** 2)), 1e-12)
    return {'params': x, 'r2': r2, 'k': float(x[0]), 'c': x[1:].tolist(), 'n': int(len(F)),
            'resid': stats(vnorm(res)), 'raw': stats(vnorm(F))}


def predict_free_hand(model, V, W, R):
    if model is None:
        return np.zeros_like(V)
    return np.einsum('nip,p->ni', free_hand_design(V, W, R), model['params'])


# ---------------- URDF 기구학 (numpy 만; K1·W1c·F1b 용) ----------------
# 녹화에는 손가락 링크 pose 가 없다 → 녹화된 tcp_pose(= URDF tcp FK 와 일치, K1) 에서 URDF 체인 + hand_q 로 손 링크를 복원한다.
# 녹화된 wrist_pose 의 회전은 USD right_hand_link 프레임이라 URDF right_hand_link 와 상수 회전만큼 다를 수 있다(K1 이 측정·보고).

def rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def axis_rot_n(axis, q):
    """축 axis 둘레 q (n,) 회전 → (n,3,3) (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    q = np.asarray(q, dtype=float)[:, None, None]
    return np.eye(3) + np.sin(q) * K + (1.0 - np.cos(q)) * (K @ K)


def load_urdf_kin(urdf):
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf).getroot()
    joints, inertial = {}, {}

    def vec(el, attr, n=3):
        return np.array([float(v) for v in (el.get(attr) or ' '.join(['0'] * n)).split()]) if el is not None else np.zeros(n)
    for j in root.iter('joint'):
        o, ax = j.find('origin'), j.find('axis')
        joints[j.find('child').get('link')] = {
            'name': j.get('name'), 'type': j.get('type'), 'parent': j.find('parent').get('link'),
            'xyz': vec(o, 'xyz'), 'R': rpy_mat(vec(o, 'rpy')), 'axis': vec(ax, 'xyz') if ax is not None else np.array([0, 0, 1.0])}
    for link in root.iter('link'):
        i = link.find('inertial')
        if i is not None and i.find('mass') is not None:
            inertial[link.get('name')] = (float(i.find('mass').get('value')), vec(i.find('origin'), 'xyz'))
    return {'joints': joints, 'inertial': inertial}


def fk_links(kin, root_link, T_root, qmap, want):
    """root_link 의 world 변환 T_root (n,4,4) 에서 want 링크들(root 아래)의 (n,4,4). qmap: 관절 이름 → (n,) rad."""
    J, n, out = kin['joints'], len(T_root), {root_link: T_root}

    def get(link):
        if link in out:
            return out[link]
        j = J[link]
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = j['R'], j['xyz']
        T = get(j['parent']) @ A
        if j['type'] in ('revolute', 'continuous'):
            M = np.tile(np.eye(4), (n, 1, 1))
            M[:, :3, :3] = axis_rot_n(j['axis'], qmap.get(j['name'], np.zeros(n)))
            T = T @ M
        out[link] = T
        return T
    return {w: get(w) for w in want}


def descendants(kin, link):
    kids = {}
    for c, j in kin['joints'].items():
        kids.setdefault(j['parent'], []).append(c)
    out, todo = [], [link]
    while todo:
        cur = todo.pop()
        out.append(cur)
        todo += kids.get(cur, [])
    return out


def pose_mat(p7):
    T = np.tile(np.eye(4), (len(p7), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = quat_to_mat(p7[:, 3:]), p7[:, :3]
    return T


# ---------------- run 문맥 ----------------

def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _load_yaml(path):
    if not path or not os.path.exists(path):
        return None
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except Exception:
        return None


def gravity_from_sim(sim):
    """isaacexec.pickplace_env.resolve_gravity_cfg 와 같은 해석 (그 모듈은 isaacsim 을 import 하므로 복제)."""
    block = sim.get('gravity')
    if block is not None:
        return bool(block.get('right_arm', False)), f"sim.gravity.right_arm={block.get('right_arm')}"
    return (not sim.get('disable_robot_gravity', True),
            f"sim.disable_robot_gravity={sim.get('disable_robot_gravity')} (legacy key)")


def robot_asset_paths(cfg):
    """config planner.curobo_robot_config → (cuRobo yml, urdf) 절대경로 (없으면 (None, None))."""
    try:
        asset = cfg.get('asset_path', 'asset')
        yml = os.path.join(REPO, asset, (cfg.get('planner') or {})['curobo_robot_config'])
        m = re.search(r"urdf_path:\s*['\"]?([^'\"\s#]+)", open(yml).read())
        urdf = os.path.join(REPO, asset, m.group(1))
        return (yml, urdf) if os.path.exists(urdf) else (None, None)
    except Exception:
        return None, None


def load_kinematics(cfg, rc):
    """URDF 체인 + cuRobo 충돌 구(손 링크) + PhysX 링크 질량. 없으면 (None, 이유)."""
    yml, urdf = robot_asset_paths(cfg)
    if urdf is None:
        return None, 'no planner.curobo_robot_config/urdf in run config'
    try:
        kin = load_urdf_kin(urdf)
    except Exception as ex:
        return None, f'urdf parse failed: {ex}'
    spheres = {}
    y = _load_yaml(yml) or {}
    cs = (((y.get('robot_cfg') or {}).get('kinematics') or {}).get('collision_spheres'))
    if isinstance(cs, str):
        cs = (_load_yaml(os.path.join(os.path.dirname(yml), cs)) or {}).get('collision_spheres')
    for link, lst in (cs or {}).items():
        spheres[link] = (np.array([s['center'] for s in lst], dtype=float), np.array([s['radius'] for s in lst], dtype=float))
    kin['spheres'] = spheres
    kin['urdf'], kin['yml'] = os.path.relpath(urdf, REPO), os.path.relpath(yml, REPO)
    arm = rc.get('right_arm') or {}
    kin['physx_mass'] = dict(zip(arm.get('body_names') or [], arm.get('body_masses_kg') or []))
    kin['T_world_base'] = np.asarray(arm['T_world_base'], dtype=float) if arm.get('T_world_base') else None
    kin['hand_links'] = [l for l in descendants(kin, 'right_hand_link') if l.startswith('right_hand')]
    fingers = (rc.get('fingers') or {}).get('distal_links') or {
        f: [f'right_hand_{f}_rota_link2' if f in ('thumb', 'index') else f'right_hand_{f}_link2'] for f in FINGER_NAMES}
    kin['distal_sphere_link'] = {f: next((l for l in fingers.get(f, []) if l in spheres), None) for f in FINGER_NAMES}
    return kin, None


def urdf_hand_efforts(cfg, names):
    """config planner.curobo_robot_config 의 urdf_path → 손 관절 effort 한계 (없으면 None)."""
    try:
        _, urdf = robot_asset_paths(cfg)
        import xml.etree.ElementTree as ET
        eff = {}
        for j in ET.parse(urdf).getroot().iter('joint'):
            lim = j.find('limit')
            if lim is not None and lim.get('effort') is not None:
                eff[j.get('name')] = float(lim.get('effort'))
        vals = [eff.get(n) for n in names]
        return (np.array(vals, dtype=float), os.path.relpath(urdf, REPO)) if all(v is not None for v in vals) else (None, None)
    except Exception:
        return None, None


def load_run_context(run_dir, hand_mass=None, tcp_mass=None, gravity=None, table_z=None):
    ctx = {'run_dir': run_dir, 'problems': [], 'notes': []}
    rc = (_load_json(os.path.join(run_dir, 'robot_cfg.json')) if run_dir else None) or {}
    cfg = (_load_yaml(os.path.join(run_dir, 'config.yaml')) if run_dir else None) or {}
    arm = rc.get('right_arm') or {}
    sim = cfg.get('sim') or {}
    g_cfg = gravity_from_sim(sim) if sim else None
    if gravity is not None:
        ctx['gravity'], ctx['gravity_src'] = bool(gravity), '--gravity'
    elif 'gravity' in arm:
        ctx['gravity'], ctx['gravity_src'] = bool(arm['gravity']), f"robot_cfg.right_arm.gravity={arm['gravity']}"
    elif g_cfg is not None:
        ctx['gravity'], ctx['gravity_src'] = g_cfg[0], 'config ' + g_cfg[1]
    else:
        ctx['gravity'], ctx['gravity_src'] = True, 'unknown (no robot_cfg/config) → assumed ON'
        ctx['problems'].append('robot gravity setting not found; assumed ON')
    if g_cfg is not None:
        ctx['gravity_src'] += f'; config {g_cfg[1]}'
        if 'gravity' in arm and bool(arm['gravity']) != g_cfg[0]:
            ctx['problems'].append(f'robot_cfg gravity={arm["gravity"]} disagrees with config ({g_cfg[1]})')
    names = arm.get('body_names') or []
    bm = arm.get('body_masses_kg')

    def mass(cli, key, pick, fallback, label):
        if cli is not None:
            return float(cli), '--' + label.replace('_', '-')
        if arm.get(key) is not None:
            return float(arm[key]), f'robot_cfg.right_arm.{key}'
        if bm and names and len(bm) == len(names):
            sel = [m for n, m in zip(names, bm) if pick(n)]
            if sel:
                return float(sum(sel)), 'robot_cfg.right_arm.body_masses_kg'
        ctx['notes'].append(f'{label}: robot_cfg 에 없음 → fallback {fallback} kg (tools/gravity_ft_spike 2026-09-02 실측)')
        return fallback, 'fallback (gravity_ft_spike 2026-09-02 measurement)'
    ctx['hand_mass'], ctx['hand_mass_src'] = mass(hand_mass, 'hand_mass_kg', lambda n: n.startswith('right_hand'),
                                                  HAND_MASS_FALLBACK_KG, 'hand_mass')
    ctx['tcp_mass'], ctx['tcp_mass_src'] = mass(tcp_mass, 'tcp_mass_kg', lambda n: n == 'tcp', TCP_MASS_FALLBACK_KG, 'tcp_mass')
    kp = np.asarray(arm.get('stiffness') or [], dtype=float)
    kd = np.asarray(arm.get('damping') or [], dtype=float)
    if kp.size >= 3 and kd.size >= 3 and np.all(kp[:3] > 0):
        ctx['tau_drive'], ctx['tau_src'] = float(np.median(kd[:3] / kp[:3])), 'robot_cfg kd/kp (arm joints 0-2)'
    else:
        ctx['tau_drive'], ctx['tau_src'] = TAU_DRIVE_FALLBACK_S, 'fallback'
    dof = arm.get('dof_names_canonical') or []
    ctx['hand_joint_names'] = dof[6:18] if len(dof) >= 18 else None
    me, mv = arm.get('max_effort'), arm.get('max_velocity')
    ctx['hand_max_effort'] = np.asarray(me[6:18], dtype=float) if me and len(me) >= 18 else None
    ctx['hand_max_velocity'] = np.asarray(mv[6:18], dtype=float) if mv and len(mv) >= 18 else None
    ctx['urdf_effort'], ctx['urdf_path'] = (urdf_hand_efforts(cfg, ctx['hand_joint_names'])
                                            if ctx['hand_joint_names'] else (None, None))
    ctx['table_z'] = float((rc.get('scene') or {}).get('table_height') or sim.get('table_height') or TABLE_Z_FALLBACK)
    if table_z is not None:
        ctx['notes'].append(f"table z overridden by --table-z: {table_z} (run value {ctx['table_z']})")
        ctx['table_z'] = float(table_z)
    wf = arm.get('wrench_frame') or {}
    if wf.get('tcp_supported_mass_kg') is not None:
        ctx['tcp_supported_mass'], ctx['tcp_supported_src'] = float(wf['tcp_supported_mass_kg']), 'robot_cfg wrench_frame.tcp_supported_mass_kg'
    else:
        ctx['tcp_supported_mass'], ctx['tcp_supported_src'] = ctx['hand_mass'] + ctx['tcp_mass'], 'hand + tcp mass'
    ctx['kin'], ctx['kin_why'] = load_kinematics(cfg, rc) if cfg else (None, 'no config.yaml')
    return ctx


def object_mass(gdir, meta):
    cands = [(meta, 'demo meta'), (_load_json(os.path.join(os.path.dirname(gdir), 'meta.json')), 'episode meta')]
    try:
        cands.append((_load_json(os.path.join(report_dir_for(gdir), 'meta.json')), 'work-dir meta'))
    except Exception:
        pass
    for m, src in cands:
        if not m:
            continue
        phys = m.get('object_physics') or (m.get('reset') or {}).get('object') or {}
        if phys.get('mass') is not None:
            return float(phys['mass']), f'{src} object_physics.mass'
    return None, None


# ---------------- 에피소드 분석 ----------------

def analyze_episode(gdir, ctx):
    rel = os.path.relpath(gdir, ctx['run_dir']) if ctx.get('run_dir') else os.path.basename(gdir)
    ep = np.load(os.path.join(gdir, 'episode.npz'))
    keys = set(ep.files)
    miss = [k for k in NEED_KEYS if k not in keys]
    if miss:
        return {'demo': rel, 'skip': f'missing keys {miss}'}

    def f(k):
        return np.asarray(ep[k], dtype=np.float64)
    meta = _load_json(os.path.join(gdir, 'meta.json')) or {}
    m_obj, m_obj_src = object_mass(gdir, meta)
    dt = 1.0 / (float(ep['control_hz']) if 'control_hz' in keys else 20.0)
    sid = np.asarray(ep['stage_id']).astype(int)
    T = len(sid)
    idx = np.arange(T)
    g_on, mh, mt = ctx['gravity'], ctx['hand_mass'], ctx['tcp_mass']
    e_w = mh * G * ZHAT if g_on else np.zeros(3)            # 정지 시 기대 손목 힘 (world)
    e_t = (mh + mt) * G * ZHAT if g_on else np.zeros(3)

    wp, tp, op = f('wrist_pose'), f('tcp_pose'), f('object_pose')
    wv, tv = f('wrist_vel'), f('tcp_vel')
    Rw, Rt = quat_to_mat(wp[:, 3:]), quat_to_mat(tp[:, 3:])
    ww, tw = f('wrist_wrench'), f('tcp_wrench')
    Fw, Tw, Ft, Tt = rot(Rw, ww[:, :3]), rot(Rw, ww[:, 3:]), rot(Rt, tw[:, :3]), rot(Rt, tw[:, 3:])
    Fw_c, Ft_c = rot_inv(Rw, ww[:, :3]), rot_inv(Rt, tw[:, :3])   # 켤레(틀린) 회전 — 판별력 비교용

    aw, alw, at, alt = ddt(wv[:, :3], dt), ddt(wv[:, 3:], dt), ddt(tv[:, :3], dt), ddt(tv[:, 3:], dt)
    qs = ((vnorm(wv[:, :3]) < QS_V) & (vnorm(wv[:, 3:]) < QS_W) & (vnorm(aw) < QS_A) & (vnorm(alw) < QS_ALPHA)
          & (vnorm(tv[:, :3]) < QS_V) & (vnorm(tv[:, 3:]) < QS_W) & (vnorm(at) < QS_A) & (vnorm(alt) < QS_ALPHA))

    dz = op[:, 2] - op[0, 2]
    disp = vnorm(op[:, :3] - op[0, :3])
    ov_fd = ddt(op[:, :3], dt)                                    # 물체 속도는 pose 유한차분으로
    ov = f('object_vel') if 'object_vel' in keys else None
    # 이 도구의 손끝 검사(F1~F3)는 '월드 프레임, 환경→손끝, 법선' 인 PhysX net contact force 를 전제로 만들어졌다.
    # 2026-09-17 부터 그 채널은 fingertip_physx_normal_force 이고 fingertip_force 는 link2 로컬·손끝→환경·법선+마찰이다
    # (isaacexec/episode.py fingertip_force_source). 새 run 에서는 PhysX 채널을 쓰고, 없으면 새 채널을 월드로 돌려 부호를 맞춘다.
    if 'fingertip_physx_normal_force' in keys:
        has_tip, tip = True, f('fingertip_physx_normal_force')
    elif 'fingertip_force' in keys and 'fingertip_force_source' in keys and 'fingertip_pose' in keys:
        has_tip = True
        Rf = quat_to_mat(f('fingertip_pose')[..., 3:].reshape(-1, 4)).reshape(T, len(FINGER_NAMES), 3, 3)
        tip = -np.einsum('tfij,tfj->tfi', Rf, f('fingertip_force'))   # 손끝→환경(링크) → 환경→손끝(월드)
    else:
        has_tip = 'fingertip_force' in keys
        tip = f('fingertip_force') if has_tip else np.zeros((T, len(FINGER_NAMES), 3))
    tipn = vnorm(tip)
    tip_max, tip_sum, S = tipn.max(1), tipn.sum(1), tip.sum(1)
    contact = tip_max >= FREE_TIP_N
    ci = np.flatnonzero(contact)
    first_c, last_c = (int(ci[0]), int(ci[-1])) if ci.size else (T, -1)
    free = (((sid == 0) & (idx < first_c)) | ((sid >= 7) & (idx > last_c))) & ~contact
    fingers_still = (np.abs(f('hand_qd')).max(1) < QS_QD) if 'hand_qd' in keys else np.ones(T, dtype=bool)
    w1m = free & qs & fingers_still
    mov = free & (vnorm(wv[:, :3]) > MOVING_V)
    held = np.isin(sid, (3, 4, 5)) & (dz > LIFT_OFF_M) & (contact if has_tip else True)
    vqs = (held & (np.abs(wv[:, 2]) < QS_V) & (np.abs(tv[:, 2]) < QS_V) & (np.abs(aw[:, 2]) < QS_A)
           & (np.abs(ov_fd[:, 2]) < OBJ_QS_V))
    dev = vnorm(Fw - e_w)
    lever = wp[:, :3] - tp[:, :3]

    cat = np.full(T, 'other', dtype='<U16')
    cat[free & qs], cat[free & ~qs] = 'free_static', 'free_moving'
    cat[contact & (dz < ON_TABLE_M)] = 'contact_on_table'
    cat[contact & (dz > LIFT_OFF_M)] = 'held_lifted'

    out = {'demo': rel, 'dir': gdir, 'frames': T, 'has_tip': has_tip, 'm_obj': m_obj, 'm_obj_src': m_obj_src}
    # W3d: 힘만으로 지탱 질량 — 손(+물체)과 tcp 가 같은 가속도 a 로 움직이면 F_wrist = M (a-g), F_tcp - F_wrist = m_tcp (a-g)
    #      → M = m_tcp (F_w·D)/|D|².  중력 on 이면 |D| ≈ m_tcp g ≈ 3.4 N 로 잘 조건화되고 속도 모델이 필요 없다.
    D, Dc_ = Ft - Fw, Ft_c - Fw_c
    dd = np.sum(D * D, 1)
    msup = np.where(dd > W3D_MIN_D_N ** 2, mt * np.sum(Fw * D, 1) / np.maximum(dd, 1e-12), np.nan)
    msup_c = np.where(np.sum(Dc_ * Dc_, 1) > W3D_MIN_D_N ** 2, mt * np.sum(Fw_c * Dc_, 1) / np.maximum(np.sum(Dc_ * Dc_, 1), 1e-12), np.nan)
    out['w3d'] = OrderedDict([('free', msup[free]), ('free_c', msup_c[free])] +
                             [(STAGE_NAMES[s], msup[held & (sid == s)]) for s in (3, 4, 5)] +
                             [(STAGE_NAMES[s] + '_c', msup_c[held & (sid == s)]) for s in (3, 4, 5)] +
                             [('held', msup[held]), ('held_c', msup_c[held])])
    Wt = tv[:, 3:]
    v1m = vnorm(Wt) > V1_MIN_W
    out['pool'] = {
        'w1_F': Fw[w1m], 'w1_Fc': Fw_c[w1m], 'w1_q': wp[w1m, 3:], 'w1_stage': sid[w1m],
        'w1_T': Tw[w1m], 'w1_R': Rw[w1m], 'w1_Ft': Ft[w1m], 'w1_Ftc': Ft_c[w1m], 'w1_Tt': Tt[w1m], 'w1_Rt': Rt[w1m],
        'w1_ww': ww[w1m], 'w1_lever': lever[w1m], 'free_q': wp[free, 3:],
        'v1_A': np.einsum('nij,njk->nik', skew(Wt), Rt)[v1m], 'v1_b': (wv[:, :3] - tv[:, :3])[v1m],
        'v1_L': rot_inv(Rt, wp[:, :3] - tp[:, :3])[v1m], 'v1_dw': vnorm(wv[:, 3:] - Wt)[v1m] / vnorm(Wt)[v1m],
        'free_F': (Fw - e_w)[free], 'free_Fc': (Fw_c - e_w)[free], 'free_v': wv[free, :3], 'free_w': wv[free, 3:],
        'free_R': Rw[free], 'free_mov': mov[free],
        'w2_D': Ft - Fw, 'w2_Dc': Ft_c - Fw_c, 'w2_qs': qs, 'w2_a': at, 'w2_v': tv[:, :3],
        'w2b_T': Tt - Tw - np.cross(lever, Fw), 'w2b_R': Rt, 'w2b_Tw': vnorm(Tw), 'w2b_lever': vnorm(np.cross(lever, Fw)),
        'dev': dev, 'stage': sid, 'cat': cat, 'vw': vnorm(wv[:, :3]),
        'tip_sum': tip_sum, 'on_table': contact & (dz < ON_TABLE_M) & (sid <= 2), 'lifted': contact & (dz > LIFT_OFF_M),
        'Fz_dev': (Fw - e_w)[:, 2], 'F_dev': Fw - e_w, 'S': S,
    }
    out['w1_n'] = int(w1m.sum())
    # W3/F2 원자료 (자유 손 모델은 run 단위로 맞춘 뒤 evaluate 에서 뺀다)
    out['w3_raw'] = {'Fz': (Fw - e_w)[vqs, 2], 'Fzc': (Fw_c - e_w)[vqs, 2], 'v': wv[vqs, :3], 'w': wv[vqs, 3:],
                     'R': Rw[vqs], 'S': S[vqs], 'tip_sum': tip_sum[vqs]}
    out['held_raw'] = {'Fz': (Fw - e_w)[held, 2], 'v': wv[held, :3], 'w': wv[held, 3:], 'R': Rw[held],
                       'n': int(held.sum()), 'tip_sum_median': float(np.median(tip_sum[held])) if held.any() else None}
    if ov is not None and held.any():
        out['object_vel_chatter'] = {
            'held_ang_rec_median': float(np.median(vnorm(ov[held, 3:]))),
            'held_wrist_ang_median': float(np.median(vnorm(wv[held, 3:]))),
            'held_lin_rec_minus_posefd_median': float(np.median(vnorm(ov[held, :3] - ov_fd[held])))}
    wmeta = {}
    if not meta.get('spawn_pos'):
        try:
            wmeta = _load_json(os.path.join(report_dir_for(gdir), 'meta.json')) or {}   # 데이터셋 meta 는 최소 키만 → 작업 폴더 meta
        except Exception:
            wmeta = {}
    sp, sm = meta.get('spawn_pos') or wmeta.get('spawn_pos'), meta.get('object_pose_world') or wmeta.get('object_pose_world')
    out['spawn_drop_mm'] = float((sp[2] - sm[2]) * 1000) if sp and sm else None

    # ---- 기구학: K1 (녹화 pose vs URDF FK), W1c 용 URDF 손 질량중심, F1b 손 충돌구의 테이블 여유 ----
    kin = ctx.get('kin')
    out['kin'] = None
    if kin is not None and 'hand_q' in keys and 'hand_joint_names' in keys:
        hq = f('hand_q')
        qmap = {str(n): hq[:, i] for i, n in enumerate(ep['hand_joint_names'])}
        sph_links = [l for l in kin['hand_links'] if l in kin['spheres']]
        mass_links = [l for l in kin['hand_links'] if l in kin['inertial']]
        TL = fk_links(kin, 'tcp', pose_mat(tp), qmap, sorted(set(sph_links + mass_links + ['right_hand_link'])))
        Twk = TL['right_hand_link']
        k = {'wrist_pos_err_mm': vnorm(Twk[:, :3, 3] - wp[:, :3]) * 1000,
             'wrist_R_off': np.einsum('nji,njk->nik', Twk[:, :3, :3], Rw)}          # R_urdf^T R_recorded
        if kin['T_world_base'] is not None and 'arm_q' in keys and 'arm_joint_names' in keys:
            aq = f('arm_q')
            Ttk = fk_links(kin, 'base', np.tile(kin['T_world_base'], (T, 1, 1)),
                           {str(n): aq[:, i] for i, n in enumerate(ep['arm_joint_names'])}, ['tcp'])['tcp']
            k['tcp_pos_err_mm'] = vnorm(Ttk[:, :3, 3] - tp[:, :3]) * 1000
            k['tcp_rot_err_deg'] = np.rad2deg(np.arccos(np.clip((np.einsum('nji,nji->n', Ttk[:, :3, :3], Rt) - 1) / 2, -1, 1)))
        pm = kin['physx_mass']
        ms = np.array([pm.get(l, kin['inertial'][l][0]) for l in mass_links])
        com = sum(m_ * (rot(TL[l][:, :3, :3], np.tile(kin['inertial'][l][1], (T, 1))) + TL[l][:, :3, 3])
                  for m_, l in zip(ms, mass_links)) / ms.sum()
        out['pool']['w1_rcom_urdf'] = (com - wp[:, :3])[w1m]
        k['urdf_hand_mass_used'] = float(ms.sum())
        clear = {}
        for l in sph_links:
            c, r = kin['spheres'][l]
            z = np.einsum('nj,sj->ns', TL[l][:, 2, :3], c) + TL[l][:, 2, 3][:, None] - r[None]
            clear[l] = z.min(1) - ctx['table_z']
        allc = np.stack([clear[l] for l in sph_links], 1)
        dl = kin['distal_sphere_link']
        distal = np.stack([clear[dl[fn]] if dl.get(fn) in clear else np.full(T, np.inf) for fn in FINGER_NAMES], 1)
        per_stage = OrderedDict()
        for s in range(len(STAGE_NAMES)):
            m = sid == s
            if not m.any():
                continue
            j = int(np.argmin(allc[m].min(0)))
            per_stage[STAGE_NAMES[s]] = {'distal_min_mm': (distal[m].min(0) * 1000).tolist(),
                                         'hand_min_mm': float(allc[m].min() * 1000), 'hand_min_link': sph_links[j]}
        ev = []
        for i, kf in zip(*np.nonzero((tipn > TIP_CONTACT_N) & (distal < F1B_NEAR_M))):
            ev.append({'demo': rel, 'frame': int(i), 'stage': STAGE_NAMES[sid[i]], 'finger': FINGER_NAMES[kf],
                       'F_N': tip[i, kf].tolist(), 'absF_N': float(tipn[i, kf]), 'clear_mm': float(distal[i, kf] * 1000),
                       'cos_up': float(tip[i, kf, 2] / max(tipn[i, kf], 1e-12)), 'object_dz_mm': float(dz[i] * 1000),
                       'touch_possible': bool(distal[i, kf] <= 0.0)})
        jmin = int(np.argmin(allc.min(1)))
        k['f1b'] = {'per_stage': per_stage, 'events': ev, 'distal_clear': distal, 'hand_clear_min': allc.min(1),
                    'min': {'frame': jmin, 'stage': STAGE_NAMES[sid[jmin]], 'mm': float(allc[jmin].min() * 1000),
                            'link': sph_links[int(np.argmin(allc[jmin]))], 'tip_N': tipn[jmin].tolist()},
                    'hand_below0_frames': int((allc.min(1) <= 0).sum())}
        out['kin'] = k

    # F1: 무접촉이어야 할 스테이지의 손끝 힘
    table_z = ctx['table_z']
    out['f1_counts'] = {}
    events = []
    for st in (0, 7, 8):
        m = sid == st
        out['f1_counts'][st] = ((tipn[m] > TIP_CONTACT_N).sum(0).tolist(), int(m.sum()))
        for k, fname in enumerate(FINGER_NAMES):
            for run_ in split_runs(np.flatnonzero(m & (tipn[:, k] > TIP_CONTACT_N))):
                j = int(run_[np.argmax(tipn[run_, k])])
                lo, hi = max(int(run_[0]) - 1, 0), min(int(run_[-1]) + 1, T - 1)
                moved = float(vnorm(op[lo:hi + 1, :3] - op[lo, :3]).max())
                events.append({'demo': rel, 'stage': STAGE_NAMES[st], 'finger': fname,
                               'frames': [int(run_[0]), int(run_[-1])], 'max_N': float(tipn[j, k]),
                               'wrist_z_above_table_m': float(wp[j, 2] - table_z),
                               'object_z_above_table_m': float(op[j, 2] - table_z), 'object_dz_m': float(dz[j]),
                               'object_moved_mm': moved * 1000,
                               'candidate': 'object contact (object moved)' if moved > 1e-3 else 'table/other (object static)'})
    out['f1_events'] = events
    low, tr = sid == 5, sid == 4
    if has_tip and low.sum() >= 3 and tr.any():
        out['lower'] = {'tip_sum_transport_median': float(np.median(tip_sum[tr])),
                        'tip_sum_lower_last3_median': float(np.median(tip_sum[low][-3:])),
                        'wrist_z_min_above_table_m': float(wp[low, 2].min() - table_z),
                        'object_dz_end_of_lower_m': float(dz[low][-1])}

    # F3: 손 토크·속도 포화, 손끝 힘 피크
    g25 = np.isin(sid, (2, 3, 4, 5))
    f3 = {}
    if 'hand_tau' in keys and g25.any():
        jmax = np.abs(f('hand_tau')[g25]).max(0)
        j = int(np.argmax(jmax))
        f3['hand_tau_max_Nm'] = float(jmax[j])
        f3['hand_tau_argmax_joint'] = ctx['hand_joint_names'][j] if ctx['hand_joint_names'] else j
        if ctx['hand_max_effort'] is not None:
            f3['effort_ratio_max'] = float((jmax / ctx['hand_max_effort']).max())
        if ctx['urdf_effort'] is not None:
            f3['urdf_ratio_max'] = float((jmax / ctx['urdf_effort']).max())
    if 'hand_qd' in keys and ctx['hand_max_velocity'] is not None:
        sat = np.abs(f('hand_qd')) >= SAT_FRAC * ctx['hand_max_velocity']
        f3['vel_sat_frac_grasp'] = float(sat[g25].any(1).mean()) if g25.any() else None
        f3['vel_sat_frac_free'] = float(sat[free].any(1).mean()) if free.any() else None
    if has_tip and ci.size:
        pk = int(np.argmax(tip_sum))
        d_pk = float(dev[pk])
        if dz[pk] < ON_TABLE_M:
            cls = 'on_table_loaded' if d_pk >= 5.0 else 'on_table_unloaded'
        elif dz[pk] > LIFT_OFF_M:
            cls = 'lifted_internal' if d_pk < 2.0 else 'lifted_loaded'
        else:
            cls = 'transitional'
        f3['tip_peak'] = {'frame': pk, 'stage': STAGE_NAMES[sid[pk]], 'tip_sum_N': float(tip_sum[pk]),
                          'tip_max_finger': FINGER_NAMES[int(np.argmax(tipn[pk]))], 'tip_max_N': float(tip_max[pk]),
                          'wrist_dev_N': d_pk, 'wrist_Fz_dev_N': float((Fw - e_w)[pk, 2]), 'object_dz_mm': float(dz[pk] * 1000),
                          'class': cls}
    out['f3'] = f3

    # X1: 이 데모의 손목 힘 최대치
    sp_i = int(np.argmax(dev))
    free_max = float(dev[free].max()) if free.any() else 0.0
    thr = max(SPIKE_MIN_N, 1.5 * free_max)
    x1 = {'frame': sp_i, 'stage': STAGE_NAMES[sid[sp_i]], 'wrist_dev_N': float(dev[sp_i]),
          'wrist_F_world_dev': (Fw - e_w)[sp_i].tolist(), 'tcp_dev_N': float(vnorm(Ft - e_t)[sp_i]),
          'tip_sum_N': float(tip_sum[sp_i]), 'tip_per_finger_N': tipn[sp_i].tolist(),
          'object_dz_mm': float(dz[sp_i] * 1000), 'object_speed_posefd': float(vnorm(ov_fd[sp_i])),
          'wrist_speed': float(vnorm(wv[sp_i, :3])), 'free_window_max_N': free_max, 'onset_threshold_N': thr,
          'onset': {'fingertip>0.5N': first_true(tip_max > TIP_CONTACT_N), 'wrist>thr': first_true(dev > thr),
                    'tcp>thr': first_true(vnorm(Ft - e_t) > thr), 'object_pose>0.5mm': first_true(disp > 5e-4)}}
    if ov is not None:
        x1['object_vel_rec_lin'] = float(vnorm(ov[sp_i, :3]))
        x1['object_vel_rec_ang'] = float(vnorm(ov[sp_i, 3:]))
        x1['onset']['object_vel>5mm/s'] = first_true(vnorm(ov[:, :3]) > 0.005)
    after = np.flatnonzero((idx > sp_i) & (dev < 0.1 * dev[sp_i]))
    x1['unload_frame'] = int(after[0]) if after.size else None
    if x1['unload_frame'] is not None:
        u = x1['unload_frame']
        x1['at_unload'] = {'stage': STAGE_NAMES[sid[u]], 'wrist_dev_N': float(dev[u]), 'tip_sum_N': float(tip_sum[u]),
                           'object_dz_mm': float(dz[u] * 1000)}
    if out.get('kin'):
        b = out['kin']['f1b']
        x1['distal_clear_mm'] = (b['distal_clear'][sp_i] * 1000).tolist()
        x1['hand_clear_min_mm'] = float(b['hand_clear_min'][sp_i] * 1000)
    out['x1'] = x1
    return out


# ---------------- run 단위 판정 ----------------

def row(cid, channel, what, expected, measured, ok, note=''):
    return OrderedDict([('id', cid), ('channel', channel), ('what', what), ('expected', expected),
                        ('measured', measured), ('pass', None if ok is None else bool(ok)), ('note', note)])


def orientation_clusters(Q):
    reps = []
    for q in Q[::max(1, len(Q) // 2000)]:
        if all(np.rad2deg(quat_angle(q, r)) > ORIENT_SEP_DEG for r in reps):
            reps.append(q)
    if not reps:
        return [], np.zeros(0, dtype=int)
    lab = np.argmin(np.stack([quat_angle(Q, r) for r in reps], 1), 1)
    return reps, lab


def count_orientations(Q):
    return len(orientation_clusters(Q)[0])


def fit_static_com(Tq, F, R):
    """정지 토크 τ = (R c) × F  (world) → 링크 로컬 c 최소제곱. (c, 잔차 (n,), 특이값) 또는 None."""
    if len(F) < 3:
        return None
    A = -np.einsum('nij,njk->nik', skew(F), R)
    c, *_ = np.linalg.lstsq(A.reshape(-1, 3), Tq.reshape(-1), rcond=None)
    return c, vnorm(Tq - np.einsum('nij,j->ni', A, c)), np.linalg.svd(A.reshape(-1, 3), compute_uv=False)


def evaluate(eps, ctx):
    good = [e for e in eps if 'skip' not in e]
    checks, det = [], OrderedDict()
    if not good:
        return [row('ALL', 'cross', 'episodes readable', '>=1', 'none', False)], det

    def P(k):
        return np.concatenate([e['pool'][k] for e in good])

    def P_opt(k):
        return P(k) if all(k in e['pool'] for e in good) else None
    g_on, mh, mt, tau = ctx['gravity'], ctx['hand_mass'], ctx['tcp_mass'], ctx['tau_drive']
    gvec = -G * ZHAT if g_on else np.zeros(3)
    gtxt = 'ON' if g_on else 'OFF'

    # ---- W1 ----
    F, Fc, Q, W1S = P('w1_F'), P('w1_Fc'), P('w1_q'), P('w1_stage')
    n = len(F)
    if n == 0:
        checks.append(row('W1', 'wrist', 'static no-contact wrist force (world) = hand weight', '-', 'no frames', None))
    else:
        reps, lab = orientation_clusters(Q)
        n_or = len(reps)
        n_demo = sum(1 for e in good if e['w1_n'])
        src = ', '.join(f'{STAGE_NAMES[s]} {int((W1S == s).sum())}' for s in np.unique(W1S))
        Fl = P('w1_ww')[:, :3]                                  # 회전 없이 local 을 world 로 취급(틀린 가설)
        zl = Fl[:, 2] if len(Fl) else np.zeros(0)
        if g_on:
            mg = mh * G

            def okf(X):
                return (np.abs(vnorm(X) - mg) / mg < W1_REL) & (angle_to(X, ZHAT) < W1_ANG_DEG)
            ok, okc, okid, okneg = okf(F), okf(Fc), okf(Fl), okf(-F)
            exp = f'(0,0,+{mg:.3f}) N = m_hand {mh:.4f} kg * g, |rel err|<{W1_REL:.0%}, angle<{W1_ANG_DEG:g} deg'
            gl = rot_inv(P('w1_R'), np.tile(-ZHAT, (n, 1)))      # 손 로컬에서 본 중력 방향: 자세 다양성
            spread = float(np.rad2deg(np.max(np.arccos(np.clip(gl @ np.median(gl, 0) / np.linalg.norm(np.median(gl, 0)), -1, 1)))))
            meas = (f'{n} frames ({src}) / {n_demo} demos / {n_or} orientation clusters (15 deg); gravity direction in hand-local '
                    f'frame spans up to {spread:.1f} deg from its median; |F| {fs(stats(vnorm(F)))}; '
                    f'rel err {fs(stats(np.abs(vnorm(F) - mg) / mg * 100), "%", 2)}; angle {fs(stats(angle_to(F, ZHAT)), "deg", 2)}; '
                    f'within tol {ok.mean():.1%}. Wrong hypotheses within tol: conjugate rotation {okc.mean():.1%}, '
                    f'no rotation (local read as world) {okid.mean():.1%}, sign flipped {okneg.mean():.1%}')
            discr = max(okc.mean(), okid.mean(), okneg.mean()) < FRAC_OK
            note = ('frame, rotation direction and sign discriminated: every wrong hypothesis fails' if discr else
                    'WARNING: a wrong hypothesis also passes; orientation set cannot catch that frame bug')
            det['W1_orient'] = [OrderedDict([('cluster', i), ('frames', int((lab == i).sum())),
                                             ('gravity_dir_hand_local', np.round(np.median(gl[lab == i], 0), 3).tolist()),
                                             ('rel_err_max_pct', float((np.abs(vnorm(F[lab == i]) - mg) / mg * 100).max())),
                                             ('angle_max_deg', float(angle_to(F[lab == i], ZHAT).max())),
                                             ('conj_angle_median_deg', float(np.median(angle_to(Fc[lab == i], ZHAT))))])
                                for i in range(n_or)]
        else:
            ok = vnorm(F) < W1_OFF_N
            exp = f'|F| < {W1_OFF_N} N (robot gravity OFF)'
            meas = (f'{n} frames ({src}) / {n_demo} demos / {n_or} orientations: |F| {fs(stats(vnorm(F)))}; within tol {ok.mean():.1%}')
            note = 'gravity OFF: magnitude only, cannot discriminate frames (see W1b/W2)'
        checks.append(row('W1', 'wrist', f'static no-contact wrist force (world) = hand weight [gravity {gtxt}]',
                          exp, meas, ok.mean() >= FRAC_OK, note))

        # ---- W1t: 정지 tcp 힘 = (손 + tcp) 무게 ----
        Ftw, Ftc = P('w1_Ft'), P('w1_Ftc')
        ms = ctx['tcp_supported_mass']
        if g_on:
            mgt = ms * G
            okt = (np.abs(vnorm(Ftw) - mgt) / mgt < W1_REL) & (angle_to(Ftw, ZHAT) < W1_ANG_DEG)
            oktc = (np.abs(vnorm(Ftc) - mgt) / mgt < W1_REL) & (angle_to(Ftc, ZHAT) < W1_ANG_DEG)
            meas = (f'{n} frames / {n_or} orientation clusters: |F_tcp| {fs(stats(vnorm(Ftw)), "N", 4)}; rel err '
                    f'{fs(stats(np.abs(vnorm(Ftw) - mgt) / mgt * 100), "%", 2)}; angle {fs(stats(angle_to(Ftw, ZHAT)), "deg", 2)}; '
                    f'within tol {okt.mean():.1%} (conjugate rotation {oktc.mean():.1%}); |F_tcp|/|F_wrist| median '
                    f'{np.median(vnorm(Ftw) / np.maximum(vnorm(F), 1e-9)):.5f} vs (m_hand+m_tcp)/m_hand {ms / mh:.5f}')
            checks.append(row('W1t', 'tcp', 'static no-contact tcp force (world) = (hand + tcp) weight [gravity ON]',
                              f'(0,0,+{mgt:.3f}) N = {ms:.4f} kg * g ({ctx["tcp_supported_src"]}), |rel err|<{W1_REL:.0%}, angle<{W1_ANG_DEG:g} deg',
                              meas, okt.mean() >= FRAC_OK and oktc.mean() < FRAC_OK))
        else:
            okt = vnorm(Ftw) < W1_OFF_N
            checks.append(row('W1t', 'tcp', 'static no-contact tcp force (world) = (hand + tcp) weight [gravity OFF]',
                              f'|F| < {W1_OFF_N} N', f'{n} frames: |F_tcp| {fs(stats(vnorm(Ftw)))}; within tol {okt.mean():.1%}',
                              okt.mean() >= FRAC_OK))

        # ---- W1c: 정지 토크 = (R c) × F — 중력이 만드는 자세별 토크로 토크 채널의 프레임·기준점 검사 ----
        Tq, Rw1 = P('w1_T'), P('w1_R')
        fit = fit_static_com(Tq, F, Rw1) if g_on else None
        if fit is None:
            checks.append(row('W1c', 'wrist', 'static wrist torque = (R_wrist c_hand) x F (gravity torque)', '-',
                              'needs robot gravity ON and >= 3 static frames', None))
        else:
            c, res, sv = fit
            RwT = np.transpose(Rw1, (0, 2, 1))
            Tw_loc = P('w1_ww')[:, 3:]
            tol = W1C_TOL_NM + W1C_TOL_REL * vnorm(Tq)
            okq = res <= tol
            alt = {'torque not rotated (local read as world)': fit_static_com(Tw_loc, F, Rw1),
                   'torque conjugate-rotated': fit_static_com(rot(RwT, Tw_loc), F, Rw1)}
            alt_ok = {k: float(np.mean(v[1] <= tol)) for k, v in alt.items()}
            ct, rest, _ = fit_static_com(P('w1_Tt'), Ftw, P('w1_Rt'))
            okt_ = rest <= W1C_TOL_NM + W1C_TOL_REL * vnorm(P('w1_Tt'))
            rcu = P_opt('w1_rcom_urdf')
            urdf_txt, com_ok = '; URDF COM comparison unavailable (no kinematics)', True
            if rcu is not None and len(rcu) == n:
                cw = rot(Rw1, np.tile(c, (n, 1)))
                d_mm = vnorm(cw - rcu) * 1000
                d_par = vnorm(cw + P('w1_lever') - rcu) * 1000      # 같은 토크를 부모(tcp) 원점 기준으로 읽었다면
                d_neg = vnorm(-cw - rcu) * 1000                      # 토크 부호가 반대라면
                ru = vnorm(Tq - np.cross(rcu, F))
                com_ok = bool(np.median(d_mm) < W1C_COM_TOL_M * 1000)
                urdf_txt = (f'; URDF hand COM (hand links, PhysX masses, FK from tcp_pose) vs fitted COM: {fs(stats(d_mm), "mm", 1)} '
                            f'(wrong hypotheses: torque referenced at tcp origin {np.median(d_par):.1f} mm, torque sign flipped '
                            f'{np.median(d_neg):.1f} mm); URDF COM predicts the torque with no fit: residual {fs(stats(ru), "N*m", 4)} '
                            f'({np.mean(ru <= tol):.1%} within tol)')
            meas = (f'{n} static frames, |tau_wrist| {fs(stats(vnorm(Tq)), "N*m")}: fitted hand COM (recorded right_hand_link local) '
                    f'{np.round(c, 4).tolist()} m, residual {fs(stats(res), "N*m", 4)}, within tol {okq.mean():.1%}; wrong hypotheses within tol: '
                    + ', '.join(f'{k} {v:.1%}' for k, v in alt_ok.items())
                    + f'; design singular values {np.round(sv, 2).tolist()} (a ~0 value = COM component unobservable){urdf_txt}; '
                    f'tcp: fitted hand+tcp COM (tcp local) {np.round(ct, 4).tolist()} m, residual {fs(stats(rest), "N*m", 4)}, '
                    f'within tol {okt_.mean():.1%}')
            checks.append(row('W1c', 'wrist', 'static wrist/tcp torque = (R c) x F_weight: torque frame + reference point under gravity',
                              f'|resid| <= {W1C_TOL_NM} N*m + {W1C_TOL_REL:.0%}|tau| on >={FRAC_OK:.0%} frames (wrist and tcp); wrong torque '
                              f'frames fail; fitted COM within {W1C_COM_TOL_M * 1000:.0f} mm of the URDF hand COM (when kinematics available)', meas,
                              okq.mean() >= FRAC_OK and okt_.mean() >= FRAC_OK and max(alt_ok.values()) < FRAC_OK and com_ok,
                              'torque about the child-link origin of a static hand is r_com x (m g z). One constant c across orientations '
                              'tests the torque frame; a constant reference-point offset or sign flip would be absorbed into c, so the '
                              'reference point is tested by comparing c with the independent URDF COM'))

    # ---- K1: 녹화 pose vs URDF FK (F1b 테이블 여유와 W1c URDF 질량중심의 전제) ----
    kins = [e['kin'] for e in good if e.get('kin')]
    if kins and all('tcp_pos_err_mm' in k for k in kins):
        tpe = np.concatenate([k['tcp_pos_err_mm'] for k in kins])
        tre = np.concatenate([k['tcp_rot_err_deg'] for k in kins])
        wpe = np.concatenate([k['wrist_pos_err_mm'] for k in kins])
        Ro = np.concatenate([k['wrist_R_off'] for k in kins])
        Rm = Ro[0]
        spread = np.rad2deg(np.arccos(np.clip((np.einsum('ij,nij->n', Rm, Ro) - 1) / 2, -1, 1)))
        ang = float(np.rad2deg(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
        ok = tpe.max() < 1.0 and tre.max() < 0.5 and wpe.max() < 1.0 and spread.max() < 0.5
        det['K1_wrist_R_urdf_T_R_recorded'] = np.round(Rm, 4).tolist()
        meas = (f'{len(tpe)} frames: URDF FK(arm_q) tcp vs tcp_pose: pos err max {tpe.max():.3f} mm, rot err max {tre.max():.3f} deg; '
                f'URDF FK(tcp_pose) right_hand_link vs wrist_pose: pos err max {wpe.max():.3f} mm; rotation R_urdf^T R_recorded is constant '
                f'(spread max {spread.max():.3f} deg) = {ang:.1f} deg rotation {np.round(Rm, 3).tolist()}')
        checks.append(row('K1', 'cross', 'recorded tcp/wrist poses vs URDF forward kinematics (premise for F1b and W1c URDF COM)',
                          'positions < 1 mm, tcp rotation < 0.5 deg, wrist rotation offset constant (< 0.5 deg spread)', meas, ok,
                          ('recorded wrist_pose orientation is the USD right_hand_link frame, NOT the URDF/cuRobo right_hand_link '
                           'frame: they differ by the constant rotation above (planner meta wrist_pose_world uses the URDF frame). '
                           'wrist_wrench is expressed in the recorded (USD) frame, which W1/W1c confirm' if ang > 0.5 else '')
                          + f' [{ctx["kin"]["urdf"]}]'))
    else:
        checks.append(row('K1', 'cross', 'recorded poses vs URDF forward kinematics', '-',
                          f'not available ({ctx.get("kin_why") or "episodes lack arm_q/hand_q names"})', None))

    # ---- W1b: 자유 손 모델 ----
    Ff, Ffc, Vf, Wf, Rf, movf = P('free_F'), P('free_Fc'), P('free_v'), P('free_w'), P('free_R'), P('free_mov').astype(bool)
    model = fit_free_hand(Ff, Vf, Wf, Rf)
    model_c = fit_free_hand(Ffc, Vf, Wf, np.transpose(Rf, (0, 2, 1)))
    ctx['free_hand_model'] = model
    if model is None or movf.sum() < W1B_MIN_N:
        checks.append(row('W1b', 'wrist', 'moving no-contact wrist force vs free-hand model (frame check)', '-',
                          f'{int(movf.sum())} moving frames (< {W1B_MIN_N})', None))
    else:
        Fm, Vm = Ff[movf], Vf[movf]
        cos = np.sum(Fm * -Vm, 1) / np.maximum(vnorm(Fm) * vnorm(Vm), 1e-12)
        Fmc = Ffc[movf]
        cosc = np.sum(Fmc * -Vm, 1) / np.maximum(vnorm(Fmc) * vnorm(Vm), 1e-12)
        ok = model['r2'] >= W1B_R2 and model['r2'] - model_c['r2'] >= W1B_R2_MARGIN
        meas = (f"{model['n']} free frames ({int(movf.sum())} moving): R2={model['r2']:.3f} (conjugate rotation "
                f"{model_c['r2']:.3f}); k={model['k']:.2f} N*s/m (k*tau={model['k'] * tau:.3f} kg vs m_hand {mh:.4f}); "
                f"c={np.round(model['c'], 3).tolist()} N*s; median cos(F,-v) moving={np.median(cos):.3f} (conj {np.median(cosc):.3f}); "
                f"|F| raw {fs(model['raw'])} -> residual {fs(model['resid'])}")
        checks.append(row('W1b', 'wrist', 'no-contact wrist force = -k*v + [w]x R_wrist c (PD staircase decel; frame check)',
                          f'R2>={W1B_R2} and R2 - R2(conjugate) >= {W1B_R2_MARGIN}', meas, ok,
                          'samples are end-of-control-step: hand decelerates at ~v/tau, *_vel finite differences miss it'))

    # ---- W2: tcp 링크 뉴턴 ----
    D, Dc, qsm, A, V = P('w2_D'), P('w2_Dc'), P('w2_qs').astype(bool), P('w2_a'), P('w2_v')
    exp_fd = mt * (A - gvec)
    exp_st = mt * (-V / tau - gvec)
    r_fd, r_st, r_stc = vnorm(D - exp_fd), vnorm(D - exp_st), vnorm(Dc - exp_st)
    tol = W2_TOL_N + W2_TOL_REL * vnorm(exp_fd)
    movm = vnorm(V) > MOVING_V
    k_t = float(np.sum((D + mt * gvec)[movm] * -V[movm]) / max(np.sum(V[movm] ** 2), 1e-12)) if movm.sum() >= W1B_MIN_N else None
    if qsm.sum() == 0:
        checks.append(row('W2', 'tcp', 'F_tcp - F_wrist = m_tcp (a_tcp - g_vec)', '-', 'no quasi-static frames', None))
    else:
        okq, okqc = (r_fd <= tol)[qsm], (vnorm(Dc - exp_fd) <= tol)[qsm]
        meas = (f'quasi-static {int(qsm.sum())} frames: resid {fs(stats(r_fd[qsm]))}, within tol {okq.mean():.1%} '
                f'(conjugate {okqc.mean():.1%}) | all {len(D)} frames: resid a=FD {fs(stats(r_fd))}; '
                f'a=-v/tau {fs(stats(r_st))} (conjugate rotation {fs(stats(r_stc))})'
                + (f'; staircase fit k={k_t:.3f} N*s/m -> m_tcp_est=k*tau={k_t * tau:.4f} kg vs {mt:.4f}' if k_t is not None else ''))
        checks.append(row('W2', 'tcp', f'tcp-link Newton: F_tcp - F_wrist = m_tcp (a_tcp - g_vec) [gravity {gtxt}]',
                          f'm_tcp={mt:.4f} kg; quasi-static |resid| <= {W2_TOL_N} N + {W2_TOL_REL:.0%}|expected| on >={FRAC_OK:.0%} frames',
                          meas, okq.mean() >= FRAC_OK,
                          'a from tcp_vel FD sees only step-average acceleration; -v/tau model is the instantaneous one'))

    # ---- W2b: 토크 전달 (기준점 규약) ----
    Tr, Rt, Twn, Lv = P('w2b_T'), P('w2b_R'), P('w2b_Tw'), P('w2b_lever')
    f_st = mt * (-V / tau - gvec)
    r_com = np.zeros(3)
    if g_on and qsm.sum() >= 3:
        Aq = -np.einsum('nij,njk->nik', skew(exp_fd[qsm]), Rt[qsm])
        r_com, *_ = np.linalg.lstsq(Aq.reshape(-1, 3), Tr[qsm].reshape(-1), rcond=None)
    pred = -np.einsum('nij,njk,k->ni', skew(f_st), Rt, r_com)
    res = vnorm(Tr - pred)
    tol_all = W2B_TOL_NM + W2B_TOL_REL * Twn + W2B_COM_BOUND_M * vnorm(f_st + mt * gvec)
    ok_all = res <= tol_all
    meas = (f'all {len(Tr)} frames: resid {fs(stats(res), "N*m")}, within tol {ok_all.mean():.1%}; '
            f'lever term |(p_w-p_t)xF_w| {fs(stats(Lv), "N*m")}; |tau_wrist| {fs(stats(Twn), "N*m")}'
            + (f'; quasi-static resid {fs(stats(res[qsm]), "N*m")}' if qsm.any() else '')
            + (f'; fitted tcp COM (tcp local) {np.round(r_com, 4).tolist()} m' if g_on else ''))
    checks.append(row('W2b', 'tcp', 'torque transfer tau_tcp - tau_wrist - (p_wrist-p_tcp) x F_wrist = r_com x m_tcp(a-g)',
                      f'|resid| <= {W2B_TOL_NM} N*m + {W2B_TOL_REL:.0%}|tau_wrist| + {W2B_COM_BOUND_M} m*m_tcp|a| on >={FRAC_OK:.0%} frames',
                      meas, ok_all.mean() >= FRAC_OK,
                      'a wrong reference point would leave the lever term (see its size) in the residual'))

    # ---- V1: 강체 속도 일관성 (손 = tcp 에 고정) → *_vel 선속도 기준점 ----
    A1, b1 = P('v1_A'), P('v1_b')
    if len(b1) >= W1B_MIN_N:
        d1, *_ = np.linalg.lstsq(A1.reshape(-1, 3), b1.reshape(-1), rcond=None)
        r_fit = b1 - np.einsum('nij,j->ni', A1, d1)
        L1 = np.median(P('v1_L'), 0)
        r_org = b1 - np.einsum('nij,j->ni', A1, L1)
        ss = max(float(np.sum(b1 ** 2)), 1e-12)
        r2f, r2o = 1 - float(np.sum(r_fit ** 2)) / ss, 1 - float(np.sum(r_org ** 2)) / ss
        dw = P('v1_dw')
        meas = (f'{len(b1)} frames with |w_tcp|>{V1_MIN_W} rad/s: |w_wrist - w_tcp|/|w_tcp| median {np.median(dw):.2e}; '
                f'v_wrist - v_tcp = w x R_tcp d with fitted d (tcp local) {np.round(d1, 4).tolist()} m: R2 {r2f:.6f}, residual rms '
                f'{np.sqrt(np.mean(np.sum(r_fit ** 2, 1))):.2e} m/s; with d = link-origin offset {np.round(L1, 4).tolist()} m: R2 {r2o:.4f}, '
                f'residual rms {np.sqrt(np.mean(np.sum(r_org ** 2, 1))):.4f} m/s (signal rms {np.sqrt(ss / len(b1)):.4f})')
        origin_ref = r2o >= V1_R2
        com_txt = ''
        kin = ctx.get('kin')
        if g_on and kin is not None and 'right_hand_link' in kin['joints'] and 'right_hand_link' in kin['inertial']:
            j = kin['joints']['right_hand_link']
            urdf_palm = j['R'] @ kin['inertial']['right_hand_link'][1] + j['xyz']          # tcp 로컬
            implied = d1 + r_com                                                           # 손 속도 기준점 = tcp 기준점(COM) + d
            com_txt = (f'. If tcp_vel is referenced at the tcp COM fitted in W2b {np.round(r_com, 4).tolist()} m, the wrist_vel reference '
                       f'point is {np.round(implied, 4).tolist()} m (tcp local) vs the URDF right_hand_link inertial origin '
                       f'{np.round(urdf_palm, 4).tolist()} m (distance {np.linalg.norm(implied - urdf_palm) * 1000:.1f} mm; link origin is '
                       f'{np.linalg.norm(L1 - urdf_palm) * 1000:.1f} mm away)')
        checks.append(row('V1', 'cross', 'rigid-body velocity consistency of wrist_vel/tcp_vel (hand is welded to tcp)',
                          f'one constant lever d explains v_wrist - v_tcp with R2 >= {V1_R2}; angular velocities equal', meas + com_txt,
                          r2f >= V1_R2 and np.median(dw) < 1e-3,
                          ('linear velocities are referenced at the link origins' if origin_ref else
                           'linear velocities are NOT link-origin velocities (the fitted lever is not the origin offset); this is '
                           'consistent with PhysX body center-of-mass velocities. Use v_origin = v - w x (R r_ref) before comparing '
                           'with pose finite differences')))
    else:
        checks.append(row('V1', 'cross', 'rigid-body velocity consistency', '-', f'{len(b1)} rotating frames', None))

    # ---- W3: 들린 물체 무게 ----
    rows3 = []
    use_model = model is not None and model['r2'] >= MODEL_MIN_R2
    for e in good:
        w3, m_obj = e['w3_raw'], e['m_obj']
        pred_z = predict_free_hand(model if use_model else None, w3['v'], w3['w'], w3['R'])[:, 2]
        # 판정 = |ω| < QS_W (허용오차 0.15 N 의 근거와 같은 준정적 조건). 모델 게이트(|ω| 무관, 예측 |F_z| 작음)는
        # 프레임 수를 늘리지만 자유 손 모델 잔차(v0 중앙값 ≈0.2 N)가 허용오차보다 커서 정보용 열로만 둔다.
        gate = vnorm(w3['w']) < QS_W
        ext = (np.abs(pred_z) < MODEL_GATE_N) if use_model else gate
        pay, payc = (w3['Fz'] - pred_z)[gate], (w3['Fzc'] - pred_z)[gate]
        h = e['held_raw']
        hpay = h['Fz'] - predict_free_hand(model if use_model else None, h['v'], h['w'], h['R'])[:, 2]
        r = OrderedDict([('demo', e['demo']), ('n', int(gate.sum())), ('held_frames', h['n']),
                         ('expected_N', m_obj * G if m_obj else None),
                         ('ext_n', int(ext.sum())),
                         ('ext_median_N', float(np.median((w3['Fz'] - pred_z)[ext])) if ext.any() else None)])
        if gate.any():
            r['median_N'] = float(np.median(pay))
            r['conj_median_N'] = float(np.median(payc))
            r['sum_tip_z_median_N'] = float(np.median(w3['S'][gate, 2]))
            r['sum_tip_xy_median_N'] = float(np.median(vnorm(w3['S'][gate, :2])))
            r['tip_sum_median_N'] = float(np.median(w3['tip_sum'][gate]))
        r['all_held_model_corrected_median_N'] = float(np.median(hpay)) if h['n'] else None
        r['all_held_tip_sum_median_N'] = h['tip_sum_median']
        if r['expected_N'] is None or r['n'] < W3_MIN_N:
            r['pass'] = None
            r['why'] = 'no object mass' if r['expected_N'] is None else f'< {W3_MIN_N} quasi-static held frames'
        elif r['expected_N'] <= W3_TOL_N:
            r['pass'] = None
            r['why'] = f'weight {r["expected_N"]:.3f} N <= tol {W3_TOL_N} N (zero payload would pass too)'
        else:
            r['err_N'] = r['median_N'] - r['expected_N']
            r['pass'] = abs(r['err_N']) <= W3_TOL_N
        rows3.append(r)
    det['W3'] = rows3
    judged = [r for r in rows3 if r['pass'] is not None]
    if judged:
        frac = np.mean([r['pass'] for r in judged])
        errs = np.array([r['err_N'] for r in judged])
        ratios = np.array([r['median_N'] / r['expected_N'] for r in judged])
        tipr = [r['tip_sum_median_N'] / r['expected_N'] for r in judged if r.get('tip_sum_median_N')]
        ext = [r for r in rows3 if r['expected_N'] and r['expected_N'] > W3_TOL_N and r['ext_n'] >= W3_MIN_N]
        ext_ok = sum(abs(r['ext_median_N'] - r['expected_N']) <= W3_TOL_N for r in ext)
        ext_err = [r['ext_median_N'] - r['expected_N'] for r in ext]
        tipc = [pearson(np.array([r['tip_sum_median_N'] for r in judged]), errs)] if len(judged) >= 5 else [None]
        meas = (f'{sum(r["pass"] for r in judged)}/{len(judged)} judged demos within tol ({len(rows3) - len(judged)} not judged); '
                f'err median {np.median(errs):+.3f} N, |err| max {np.abs(errs).max():.3f} N; payload/expected median {np.median(ratios):.2f} '
                f'(range {ratios.min():.2f}..{ratios.max():.2f}); meanwhile sum|fingertip| = {np.median(tipr):.0f}x object weight, '
                f'corr(sum|tip|, err) over demos {tipc[0] if tipc[0] is None else round(tipc[0], 2)} (internal squeeze does not reach the wrist)'
                + (f' | extended model-gated frames (info): {ext_ok}/{len(ext)} demos within tol, err median {np.median(ext_err):+.3f} N, '
                   f'|err| max {np.max(np.abs(ext_err)):.3f} N' if ext else '')
                + ('' if use_model else '; free-hand model unavailable -> no correction'))
        checks.append(row('W3', 'cross', f'held-object weight at wrist: F_wrist_z - {"m_hand g - " if g_on else ""}free-hand model = m_obj g',
                          f'per demo |median - m_obj g| <= {W3_TOL_N} N on quasi-static lifted frames; >= {FRAC_DEMO_OK:.0%} of judged demos',
                          meas, frac >= FRAC_DEMO_OK,
                          f'frames: stage lift/transport/lower, object dz>{LIFT_OFF_M} m, fingertip contact, |v_z|<{QS_V} m/s (wrist, tcp), '
                          f'|a_z|<{QS_A} m/s^2, |w|<{QS_W} rad/s, object pose-FD |v_z|<{OBJ_QS_V} m/s; demos need >= {W3_MIN_N} frames and '
                          f'm_obj g > {W3_TOL_N} N. Extended gate replaces |w| by |free-hand model F_z|<{MODEL_GATE_N} N'))
    else:
        checks.append(row('W3', 'cross', 'held-object weight at wrist', f'm_obj g', 'no judgeable demo', None))

    # ---- W3d: 힘 비율로 본 지탱 질량 (중력 on 에서만 조건 양호; 속도 모델 불필요) ----
    rows3d, w3d_ratio = [], None
    if not g_on:
        checks.append(row('W3d', 'cross', 'held-object mass from force ratio M = m_tcp (F_w.D)/|D|^2, D = F_tcp - F_wrist', '-',
                          'robot gravity OFF: D = m_tcp a is ~0 on slow frames (ill-conditioned) -> use W3', None))
    else:
        free_all = np.concatenate([e['w3d']['free'] for e in good])
        free_all = free_all[np.isfinite(free_all)]
        free_c = np.concatenate([e['w3d']['free_c'] for e in good])
        free_c = free_c[np.isfinite(free_c)]
        cal = float(np.median(free_all)) if free_all.size else float('nan')
        Rf_ = P('free_R')
        glf = rot_inv(Rf_, np.tile(-ZHAT, (len(Rf_), 1)))
        glm = np.median(glf, 0) / max(np.linalg.norm(np.median(glf, 0)), 1e-12)
        free_spread = float(np.rad2deg(np.arccos(np.clip(glf @ glm, -1, 1))).max()) if len(glf) else float('nan')
        cal_ok = bool(free_all.size >= W1B_MIN_N and abs(cal - mh) / mh < W3D_CAL_REL)
        for e in good:
            w, m_obj = e['w3d'], e['m_obj']
            r = OrderedDict([('demo', e['demo']), ('expected_kg', m_obj), ('expected_N', m_obj * G if m_obj else None)])
            for s in ('lift', 'transport', 'lower', 'held'):
                x = w[s][np.isfinite(w[s])]
                xc = w[s + '_c'][np.isfinite(w[s + '_c'])]
                r[s + '_n'] = int(x.size)
                r[s + '_m_obj_kg'] = float(np.median(x) - mh) if x.size else None
                r[s + '_conj_m_obj_kg'] = float(np.median(xc) - mh) if xc.size else None
            x = w['transport'][np.isfinite(w['transport'])]
            if m_obj is None or x.size < W3_MIN_N:
                r['pass'], r['why'] = None, 'no object mass' if m_obj is None else f'< {W3_MIN_N} transport held frames'
            else:
                r['err_N'] = (r['transport_m_obj_kg'] - m_obj) * G
                r['held_err_N'] = (r['held_m_obj_kg'] - m_obj) * G
                r['pass'] = abs(r['err_N']) <= W3_TOL_N
                r['zero_payload_excluded'] = abs(m_obj * G) > W3_TOL_N
            rows3d.append(r)
        det['W3d'] = rows3d
        jd = [r for r in rows3d if r['pass'] is not None]
        if jd:
            errs = np.array([r['err_N'] for r in jd])
            herrs = np.array([r['held_err_N'] for r in jd])
            w3d_ratio = float(np.median([(r['transport_m_obj_kg']) / r['expected_kg'] for r in jd]))
            conj = [r['transport_conj_m_obj_kg'] for r in jd if r['transport_conj_m_obj_kg'] is not None]
            meas = (f'calibration on {free_all.size} no-contact frames (approach/retreat/settle; gravity direction in hand-local frame '
                    f'spans up to {free_spread:.0f} deg from its median): supported mass median {cal:.4f} kg vs m_hand {mh:.4f} '
                    f'({(cal - mh) / mh:+.2%}; p5..p95 {np.percentile(free_all, 5):.3f}..{np.percentile(free_all, 95):.3f}; conjugate rotation '
                    f'median {np.median(free_c) if free_c.size else float("nan"):.3f}). Transport (object held, moving): '
                    f'{sum(r["pass"] for r in jd)}/{len(jd)} demos within tol ({len(rows3d) - len(jd)} not judged); error median {np.median(errs):+.3f} N, '
                    f'|error| max {np.abs(errs).max():.3f} N; m_obj_est/m_obj median {w3d_ratio:.2f} '
                    f'(range {min(r["transport_m_obj_kg"] / r["expected_kg"] for r in jd):.2f}..{max(r["transport_m_obj_kg"] / r["expected_kg"] for r in jd):.2f}); '
                    f'{sum(r["zero_payload_excluded"] for r in jd)}/{len(jd)} demos also exclude zero payload. All held frames '
                    f'(lift+transport+lower): |error| max {np.abs(herrs).max():.3f} N. Conjugate rotation m_obj_est median '
                    f'{np.median(conj) if conj else float("nan"):+.3f} kg')
            frac = np.mean([r['pass'] for r in jd])
            checks.append(row('W3d', 'cross', 'held-object mass during transport from wrist/tcp force ratio (on top of hand weight) [gravity ON]',
                              f'free-frame supported mass = m_hand within {W3D_CAL_REL:.0%}; per demo |(median M - m_hand) g - m_obj g| <= '
                              f'{W3_TOL_N} N on transport held frames (>= {W3_MIN_N}); >= {FRAC_DEMO_OK:.0%} of judged demos',
                              meas, cal_ok and frac >= FRAC_DEMO_OK,
                              f'F_wrist = (m_hand+m_obj)(a-g) and F_tcp - F_wrist = m_tcp (a-g) share a-g when hand, object and tcp move '
                              f'together, so no velocity model is needed; frames: stage lift/transport/lower, object dz > {LIFT_OFF_M} m, '
                              f'fingertip contact, |D| > {W3D_MIN_D_N} N. Uses m_tcp {mt:.4f} kg ({ctx["tcp_mass_src"]})'))
        else:
            checks.append(row('W3d', 'cross', 'held-object mass from force ratio', '-', 'no judgeable demo', None))

    # ---- O1: 물체 중력 ----
    drops = [e['spawn_drop_mm'] for e in good if e['spawn_drop_mm'] is not None]
    drop_txt = (f'reset spawn->settled drop {fs(stats(drops), "mm", 1)} (a floating object would not drop)' if drops else 'no spawn meta')
    if w3d_ratio is not None or judged:
        med_ratio = w3d_ratio if w3d_ratio is not None else float(np.median(ratios))
        src_txt = 'W3d transport m_obj_est/m_obj' if w3d_ratio is not None else f'W3 payload/expected over {len(judged)} demos'
        meas = (f'{src_txt} median {med_ratio:.2f} (0 if object gravity were off)'
                + (f'; W3 payload/expected median {np.median(ratios):.2f} over {len(judged)} demos' if judged and w3d_ratio is not None else '')
                + f'; {drop_txt}')
        checks.append(row('O1', 'cross', 'object gravity is ON', 'payload/expected in [0.5, 1.5]', meas, 0.5 <= med_ratio <= 1.5))
    else:
        checks.append(row('O1', 'cross', 'object gravity is ON', 'payload/expected in [0.5, 1.5]', f'no W3/W3d demos; {drop_txt}', None))

    # ---- F1 ----
    has_tip = any(e['has_tip'] for e in good)
    events = [ev for e in good for ev in e['f1_events']]
    det['F1_events'] = events
    lines = []
    for st in (0, 7, 8):
        cnt = np.sum([e['f1_counts'][st][0] for e in good], axis=0)
        tot = sum(e['f1_counts'][st][1] for e in good)
        lines.append(f"{STAGE_NAMES[st]} ({tot} frames): " + ' '.join(f'{fn}={c / max(tot, 1):.1%}' for fn, c in zip(FINGER_NAMES, cnt)))
    det['F1_lower'] = [OrderedDict([('demo', e['demo'])] + list(e['lower'].items())) for e in good if e.get('lower')]
    if has_tip:
        meas = ('; '.join(lines) + f' | events {len(events)}'
                + (f" (object moved {sum(ev['object_moved_mm'] > 1 for ev in events)}, static object "
                   f"{sum(ev['object_moved_mm'] <= 1 for ev in events)})" if events else ''))
        checks.append(row('F1', 'fingertip', 'fingertip force zero where nothing should be touched',
                          f'frac(|F|>{TIP_CONTACT_N} N) = 0 in approach/retreat/settle', meas, len(events) == 0,
                          'fingertip world height not recorded: events list wrist z / object z above table as context'))
    else:
        checks.append(row('F1', 'fingertip', 'fingertip force zero where nothing should be touched', '-', 'no fingertip_force', None))

    # ---- F1b: 손 충돌구(URDF FK + cuRobo 구)의 테이블 여유 — 모든 스테이지에서 손가락이 테이블을 누를 수 있었나 ----
    fk1 = [(e['demo'], e['kin']['f1b']) for e in good if e.get('kin') and e['kin'].get('f1b')]
    if fk1 and has_tip:
        ev = [x for _, b in fk1 for x in b['events']]
        det['F1b_events'] = ev
        det['F1b_per_demo'] = [OrderedDict([('demo', d), ('min', b['min']), ('per_stage', b['per_stage']),
                                            ('hand_below0_frames', b['hand_below0_frames'])]) for d, b in fk1]
        dist_all = np.concatenate([b['distal_clear'] for _, b in fk1])
        hand_all = np.concatenate([b['hand_clear_min'] for _, b in fk1])
        stg_all = np.concatenate([e['pool']['stage'] for e in good if e.get('kin') and e['kin'].get('f1b')])
        touch = [x for x in ev if x['touch_possible']]
        up = [x for x in ev if x['cos_up'] > 0.5]
        by_stage = '; '.join(f'{STAGE_NAMES[s]} distal {dist_all[stg_all == s].min() * 1000:.1f} / any hand link {hand_all[stg_all == s].min() * 1000:.1f}'
                             for s in range(len(STAGE_NAMES)) if (stg_all == s).any())
        gmin = min((b['min'] for _, b in fk1), key=lambda m: m['mm'])
        gdemo = next(d for d, b in fk1 if b['min'] is gmin)
        meas = (f'{len(fk1)} demos, {len(dist_all)} frames. Minimum sphere clearance above table (mm) per stage: {by_stage}. '
                f'Closest: {gmin["mm"]:.1f} mm, {gmin["link"]}, {gdemo} frame {gmin["frame"]} ({gmin["stage"]}). '
                f'Frames with any hand sphere at/below the table plane: {int((hand_all <= 0).sum())}. '
                f'Finger |F| > {TIP_CONTACT_N} N with its distal sphere < {F1B_NEAR_M * 1000:.0f} mm from the table: {len(ev)} frames '
                f'({len(touch)} with sphere at/below the table, {len(up)} with force pointing up (cos>0.5))'
                + (f'; e.g. {ev[0]["demo"]} frame {ev[0]["frame"]} {ev[0]["finger"]} {ev[0]["absF_N"]:.1f} N, F {np.round(ev[0]["F_N"], 1).tolist()}, '
                   f'clearance {ev[0]["clear_mm"]:.1f} mm' if ev else ''))
        checks.append(row('F1b', 'fingertip', 'no finger can be pressing on the table in ANY stage (geometry + fingertip force)',
                          'no frame where a finger carries |F| > 0.5 N while its distal collision spheres reach the table plane '
                          '(sphere clearance <= 0)', meas, len(touch) == 0,
                          f'finger links rebuilt from tcp_pose + hand_q with {ctx["kin"]["urdf"]} (K1) and bounded by the cuRobo collision '
                          f'spheres in {ctx["kin"]["yml"]} (fit to contain the link meshes), so clearance > 0 excludes contact of that '
                          f'geometry; the Isaac collider shapes themselves are not read offline (binary USD). Table treated as the plane '
                          f'z = {ctx["table_z"]}'))
    else:
        checks.append(row('F1b', 'fingertip', 'finger/table clearance in all stages', '-',
                          f'no kinematics ({ctx.get("kin_why")})' if not fk1 else 'no fingertip_force', None))

    # ---- F2 ----
    f2 = [r for r in rows3 if r.get('n') and r.get('sum_tip_z_median_N') is not None and r['expected_N']]
    if f2:
        meas = (f'{len(f2)} demos: sum fingertip F_z median {np.median([r["sum_tip_z_median_N"] for r in f2]):+.2f} N '
                f'vs -m_obj g median {-np.median([r["expected_N"] for r in f2]):+.3f} N; |sum F_xy| median '
                f'{np.median([r["sum_tip_xy_median_N"] for r in f2]):.2f} N; sum|F| median {np.median([r["tip_sum_median_N"] for r in f2]):.1f} N')
        checks.append(row('F2', 'fingertip', 'held object vertical balance hint: sum fingertip F_z vs -m_obj g',
                          '-m_obj g only if distal links alone carried the object', meas, None,
                          'inconclusive by construction: palm/link1 contacts are not recorded, so the net fingertip vector '
                          'need not balance the weight; a large |sum F| with small net means internal squeeze'))
    else:
        checks.append(row('F2', 'fingertip', 'held object vertical balance hint', '-', 'no quasi-static held frames', None))

    # ---- F3 ----
    f3s = [(e['demo'], e['f3']) for e in good if e['f3']]
    det['F3'] = [OrderedDict([('demo', d)] + list(v.items())) for d, v in f3s]
    eff = [v['effort_ratio_max'] for _, v in f3s if 'effort_ratio_max' in v]
    if f3s:
        taus = [(v['hand_tau_max_Nm'], v['hand_tau_argmax_joint'], d) for d, v in f3s if 'hand_tau_max_Nm' in v]
        tmax = max(taus) if taus else None
        urdf = [v['urdf_ratio_max'] for _, v in f3s if 'urdf_ratio_max' in v]
        vs = [v['vel_sat_frac_grasp'] for _, v in f3s if v.get('vel_sat_frac_grasp') is not None]
        vsf = [v['vel_sat_frac_free'] for _, v in f3s if v.get('vel_sat_frac_free') is not None]
        classes = {}
        for _, v in f3s:
            if 'tip_peak' in v:
                classes[v['tip_peak']['class']] = classes.get(v['tip_peak']['class'], 0) + 1
        tip_all, dev_all = P('tip_sum'), P('dev')
        ont, lif = P('on_table').astype(bool), P('lifted').astype(bool)
        c_on, c_li = pearson(tip_all[ont], dev_all[ont]), pearson(tip_all[lif], dev_all[lif])
        fz_on = float(np.median(P('Fz_dev')[ont])) if ont.any() else None
        # 부호 교차검사: 테이블 위 물체를 누르는 프레임에서 손목 힘(부모→손) 은 손끝이 받는 힘 합과 반대여야 한다
        Fd, Sv = P('F_dev'), P('S')
        loaded = ont & (vnorm(Fd) > 5.0) & (vnorm(Sv) > 5.0)
        cos_ts = np.sum(Fd[loaded] * -Sv[loaded], 1) / np.maximum(vnorm(Fd[loaded]) * vnorm(Sv[loaded]), 1e-12)
        bal = vnorm(Fd[loaded] + Sv[loaded]) / np.maximum(vnorm(Fd[loaded]), 1e-12)
        meas = ((f'max |hand_tau| stages squeeze..lower {tmax[0]:.2f} N*m ({tmax[1]}, {tmax[2]}); ' if tmax else '')
                + (f'max/max_effort {max(eff):.1%} (limit {ctx["hand_max_effort"].max():g} N*m); ' if eff else '')
                + (f'max/URDF effort {max(urdf):.1f}x ({ctx["urdf_path"]}); ' if urdf else '')
                + (f'finger velocity saturated (|qd|>={SAT_FRAC:.0%} max_velocity) in {np.mean(vs):.0%} of grasp frames '
                   f'(free frames {np.mean(vsf):.0%}); ' if vs else '')
                + f'fingertip-sum peak class {classes}; corr(sum|tip|, |F_wrist dev|): object on table {c_on if c_on is None else round(c_on, 2)}, '
                  f'lifted {c_li if c_li is None else round(c_li, 2)}'
                + (f'; on-table contact median F_wrist_z dev {fz_on:+.2f} N (<0: contacts push the hand up = hand presses object into table)'
                   if fz_on is not None else '')
                + (f'; sign cross-check on {int(loaded.sum())} table-loaded frames (|F_wrist|,|sum tip|>5 N): median cos(F_wrist, -sum tip) '
                   f'{np.median(cos_ts):.2f} ({np.mean(cos_ts > 0):.0%} >0), |F_wrist + sum tip|/|F_wrist| median {np.median(bal):.2f} '
                   f'(rest = unrecorded palm/link1 contacts)' if loaded.sum() >= 5 else ''))
        checks.append(row('F3', 'fingertip', 'finger actuator capability vs fingertip force; peaks vs table loading',
                          f'recorded hand_tau below drive max_effort (not clipped): max ratio < {SAT_FRAC:.0%}', meas,
                          (max(eff) < SAT_FRAC) if eff else None,
                          'URDF motor limits (1.1/0.4 N*m) are not applied in sim; hand_qd pinned at max_velocity during grasp is substep chatter'))
    else:
        checks.append(row('F3', 'fingertip', 'finger actuator capability', '-', 'no hand_tau/fingertip data', None))

    # ---- X1: 이상치 설명 ----
    spikes = sorted((e['x1'] for e in good), key=lambda x: -x['wrist_dev_N'])
    for e in good:
        e['x1']['demo'] = e['demo']
    det['X1_spikes'] = spikes
    dev, stg, cat, vw = P('dev'), P('stage'), P('cat'), P('vw')
    det['X1_stage'] = [OrderedDict([('stage', STAGE_NAMES[s]), ('frames', int((stg == s).sum())),
                                    ('dev', stats(dev[stg == s])), ('wrist_speed_median', float(np.median(vw[stg == s])))])
                       for s in range(len(STAGE_NAMES)) if (stg == s).any()]
    det['X1_cat'] = [OrderedDict([('category', c), ('frames', int((cat == c).sum())), ('dev', stats(dev[cat == c]))])
                     for c in ('free_static', 'free_moving', 'contact_on_table', 'held_lifted', 'other') if (cat == c).any()]
    top = spikes[0]
    after_model = (fs(stats(vnorm(Ff - predict_free_hand(model, Vf, Wf, Rf)))) if model else 'n/a')
    meas = (f"all-frames median |F_wrist{' - m_hand g' if g_on else ''}| = {np.median(dev):.3f} N; free frames {fs(stats(vnorm(Ff)))} "
            f"-> after free-hand model {after_model}. Largest spike {top['wrist_dev_N']:.1f} N in {top['demo']} frame {top['frame']} "
            f"({top['stage']}), object dz {top['object_dz_mm']:.1f} mm, sum fingertip {top['tip_sum_N']:.0f} N")
    checks.append(row('X1', 'cross', 'wrist-force outliers and non-zero baseline explained', '-', meas, None,
                      'see X1 details: per-stage breakdown, onset order, unload frame'))
    return checks, det


# ---------------- 출력 ----------------

def _short(name, n=44):
    return name if len(name) <= n else name[:n - 3] + '...'


def print_run(run_label, ctx, eps, checks, det, explain=()):
    good = [e for e in eps if 'skip' not in e]
    print(f'\n=== FT physics: {run_label} ({len(good)} demos'
          + (f', {len(eps) - len(good)} skipped' if len(eps) != len(good) else '') + ') ===')
    print(f"robot gravity (right arm): {'ON' if ctx['gravity'] else 'OFF'}  [{ctx['gravity_src']}]")
    print(f"masses: hand {ctx['hand_mass']:.4f} kg ({ctx['hand_mass_src']}), tcp {ctx['tcp_mass']:.4f} kg ({ctx['tcp_mass_src']}); "
          f"object: {good[0]['m_obj_src'] if good else '-'}")
    print(f"drive tau = {ctx['tau_drive']:.3f} s ({ctx['tau_src']}); table z {ctx['table_z']}")
    print(f'thresholds: no-contact |F_tip|<{FREE_TIP_N} N, contact >{TIP_CONTACT_N} N; quasi-static |v|<{QS_V} m/s, |w|<{QS_W} rad/s, '
          f'|a_FD|<{QS_A} m/s^2, |alpha_FD|<{QS_ALPHA} rad/s^2; lifted dz>{LIFT_OFF_M} m; on table dz<{ON_TABLE_M} m')
    for e in eps:
        if 'skip' in e:
            print(f"  skip {e['demo']}: {e['skip']}")
    print(f"\n{'id':<4} {'channel':<9} {'pass':<5} what")
    for c in checks:
        p = {True: 'PASS', False: 'FAIL', None: 'INFO'}[c['pass']]
        print(f"{c['id']:<4} {c['channel']:<9} {p:<5} {c['what']}")
        print(f"{'':<20}expected: {c['expected']}")
        print(f"{'':<20}measured: {c['measured']}")
        if c['note']:
            print(f"{'':<20}note: {c['note']}")

    if det.get('W3'):
        print('\n--- W3 held-object weight per demo (N) ---')
        print(f"{'demo':<44} {'n_qs':>4} {'held':>4} {'expect':>7} {'median':>7} {'err':>7} {'conj':>7} {'ext_n':>5} {'ext_med':>7} "
              f"{'allheld':>7} {'sum|tip|':>8} pass")
        for r in det['W3']:
            def g(k, fmt='{:7.3f}'):
                return fmt.format(r[k]) if r.get(k) is not None else f"{'-':>7}"
            p = {True: 'PASS', False: 'FAIL', None: 'n/a (' + r.get('why', '') + ')'}[r['pass']]
            print(f"{_short(r['demo']):<44} {r['n']:>4} {r['held_frames']:>4} {g('expected_N')} {g('median_N')} "
                  f"{g('err_N', '{:+7.3f}')} {g('conj_median_N')} {r['ext_n']:>5} {g('ext_median_N')} {g('all_held_model_corrected_median_N')} "
                  f"{g('tip_sum_median_N', '{:8.1f}') if r.get('tip_sum_median_N') is not None else '       -'} {p}")
        chat = [e['object_vel_chatter'] for e in good if e.get('object_vel_chatter')]
        if chat:
            print(f"object_vel while held: recorded |w_obj| median {np.median([c['held_ang_rec_median'] for c in chat]):.2f} rad/s "
                  f"(per-demo {min(c['held_ang_rec_median'] for c in chat):.2f}..{max(c['held_ang_rec_median'] for c in chat):.2f}) vs wrist "
                  f"{np.median([c['held_wrist_ang_median'] for c in chat]):.3f} rad/s; |v_rec - v_poseFD| median "
                  f"{np.median([c['held_lin_rec_minus_posefd_median'] for c in chat]):.3f} m/s  -> substep chatter, not rigid motion")

    if det.get('W1_orient'):
        print('\n--- W1 per orientation cluster (gravity direction seen in hand-local frame) ---')
        for r in det['W1_orient']:
            print(f"  #{r['cluster']} frames {r['frames']:>3} g_local {r['gravity_dir_hand_local']} rel err max {r['rel_err_max_pct']:.2f} % "
                  f"angle max {r['angle_max_deg']:.2f} deg (conjugate median {r['conj_angle_median_deg']:.1f} deg)")
    if det.get('W3d'):
        print('\n--- W3d held-object mass from force ratio, per demo (m_obj estimate in g; expected = meta object_physics.mass) ---')
        print(f"{'demo':<44} {'expect':>6} {'lift':>6} {'transp':>6} {'lower':>6} {'held':>6} {'n_tr':>4} {'err_N':>6} {'conj_tr':>7} pass")
        for r in det['W3d']:
            def gg(k):
                return f"{r[k] * 1000:6.1f}" if r.get(k) is not None else f"{'-':>6}"
            p = {True: 'PASS', False: 'FAIL', None: 'n/a (' + r.get('why', '') + ')'}[r['pass']]
            print(f"{_short(r['demo']):<44} {gg('expected_kg')} {gg('lift_m_obj_kg')} {gg('transport_m_obj_kg')} {gg('lower_m_obj_kg')} "
                  f"{gg('held_m_obj_kg')} {r['transport_n']:>4} {r.get('err_N', float('nan')):+6.3f} "
                  f"{(r['transport_conj_m_obj_kg'] or float('nan')) * 1000:7.0f} {p}")

    print('\n--- F1 fingertip contact where none expected ---')
    if det.get('F1_events'):
        for ev in det['F1_events']:
            print(f"  {_short(ev['demo'])} {ev['stage']} {ev['finger']} frames {ev['frames']} max {ev['max_N']:.2f} N | "
                  f"wrist z-table {ev['wrist_z_above_table_m']:.3f} m, object z-table {ev['object_z_above_table_m']:.3f} m, "
                  f"object moved {ev['object_moved_mm']:.1f} mm -> {ev['candidate']}")
    else:
        print('  none (approach / retreat / settle: every finger |F| <= 0.5 N in every frame)')
    if det.get('F1_lower'):
        lw = det['F1_lower']
        ratio = [r['tip_sum_lower_last3_median'] / max(r['tip_sum_transport_median'], 1e-6) for r in lw]
        print(f"  lower stage (object held, table contact would add force): sum|tip| last 3 lower frames / transport median = "
              f"median {np.median(ratio):.2f} (range {min(ratio):.2f}..{max(ratio):.2f}); object dz at end of lower "
              f"{min(r['object_dz_end_of_lower_m'] for r in lw) * 1000:.0f}..{max(r['object_dz_end_of_lower_m'] for r in lw) * 1000:.0f} mm; "
              f"min wrist z above table {min(r['wrist_z_min_above_table_m'] for r in lw):.3f} m")
        for r, q in zip(lw, ratio):
            if q > 1.5:
                print(f"    lower force rise x{q:.2f}: {r['demo']} (object dz end {r['object_dz_end_of_lower_m'] * 1000:.0f} mm)")

    if det.get('F1b_per_demo'):
        print('\n--- F1b collision-sphere clearance above the table per demo (mm; distal = min over the 5 finger link2) ---')
        stg = [STAGE_NAMES[s] for s in (0, 1, 2, 3, 5, 6, 7)]
        print(f"{'demo':<44} " + ' '.join(f'{s[:7]:>7}' for s in stg) + '  closest link (frame, stage)')
        for r in det['F1b_per_demo']:
            ps = r['per_stage']
            print(f"{_short(r['demo']):<44} " + ' '.join(f"{min(ps[s]['distal_min_mm']):7.1f}" if s in ps else f"{'-':>7}" for s in stg)
                  + f"  {r['min']['mm']:.1f} {r['min']['link']} ({r['min']['frame']}, {r['min']['stage']})")
        for x in det.get('F1b_events', [])[:12]:
            print(f"  near-table loaded finger: {_short(x['demo'])} frame {x['frame']} {x['stage']} {x['finger']} |F| {x['absF_N']:.1f} N "
                  f"F {np.round(x['F_N'], 1).tolist()} (cos up {x['cos_up']:+.2f}) sphere clearance {x['clear_mm']:.1f} mm, object dz {x['object_dz_mm']:.1f} mm")
        if len(det.get('F1b_events', [])) > 12:
            print(f"  ... {len(det['F1b_events']) - 12} more in --json")

    if det.get('F3'):
        print('\n--- F3 per demo ---')
        print(f"{'demo':<44} {'tau_max':>7} {'xURDF':>6} {'vsat%':>5}  peak: frame stage sum|tip| wrist_dev dz_mm class")
        for r in det['F3']:
            pk = r.get('tip_peak') or {}
            print(f"{_short(r['demo']):<44} {r.get('hand_tau_max_Nm', float('nan')):7.2f} {r.get('urdf_ratio_max', float('nan')):6.1f} "
                  f"{100 * (r.get('vel_sat_frac_grasp') or 0):5.0f}  {pk.get('frame', '-')} {pk.get('stage', '-')} "
                  f"{pk.get('tip_sum_N', float('nan')):.0f} {pk.get('wrist_dev_N', float('nan')):.1f} {pk.get('object_dz_mm', float('nan')):.1f} "
                  f"{pk.get('class', '-')}")

    print('\n--- X1 wrist |F' + (' - m_hand g' if ctx['gravity'] else '') + '| by stage (all demos) ---')
    for r in det.get('X1_stage', []):
        print(f"  {r['stage']:<9} {fs(r['dev'])}  median wrist speed {r['wrist_speed_median']:.3f} m/s")
    for r in det.get('X1_cat', []):
        print(f"  [{r['category']}] {fs(r['dev'])}")
    shown = set()
    spikes = det.get('X1_spikes', [])
    todo = spikes[:3] + [s for s in spikes if any(p in s['demo'] for p in explain)]
    for s in todo:
        if s['demo'] in shown:
            continue
        shown.add(s['demo'])
        o = s['onset']
        print(f"  spike {s['wrist_dev_N']:.1f} N: {s['demo']} frame {s['frame']} ({s['stage']}); F_world dev "
              f"{np.round(s['wrist_F_world_dev'], 1).tolist()} N; tcp {s['tcp_dev_N']:.1f} N; sum fingertip {s['tip_sum_N']:.0f} N "
              f"{np.round(s['tip_per_finger_N'], 1).tolist()}; object dz {s['object_dz_mm']:.2f} mm, pose-FD speed "
              f"{s['object_speed_posefd']:.3f} m/s" + (f", object_vel rec {s['object_vel_rec_lin']:.3f} m/s / {s['object_vel_rec_ang']:.2f} rad/s"
                                                        if 'object_vel_rec_lin' in s else '')
              + f"; wrist speed {s['wrist_speed']:.4f} m/s")
        print(f"      onset frames (thr {s['onset_threshold_N']:.1f} N = max(3, 1.5 x free-window max {s['free_window_max_N']:.2f})): {o}")
        if s.get('distal_clear_mm') is not None:
            print(f"      table clearance at this frame (collision spheres): distal {dict(zip(FINGER_NAMES, np.round(s['distal_clear_mm'], 1).tolist()))} mm, "
                  f"any hand link {s['hand_clear_min_mm']:.1f} mm")
        if s.get('at_unload'):
            u = s['at_unload']
            print(f"      unloaded (<10%) at frame {s['unload_frame']} ({u['stage']}): wrist {u['wrist_dev_N']:.2f} N, sum fingertip "
                  f"{u['tip_sum_N']:.0f} N, object dz {u['object_dz_mm']:.2f} mm")
    if ctx['problems'] or ctx['notes']:
        print('\n--- context notes ---')
        for p in ctx['problems']:
            print(f'  PROBLEM: {p}')
        for p in ctx['notes']:
            print(f'  note: {p}')


def run_checks(paths, args):
    dirs = find_episode_dirs(paths, include_failed=args.include_failed)
    if args.max:
        dirs = dirs[:args.max]
    groups = OrderedDict()
    for d in dirs:
        groups.setdefault(find_run_dir(d), []).append(d)
    all_checks, report = [], {'runs': []}
    for run_dir, ds in groups.items():
        ctx = load_run_context(run_dir, args.hand_mass, args.tcp_mass,
                               None if args.gravity is None else args.gravity == 'on', args.table_z)
        eps = [analyze_episode(d, ctx) for d in ds]
        checks, det = evaluate(eps, ctx)
        label = os.path.relpath(run_dir, REPO) if run_dir else 'no run dir'
        print_run(label, ctx, eps, checks, det, explain=args.explain or ())
        prefix = f'{os.path.basename(run_dir)}:' if len(groups) > 1 and run_dir else ''
        all_checks += [dict(c, id=prefix + c['id']) for c in checks]
        model = ctx.get('free_hand_model')
        report['runs'].append({
            'run_dir': run_dir, 'checks': checks, 'details': det,
            'context': {k: v for k, v in ctx.items() if k not in ('free_hand_model',)},
            'free_hand_model': None if model is None else {k: v for k, v in model.items() if k != 'params'},
            'demos': [{k: v for k, v in e.items() if k not in ('pool', 'w3_raw', 'held_raw', 'dir', 'kin', 'w3d')} for e in eps]})
    return all_checks, report


def result_line(checks):
    judged = [c for c in checks if c['pass'] is not None]
    k = sum(c['pass'] for c in judged)
    if judged and k == len(judged):
        return f'FT_PHYSICS RESULT: PASS {k}/{len(judged)}'
    failed = ', '.join(c['id'] for c in judged if not c['pass'])
    return f'FT_PHYSICS RESULT: FAIL {k}/{len(judged)}' + (f' (failed: {failed})' if failed else ' (nothing judgeable)')


# ---------------- 자체 검증 ----------------

def make_synthetic_run(run, flip=False, hz=20.0):
    """중력 on 합성 run 1개: 알려진 쿼터니언 4자세 정지 + 등속 이동 1구간(계단 PD 감속 모델 힘).
    flip=True 면 world→local 에 R 대신 R 을 한 번 더 쓴(=켤레 회전) wrench 를 기록한다."""
    mh, mt, tau = HAND_MASS_FALLBACK_KG, TCP_MASS_FALLBACK_KG, 0.05
    gvec = -G * ZHAT
    r_hand, r_tcp = np.array([0.0, 0.02, 0.08]), np.array([0.01, 0.0, 0.02])   # COM (링크 로컬)
    q_mount = axis_angle_quat([0, 0, 1], 90)
    lever_local = np.array([0.0, 0.0, -0.067])                                  # tcp 원점 = wrist 원점 + R_w·lever
    quats = [axis_angle_quat([1, 0, 0], 90), axis_angle_quat([1, 1, 1], 120),
             axis_angle_quat([0, 1, 0], 45), np.array([-0.7067, 0.7075, 0.0008, -0.0002])]
    segs = [(0, quats[0], 15, 0.0), (0, quats[1], 15, 0.0), (7, quats[2], 40, 1.0), (8, quats[2], 15, 0.0), (8, quats[3], 15, 0.0)]
    v_move = np.array([0.1, -0.05, 0.03])
    rec = {k: [] for k in ('stage_id', 'wrist_pose', 'tcp_pose', 'wrist_vel', 'tcp_vel', 'wrist_wrench', 'tcp_wrench')}
    p = np.array([0.3, -0.4, 1.1])
    for st, q, n, moving in segs:
        R = quat_to_mat(q)
        qt = quat_mul(q, q_mount)
        Rtm = quat_to_mat(qt)
        for _ in range(n):
            v = v_move * moving
            p = p + v / hz
            a = -v / tau
            Fw = mh * (a - gvec)
            Tw = np.cross(R @ r_hand, Fw)
            pt = p + R @ lever_local
            Ft = Fw + mt * (a - gvec)
            Tt = Tw + np.cross(p - pt, Fw) + np.cross(Rtm @ r_tcp, mt * (a - gvec))
            to_local_w = R if flip else R.T
            to_local_t = Rtm if flip else Rtm.T
            rec['stage_id'].append(st)
            rec['wrist_pose'].append(np.concatenate([p, q]))
            rec['tcp_pose'].append(np.concatenate([pt, qt]))
            rec['wrist_vel'].append(np.concatenate([v, np.zeros(3)]))
            rec['tcp_vel'].append(np.concatenate([v, np.zeros(3)]))
            rec['wrist_wrench'].append(np.concatenate([to_local_w @ Fw, to_local_w @ Tw]))
            rec['tcp_wrench'].append(np.concatenate([to_local_t @ Ft, to_local_t @ Tt]))
    T = len(rec['stage_id'])
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}
    arrays['stage_id'] = np.asarray(rec['stage_id'], dtype=np.int64)
    arrays['object_pose'] = np.tile(np.array([0.3, -0.5, 0.9, 1, 0, 0, 0], dtype=np.float32), (T, 1))
    arrays['object_vel'] = np.zeros((T, 6), dtype=np.float32)
    arrays['fingertip_force'] = np.zeros((T, 5, 3), dtype=np.float32)
    arrays['hand_tau'] = np.zeros((T, 12), dtype=np.float32)
    arrays['hand_qd'] = np.zeros((T, 12), dtype=np.float32)
    arrays['control_hz'] = np.float64(hz)
    gdir = os.path.join(run, 'synthetic_object', 'ep00', 'g00')
    os.makedirs(gdir, exist_ok=True)
    np.savez_compressed(os.path.join(gdir, 'episode.npz'), **arrays)
    with open(os.path.join(gdir, 'meta.json'), 'w') as f:
        json.dump({'object_physics': {'mass': 0.05}, 'spawn_pos': [0.3, -0.5, 0.905], 'object_pose_world': [0.3, -0.5, 0.9, 1, 0, 0, 0]}, f)
    names = ['j%d' % i for i in range(18)]
    with open(os.path.join(run, 'robot_cfg.json'), 'w') as f:
        json.dump({'right_arm': {'gravity': True, 'hand_mass_kg': mh, 'tcp_mass_kg': mt, 'dof_names_canonical': names,
                                 'stiffness': [45836.6] * 3 + [11459.2] * 3 + [22918.3] * 12,
                                 'damping': [2291.83] * 3 + [859.4] * 3 + [1145.9] * 12,
                                 'max_effort': [150.0] * 6 + [300.0] * 12, 'max_velocity': [3.14] * 6 + [8.63] * 12},
                   'scene': {'table_height': TABLE_Z_FALLBACK}}, f)
    with open(os.path.join(run, 'config.yaml'), 'w') as f:
        f.write('sim:\n  table_height: 0.845\n  gravity:\n    right_arm: true\n    left_arm: false\n    compensation: feedforward\n')
    return gdir


def self_test(root):
    root = root or tempfile.mkdtemp(prefix='ft_physics_selftest_')
    verdict = {}
    for variant in ('correct', 'flipped'):
        run = os.path.join(os.path.abspath(root), f'selftest_{variant}')
        make_synthetic_run(run, flip=(variant == 'flipped'))
        ctx = load_run_context(run)
        eps = [analyze_episode(d, ctx) for d in find_episode_dirs([run])]
        checks, det = evaluate(eps, ctx)
        print_run(f'self-test [{variant} frame] {run}', ctx, eps, checks, det)
        verdict[variant] = {c['id']: c['pass'] for c in checks}
    want = {'correct': {'W1': True, 'W1t': True, 'W1c': True, 'W1b': True, 'W2': True, 'W2b': True},
            'flipped': {'W1': False, 'W1t': False, 'W1c': False, 'W2': False}}
    bad = [f'{v}:{k}={verdict[v].get(k)} (want {w})' for v, exp in want.items() for k, w in exp.items() if verdict[v].get(k) is not w]
    print(f"\nself-test verdicts: correct={verdict['correct']}  flipped={verdict['flipped']}")
    print('FT_PHYSICS SELFTEST: ' + ('PASS' if not bad else 'FAIL ' + '; '.join(bad)))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*', help='데이터셋(run) / 물체 / ep / g 디렉터리 (episode.npz 를 재귀 탐색)')
    ap.add_argument('--json', default=None, help='전체 리포트(검사·데모별 상세) JSON 경로')
    ap.add_argument('--explain', action='append', help='X1 상세를 출력할 데모 경로 부분문자열 (여러 번 가능)')
    ap.add_argument('--gravity', choices=('on', 'off'), default=None, help='run 설정 대신 로봇 중력 on/off 강제')
    ap.add_argument('--hand-mass', type=float, default=None, help='손 서브트리 질량 kg (robot_cfg 대신)')
    ap.add_argument('--tcp-mass', type=float, default=None, help='tcp 링크 질량 kg (robot_cfg 대신)')
    ap.add_argument('--table-z', type=float, default=None, help='테이블 상판 z 강제 (F1b 음성 대조용; 기본 run 값)')
    ap.add_argument('--include-failed', action='store_true', help='경로 아래 failed/ 도 포함')
    ap.add_argument('--max', type=int, default=0, help='최대 에피소드 수 (0=전부)')
    ap.add_argument('--self-test', nargs='?', const='', default=None, metavar='DIR',
                    help='합성 에피소드(정상/켤레 회전)로 W1·W2 가 통과/실패하는지 확인 (DIR 생략 시 임시 폴더)')
    args = ap.parse_args()

    if args.self_test is not None:
        self_test(args.self_test)
        return
    if not args.paths:
        ap.error('paths required (or --self-test)')
    checks, report = run_checks(args.paths, args)
    if not report['runs']:
        print('no episodes found (need episode.npz)')
        print('FT_PHYSICS RESULT: FAIL 0/0')
        return
    line = result_line(checks)
    report['result'] = line
    if args.json:
        write_report(args.json, report)
        print(f'\njson: {args.json}')
    print(line)


if __name__ == '__main__':
    main()

"""중력 on/off + feedforward 중력보상 A/B 스파이크 (손목/플랜지 F/T 자중 반영 사전 검증).

실행: conda run -n isaac601 python -m tools.gravity_ft_spike   (repo root에서)
판정: 마지막 'SPIKE RESULT: ...' 라인으로만 판단 (kit이 exit code를 삼킨다).

한 프로세스 안에서 물체 없이 홈 자세를 유지하며 세 조건을 비교한다.
  A  중력 off (현행) — 기준 EE pose, |wrist F| ≈ 0
  B  중력 on, 보상 없음 — 처짐(mm)/관절 오차 보고
  C  중력 on + 매 물리 서브스텝 feedforward τ_g = PhysX generalized gravity force
  C' 중력 on + 제어스텝(20 Hz)마다 1회 τ_g — 서브스텝 인가가 필요한지 확인

게이트:
  S1 조인트 프레임: attach_right_hand / tcp_joint 의 localPos1·localRot1 이 identity (앵커 변환 불필요)
  S2 런타임 질량: 손 서브트리 질량 합, tcp 파생 질량 보고 (USD 질량 0 → PhysX 파생 여부)
  S3 A 기준: |wrist F| < 0.05 N
  S4 C 처짐: EE < 1 mm, 팔 관절 |q-home| < 1 mrad (A 대비)
  S5 C 정역학: |wrist F| = m_hand·g ±5 %, 방향 cos > 0.999, 토크 ±5 % (또는 절대 5 mN·m)
  S6 C 정역학(tcp): |tcp F| = (m_hand+m_tcp)·g ±5 %
  S7 C 에서 arm_tau ≈ τ_ff (정지 시 measured effort 가 자중을 포함)
  S8 C 결정성: 두 번 반복 시 wrist_wrench 일치
"""
import os
import sys

import numpy as np
import yaml

from isaacexec.sim_app import launch_app

launch_app()

from scipy.spatial.transform import Rotation as Rot  # noqa: E402

from isaacexec.pickplace_env import PickPlaceEnv  # noqa: E402

G = 9.81
RESULTS = []


def gate(name, ok, detail=''):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def joint_child_local_poses(stage, geom_root):
    """오른팔 조인트의 (자식 링크 이름 → localPos1, localRot1(wxyz))."""
    from pxr import Gf, UsdPhysics
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        targets = j.GetBody1Rel().GetTargets()
        if not targets or not str(targets[0]).startswith(geom_root):
            continue
        pos = j.GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0)
        rot = j.GetLocalRot1Attr().Get() or Gf.Quatf(1, 0, 0, 0)
        out[str(targets[0]).rsplit('/', 1)[-1]] = (
            np.array([pos[0], pos[1], pos[2]], dtype=np.float64),
            np.array([rot.GetReal(), *rot.GetImaginary()], dtype=np.float64))
    return out


def set_gravity(view, enabled):
    """런타임 텐서 API 로 오른팔 전 링크 중력 토글 (stop/reset 불필요)."""
    n = len(view.body_names)
    view.set_body_disable_gravity(np.full((1, n), not enabled, dtype=bool))


def apply_ff(view):
    """PhysX generalized gravity force 를 관절 actuation force 로 인가. 반환: (18,) PhysX 순서."""
    tau = np.asarray(view.get_generalized_gravity_forces(), dtype=np.float64)  # (1,18)
    if not np.isfinite(tau).all():
        raise RuntimeError(f'non-finite generalized gravity forces: {tau}')
    view.set_joint_efforts(tau)
    return tau[0]


def hold(env, steps, ff_mode=None):
    """홈 명령을 steps 제어스텝 유지. ff_mode: None | 'substep' | 'control'. 반환 (state, ee, tau_ff)."""
    view = env.robot_right._articulation_view
    action = np.concatenate(env.init_qpos, axis=-1)
    tau = np.zeros(18)
    for _ in range(steps):
        env.apply_action(action)
        if ff_mode == 'control':
            tau = apply_ff(view)
        for _ in range(env.frame_skip):
            if ff_mode == 'substep':
                tau = apply_ff(view)
            env.world.step(render=False)
    return env.get_state(link_wrenches=False), env.get_ee_pose(), tau


def link_com_world(view):
    """(링크 원점 world pos, 링크 world 회전행렬, COM world pos) — 모두 (L,…)."""
    tf = np.asarray(view._physics_view.get_link_transforms(), dtype=np.float64).reshape(-1, 7)  # xyzw
    pos = tf[:, :3]
    rot = Rot.from_quat(tf[:, 3:7])  # scipy 는 xyzw
    coms = view.get_body_coms()  # (positions (1,L,3), orientations (1,L,4)) 튜플
    com_local = np.asarray(coms[0] if isinstance(coms, tuple) else coms, dtype=np.float64)[0][:, :3]
    com_world = pos + rot.apply(com_local)
    return pos, rot, com_world


def expected_wrench(view, rows, child_row):
    """child_row 링크 원점에서 rows 집합(원위측 링크들)을 지탱하는 정역학 wrench, child 링크 프레임.

    힘 평형: F_j + Σ m_i g = 0 → F_j = (0,0,+Σm·g).  모멘트(child 원점 기준): τ_j = −Σ (r_com−r_o)×(m_i g).
    """
    masses = np.asarray(view.get_body_masses(), dtype=np.float64)[0]
    pos, rot, com_w = link_com_world(view)
    g_vec = np.array([0.0, 0.0, -G])
    r_o = pos[child_row]
    F = np.zeros(3)
    T = np.zeros(3)
    for i in rows:
        w = masses[i] * g_vec
        F -= w
        T -= np.cross(com_w[i] - r_o, w)
    R_child = rot[child_row].as_matrix()
    return R_child.T @ F, R_child.T @ T


def rel_err(a, b):
    return abs(a - b) / max(abs(b), 1e-9)


def main():
    config = yaml.safe_load(open('config/pickplace.yaml'))
    env = PickPlaceEnv(config)
    view = env.robot_right._articulation_view
    names = list(env.right_body_names)
    row = {n: i for i, n in enumerate(names)}

    # ---------- S1 조인트 프레임 ----------
    from isaacsim.core.utils.stage import get_current_stage
    geom_root = os.path.dirname(config['sim']['right_articulation_prim'])
    locals_ = joint_child_local_poses(get_current_stage(), geom_root)
    ok1 = True
    for link in ('right_hand_link', 'tcp'):
        p, q = locals_.get(link, (None, None))
        if p is None:
            ok1 = False
            print(f'  {link}: joint not found')
            continue
        ident = np.linalg.norm(p) < 1e-6 and abs(q[0] - 1.0) < 1e-6 and np.linalg.norm(q[1:]) < 1e-6
        ok1 &= ident
        print(f'  {link}: localPos1={np.round(p, 6)} localRot1(wxyz)={np.round(q, 6)} identity={ident}')
    gate('S1_joint_frame_identity', ok1, '(identity 면 앵커 이동/회전 불필요)')

    # ---------- S2 런타임 질량 ----------
    masses = np.asarray(view.get_body_masses(), dtype=np.float64)[0]
    hand_rows = [i for i, n in enumerate(names) if n.startswith('right_hand')]
    m_hand = float(masses[hand_rows].sum())
    m_tcp = float(masses[row['tcp']])
    m_arm = float(masses[[row[f'link{i}'] for i in range(1, 7)]].sum())
    print(f'  m_hand={m_hand:.4f} kg (links={len(hand_rows)})  m_tcp={m_tcp:.6f} kg  m_arm(link1-6)={m_arm:.4f} kg')
    print(f'  zero-mass links: {[n for n, m in zip(names, masses) if m == 0.0]}')
    tau_shape = np.asarray(view.get_generalized_gravity_forces()).shape
    kps = np.asarray(view.get_gains()[0], dtype=np.float64)[0]
    print(f'  generalized_gravity_forces shape={tau_shape}  hand kp[canonical6:]={np.round(kps[env.RIGHT_CANONICAL_FROM_PHYSX][6:], 1)}')
    gate('S2_masses', m_hand > 0.5 and tau_shape[-1] == 18, f'm_hand={m_hand:.4f} m_tcp={m_tcp:.6f}')

    tcp_rows = hand_rows + [row['tcp']]
    m_tcp_side = m_hand + m_tcp

    # ---------- A: 중력 off ----------
    set_gravity(view, False)
    env.reset_to_home(settle_object=False)
    st_a, ee_a, _ = hold(env, 40)
    f_a = np.linalg.norm(st_a['wrist_wrench'][:3])
    q_home = env.init_qpos[1]
    print(f"  A wrist_wrench={np.round(st_a['wrist_wrench'], 4)}  ee={np.round(ee_a[:3], 5)}")
    gate('S3_gravity_off_zero', f_a < 0.05, f'|wrist F|={f_a:.4f} N')

    # ---------- B: 중력 on, 보상 없음 ----------
    set_gravity(view, True)
    env.reset_to_home(settle_object=False)
    st_b, ee_b, _ = hold(env, 40)
    sag_b = float(np.linalg.norm(ee_b[:3] - ee_a[:3])) * 1000
    qerr_b = float(np.abs(st_b['arm_q'] - q_home[:6]).max()) * 1000
    print(f"  B sag={sag_b:.3f} mm  max|q-home|={qerr_b:.3f} mrad  wrist_wrench={np.round(st_b['wrist_wrench'], 3)}")
    print(f"  B arm_tau={np.round(st_b['arm_tau'], 2)}")

    # ---------- C: 중력 on + 서브스텝 feedforward ----------
    env.reset_to_home(settle_object=False)
    st_c, ee_c, tau_c = hold(env, 40, ff_mode='substep')
    sag_c = float(np.linalg.norm(ee_c[:3] - ee_a[:3])) * 1000
    qerr_c = float(np.abs(st_c['arm_q'] - q_home[:6]).max()) * 1000
    print(f"  C sag={sag_c:.3f} mm  max|q-home|={qerr_c:.3f} mrad")
    gate('S4_ff_no_sag', sag_c < 1.0 and qerr_c < 1.0, f'sag={sag_c:.3f} mm  qerr={qerr_c:.3f} mrad (B: {sag_b:.3f} mm / {qerr_b:.3f} mrad)')

    # ---------- C': 제어스텝 1회 인가 ----------
    env.reset_to_home(settle_object=False)
    st_cc, ee_cc, _ = hold(env, 40, ff_mode='control')
    sag_cc = float(np.linalg.norm(ee_cc[:3] - ee_a[:3])) * 1000
    print(f"  C-prime (control-rate ff) sag={sag_cc:.3f} mm  max|q-home|={np.abs(st_cc['arm_q'] - q_home[:6]).max() * 1000:.3f} mrad")

    # ---------- S5/S6 정역학 ----------
    env.reset_to_home(settle_object=False)
    st, _, tau_ff = hold(env, 40, ff_mode='substep')
    for tag, rows_, child, m_exp in (('wrist', hand_rows, 'right_hand_link', m_hand),
                                     ('tcp', tcp_rows, 'tcp', m_tcp_side)):
        meas = np.asarray(st[f'{tag}_wrench'], dtype=np.float64)
        F_exp, T_exp = expected_wrench(view, rows_, row[child])
        fm, fe = np.linalg.norm(meas[:3]), np.linalg.norm(F_exp)
        cos = float(meas[:3] @ F_exp / max(fm * fe, 1e-12))
        terr = float(np.linalg.norm(meas[3:] - T_exp))
        R_child = link_com_world(view)[1][row[child]].as_matrix()
        print(f'  {tag}: meas F={np.round(meas[:3], 4)} T={np.round(meas[3:], 5)}  (world F={np.round(R_child @ meas[:3], 4)})')
        print(f'  {tag}: expect F={np.round(F_exp, 4)} T={np.round(T_exp, 5)}   (|F| meas {fm:.4f} vs {fe:.4f} = m·g, cos={cos:+.5f})')
        ok = rel_err(fm, m_exp * G) < 0.05 and cos > 0.999 and (terr < 0.005 or terr < 0.05 * max(np.linalg.norm(T_exp), 1e-9))
        gate(f'S{5 if tag == "wrist" else 6}_statics_{tag}', ok,
             f'|F|={fm:.4f} N (m·g={m_exp * G:.4f}) cos={cos:+.5f} |dT|={terr:.5f} N·m')

    # ---------- S7 arm_tau vs tau_ff ----------
    ir = env.RIGHT_CANONICAL_FROM_PHYSX
    tau_ff_arm = tau_ff[ir][:6]
    d = float(np.abs(st['arm_tau'] - tau_ff_arm).max())
    scale = max(float(np.abs(tau_ff_arm).max()), 1e-9)
    print(f'  arm_tau ={np.round(st["arm_tau"], 3)}')
    print(f'  tau_ff  ={np.round(tau_ff_arm, 3)}')
    gate('S7_arm_tau_includes_gravity', d < 0.05 * scale + 0.5, f'max|arm_tau-tau_ff|={d:.4f} N·m (|tau_ff|max={scale:.3f})')

    # ---------- S8 결정성 ----------
    env.reset_to_home(settle_object=False)
    st2, _, _ = hold(env, 40, ff_mode='substep')
    same = np.allclose(st['wrist_wrench'], st2['wrist_wrench'], atol=1e-6)
    gate('S8_deterministic', same, f'max diff={np.abs(st["wrist_wrench"] - st2["wrist_wrench"]).max():.2e}')

    # 원상복구 (설정대로)
    set_gravity(view, not config['sim'].get('disable_robot_gravity', True))

    all_pass = all(ok for _, ok in RESULTS)
    print(f"SPIKE RESULT: {'ALL PASS' if all_pass else 'FAIL ' + ','.join(n for n, ok in RESULTS if not ok)}")


if __name__ == '__main__':
    main()

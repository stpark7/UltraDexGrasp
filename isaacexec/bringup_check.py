"""Isaac 6.0.1 씬 브링업 게이트 (sibling M1/M2 게이트 축약판).

실행: conda run -n isaac601 python -m isaacexec.bringup_check   (repo root에서)
판정: 마지막 'BRINGUP RESULT: ...' 라인으로만 판단 (kit이 exit code를 삼킨다).

게이트:
  G1 씬 로드 + articulation 바인딩 + dof 이름 18개 캐노니컬 매핑
  G2 베이스 4×4: 오른팔 base ≈ RotZ(-90°)@원점, 왼팔 base ≈ (1.1,0,0)
  G3 홈 수렴: warm_up 후 |q-home| < 0.02 rad (양팔 전 관절)
  G4 물체 저작+정착: DGN 오브젝트 settle, 최종 z가 테이블 위(0.845 근방)
  G5 EE prim 포즈 읽기 + 카메라 프레임 캡처(PNG 저장)
  G6 중력/F/T 정역학: 중력 on 이면 정지 시 |wrist F| = 손 질량·g (±5 %), |tcp F| = (손+tcp)·g,
     중력보상으로 |q-home| < 1 mrad, arm_tau ≈ arm_tau_ff. 중력 off 설정이면 |wrist F| < 0.05 N
  G7 손끝 힘/촉각 관찰자(tactile.enable): 무접촉 홈 자세에서 손가락별 |fingertip_force| < 0.1 N (link2 서브트리 자중이
     정확히 제거됐는가), 촉각 전부 0·status 0·CoP NaN, 레이아웃 (5,120), 물체 기하 로드
"""
import argparse
import json
import os

from isaacexec.sim_app import launch_app
from ultradexgrasp.core.assets import DEFAULT_OBJECT_SCALE, resolve_warmup_object_dir
from ultradexgrasp.core.config import load_config

RESULTS = []


def gate(name, ok, detail=''):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check the configured Isaac scene and warm-up object.')
    parser.add_argument('--config', default='config/pickplace.yaml')
    config = load_config(parser.parse_args(argv).config)
    launch_app()
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    from isaacexec.pickplace_env import PickPlaceEnv

    RESULTS.clear()
    out_dir = 'outputs/bringup'
    os.makedirs(out_dir, exist_ok=True)

    env = PickPlaceEnv(config)

    # G1
    names_r = list(env.robot_right.dof_names)
    gate('G1_dof', len(names_r) == 18 and len(env.RIGHT_CANONICAL_FROM_PHYSX) == 18,
         f'right dof_names={names_r}')

    # G2
    T_r = env.robot_right_transformation
    T_l = env.robot_left_transformation
    expect_rot = R.from_euler('z', -90, degrees=True).as_matrix()
    rot_err_r = np.abs(T_r[:3, :3] - expect_rot).max()
    pos_r = T_r[:3, 3]
    pos_l = T_l[:3, 3]
    print('T_world_rightbase=\n', np.round(T_r, 5))
    print('T_world_leftbase=\n', np.round(T_l, 5))
    gate('G2_base', rot_err_r < 1e-3 and np.linalg.norm(pos_r) < 1e-3 and abs(pos_l[0] - 1.1) < 1e-3,
         f'rot_err_r={rot_err_r:.2e} pos_r={np.round(pos_r,4)} pos_l={np.round(pos_l,4)}')

    # G3 (물체 없이 홈 수렴)
    env.reset_to_home(settle_object=False)
    ql, qr = env.get_qpos()
    err_l = np.abs(ql - env.init_qpos[0]).max()
    err_r = np.abs(qr - env.init_qpos[1]).max()
    gate('G3_home', err_l < 0.02 and err_r < 0.02, f'err_l={err_l:.4f} err_r={err_r:.4f} rad')

    # G6 중력/F/T 정역학 (물체 없는 홈 자세에서 — 손에 닿는 것이 없어야 자중만 잡힌다)
    for _ in range(40):
        env.step(np.concatenate(env.init_qpos, axis=-1), render=False)
    st = env.get_state(link_wrenches=False)
    f_wrist = float(np.linalg.norm(st['wrist_wrench'][:3]))
    f_tcp = float(np.linalg.norm(st['tcp_wrench'][:3]))
    if env.gravity_cfg['right_arm']:
        exp_w = env.hand_mass * 9.81
        exp_t = (env.hand_mass + env.tcp_mass) * 9.81
        # 자중은 월드 +Z(중력 반대)로 손을 떠받치는 방향 — 링크 프레임으로 돌려 방향 일치 확인
        R_hand = R.from_quat(st['wrist_pose'][3:], scalar_first=True).as_matrix()
        cos = float(R_hand @ st['wrist_wrench'][:3] @ np.array([0., 0., 1.]) / max(f_wrist, 1e-9))
        qerr = float(np.abs(st['arm_q'] - env.init_qpos[1][:6]).max())
        tau_ok = True
        detail_tau = 'compensation=none'
        if 'arm_tau_ff' in st:
            dtau = float(np.abs(st['arm_tau'] - st['arm_tau_ff']).max())
            scale = max(float(np.abs(st['arm_tau_ff']).max()), 1e-9)
            tau_ok = np.isfinite(st['arm_tau_ff']).all() and dtau < 0.05 * scale + 0.5
            detail_tau = f'|arm_tau-ff|={dtau:.4f}'
        ok6 = (abs(f_wrist - exp_w) < 0.05 * exp_w and abs(f_tcp - exp_t) < 0.05 * exp_t
               and cos > 0.999 and qerr < 1e-3 and tau_ok)
        gate('G6_gravity_statics', ok6,
             f'|wristF|={f_wrist:.4f}/{exp_w:.4f} N |tcpF|={f_tcp:.4f}/{exp_t:.4f} N '
             f'cos={cos:+.5f} qerr={qerr * 1000:.3f} mrad {detail_tau}')
    else:
        gate('G6_gravity_statics', f_wrist < 0.05, f'gravity off: |wristF|={f_wrist:.4f} N (< 0.05 기대)')

    # G7 손끝 힘/촉각 관찰자 — 같은 무접촉 홈 자세 상태(st)에서
    if env.tactile_enabled:
        ff = np.linalg.norm(st['fingertip_force'], axis=-1)
        fj = np.linalg.norm(st['fingertip_wrench'][:, :3], axis=-1)   # 원값(자중 포함) — 제거 전 크기 참고용
        ok7 = (ff.max() < 0.1 and float(np.abs(st['tactile_force']).sum()) == 0.0 and int(st['tactile_status'].max()) == 0
               and np.isnan(st['fingertip_cop']).all() and env.taxel_layout.pos.shape == (5, 120, 3)
               and np.isfinite(st['fingertip_pose']).all())
        gate('G7_fingertip_tactile_idle', ok7,
             f'|F| per finger={np.round(ff, 4)} N (joint raw {np.round(fj, 3)} N, m_sub={np.round(env.finger_sub_mass, 4)} kg) '
             f'layout={env.taxel_layout.pos.shape} sha1={env.taxel_layout.sha1[:8]}')
    else:
        gate('G7_fingertip_tactile_idle', True, 'tactile.enable=false (skip)')

    # G4 물체 정착
    objects = config['objects']
    scale = (objects.get('scale_by_code') or {}).get(
        objects.get('warmup_code'), objects.get('scale_preferred', DEFAULT_OBJECT_SCALE))
    obj_dir = resolve_warmup_object_dir(config)
    poses = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))
    stable = poses[0]
    pick_x = 0.25
    pick_y = -0.55
    pos = [pick_x, pick_y, config['sim']['table_height'] + stable[2] * scale + 0.005]
    quat = stable[3:]
    env.spawn_object(os.path.join(obj_dir, 'mesh', 'simplified.obj'), scale, pos, quat)
    info = env.reset_to_home(settle_object=True)
    obj_pose = env.get_object_pose()
    on_table = config['sim']['table_height'] - 0.01 < obj_pose[2] < config['sim']['table_height'] + 0.3
    near_xy = np.linalg.norm(obj_pose[:2] - np.array([pick_x, pick_y])) < 0.1
    gate('G4_object', info['settled'] and on_table and near_xy,
         f"settled={info['settled']} steps={info['steps']} pose={np.round(obj_pose,4)}")
    if env.tactile_enabled:
        g = env.object_geom
        print(f"  tactile object geometry: {g.meta() if g is not None else None}")

    # G5 EE + 카메라
    ee = env.get_ee_pose()
    print('home_ee_pose_world=', np.round(ee, 5).tolist())
    for _ in range(10):
        env.world.render()
    rgb = env.get_rgb()
    try:
        import imageio.v2 as imageio
        imageio.imwrite(os.path.join(out_dir, 'bringup_rgb.png'), rgb)
        saved = True
    except Exception as e:  # imageio 없으면 npy로라도 남긴다
        np.save(os.path.join(out_dir, 'bringup_rgb.npy'), rgb)
        saved = True
        print('imageio unavailable:', e)
    gate('G5_ee_cam', np.isfinite(ee).all() and rgb.shape == (480, 640, 3) and saved,
         f'ee={np.round(ee,4)} rgb={rgb.shape}')

    # 플래너 핸드오프에 필요한 값 덤프
    state = {
        'T_world_rightbase': T_r.tolist(),
        'home_ee_pose_world': ee.tolist(),
        'object_pose_settled': obj_pose.tolist(),
        'right_dof_names_physx': names_r,
    }
    with open(os.path.join(out_dir, 'bringup_state.json'), 'w') as f:
        json.dump(state, f, indent=1)

    all_pass = all(ok for _, ok in RESULTS)
    print(f"BRINGUP RESULT: {'ALL PASS' if all_pass else 'FAIL ' + ','.join(n for n, ok in RESULTS if not ok)}")


if __name__ == '__main__':
    main()

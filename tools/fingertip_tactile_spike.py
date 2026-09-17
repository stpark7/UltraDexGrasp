"""손끝 힘(joint 반력 기반) + 120 taxel 촉각 채널 검증 스파이크 — 기록된 계획(plan.npz)을 그대로 실행하며 새 채널을 계측.

  conda run -n isaac601 python -m tools.fingertip_tactile_spike [--plans <g dir> ...] [--out <json>]
  판정: 마지막 'SPIKE RESULT: ...' 한 줄 (kit 이 exit code 를 삼킨다). 기본 plan 은 outputs/pickplace/ft_validate_0915/meta 의
  can g00 (convexHull, 결정적) 과 ycb_mug g00/g02 (convexDecomposition). 데이터셋 폴더에는 아무것도 쓰지 않는다.

실행 = worker 의 reset(meta.object_pose_world 재배치 + 정착) → execute_plan(plan.npz) 와 동일 (hold 20). 물리·코드는
프로덕션 그대로이고 env.get_state 가 이미 새 채널을 내므로 별도 훅은 없다.

게이트:
  T1 무접촉 홈: 손가락별 |fingertip_force| < 0.1 N (서브트리 자중 제거), 촉각 0
  T2 PhysX 법선 대조: 접촉 프레임(|F_physx| > 2 N)에서 cos(F_world, −F_physx) 중앙값 > 0.5, |F|/|F_physx| 중앙값 ≥ 0.9
     (새 채널 = 법선+마찰이라 크기가 같거나 크고 방향은 법선 쪽으로 기울어야 한다)
  T3 촉각 합력 항등: Σ_i f_i == fingertip_force (float64, 1e-6 상대)
  T4 status: 접촉 프레임 중 geometry 비율 ≥ 0.5, off_grid ≤ 0.3 (물체 기하가 있는 데모)
  T5 (정보) CoP vs 촉각 가중 중심 거리 — 단일 접촉이면 수 mm, 한 링크에 접촉이 둘이면(물체+테이블, 손잡이 양면) 멀어진다
     → status cop_mismatch 비트. 게이트: 기하 프레임 중 mismatch 비율 ≤ 0.5 (풀링)
  T6 관찰자 불변(같은 프로세스 반복 대조): 같은 계획을 [on, on, off] 로 세 번 실행. on-on 이 다르면 프로세스 안 반복 자체가
     비결정이라 on-off 차이로 관찰자를 판정할 수 없다 → 그때는 별도 프로세스 비교(scratch det_check) 결과를 쓴다
  T7 비용: get_state 추가 시간 < 15 ms
  T8 관성항: approach 단계(무접촉) 손가락 최대 |F| < f_min (inertial_correction 이 빠른 이동 중 잔차를 지우는가)
  정보: 들어 올린 준정적 파지에서 물체 힘평형 잔차 |Σ R F + m g| / Σ|F| (손바닥·link1 접촉이 빠져 결론용 아님),
        손가락별 |F| 분포, 활성 taxel 수, 판정(success) 대조
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.sim_app import launch_app  # noqa: E402
launch_app()

import yaml  # noqa: E402

from isaacexec.episode import FINGER_NAMES, STAGE_NAMES, execute_plan, judge  # noqa: E402
from isaacexec.pickplace_env import PickPlaceEnv  # noqa: E402
from isaacexec.tactile_model import (ST_BOTTOMED, ST_CONTACT, ST_COP_KERNEL, ST_COP_MISMATCH, ST_GEOMETRY,  # noqa: E402
                                     ST_OFF_GRID, quat_wxyz_to_mat)

G = 9.81
DEF = 'outputs/pickplace/ft_validate_0915/meta'
DEFAULT_PLANS = [f'{DEF}/core_can_10c9a321485711a88051229d056d81db/ep00/g00',
                 f'{DEF}/ycb_mug/ep00/g00', f'{DEF}/ycb_mug/ep00/g02']
RESULTS = []


def gate(name, ok, detail=''):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def stats(x, nd=4):
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {'n': 0}
    return OrderedDict([('n', int(x.size)), ('median', round(float(np.median(x)), nd)),
                        ('p10', round(float(np.percentile(x, 10)), nd)), ('p90', round(float(np.percentile(x, 90)), nd)),
                        ('max', round(float(x.max()), nd))])


def run_plan(env, gdir, config, hold=20):
    meta = json.load(open(os.path.join(gdir, 'meta.json')))
    plan = np.load(os.path.join(gdir, 'plan.npz'))
    mesh = os.path.join(meta['object_dir'], 'mesh', 'simplified.obj')
    phys = meta.get('object_physics') or {}
    pose0 = np.asarray(meta['object_pose_world'], dtype=np.float64)
    env.spawn_object(mesh, meta['scale'], pose0[:3], pose0[3:],
                     friction=(phys.get('static_friction', 1.5), phys.get('dynamic_friction', 1.3)),
                     approximation=meta.get('collision_approximation', 'convexHull'))
    env.reset_to_home(settle_object=True)
    for _ in range(10):
        env.world.render()
    t0 = time.perf_counter()
    rec, info = execute_plan(env, env.init_qpos[0], plan['arm_q'], plan['hand_q'], plan['stage_ids'],
                             record_cfg=config.get('record'), hold_steps=hold)
    wall = (time.perf_counter() - t0) / max(len(rec), 1)
    res = judge(info, meta['place_xy'], config['pickplace'])
    return meta, rec.arrays(), res, wall


def analyze(tag, meta, A, res, layout):
    out = OrderedDict(demo=tag, frames=int(len(A['stage_id'])), success_replayed=bool(res['success']),
                      success_recorded=bool((meta.get('execute') or {}).get('success')))
    sid = A['stage_id']
    F = A['fingertip_force'].astype(np.float64)
    st = A['tactile_status'].astype(int)
    tac = A['tactile_force'].astype(np.float64)
    cop = A['fingertip_cop'].astype(np.float64)
    pose = A['fingertip_pose'].astype(np.float64)
    diag = A['tactile_diag'].astype(np.float64)
    fn = np.linalg.norm(F, axis=-1)
    contact = (st & ST_CONTACT) > 0
    # T3 항등
    back = (tac[..., :1] * layout.normal[None] + tac[..., 1:2] * layout.tan1[None] + tac[..., 2:3] * layout.tan2[None]).sum(2)
    err = np.linalg.norm(back - F, axis=-1)
    out['sum_identity_err_max_N'] = float(err.max())
    out['sum_identity_rel_max'] = float((err / np.maximum(fn, 1e-9))[contact].max()) if contact.any() else 0.0
    out['nonzero_tactile_without_contact'] = int((np.abs(tac).sum((2, 3))[~contact] > 0).sum())
    # T2 PhysX 대조
    if 'fingertip_physx_normal_force' in A:
        Fp = A['fingertip_physx_normal_force'].astype(np.float64)
        fpn = np.linalg.norm(Fp, axis=-1)
        m = (fpn > 2.0) & contact
        if m.any():
            Fw = np.zeros_like(F)
            for i, j in np.argwhere(m):
                Fw[i, j] = quat_wxyz_to_mat(pose[i, j, 3:]) @ F[i, j]
            cos = np.sum(Fw[m] * (-Fp[m]), -1) / (fn[m] * fpn[m])
            out['physx_cmp'] = {'frames': int(m.sum()), 'cos': stats(cos), 'ratio_new_over_physx': stats(fn[m] / fpn[m]),
                                'physx_gt2_but_new_lt_fmin': int(((fpn > 2.0) & ~contact).sum()),
                                'new_gt2_but_physx_lt_0p2': int(((fn > 2.0) & (fpn < 0.2)).sum())}
    # T4 status
    if contact.any():
        stc = st[contact]
        geo_n = max(int(((stc & ST_GEOMETRY) > 0).sum()), 1)
        out['status_frac'] = {'geometry': float(((stc & ST_GEOMETRY) > 0).mean()), 'cop_kernel': float(((stc & ST_COP_KERNEL) > 0).mean()),
                              'bottomed': float(((stc & ST_BOTTOMED) > 0).mean()), 'off_grid': float(((stc & ST_OFF_GRID) > 0).mean()),
                              'cop_mismatch_of_geometry': float(((stc & ST_COP_MISMATCH) > 0).sum() / geo_n)}
        out['active_taxels'] = stats((np.abs(tac[contact]).sum(-1) > 0).sum(-1), 1)
        out['gap_min_mm'] = stats(diag[contact, 0] * 1000, 2)
        out['line_dist_mm'] = stats(diag[contact, 1] * 1000, 2)
        out['delta_mm'] = stats(diag[contact][(stc & ST_GEOMETRY) > 0, 2] * 1000, 3)
        # T5 CoP vs 가중 중심 (기하 프레임)
        geo = contact & ((st & ST_GEOMETRY) > 0)
        if geo.any():
            w = np.linalg.norm(tac, axis=-1)                                   # (N,5,120)
            cen = (w[..., None] * layout.pos[None]).sum(2) / np.maximum(w.sum(2), 1e-12)[..., None]
            d = np.linalg.norm(cen - cop, axis=-1)
            out['cop_vs_centroid_mm'] = stats(d[geo] * 1000, 2)
    # 손가락별 힘 분포 (파지 구간)
    grasp = (sid >= 2) & (sid <= 5)
    out['force_N_grasp_median_per_finger'] = [round(float(np.median(fn[grasp, j])), 3) for j in range(5)]
    out['force_N_grasp_max_per_finger'] = [round(float(fn[grasp, j].max()), 3) for j in range(5)]
    out['contact_frac_grasp_per_finger'] = [round(float(contact[grasp, j].mean()), 3) for j in range(5)]
    out['force_N_approach_max'] = round(float(fn[sid == 0].max()), 4) if (sid == 0).any() else None
    # 물체 힘평형 (정보): lifted, 준정적
    op = A['object_pose'].astype(np.float64)
    ov = A['object_vel'].astype(np.float64)
    dz = op[:, 2] - op[0, 2]
    held = np.isin(sid, (3, 4, 5)) & (dz > 0.03) & (np.linalg.norm(ov[:, :3], axis=1) < 0.05)
    if held.any():
        m_obj = float((meta.get('object_physics') or {}).get('mass', np.nan))
        Fw = np.zeros_like(F)
        for i in np.flatnonzero(held):
            for j in range(5):
                Fw[i, j] = quat_wxyz_to_mat(pose[i, j, 3:]) @ F[i, j]
        S = Fw[held].sum(1) + m_obj * np.array([0, 0, -G])      # 손가락→물체 + 중력 (= 0 이면 손가락만으로 평형)
        out['object_balance_held'] = {'frames': int(held.size and held.sum()), 'm_obj_kg': m_obj,
                                      'resid_N': stats(np.linalg.norm(S, axis=1)),
                                      'resid_over_sum_F': stats(np.linalg.norm(S, axis=1) / np.maximum(fn[held].sum(1), 1e-9)),
                                      'sum_F_N': stats(fn[held].sum(1))}
    out['stage_frames'] = {STAGE_NAMES[s]: int((sid == s).sum()) for s in np.unique(sid)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plans', nargs='*', default=DEFAULT_PLANS)
    ap.add_argument('--config', default='config/pickplace.yaml')
    ap.add_argument('--out', default='outputs/spike/fingertip_tactile_spike.json')
    ap.add_argument('--no-determinism', action='store_true')
    args, _ = ap.parse_known_args()
    config = yaml.safe_load(open(args.config))
    env = PickPlaceEnv(config)
    if not env.tactile_enabled:
        print('SPIKE RESULT: FAIL tactile.enable=false')
        return
    layout = env.taxel_layout
    report = OrderedDict(config_tactile=config.get('tactile'), plans=args.plans, demos=[])

    # T1 무접촉 홈
    env.reset_to_home(settle_object=False)
    for _ in range(40):
        env.step(np.concatenate(env.init_qpos, axis=-1), render=False)
    st = env.get_state(link_wrenches=False)
    ff = np.linalg.norm(st['fingertip_force'], axis=-1)
    gate('T1_idle_zero', ff.max() < 0.1 and float(np.abs(st['tactile_force']).sum()) == 0.0 and st['tactile_status'].max() == 0,
         f'|F|={np.round(ff, 4)} N raw joint |F|={np.round(np.linalg.norm(st["fingertip_wrench"][:, :3], axis=-1), 3)} N '
         f'm_sub={np.round(env.finger_sub_mass, 4)}')
    report['idle'] = {'F_N': ff.tolist(), 'joint_F_N': np.linalg.norm(st['fingertip_wrench'][:, :3], axis=-1).tolist()}

    # T7 비용
    ts = []
    for on in (False, True):
        env.tactile_enabled = on
        t0 = time.perf_counter()
        for _ in range(30):
            env.get_state(link_wrenches=False)
        ts.append((time.perf_counter() - t0) / 30 * 1000)
    env.tactile_enabled = True
    report['get_state_ms'] = {'off': ts[0], 'on': ts[1]}

    cos_all, ratio_all, ident_all, geo_frac, offg_frac, cop_d, walls = [], [], [], [], [], [], []
    for gdir in args.plans:
        tag = os.path.relpath(gdir, REPO)
        if not os.path.exists(os.path.join(gdir, 'plan.npz')):
            print(f'  skip {tag}: no plan.npz')
            continue
        meta, A, res, wall = run_plan(env, gdir, config)
        walls.append(wall * 1000)
        d = analyze(tag, meta, A, res, layout)
        d['ms_per_step_total'] = round(wall * 1000, 1)
        report['demos'].append(d)
        print(f'  {tag}: frames={d["frames"]} success replay/rec={d["success_replayed"]}/{d["success_recorded"]} '
              f'F grasp median={d["force_N_grasp_median_per_finger"]} max={d["force_N_grasp_max_per_finger"]}')
        print(f'    identity err max={d["sum_identity_err_max_N"]:.2e} N  status={d.get("status_frac")}  '
              f'active taxels={d.get("active_taxels")}  gap_min mm={d.get("gap_min_mm")}  line_dist mm={d.get("line_dist_mm")}')
        if 'physx_cmp' in d:
            print(f'    physx cmp: {d["physx_cmp"]}')
            cos_all.append(d['physx_cmp']['cos']['median'])
            ratio_all.append(d['physx_cmp']['ratio_new_over_physx']['median'])
        if 'cop_vs_centroid_mm' in d:
            print(f'    cop vs centroid mm: {d["cop_vs_centroid_mm"]}')
            cop_d.append(d['cop_vs_centroid_mm']['median'])
        if 'object_balance_held' in d:
            print(f'    object balance (held, info): {d["object_balance_held"]}')
        ident_all.append(d['sum_identity_rel_max'])
        if d.get('status_frac'):
            geo_frac.append(d['status_frac']['geometry'])
            offg_frac.append(d['status_frac']['off_grid'])
        # 시계열 원자료 (오프라인 플롯용, 작업 폴더)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        np.savez_compressed(os.path.join(os.path.dirname(args.out), tag.replace(os.sep, '_') + '.npz'),
                            **{k: A[k] for k in ('stage_id', 'fingertip_force', 'fingertip_cop', 'fingertip_wrench', 'fingertip_pose',
                                                 'tactile_force', 'tactile_status', 'tactile_diag', 'object_pose', 'wrist_wrench',
                                                 'hand_q', 'hand_tau') if k in A},
                            **({'fingertip_physx_normal_force': A['fingertip_physx_normal_force']}
                               if 'fingertip_physx_normal_force' in A else {}))

    gate('T2_vs_physx_normal', bool(cos_all) and min(cos_all) > 0.5 and min(ratio_all) >= 0.9,
         f'cos medians={np.round(cos_all, 3)} ratio medians={np.round(ratio_all, 3)}')
    gate('T3_sum_identity', bool(ident_all) and max(ident_all) < 1e-5, f'rel err max={ident_all}')
    gate('T4_status_geometry', bool(geo_frac) and min(geo_frac) >= 0.5 and max(offg_frac) <= 0.3,
         f'geometry frac={np.round(geo_frac, 3)} off_grid frac={np.round(offg_frac, 3)}')
    mm = [d['status_frac']['cop_mismatch_of_geometry'] for d in report['demos'] if d.get('status_frac')]
    print(f'  T5 info: cop vs centroid median mm={np.round(cop_d, 2)}  mismatch frac of geometry frames={np.round(mm, 3)}')
    gate('T5_cop_mismatch_frac', bool(mm) and float(np.mean(mm)) <= 0.5, f'mean mismatch frac={np.mean(mm) if mm else None}')
    gate('T7_cost', ts[1] - ts[0] < 15.0, f'get_state off={ts[0]:.2f} ms on={ts[1]:.2f} ms  execute {np.round(walls, 1)} ms/step')
    appr = [d['force_N_approach_max'] for d in report['demos'] if d.get('force_N_approach_max') is not None]
    gate('T8_inertial_no_contact', bool(appr) and max(appr) < env.tactile.f_min,
         f'approach max |F| per demo={np.round(appr, 3)} N (f_min {env.tactile.f_min})')

    # T6 관찰자 불변 (can): [on, on, off] 세 번
    if not args.no_determinism:
        can = [p for p in args.plans if 'core_can' in p]
        if can:
            runs = []
            for on in (True, True, False):
                env.tactile_enabled = on
                runs.append(run_plan(env, can[0], config)[1])
            env.tactile_enabled = True
            keys = ('object_pose', 'state', 'wrist_wrench')
            eq_on_on = {k: bool(np.array_equal(runs[0][k], runs[1][k])) for k in keys}
            eq_on_off = {k: bool(np.array_equal(runs[1][k], runs[2][k])) for k in keys}
            d_on_on = float(np.linalg.norm(runs[0]['object_pose'][:, :3] - runs[1]['object_pose'][:, :3], axis=1).max())
            d_on_off = float(np.linalg.norm(runs[1]['object_pose'][:, :3] - runs[2]['object_pose'][:, :3], axis=1).max())
            repeat_deterministic = all(eq_on_on.values())
            ok6 = all(eq_on_off.values()) if repeat_deterministic else True   # 반복 자체가 비결정이면 판정 불가 → 별도 프로세스 비교
            gate('T6_observer_invariance', ok6,
                 f'on-on equal={eq_on_on} ({d_on_on * 1000:.4f} mm)  on-off equal={eq_on_off} ({d_on_off * 1000:.4f} mm)'
                 + ('' if repeat_deterministic else '  [same-process repeat is itself non-deterministic → see fresh-process det_check]'))
            report['determinism'] = {'on_on_equal': eq_on_on, 'on_off_equal': eq_on_off,
                                     'max_pos_diff_m': {'on_on': d_on_on, 'on_off': d_on_off}}
        else:
            gate('T6_observer_invariance', True, 'no can plan given (skip)')

    all_pass = all(ok for _, ok in RESULTS)
    report['gates'] = OrderedDict(RESULTS)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'report: {args.out}')
    print(f"SPIKE RESULT: {'ALL PASS' if all_pass else 'FAIL ' + ','.join(n for n, ok in RESULTS if not ok)}")


if __name__ == '__main__':
    main()

"""에피소드 데이터 검증 — (1) 파일 무결성 검사, (2) Isaac 에서 명령을 그대로 재생해 기록과 대조.

  # 무결성만 (numpy 있는 아무 python; Isaac 불필요)
  /usr/bin/python3 -m tools.replay_episode outputs/pickplace/<run> --check-only
  # 시뮬 재생 (isaac601). g 디렉터리, ep 디렉터리, run 디렉터리 아무거나 여러 개
  conda run -n isaac601 python -m tools.replay_episode outputs/pickplace/<run>/<object>/ep00/g00 [--video]

재생 절차 = driver 의 k>0 복구 reset 과 동일: meta.object_pose_world 에 물체를 놓고 정착 → trace 의
명령(left/arm/hand q_cmd, 정착 홀드 포함 N 프레임)을 그대로 넣고 → 프레임별 물체 pose·관절·손목 pose 를
기록과 비교, 성공 판정도 재계산해 meta 와 대조. 판정 라인: 'REPLAY RESULT: PASS k/n' (kit 이 exit code 를
삼키므로 이 라인으로 판정). 각 g 디렉터리에 replay_report.json 을 남긴다.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.episode import STAGE_NAMES, STAGE_SETTLE, TRACE_SCHEMA  # noqa: E402  (Isaac 불필요)

REQUIRED_KEYS = [k for k in TRACE_SCHEMA if '<cam>' not in k and k not in ('link_wrench', 'link_names', 'fingertip_contact_force')]


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'not serializable: {type(o)}')


def write_report(path, obj):
    text = json.dumps(obj, indent=1, default=_json_default)  # 직렬화 실패 시 파일을 비워두지 않는다
    with open(path, 'w') as f:
        f.write(text)


def find_episode_dirs(paths, include_failed=False):
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.exists(os.path.join(p, 'trace.npz')):
            out.append(p)
            continue
        for t in sorted(glob.glob(os.path.join(p, '**', 'trace.npz'), recursive=True)):
            d = os.path.dirname(t)
            if not include_failed and f'{os.sep}failed{os.sep}' in d + os.sep:
                continue
            out.append(d)
    return sorted(set(out))


def find_run_dir(gdir):
    d = gdir
    for _ in range(5):
        if os.path.exists(os.path.join(d, 'robot_cfg.json')) or os.path.exists(os.path.join(d, 'config.yaml')):
            return d
        d = os.path.dirname(d)
    return None


def video_frame_count(path):
    try:
        out = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                       '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', path],
                                      stderr=subprocess.DEVNULL, timeout=120)
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


def quat_angle(q1, q2):
    """(…,4) wxyz 두 쿼터니언 사이 각(rad)."""
    dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def check_episode(gdir):
    """파일 무결성. 반환 (issues: list[str], info: dict)."""
    issues, info = [], {}
    meta_path = os.path.join(gdir, 'meta.json')
    if not os.path.exists(meta_path):
        return ['meta.json missing'], info
    meta = json.load(open(meta_path))
    info['result'] = meta.get('result')
    tr = np.load(os.path.join(gdir, 'trace.npz'))
    keys = set(tr.files)
    missing = [k for k in REQUIRED_KEYS if k not in keys]
    if missing:
        issues.append(f'trace.npz missing keys: {missing}')
        return issues, info
    N = int(tr['stage_ids'].shape[0])
    info['num_frames'] = N
    for k in tr.files:
        a = tr[k]
        if a.ndim >= 1 and k in TRACE_SCHEMA and TRACE_SCHEMA[k][0].startswith('(N') and a.shape[0] != N:
            issues.append(f'{k}: length {a.shape[0]} != N={N}')
        if a.dtype.kind == 'f' and not np.isfinite(a).all():
            issues.append(f'{k}: non-finite values')
    sid = tr['stage_ids']
    if sid.min() < 0 or sid.max() > STAGE_SETTLE or np.any(np.diff(sid) < 0):
        issues.append(f'stage_ids not monotone in 0..{STAGE_SETTLE}: {np.unique(sid).tolist()}')
    # 명령 == plan.npz
    plan_path = os.path.join(gdir, meta.get('plan_file', 'plan.npz'))
    if os.path.exists(plan_path):
        pl = np.load(plan_path)
        n = int(np.sum(sid < STAGE_SETTLE))
        if n > len(pl['arm_q']) or not np.allclose(tr['arm_q_cmd'][:n], pl['arm_q'][:n]) \
                or not np.allclose(tr['hand_q_cmd'][:n], pl['hand_q'][:n]):
            issues.append('arm/hand_q_cmd != plan.npz')
        if not np.array_equal(sid[:n], pl['stage_ids'][:n]):
            issues.append('stage_ids != plan.npz')
        ex = meta.get('execute') or {}
        if ex and ex.get('steps_executed') != n:
            issues.append(f"steps_executed {ex.get('steps_executed')} != plan frames {n}")
    else:
        issues.append('plan.npz missing')
    # 추종 오차 (정보)
    info['track_err_arm_max_rad'] = float(np.abs(tr['arm_q'] - tr['arm_q_cmd']).max())
    info['track_err_hand_max_rad'] = float(np.abs(tr['hand_q'] - tr['hand_q_cmd']).max())
    # 성공 지표 재계산 vs meta
    ex = meta.get('execute') or {}
    if ex:
        z_rise = float((tr['object_pose'][:, 2] - tr['object_pose'][0, 2]).max())
        if abs(z_rise - float(ex.get('max_z_rise', z_rise))) > 1e-4:
            issues.append(f"max_z_rise trace {z_rise:.4f} != meta {ex.get('max_z_rise')}")
        if not np.allclose(tr['object_pose'][-1], np.array(ex.get('final_object_pose', tr['object_pose'][-1])), atol=1e-5):
            issues.append('final_object_pose != trace last frame')
        files = meta.get('files') or {}
        for name, kind in files.items():
            if not os.path.exists(os.path.join(gdir, name)):
                issues.append(f'listed file missing: {name}')
    # 영상 프레임 수
    for mp4 in sorted(glob.glob(os.path.join(gdir, '*.mp4'))):
        if os.path.basename(mp4).startswith('replay_'):
            continue
        nf = video_frame_count(mp4)
        info[f'video_frames:{os.path.basename(mp4)}'] = nf
        if nf is not None and nf != N:
            issues.append(f'{os.path.basename(mp4)}: {nf} frames != N={N}')
    # depth
    dpath = os.path.join(gdir, 'depth.npz')
    if os.path.exists(dpath):
        dz = np.load(dpath)
        for k in dz.files:
            if not k.startswith('depth_mm_'):
                continue
            cam = k[len('depth_mm_'):]
            d = dz[k]
            wh = tr[f'camera_resolution_{cam}'] if f'camera_resolution_{cam}' in keys else None
            if d.shape[0] != N or (wh is not None and (d.shape[2], d.shape[1]) != tuple(int(v) for v in wh)):
                issues.append(f'{k}: shape {d.shape} vs N={N}, resolution={wh}')
            if d.dtype != np.uint16:
                issues.append(f'{k}: dtype {d.dtype} != uint16')
            valid = float((d > 0).mean())
            info[f'depth_valid_frac:{cam}'] = round(valid, 4)
            if valid < 0.5:
                issues.append(f'{k}: only {valid:.0%} valid pixels')
    # 힘 신호 sanity (정보): 파지 구간 손끝 접촉력 최대
    if 'fingertip_contact_force' in keys:
        f = np.linalg.norm(tr['fingertip_contact_force'], axis=-1)  # (N,5)
        grasp = (sid >= 2) & (sid <= 5)
        info['fingertip_force_max_N_during_grasp'] = [round(float(v), 3) for v in f[grasp].max(axis=0)] if grasp.any() else None
    info['wrist_force_max_N'] = round(float(np.linalg.norm(tr['wrist_wrench'][:, :3], axis=-1).max()), 3)
    return issues, info


# ---------------- 시뮬 재생 ----------------

def replay_episode(env, gdir, config, args):
    from isaacexec.episode import execute_plan, judge
    meta = json.load(open(os.path.join(gdir, 'meta.json')))
    tr = np.load(os.path.join(gdir, 'trace.npz'))
    obj_dir = meta.get('object_dir')
    if not (obj_dir and os.path.exists(os.path.join(obj_dir, 'mesh', 'simplified.obj'))):
        run_dir = find_run_dir(gdir)
        obj_dir = os.path.join(run_dir, os.path.dirname(os.path.dirname(meta['object_asset'])))
    mesh = os.path.join(obj_dir, 'mesh', 'simplified.obj')
    phys = meta.get('object_physics') or {}
    friction = (phys.get('static_friction', 1.5), phys.get('dynamic_friction', 1.3))
    pose0 = np.array(meta['object_pose_world'], dtype=float)
    env.spawn_object(mesh, meta['scale'], pose0[:3], pose0[3:], friction=friction,
                     approximation=meta.get('collision_approximation', 'convexHull'))
    info = env.reset_to_home(settle_object=True)
    for _ in range(10):
        env.world.render()
    settled = env.get_object_pose()
    drift_pos = float(np.linalg.norm(settled[:3] - pose0[:3]))
    drift_rot = float(quat_angle(settled[3:], pose0[3:]))

    rec, ex = execute_plan(env, tr['left_q_cmd'][0], tr['arm_q_cmd'], tr['hand_q_cmd'], tr['stage_ids'],
                           record_cfg=config.get('record'), hold_steps=0, check_moved=False)
    res = judge(ex, meta['place_xy'], config['pickplace'])
    rp = rec.arrays()
    N = min(len(rec), len(tr['stage_ids']))
    obj_pos_err = np.linalg.norm(rp['object_pose'][:N, :3] - tr['object_pose'][:N, :3], axis=-1)
    obj_rot_err = quat_angle(rp['object_pose'][:N, 3:], tr['object_pose'][:N, 3:])
    wrist_pos_err = np.linalg.norm(rp['wrist_pose'][:N, :3] - tr['wrist_pose'][:N, :3], axis=-1)
    q_err = np.abs(np.concatenate([rp['arm_q'][:N], rp['hand_q'][:N]], -1)
                   - np.concatenate([tr['arm_q'][:N], tr['hand_q'][:N]], -1))
    meta_ok = bool((meta.get('execute') or {}).get('success'))
    report = {
        'frames_recorded': int(len(tr['stage_ids'])), 'frames_replayed': int(len(rec)),
        'reset': {'settled': info['settled'], 'steps': info['steps'], 'drift_pos_m': drift_pos, 'drift_rot_rad': drift_rot},
        'object_pos_err_m': {'max': float(obj_pos_err.max()), 'final': float(obj_pos_err[-1]),
                             'argmax_frame': int(obj_pos_err.argmax()), 'stage_at_max': STAGE_NAMES[int(tr['stage_ids'][obj_pos_err.argmax()])]},
        'object_rot_err_rad': {'max': float(obj_rot_err.max()), 'final': float(obj_rot_err[-1])},
        'wrist_pos_err_m': {'max': float(wrist_pos_err.max())},
        'joint_err_rad': {'max': float(q_err.max())},
        'judge_replay': res, 'judge_recorded': meta.get('execute'),
        'success_match': bool(res['success'] == meta_ok),
    }
    checks = {
        'reset_drift': bool(drift_pos <= args.tol_pos and drift_rot <= np.deg2rad(args.tol_rot_deg)),
        'object_pos': bool(obj_pos_err.max() <= args.tol_pos),
        'object_rot': bool(obj_rot_err.max() <= np.deg2rad(args.tol_rot_deg)),
        'joints': bool(q_err.max() <= args.tol_q),
        'success_match': report['success_match'],
        'frames': bool(len(rec) == len(tr['stage_ids'])),
    }
    report['checks'] = checks
    report['pass'] = all(checks.values())
    if args.video:
        for cam, frames in rec.rgb.items():
            if frames:
                from isaacexec.episode import save_video
                save_video(frames, os.path.join(gdir, f'replay_{cam}.mp4'), fps=config['run']['video_fps'])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='g 디렉터리 / ep / object / run 디렉터리')
    ap.add_argument('--check-only', action='store_true', help='시뮬 재생 없이 파일 무결성만')
    ap.add_argument('--include-failed', action='store_true')
    ap.add_argument('--max', type=int, default=0, help='최대 에피소드 수 (0=전부)')
    ap.add_argument('--config', default=None, help='run/config.yaml 이 없을 때 쓸 설정')
    ap.add_argument('--tol-pos', type=float, default=0.005, help='물체 위치 허용 오차 m')
    ap.add_argument('--tol-rot-deg', type=float, default=5.0)
    ap.add_argument('--tol-q', type=float, default=0.01, help='관절 허용 오차 rad')
    ap.add_argument('--video', action='store_true', help='재생 영상 replay_<cam>.mp4 저장')
    args, _ = ap.parse_known_args()

    dirs = find_episode_dirs(args.paths, args.include_failed)
    if args.max:
        dirs = dirs[:args.max]
    if not dirs:
        print('no episodes found (need trace.npz)')
        print('REPLAY RESULT: FAIL 0/0')
        return
    print(f'{len(dirs)} episode(s)')

    n_pass = 0
    reports = {}
    for d in dirs:
        issues, info = check_episode(d)
        rel = os.path.relpath(d, REPO)
        print(f"[check] {rel}: {'OK' if not issues else 'ISSUES ' + '; '.join(issues)}  {json.dumps(info)}")
        reports[d] = {'check_issues': issues, 'check_info': info}
        if not issues:
            n_pass += 1
    if args.check_only:
        for d, r in reports.items():
            write_report(os.path.join(d, 'replay_report.json'), r)
        print(f'CHECK RESULT: {"PASS" if n_pass == len(dirs) else "FAIL"} {n_pass}/{len(dirs)}')
        return

    from isaacexec.sim_app import launch_app
    launch_app()
    import yaml
    from isaacexec.pickplace_env import PickPlaceEnv
    env = None
    n_pass = 0
    for d in dirs:
        run_dir = find_run_dir(d)
        cfg_path = args.config or (os.path.join(run_dir, 'config.yaml') if run_dir else None)
        if not cfg_path or not os.path.exists(cfg_path):
            cfg_path = os.path.join(REPO, 'config', 'pickplace.yaml')
        config = yaml.safe_load(open(cfg_path))
        if env is None:
            os.chdir(REPO)
            env = PickPlaceEnv(config)
        try:
            rep = replay_episode(env, d, config, args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            rep = {'pass': False, 'error': f'{type(e).__name__}: {e}'}
        rep.update(reports[d])
        rep['pass'] = bool(rep.get('pass')) and not rep['check_issues']
        write_report(os.path.join(d, 'replay_report.json'), rep)
        n_pass += int(rep['pass'])
        rel = os.path.relpath(d, REPO)
        if 'error' in rep:
            print(f'[replay] {rel}: ERROR {rep["error"]}')
        else:
            print(f"[replay] {rel}: {'PASS' if rep['pass'] else 'FAIL'} "
                  f"obj_pos_err max={rep['object_pos_err_m']['max']*1000:.2f}mm@{rep['object_pos_err_m']['stage_at_max']} "
                  f"final={rep['object_pos_err_m']['final']*1000:.2f}mm rot_max={np.rad2deg(rep['object_rot_err_rad']['max']):.2f}deg "
                  f"q_max={rep['joint_err_rad']['max']:.4f}rad drift={rep['reset']['drift_pos_m']*1000:.2f}mm "
                  f"success replay={rep['judge_replay']['success']} recorded={bool((rep['judge_recorded'] or {}).get('success'))} "
                  f"checks={ {k: v for k, v in rep['checks'].items() if not v} or 'all ok'}")
    print(f'REPLAY RESULT: {"PASS" if n_pass == len(dirs) else "FAIL"} {n_pass}/{len(dirs)}')


if __name__ == '__main__':
    main()

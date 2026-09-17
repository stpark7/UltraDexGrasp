"""에피소드 데이터 검증 — (1) 파일 무결성 검사 + 데이터셋 요약, (2) Isaac 에서 명령을 그대로 재생해 기록과 대조.

  # 무결성만 (numpy 있는 아무 python; Isaac 불필요). 데이터셋 폴더·물체·ep·g 디렉터리 아무거나 여러 개
  /usr/bin/python3 -m tools.replay_episode datasets/raw/<run> --check-only
  # 시뮬 재생 (isaac601)
  conda run -n isaac601 python -m tools.replay_episode datasets/raw/<run>/<object>/ep00/g00 [--video]

에피소드 디렉터리 = {meta.json, episode.npz, videos/<cam>.mp4, videos/<cam>_depth.npz}
(스키마: isaacexec/episode.py SPEC, 설명: datasets/README.md). 데이터셋 폴더에는 학습 데이터만 두므로
검증 산출물(replay_report.json, --video 의 replay_<cam>.mp4)과 계획 원본 plan.npz 는 작업 폴더
{run.out_dir}/{run}/meta/<물체>/ep{N}/g{K}/ 에 모인다 (--report-dir 로 바꿀 수 있다).
plan.npz 를 찾으면 '명령 == 계획' 교차검증을 덤으로 한다.

재생 절차 = driver 의 복구 reset 과 동일: meta.object_pose_world 에 물체를 놓고 정착 → episode.npz 의
명령(left_action / action, 정착 홀드 포함 N 프레임)을 그대로 넣고 → 프레임별 물체 pose·관절·손목 pose 를
기록과 비교, 성공 판정도 재계산해 meta 와 대조. 판정 라인: 'REPLAY RESULT: PASS k/n' (kit 이 exit code 를
삼키므로 이 라인으로 판정).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.episode import (FRAME_CONVENTION, NAN_OK_KEYS, OPTIONAL_KEYS, SPEC, STAGE_NAMES,  # noqa: E402
                               STAGE_SETTLE, VEL_REFERENCE)  # (Isaac 불필요)
from isaacexec.tactile_model import (ST_BOTTOMED, ST_CONTACT, ST_COP_KERNEL, ST_GEOMETRY, ST_OFF_GRID,  # noqa: E402
                                     TaxelLayout, taxel_forces_to_link)

REQUIRED_KEYS = [k for k in SPEC if '<cam>' not in k and k not in OPTIONAL_KEYS]
CAMERA_KEY_PREFIXES = ('camera_pose_', 'camera_intrinsics_', 'camera_resolution_')
Z_RISE_WARN_M = 0.5  # 이보다 높이 튀면 물리 폭발 의심 (pickplace.max_z_rise_success 와 같은 값)
OLD_FRAME_CONVENTION = 'obs_after_action'  # 2026-09-16 이전 기록 (프레임 i = action[i] 실행 '직후')
OLD_VEL_REFERENCE = 'com'  # 2026-09-16 이전 기록 (선속도가 PhysX 원값 = COM 기준)
# wrist(right_hand_link) 원점 ↔ tcp 원점 거리 [m] — 고정조인트 상수 (datasets/README.md §위치)
WRIST_TCP_OFFSET_M = 0.0669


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
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def find_episode_dirs(paths, include_failed=False):
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.exists(os.path.join(p, 'episode.npz')):
            out.append(p)
            continue
        for t in sorted(glob.glob(os.path.join(p, '**', 'episode.npz'), recursive=True)):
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


def frame_convention_of(gdir, meta=None, ep=None):
    """이 데모의 프레임 정렬 규약. episode.npz > 데모 meta.json > run/schema.json 순으로 찾고,
    셋 다 없으면 구 규약(OLD_FRAME_CONVENTION) — 2026-09-16 이전 데이터다."""
    if ep is not None and 'frame_convention' in set(getattr(ep, 'files', ())):
        return str(ep['frame_convention'])
    if meta and meta.get('frame_convention'):
        return str(meta['frame_convention'])
    run_dir = find_run_dir(gdir)
    schema = os.path.join(run_dir, 'schema.json') if run_dir else None
    if schema and os.path.exists(schema):
        try:
            return str(json.load(open(schema)).get('frame_convention') or OLD_FRAME_CONVENTION)
        except (ValueError, OSError):
            pass
    return OLD_FRAME_CONVENTION


def vel_reference_of(gdir, meta=None, ep=None):
    """이 데모 선속도의 기준점. episode.npz > run/schema.json 순으로 찾고, 없으면 구 규약(COM 기준)."""
    if ep is not None and 'vel_reference' in set(getattr(ep, 'files', ())):
        return str(ep['vel_reference'])
    run_dir = find_run_dir(gdir)
    schema = os.path.join(run_dir, 'schema.json') if run_dir else None
    if schema and os.path.exists(schema):
        try:
            return str(json.load(open(schema)).get('vel_reference') or OLD_VEL_REFERENCE)
        except (ValueError, OSError):
            pass
    return OLD_VEL_REFERENCE


def _run_out_dir(run_dir):
    """run/config.yaml 의 run.out_dir (작업 폴더). yaml 모듈 없이도 되게 그 줄만 훑는다."""
    path = os.path.join(run_dir, 'config.yaml')
    if not os.path.exists(path):
        return None
    in_run = False
    for line in open(path):
        if line.strip() and not line[0].isspace() and not line.startswith('#'):
            in_run = line.split(':', 1)[0].strip() == 'run'
        elif in_run:
            m = re.match(r"\s+out_dir:\s*['\"]?([^'\"#\s]+)", line)
            if m:
                return m.group(1)
    return None


def report_dir_for(gdir, report_root=None):
    """검증 산출물(replay_report.json, replay_<cam>.mp4)을 쓸 디렉터리이자 계획 원본 plan.npz 를 찾을 곳.

    데이터셋 폴더에는 학습 데이터만 남기므로, 데이터셋 run 안의 에피소드면 driver 가 전체 진단 meta 와
    plan.npz 를 두는 작업 폴더 {run.out_dir}/{run}/meta/<상대경로>/ 로 보낸다. --report-dir 이 있으면
    그 아래 같은 상대경로. run 을 못 찾거나(작업 폴더·failed/ 를 직접 준 경우) out_dir 을 못 읽으면
    gdir 자신 — 이미 작업 폴더이거나 달리 둘 곳이 없다."""
    run_dir = find_run_dir(gdir)
    if run_dir is None:
        return gdir
    rel = os.path.relpath(gdir, run_dir)
    if report_root:
        return os.path.join(os.path.abspath(report_root), rel)
    out_dir = _run_out_dir(run_dir)
    if not out_dir:
        return gdir
    return os.path.join(REPO, out_dir, os.path.basename(run_dir), 'meta', rel)


def _robot_cfg_of(gdir):
    """에피소드가 속한 run 의 robot_cfg.json (없으면 None)."""
    run_dir = find_run_dir(gdir)
    path = os.path.join(run_dir, 'robot_cfg.json') if run_dir else None
    if not path or not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def video_props(path):
    """(프레임 수, width, height) — ffprobe. 실패 시 None."""
    try:
        out = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                       '-show_entries', 'stream=nb_read_frames,width,height', '-of', 'json', path],
                                      stderr=subprocess.DEVNULL, timeout=120)
        s = json.loads(out.decode())['streams'][0]
        return int(s['nb_read_frames']), int(s['width']), int(s['height'])
    except Exception:
        return None


def video_frame_count(path):
    p = video_props(path)
    return None if p is None else p[0]


def quat_angle(q1, q2):
    """(…,4) wxyz 두 쿼터니언 사이 각(rad)."""
    dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _spec_for(key):
    if key in SPEC:
        return SPEC[key]
    for pre in CAMERA_KEY_PREFIXES:
        if key.startswith(pre):
            return SPEC[pre + '<cam>']
    return None


def check_episode(gdir, plan_dir=None):
    """파일 무결성. 반환 (issues: list[str], info: dict). info['warnings'] 는 실패는 아니지만 봐둘 것.
    plan_dir 은 계획 원본 plan.npz 가 있는 작업 폴더(report_dir_for) — 있으면 '명령 == 계획' 대조까지 한다."""
    issues, warnings, info = [], [], {}
    meta_path = os.path.join(gdir, 'meta.json')
    if not os.path.exists(meta_path):
        return ['meta.json missing'], info
    meta = json.load(open(meta_path))
    info['success'] = bool((meta.get('execute') or {}).get('success'))
    ep_path = os.path.join(gdir, 'episode.npz')
    if not os.path.exists(ep_path):
        return ['episode.npz missing'], info
    ep = np.load(ep_path)
    keys = set(ep.files)
    missing = [k for k in REQUIRED_KEYS if k not in keys]
    if missing:
        issues.append(f'episode.npz missing keys: {missing}')
        return issues, info
    unknown = [k for k in keys if _spec_for(k) is None]
    if unknown:
        issues.append(f'episode.npz keys not in SPEC: {unknown}')
    N = int(ep['stage_id'].shape[0])
    info['num_frames'] = N
    info['frame_convention'] = frame_convention_of(gdir, meta, ep)
    for k in ep.files:
        a = ep[k]
        sp = _spec_for(k)
        if sp is not None and sp[0].startswith('(T') and (a.ndim == 0 or a.shape[0] != N):
            issues.append(f'{k}: length {a.shape} != N={N}')
        if a.dtype.kind == 'f' and k not in NAN_OK_KEYS and not np.isfinite(a).all():
            issues.append(f'{k}: non-finite values')
    for k in ('action', 'state'):
        if ep[k].shape[1:] != (18,):
            issues.append(f'{k}: shape {ep[k].shape} != (N,18)')
    sid = ep['stage_id']
    if sid.min() < 0 or sid.max() > STAGE_SETTLE or np.any(np.diff(sid) < 0):
        issues.append(f'stage_id not monotone in 0..{STAGE_SETTLE}: {np.unique(sid).tolist()}')
    cams = [str(c) for c in ep['camera_names']]
    info['cameras'] = cams
    for cam in cams:
        for pre in CAMERA_KEY_PREFIXES:
            if f'{pre}{cam}' not in keys:
                issues.append(f'{pre}{cam} missing')
    # 계획 구간 길이(정착 홀드 앞) == meta.execute.steps_executed
    n = int(np.sum(sid < STAGE_SETTLE))
    ex = meta.get('execute') or {}
    if ex and ex.get('steps_executed') != n:
        issues.append(f"steps_executed {ex.get('steps_executed')} != plan frames {n}")
    # 명령 == plan.npz (계획 원본을 찾았을 때만 — 데이터셋엔 없고 작업 폴더 meta/ 에 있다)
    plan_name = meta.get('plan_file', 'plan.npz')
    plan_path = next((q for q in (os.path.join(d, plan_name) for d in (gdir, plan_dir) if d)
                      if os.path.exists(q)), None)
    if plan_path:
        pl = np.load(plan_path)
        info['plan_cross_checked'] = True
        if n > len(pl['arm_q']) or not np.allclose(ep['action'][:n, :6], pl['arm_q'][:n]) \
                or not np.allclose(ep['action'][:n, 6:], pl['hand_q'][:n]):
            issues.append('action != plan.npz')
        if not np.array_equal(sid[:n], pl['stage_ids'][:n]):
            issues.append('stage_id != plan.npz')
    # 추종 오차 (정보)
    err = np.abs(ep['state'] - ep['action'])
    info['track_err_arm_max_rad'] = float(err[:, :6].max())
    info['track_err_hand_max_rad'] = float(err[:, 6:].max())
    # 성공 지표 재계산 vs meta
    z = ep['object_pose'][:, 2].astype(np.float64)
    z_rise = float((z - z[0]).max())
    info['max_z_rise_m'] = round(z_rise, 4)
    if z_rise > Z_RISE_WARN_M:
        warnings.append(f'object rose {z_rise:.2f} m (physics blow-up?)')
    ex = meta.get('execute') or {}
    if ex:
        if abs(z_rise - float(ex.get('max_z_rise', z_rise))) > 1e-4:
            issues.append(f"max_z_rise episode {z_rise:.4f} != meta {ex.get('max_z_rise')}")
        if not np.allclose(ep['object_pose'][-1], np.array(ex.get('final_object_pose', ep['object_pose'][-1])), atol=1e-5):
            issues.append('final_object_pose != episode last frame')
        if ex.get('num_frames') not in (None, N):
            issues.append(f"meta num_frames {ex.get('num_frames')} != N={N}")
    files = meta.get('files') or {}
    for name in files:
        if not os.path.exists(os.path.join(gdir, name)):
            issues.append(f'listed file missing: {name}')
    # 영상: videos/<cam>.mp4 프레임 수·해상도
    for cam in cams:
        mp4 = os.path.join(gdir, 'videos', f'{cam}.mp4')
        if not os.path.exists(mp4):
            if f'rgb:{cam}' in files.values():
                issues.append(f'videos/{cam}.mp4 missing')
            continue
        props = video_props(mp4)
        info[f'video_frames:{cam}'] = None if props is None else props[0]
        if props is None:
            issues.append(f'videos/{cam}.mp4: ffprobe failed')
            continue
        nf, w, h = props
        if nf != N:
            issues.append(f'videos/{cam}.mp4: {nf} frames != N={N}')
        wh = tuple(int(v) for v in ep[f'camera_resolution_{cam}'])
        if (w, h) != wh:
            issues.append(f'videos/{cam}.mp4: {w}x{h} != camera_resolution {wh}')
    # depth: videos/<cam>_depth.npz
    for cam in cams:
        dpath = os.path.join(gdir, 'videos', f'{cam}_depth.npz')
        if not os.path.exists(dpath):
            if f'depth:{cam}' in files.values():
                issues.append(f'videos/{cam}_depth.npz missing')
            continue
        dz = np.load(dpath)
        if 'depth' not in dz.files:
            issues.append(f'videos/{cam}_depth.npz: no "depth" key')
            continue
        d = dz['depth']
        wh = tuple(int(v) for v in ep[f'camera_resolution_{cam}'])
        if d.ndim != 3 or d.shape[0] != N or (d.shape[2], d.shape[1]) != wh:
            issues.append(f'videos/{cam}_depth.npz: shape {d.shape} vs N={N}, resolution={wh}')
        if d.dtype != np.uint16:
            issues.append(f'videos/{cam}_depth.npz: dtype {d.dtype} != uint16')
        valid = float((d > 0).mean())
        info[f'depth_valid_frac:{cam}'] = round(valid, 4)
        if valid < 0.5:
            warnings.append(f'{cam} depth only {valid:.0%} valid pixels')
    # 속도 기준점 검증: wrist 와 tcp 는 고정조인트로 붙은 한 강체라, 두 '원점'의 속도는
    # v_wrist - v_tcp = w x (p_wrist - p_tcp) 를 정확히 만족해야 한다. 잔차를 |w| 로 나누면
    # "속도가 실제로 어느 점에서 측정됐는지"의 어긋남이 미터로 나온다 — COM 기준(구 데이터)이면 23 mm 쯤 나온다.
    info['vel_reference'] = vel_reference_of(gdir, meta, ep)
    if {'wrist_vel', 'tcp_vel', 'wrist_pose', 'tcp_pose'} <= keys:
        w = ep['wrist_vel'][:, 3:].astype(np.float64)
        dv = (ep['wrist_vel'][:, :3] - ep['tcp_vel'][:, :3]).astype(np.float64)
        dp = (ep['wrist_pose'][:, :3] - ep['tcp_pose'][:, :3]).astype(np.float64)
        wn = np.linalg.norm(w, axis=1)
        spin = wn > 0.5  # 회전이 있어야 기준점 차이가 드러난다
        if spin.any():
            err_m = np.linalg.norm(dv[spin] - np.cross(w[spin], dp[spin]), axis=1) / wn[spin]
            info['vel_ref_offset_err_mm'] = round(float(err_m.max()) * 1000, 3)
            info['wrist_tcp_dist_mm'] = round(float(np.linalg.norm(dp, axis=1).mean()) * 1000, 3)
            if info['vel_reference'] == VEL_REFERENCE and err_m.max() > 2e-3:
                issues.append(f"wrist/tcp 선속도가 강체 관계에서 {info['vel_ref_offset_err_mm']} mm 벗어남 "
                              f"(vel_reference={VEL_REFERENCE} 인데 링크 원점 기준이 아님)")
            if abs(info['wrist_tcp_dist_mm'] - WRIST_TCP_OFFSET_M * 1000) > 1.0:
                warnings.append(f"wrist-tcp 거리 {info['wrist_tcp_dist_mm']} mm != {WRIST_TCP_OFFSET_M * 1000} mm")
    # 힘 신호 sanity (정보): 파지 구간 손끝 접촉력 최대, 손목 힘 최대
    if 'fingertip_force' in keys:
        f = np.linalg.norm(ep['fingertip_force'], axis=-1)  # (N,5)
        grasp = (sid >= 2) & (sid <= 5)
        info['fingertip_force_max_N_during_grasp'] = [round(float(v), 3) for v in f[grasp].max(axis=0)] if grasp.any() else None
    if 'tactile_force' in keys:
        check_tactile(gdir, ep, sid, issues, warnings, info)
    if 'wrist_wrench' in keys:
        wf = np.linalg.norm(ep['wrist_wrench'][:, :3], axis=-1)
        info['wrist_force_max_N'] = round(float(wf.max()), 3)
        # 자중 확인은 정착 홀드(stage 8, 물체를 놓고 팔이 멈춰 있음)에서만 — 이동 중엔 관성 때문에
        # |f| 가 자중보다 작아지는 게 정상이라 전체 최소값으로는 판정할 수 없다.
        rest = wf[sid == STAGE_SETTLE]
        if rest.size:
            info['wrist_force_rest_N'] = round(float(np.median(rest)), 3)
            rc = _robot_cfg_of(gdir)
            arm = (rc or {}).get('right_arm') or {}
            m_hand = arm.get('hand_mass_kg')
            if m_hand is not None:  # 중력 메타를 기록한 run 만 검사 (옛 run 은 조용히 skip)
                expect = float(m_hand) * 9.81
                rest_med = float(np.median(rest))
                if arm.get('gravity') and abs(rest_med - expect) > 0.1 * expect:
                    warnings.append(f'gravity on: 정착 구간 손목 힘 {rest_med:.2f} N != 손 자중 {expect:.2f} N')
                elif not arm.get('gravity') and rest_med > 1.0:
                    warnings.append(f'gravity off: 정착 구간 손목 힘 {rest_med:.2f} N > 1 N')
    info['warnings'] = warnings
    return issues, info


def _tactile_layout_of(gdir):
    """run/assets/tactile/*.npz (driver 가 복사) → TaxelLayout, 없으면 None."""
    run_dir = find_run_dir(gdir)
    if not run_dir:
        return None
    cands = sorted(glob.glob(os.path.join(run_dir, 'assets', 'tactile', '*.npz')))
    if not cands:
        return None
    finger_names = None
    return TaxelLayout.load(cands[0], finger_names or [str(s) for s in np.load(cands[0])['finger_order']])


def check_tactile(gdir, ep, sid, issues, warnings, info):
    """손끝 힘/촉각 채널 일관성 (데이터만으로 검사 가능한 항등식들).

    - 합력 항등: 링크 프레임에서 Σ_i f_i == fingertip_force (float32 오차 이내), 접촉 프레임 전부
    - 무접촉(status&1 == 0) 이면 촉각 전부 0, CoP NaN, |fingertip_force| < f_min
    - 접촉이면 CoP 유한
    - 통계: 접촉/기하/커널/off_grid/bottomed 비율, approach 단계 최대 |F| (닿을 게 없어야 함 → 경고),
      PhysX 법선 채널이 있으면 |F|/|F_physx| 와 방향 cos (마찰이 포함되므로 비율 ≥ 1 근처, cos > 0.5 기대)
    """
    F = ep['fingertip_force'].astype(np.float64)            # (N,5,3) link
    tac = ep['tactile_force'].astype(np.float64)            # (N,5,120,3)
    st = ep['tactile_status'].astype(int)                   # (N,5)
    cop = ep['fingertip_cop'].astype(np.float64)
    N, nf = st.shape
    contact = (st & ST_CONTACT) > 0
    rc = _robot_cfg_of(gdir) or {}
    tcfg = (rc.get('tactile') or {})
    f_min = float((tcfg.get('model') or {}).get('f_min', 0.2))
    fn = np.linalg.norm(F, axis=-1)
    layout = None
    try:
        layout = _tactile_layout_of(gdir)
    except Exception as e:  # 레이아웃이 깨졌으면 항등 검사만 건너뛰고 알린다
        warnings.append(f'tactile layout unreadable: {e}')
    if layout is None:
        warnings.append('tactile layout npz not found under run/assets/tactile — Σ 항등 검사 생략')
    else:
        names = [str(s) for s in ep['finger_names']]
        if layout.finger_names != names:
            order = [layout.finger_names.index(n) for n in names]
            layout = TaxelLayout(layout.pos[order], layout.normal[order], layout.tan1[order], layout.tan2[order],
                                 layout.area[order], names, [layout.link_names[i] for i in order], layout.sha1)
        # Σ_i (t_n n_i + t_1 t1_i + t_2 t2_i) 를 프레임·손가락 전체에 대해 한 번에
        back = (tac[..., 0:1] * layout.normal[None] + tac[..., 1:2] * layout.tan1[None]
                + tac[..., 2:3] * layout.tan2[None]).sum(axis=2)                       # (N,5,3)
        err = np.linalg.norm(back - F, axis=-1)
        tol = 2e-3 + 2e-3 * fn                                                        # float32 저장 오차 여유
        # 항등은 접촉 프레임에서만 성립한다 — |F| < f_min 이면 촉각은 설계상 0 이고 fingertip_force 는 원값을 그대로 둔다
        bad = (err > tol) & contact
        info['tactile_sum_err_max_N'] = round(float(err[contact].max()), 5) if contact.any() else 0.0
        if bad.any():
            i, j = np.argwhere(bad)[0]
            issues.append(f'tactile Σ ≠ fingertip_force: {int(bad.sum())} (frame,finger) 초과, 예 frame {i} {names[j]} '
                          f'err {err[i, j]:.4f} N (|F| {fn[i, j]:.3f})')
    # 무접촉 ↔ 0/NaN, 접촉 ↔ CoP 유한
    tac_abs = np.abs(tac).sum(axis=(2, 3))                                            # (N,5)
    nc = ~contact
    if (tac_abs[nc] > 0).any():
        issues.append(f'tactile nonzero without contact bit: {int((tac_abs[nc] > 0).sum())}')
    if (fn[nc] >= f_min).any():
        issues.append(f'|fingertip_force| ≥ f_min({f_min}) but contact bit unset: {int((fn[nc] >= f_min).sum())}')
    if (fn[contact] < f_min).any():
        issues.append(f'contact bit set but |fingertip_force| < f_min: {int((fn[contact] < f_min).sum())}')
    if not np.isfinite(cop[contact]).all():
        issues.append('fingertip_cop non-finite on contact frames')
    if np.isfinite(cop[nc]).any():
        issues.append('fingertip_cop finite on no-contact frames (expected NaN)')
    if (tac_abs[contact] == 0).any():
        issues.append(f'contact frames with all-zero tactile: {int((tac_abs[contact] == 0).sum())}')
    n_c = int(contact.sum())
    info['tactile_contact_frames_frac'] = round(n_c / max(N * nf, 1), 4)
    if n_c:
        stc = st[contact]
        info['tactile_status_frac'] = {
            'geometry': round(float(((stc & ST_GEOMETRY) > 0).mean()), 3),
            'cop_kernel': round(float(((stc & ST_COP_KERNEL) > 0).mean()), 3),
            'bottomed': round(float(((stc & ST_BOTTOMED) > 0).mean()), 3),
            'off_grid': round(float(((stc & ST_OFF_GRID) > 0).mean()), 3)}
        act = (np.abs(tac[contact]).sum(axis=-1) > 0).sum(axis=-1)                   # 접촉당 활성 taxel 수
        info['tactile_active_taxels_median'] = int(np.median(act))
    grasp = (sid >= 2) & (sid <= 5)
    if grasp.any():
        info['fingertip_contact_frac_during_grasp'] = [round(float(v), 3) for v in contact[grasp].mean(axis=0)]
    approach = sid == 0
    if approach.any():
        fa = float(fn[approach].max())
        info['fingertip_force_max_N_approach'] = round(fa, 3)
        if fa > 2.0:
            warnings.append(f'approach 단계 손끝 힘 {fa:.2f} N (닿을 것이 없어야 함 — 물체/테이블 조기 접촉?)')
    if 'fingertip_physx_normal_force' in set(ep.files) and 'fingertip_pose' in set(ep.files):
        from isaacexec.tactile_model import quat_wxyz_to_mat
        Fp = ep['fingertip_physx_normal_force'].astype(np.float64)                   # world, 환경→손끝, 법선만
        fpn = np.linalg.norm(Fp, axis=-1)
        m = (fpn > 2.0) & contact
        if m.any():
            q = ep['fingertip_pose'][..., 3:].astype(np.float64)
            Fw = np.zeros_like(F)
            for i, j in np.argwhere(m):
                Fw[i, j] = quat_wxyz_to_mat(q[i, j]) @ F[i, j]
            cos = np.sum(Fw[m] * (-Fp[m]), axis=-1) / (fn[m] * fpn[m])
            ratio = fn[m] / fpn[m]
            info['fingertip_vs_physx_normal'] = {'frames': int(m.sum()), 'cos_median': round(float(np.median(cos)), 3),
                                                 'ratio_median': round(float(np.median(ratio)), 3),
                                                 'ratio_p10': round(float(np.percentile(ratio, 10)), 3)}
            if np.median(cos) < 0.5:
                warnings.append(f'fingertip_force 방향이 PhysX 법선과 어긋남 (cos 중앙값 {np.median(cos):.2f})')


def print_summary(reports):
    """--check-only 요약: 물체별 에피소드/프레임, 카메라 커버리지, 경고·실패 목록."""
    per_obj = OrderedDict()
    cam_cov = {}
    total_frames = 0
    hz = 20.0
    for d, r in reports.items():
        meta = json.load(open(os.path.join(d, 'meta.json'))) if os.path.exists(os.path.join(d, 'meta.json')) else {}
        code = meta.get('object') or os.path.basename(os.path.dirname(os.path.dirname(d)))
        info = r['check_info']
        n = int(info.get('num_frames') or 0)
        o = per_obj.setdefault(code, {'episodes': 0, 'frames': 0, 'issues': 0, 'warnings': 0})
        o['episodes'] += 1
        o['frames'] += n
        o['issues'] += int(bool(r['check_issues']))
        o['warnings'] += int(bool(info.get('warnings')))
        total_frames += n
        for cam in info.get('cameras') or []:
            cam_cov[cam] = cam_cov.get(cam, 0) + 1
    print('\n=== dataset summary ===')
    print(f'{"object":<60} {"episodes":>8} {"frames":>8} {"issues":>7} {"warn":>5}')
    for code, o in per_obj.items():
        print(f'{code[:60]:<60} {o["episodes"]:>8} {o["frames"]:>8} {o["issues"]:>7} {o["warnings"]:>5}')
    n_ep = sum(o['episodes'] for o in per_obj.values())
    print(f'total: {len(per_obj)} objects, {n_ep} episodes, {total_frames} frames (~{total_frames / hz / 60:.1f} min @ {hz:g} Hz)')
    print('cameras: ' + (', '.join(f'{c} ({k}/{n_ep})' for c, k in sorted(cam_cov.items())) or 'none'))
    bad = [(d, r) for d, r in reports.items() if r['check_issues']]
    warn = [(d, r) for d, r in reports.items() if r['check_info'].get('warnings')]
    if warn:
        print(f'warnings ({len(warn)}):')
        for d, r in warn:
            print(f'  {os.path.relpath(d, REPO)}: ' + '; '.join(r['check_info']['warnings']))
    if bad:
        print(f'FAILED ({len(bad)}):')
        for d, r in bad:
            print(f'  {os.path.relpath(d, REPO)}: ' + '; '.join(r['check_issues']))


# ---------------- 시뮬 재생 ----------------

def replay_episode(env, gdir, config, args, out_dir=None):
    from isaacexec.episode import execute_plan, judge
    meta = json.load(open(os.path.join(gdir, 'meta.json')))
    ep = np.load(os.path.join(gdir, 'episode.npz'))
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

    action = ep['action'].astype(np.float64)
    rec, ex = execute_plan(env, ep['left_action'][0].astype(np.float64), action[:, :6], action[:, 6:], ep['stage_id'],
                           record_cfg=config.get('record'), hold_steps=0, check_moved=False)
    res = judge(ex, meta['place_xy'], config['pickplace'])
    rp = rec.arrays()
    # 구 규약 기록은 재생본보다 한 프레임 앞선다(기록 i = action[i] '직후' = 재생 i+1 의 '직전' 관측)
    conv = frame_convention_of(gdir, meta, ep)
    off = 0 if conv == FRAME_CONVENTION else 1
    N = min(len(rec) - off, len(ep['stage_id']))

    def rpv(key):  # 재생본의 대응 프레임 구간
        return rp[key][off:off + N]

    obj_pos_err = np.linalg.norm(rpv('object_pose')[:, :3] - ep['object_pose'][:N, :3], axis=-1)
    obj_rot_err = quat_angle(rpv('object_pose')[:, 3:], ep['object_pose'][:N, 3:])
    wrist_pos_err = np.linalg.norm(rpv('wrist_pose')[:, :3] - ep['wrist_pose'][:N, :3], axis=-1)
    q_err = np.abs(rpv('state') - ep['state'][:N])
    meta_ok = bool((meta.get('execute') or {}).get('success'))
    report = {
        'frames_recorded': int(len(ep['stage_id'])), 'frames_replayed': int(len(rec)),
        'frame_convention': conv, 'compare_offset': int(off), 'frames_compared': int(N),
        'reset': {'settled': info['settled'], 'steps': info['steps'], 'drift_pos_m': drift_pos, 'drift_rot_rad': drift_rot},
        'object_pos_err_m': {'max': float(obj_pos_err.max()), 'final': float(obj_pos_err[-1]),
                             'argmax_frame': int(obj_pos_err.argmax()), 'stage_at_max': STAGE_NAMES[int(ep['stage_id'][obj_pos_err.argmax()])]},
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
        # 재생본은 기록의 명령 N 개를 그대로 넣으므로 종단 관측 1행만큼 길다(len(rec) = N + 1).
        # 구 규약 기록은 offset 1 로 맞추므로 어느 쪽이든 '기록 전 프레임이 대조됐는가' 가 기준
        'frames': bool(N == len(ep['stage_id'])),
    }
    report['checks'] = checks
    report['pass'] = all(checks.values())
    if args.video:
        for cam, frames in rec.rgb.items():
            if frames:
                from isaacexec.episode import save_video
                path = os.path.join(out_dir or gdir, f'replay_{cam}.mp4')
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                save_video(frames, path, fps=config['run']['video_fps'])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='에피소드(g) / ep / 물체 / 데이터셋(run) 디렉터리')
    ap.add_argument('--check-only', action='store_true', help='시뮬 재생 없이 파일 무결성만 + 요약')
    ap.add_argument('--include-failed', action='store_true', help='경로 아래 failed/ 도 포함 (작업 폴더를 줄 때)')
    ap.add_argument('--max', type=int, default=0, help='최대 에피소드 수 (0=전부)')
    ap.add_argument('--config', default=None, help='run/config.yaml 이 없을 때 쓸 설정')
    ap.add_argument('--tol-pos', type=float, default=0.005, help='물체 위치 허용 오차 m')
    ap.add_argument('--tol-rot-deg', type=float, default=5.0)
    ap.add_argument('--tol-q', type=float, default=0.01, help='관절 허용 오차 rad')
    ap.add_argument('--video', action='store_true', help='재생 영상 replay_<cam>.mp4 저장 (리포트와 같은 폴더)')
    ap.add_argument('--report-dir', default=None,
                    help='검증 산출물 루트. 기본 = 작업 폴더 {run.out_dir}/{run}/meta/ (데이터셋엔 쓰지 않는다)')
    args, _ = ap.parse_known_args()

    dirs = find_episode_dirs(args.paths, args.include_failed)
    if args.max:
        dirs = dirs[:args.max]
    if not dirs:
        print('no episodes found (need episode.npz)')
        print('REPLAY RESULT: FAIL 0/0')
        return
    print(f'{len(dirs)} episode(s)')

    n_pass = 0
    reports = OrderedDict()
    report_dirs = {d: report_dir_for(d, args.report_dir) for d in dirs}
    for d in dirs:
        issues, info = check_episode(d, report_dirs[d])
        rel = os.path.relpath(d, REPO)
        print(f"[check] {rel}: {'OK' if not issues else 'ISSUES ' + '; '.join(issues)}  {json.dumps(info)}")
        reports[d] = {'check_issues': issues, 'check_info': info}
        if not issues:
            n_pass += 1
    if args.check_only:
        for d, r in reports.items():
            write_report(os.path.join(report_dirs[d], 'replay_report.json'), r)
        print_summary(reports)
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
            rep = replay_episode(env, d, config, args, out_dir=report_dirs[d])
        except Exception as e:
            import traceback
            traceback.print_exc()
            rep = {'pass': False, 'error': f'{type(e).__name__}: {e}'}
        rep.update(reports[d])
        rep['pass'] = bool(rep.get('pass')) and not rep['check_issues']
        write_report(os.path.join(report_dirs[d], 'replay_report.json'), rep)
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

"""Pick-and-place 데이터 생성 드라이버.

두 워커(isaac601 executor, bodex planner)를 서브프로세스로 띄우고 파일 RPC로
에피소드 루프를 돌린다. 한 에피소드(=씬 1개)마다 플래너가 서로 다른 파지를 최대
planner.num_plans개 계획하고, 드라이버는 그것을 **전부** 실행해 각각 하나의 데모로
저장한다(파지·궤적 다양성이 목적). 모든 파지는 실행 전에 물체를 계획 당시
자세로 되돌린다(executor reset) — 앞선 실행이 물체를 place 위치로 옮겨놨기 때문이고,
첫 파지도 같은 절차를 거쳐야 replay 검증이 비트 단위로 재현된다.
오브젝트당 최대 episodes_per_object 에피소드, 성공 데모 successes_per_object개
달성 시 다음 오브젝트로.

실행: python3 driver.py                       (아무 env — stdlib + yaml/numpy 불요)
      python3 driver.py --object-set batch2   (config의 objects.codes_batch2 실행)
      python3 driver.py --objects core_can_10c9...   (부분 실행)
산출: 작업 폴더  {run.out_dir}/{run_name}/ {rpc/, exec_worker.log, plan_worker.log, summary.json}
                  {run.out_dir}/{run_name}/meta/{object}/ep{N}/[g{K}/]{meta.json, plan.npz}
                                              (전체 진단 메타: spawn/reset/플래너 통계 + 계획 원본)
                  {run.out_dir}/{run_name}/failed/{object}/ep{N}/[g{K}/]         (실패 산출물 전체)
      데이터셋   {run.dataset_dir}/{run_name}/{object}/ep{N}/g{K}/
                      {meta.json, episode.npz, videos/<cam>.mp4, videos/<cam>_depth.npz}
                  {run.dataset_dir}/{run_name}/{config.yaml, robot_cfg.json, schema.json,
                                                episodes.csv, assets/<object>/...}
run.dataset_dir 이 없으면 데이터셋도 작업 폴더에 같이 쓴다. 데이터셋 폴더에는 성공한 데모만 남고
(실패는 실행 중 failed/ 로 옮겨짐), 데모 meta.json 은 학습·재생에 필요한 최소 키만 담는다(dataset_meta 참조).
계획 원본 plan.npz 는 명령이 episode.npz action 과 완전히 겹쳐 데이터셋에 남기지 않는다(거기서만 나오는
파지 키프레임은 meta.grasp_keyframes 로 옮긴다). 수율(실패 포함)은 작업 폴더 summary.json 에만 있다.
데이터 스키마는 datasets/README.md, 검증은 tools/replay_episode.py.
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))


def load_config(path):
    try:
        import yaml
        return yaml.safe_load(open(path))
    except ImportError:
        # yaml 없는 인터프리터 대비: bodex env로 json 덤프
        out = subprocess.check_output(
            ['conda', 'run', '-n', 'bodex', 'python', '-c',
             f"import yaml,json;print(json.dumps(yaml.safe_load(open('{path}'))))"])
        return json.loads(out)


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Worker:
    def __init__(self, name, cmd, run_dir, ready_file, log_path):
        self.name = name
        self.run_dir = run_dir
        self.prefix = name  # 'exec' | 'plan'
        self.seq = 0
        self.log = open(log_path, 'w')
        self.proc = subprocess.Popen(cmd, cwd=REPO, stdout=self.log, stderr=subprocess.STDOUT)
        self.ready_file = ready_file

    def wait_ready(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if os.path.exists(self.ready_file):
                return True
            if self.proc.poll() is not None:
                raise RuntimeError(f'{self.name} worker died during startup (see log)')
            time.sleep(1.0)
        raise RuntimeError(f'{self.name} worker not ready after {timeout}s')

    def call(self, cmd_obj, timeout=600):
        cmd_path = os.path.join(self.run_dir, f'{self.prefix}_cmd_{self.seq:04d}.json')
        res_path = os.path.join(self.run_dir, f'{self.prefix}_res_{self.seq:04d}.json')
        write_json_atomic(cmd_path, cmd_obj)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if os.path.exists(res_path):
                self.seq += 1
                return json.load(open(res_path))
            if self.proc.poll() is not None:
                raise RuntimeError(f'{self.name} worker died (see log)')
            time.sleep(0.3)
        raise RuntimeError(f'{self.name} call timeout: {cmd_obj.get("op")}')

    def shutdown(self):
        try:
            if self.proc.poll() is None:
                self.call({'op': 'shutdown'}, timeout=60)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        self.log.close()


def quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2]


def dataset_meta(gmeta):
    """데이터셋 g*/meta.json 에 남길 최소 키 — 학습(언어 라벨·파일 목록·프레임 수)과 재생 검증(씬 정의·판정)용.
    시작 자세는 episode.npz 0프레임, T_world_base 는 robot_cfg.json 에 이미 있고, spawn/reset/플래너 통계·감쇠
    같은 진단·상수 값은 작업 폴더 meta/ 의 전체 meta 에만 둔다. plan.npz 는 데이터셋에 남기지 않으므로
    (명령 = episode.npz action) 거기서만 나오는 파지 키프레임은 grasp_keyframes 로 옮긴다."""
    ex = gmeta.get('execute') or {}
    phys = gmeta.get('object_physics') or {}
    return {
        'object': gmeta['object'], 'episode': gmeta['episode'], 'grasp': gmeta['grasp'],
        'language': gmeta['language'],
        'num_frames': ex.get('num_frames'),
        'files': dict(gmeta.get('files') or {}),
        'object_asset': gmeta['object_asset'], 'scale': gmeta['scale'],
        'collision_approximation': gmeta['collision_approximation'],
        # com_mesh_origin: 선속도를 COM 기준으로 되돌릴 때 필요 (datasets/README.md §속도)
        'object_physics': {k: phys[k] for k in ('mass', 'static_friction', 'dynamic_friction',
                                                'com_mesh_origin') if k in phys},
        'object_pose_world': gmeta['object_pose_world'], 'place_xy': gmeta['place_xy'],
        'grasp_keyframes': (gmeta.get('plan') or {}).get('keyframes'),
        'execute': {k: ex[k] for k in ('success', 'lifted', 'placed', 'max_z_rise', 'place_err_xy', 'steps_executed')
                    if k in ex},
    }


def finalize_dir(src_dir, failed_dir, diag_dir, meta, keep, keep_meta=None, diag_files=()):
    """전체 meta 는 작업 폴더 diag_dir/meta.json 에 항상 기록(진단용). keep=True 면 산출물을 데이터셋에 남기고
    keep_meta 가 있으면 그것만 src_dir/meta.json 으로 쓴다(None 이면 데이터셋에 meta.json 을 쓰지 않는다 — 씬 디렉터리).
    diag_files 는 데이터셋에 남기지 않을 파일 이름 — keep=True 일 때 diag_dir 로 옮긴다.
    keep=False 면 산출물을 통째로 failed/ 아래로 옮기고 거기에도 전체 meta 를 쓴다.

    성공한 것만 {run}/{object}/... 아래 남는다. 디렉터리 자체를 rename 하지 않고 내용물을
    옮기는 이유: 실패한 파지가 먼저 failed/{object}/ep{N}/g{K}/ 를 만들어 둔 상태에서
    에피소드 전체를 rename 하면 "디렉터리가 비어있지 않음"으로 깨진다.
    """
    os.makedirs(diag_dir, exist_ok=True)
    write_json_atomic(os.path.join(diag_dir, 'meta.json'), meta)
    if keep:
        for name in diag_files:
            src = os.path.join(src_dir, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(diag_dir, name))
        if keep_meta is not None:
            write_json_atomic(os.path.join(src_dir, 'meta.json'), keep_meta)
        return src_dir
    os.makedirs(failed_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        dst = os.path.join(failed_dir, name)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.move(os.path.join(src_dir, name), dst)
    shutil.rmtree(src_dir, ignore_errors=True)
    write_json_atomic(os.path.join(failed_dir, 'meta.json'), meta)
    return failed_dir


def write_episode_index(data_dir):
    """데이터셋 폴더의 성공 에피소드 목록 episodes.csv 재작성 (stdlib csv). 열 순서는 datasets/README.md 참조."""
    import csv
    rows = []
    for meta_path in sorted(glob.glob(os.path.join(data_dir, '*', 'ep*', 'g*', 'meta.json'))):
        try:
            m = json.load(open(meta_path))
        except (OSError, ValueError):
            continue
        g_dir = os.path.dirname(meta_path)
        ex = m.get('execute') or {}
        if not ex.get('success'):
            continue
        cams = sorted(v.split(':', 1)[1] for v in (m.get('files') or {}).values() if v.startswith('rgb:'))
        rows.append({
            'episode_id': f"{m['object']}__ep{m['episode']:02d}_g{m['grasp']:02d}",
            'path': os.path.relpath(g_dir, data_dir),
            'object_code': m['object'],
            'object_name': (m.get('language') or {}).get('object_name', ''),
            'task': (m.get('language') or {}).get('task', ''),
            'num_frames': m.get('num_frames', ex.get('num_frames', '')),   # 구 형식은 execute 안에
            'scale': m.get('scale', ''),
            'max_z_rise': round(ex['max_z_rise'], 4) if 'max_z_rise' in ex else '',
            'place_err_xy': round(ex['place_err_xy'], 4) if 'place_err_xy' in ex else '',
            'cameras': ' '.join(cams),
        })
    fields = ['episode_id', 'path', 'object_code', 'object_name', 'task', 'num_frames', 'scale',
              'max_z_rise', 'place_err_xy', 'cameras']
    tmp = os.path.join(data_dir, 'episodes.csv.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(data_dir, 'episodes.csv'))
    return len(rows)


def pose_drift(a, b):
    """두 pose(7, wxyz) 사이의 (위치 m, 회전 rad) 차이."""
    if not a or not b:
        return None
    dp = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3])))
    dot = min(1.0, abs(sum(x * y for x, y in zip(a[3:7], b[3:7]))))
    return [round(dp, 6), round(2 * math.acos(dot), 6)]


def resolve_object_dir(config, code):
    """objects.root → objects.extra_roots 순서로 <root>/<code>/mesh/simplified.obj 를 찾는다."""
    roots = [config['objects']['root']] + list(config['objects'].get('extra_roots') or [])
    for root in roots:
        d = os.path.join(REPO, root, code)
        if os.path.exists(os.path.join(d, 'mesh', 'simplified.obj')):
            return d
    raise FileNotFoundError(f'object {code!r} not found under {roots} '
                            f'(need <root>/{code}/mesh/simplified.obj — see docs/adding_objects.md)')


_CODE_PREFIXES = ('core', 'sem', 'ddg', 'mujoco', 'ycb', 'bigbird', 'kit')


def object_name_from_code(code, config):
    """언어 라벨용 물체 이름. objects.labels_by_code 우선, 없으면 코드에서 휴리스틱 생성:
    데이터셋 접두 토큰·해시(16자 이상 hex)·숫자 토큰 제거, CamelCase 분리, 소문자."""
    labels = (config['objects'].get('labels_by_code') or {})
    if code in labels:
        return str(labels[code])
    import re
    words = []
    for tok in code.split('_'):
        if not tok or (tok.lower() in _CODE_PREFIXES and not words):
            continue
        if tok.isdigit() or (len(tok) >= 16 and re.fullmatch(r'[0-9a-f]+', tok)):
            continue
        words += re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+', tok)
    return ' '.join(w.lower() for w in words) or code


def language_label(code, config):
    name = object_name_from_code(code, config)
    template = (config.get('record') or {}).get('task_template') or 'Pick up the {object} and place it at the target location.'
    return {'object_name': name, 'task': template.format(object=name)}


def copy_object_asset(obj_dir, dst_dir):
    """run/assets/<code>/ 에 mesh/simplified.obj(+mtl/텍스처)와 info/*.json 을 1회 복사. 반환: 복사된 상대경로 목록."""
    if os.path.exists(os.path.join(dst_dir, 'mesh', 'simplified.obj')):
        return None
    copied = []
    for sub, pattern in (('mesh', ('simplified.obj', 'material.mtl', 'material_0.png')), ('info', None)):
        src_sub = os.path.join(obj_dir, sub)
        if not os.path.isdir(src_sub):
            continue
        os.makedirs(os.path.join(dst_dir, sub), exist_ok=True)
        for name in sorted(os.listdir(src_sub)):
            if pattern is None and not name.endswith('.json'):
                continue
            if pattern is not None and name not in pattern:
                continue
            shutil.copy2(os.path.join(src_sub, name), os.path.join(dst_dir, sub, name))
            copied.append(f'{sub}/{name}')
    return copied


def copy_tactile_layout(config, data_dir):
    """tactile.enable 이면 taxel 레이아웃(npz + 같은 이름의 사이드카 json/png)을 run/assets/tactile/ 로 복사.
    episode.npz 의 tactile_force (T,5,120,3) 를 해석하려면 이 파일이 필요하다(taxel 위치/프레임)."""
    tcfg = config.get('tactile') or {}
    layout = tcfg.get('layout')
    if not tcfg.get('enable', True) or not layout:
        return []
    src = os.path.join(REPO, layout)
    if not os.path.exists(src):
        raise FileNotFoundError(f'tactile.layout not found: {src}')
    dst_dir = os.path.join(data_dir, 'assets', 'tactile')
    os.makedirs(dst_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    copied = []
    for name in sorted(os.listdir(os.path.dirname(src))):
        if name.startswith(stem) and name.endswith(('.npz', '.json', '.png')):
            shutil.copy2(os.path.join(os.path.dirname(src), name), os.path.join(dst_dir, name))
            copied.append(name)
    return copied


def choose_scale_and_pose(obj_dir, preferred_scale, rng, fixed_scale=None):
    """scale 과 안정 자세(tabletop_pose) 선택. fixed_scale(objects.scale_by_code) 이 있으면 클램핑 없이
    그 값을 쓰고 자세는 index 0 (import_object 가 저작 자세를 0번에 둔다). 요(yaw)는 항상 랜덤."""
    poses = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))
    scales = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_scale.json')))
    if fixed_scale is not None:
        scale, pose_idx, pose = float(fixed_scale), 0, poses[0]
    else:
        candidates = []
        for i, (pose, (lo, hi)) in enumerate(zip(poses, scales)):
            s = min(max(preferred_scale, lo), hi)
            candidates.append((abs(s - preferred_scale), s, i, pose))
        candidates.sort(key=lambda c: c[0])
        _, scale, pose_idx, pose = candidates[0]
    yaw = rng.uniform(-math.pi, math.pi)
    qz = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    quat = quat_mul_wxyz(qz, pose[3:])
    return scale, pose_idx, pose[2] * scale, quat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/pickplace.yaml')
    parser.add_argument('--run-name', default=time.strftime('run_%m%d_%H%M'))
    parser.add_argument('--objects', nargs='*', default=None)
    parser.add_argument('--object-set', default='batch1',
                        help="config objects.codes_<name> 중 실행할 배치 (기본 batch1)")
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    config = load_config(args.config)
    rng = random.Random(args.seed)
    codes = args.objects if args.objects else config['objects'][f'codes_{args.object_set}']
    obj_dirs = {code: resolve_object_dir(config, code) for code in codes}  # 실행 전에 전부 확인
    scale_by_code = config['objects'].get('scale_by_code') or {}
    collision_by_code = config['objects'].get('collision_by_code') or {}
    collision_default = config['sim'].get('object_collision_approximation', 'convexHull')
    # 작업 폴더(rpc·로그·failed) 와 데이터셋 폴더(성공 데모 + run 메타) 분리
    work_dir = os.path.join(REPO, config['run']['out_dir'], args.run_name)
    dataset_root = config['run'].get('dataset_dir')
    data_dir = os.path.join(REPO, dataset_root, args.run_name) if dataset_root else work_dir
    rpc_dir = os.path.join(work_dir, 'rpc')
    os.makedirs(rpc_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    print(f'work dir: {os.path.relpath(work_dir, REPO)}\ndataset dir: {os.path.relpath(data_dir, REPO)}')

    execw = Worker('exec', ['conda', 'run', '--no-capture-output', '-n', 'isaac601', 'python', '-m',
                            'isaacexec.worker', '--run-dir', rpc_dir, '--config', args.config],
                   rpc_dir, os.path.join(rpc_dir, 'exec_ready.json'), os.path.join(work_dir, 'exec_worker.log'))
    planw = Worker('plan', ['conda', 'run', '--no-capture-output', '-n', 'bodex', 'python', '-m',
                            'planner.worker', '--run-dir', rpc_dir, '--config', args.config],
                   rpc_dir, os.path.join(rpc_dir, 'plan_ready.json'), os.path.join(work_dir, 'plan_worker.log'))
    print('waiting for workers...')
    execw.wait_ready(timeout=900)
    print('executor ready')
    planw.wait_ready(timeout=900)
    print('planner ready')

    # run 단위 공통 파일(데이터셋 폴더): 설정 사본, 실제 PhysX 제어기/물리 파라미터, episode.npz 스키마
    shutil.copy2(args.config, os.path.join(data_dir, 'config.yaml'))
    rc = execw.call({'op': 'robot_cfg'}, timeout=120)
    if not rc.get('ok'):
        raise RuntimeError(f"robot_cfg failed: {rc.get('reason')}")
    write_json_atomic(os.path.join(data_dir, 'robot_cfg.json'), rc['robot_cfg'])
    write_json_atomic(os.path.join(data_dir, 'schema.json'), rc['schema'])
    copy_tactile_layout(config, data_dir)

    ws = config['pickplace']['pick_workspace']
    place_xy = config['pickplace']['place_xy']
    table_h = config['sim']['table_height']
    tol_pos = config['pickplace'].get('reset_drift_tol_pos', 0.005)
    tol_rot = config['pickplace'].get('reset_drift_tol_rot_deg', 5.0) * math.pi / 180
    plan_timeout = config['run'].get('plan_timeout', 1500)
    failed_root = os.path.join(work_dir, 'failed')
    diag_root = os.path.join(work_dir, 'meta')      # 전체 진단 meta (데이터셋 meta.json 은 최소 키만)
    summary = {'objects': {}, 'config_place_xy': place_xy,
               'object_set': 'custom' if args.objects else args.object_set, 'seed': args.seed}

    try:
        for code in codes:
            obj_dir = obj_dirs[code]
            obj_out = os.path.join(data_dir, code)
            collision = collision_by_code.get(code, collision_default)
            os.makedirs(obj_out, exist_ok=True)
            asset_rel = os.path.join('assets', code)
            copy_object_asset(obj_dir, os.path.join(data_dir, asset_rel))
            language = language_label(code, config)
            episodes, grasp_results = [], []
            successes = 0
            for ep in range(config['run']['episodes_per_object']):
                ep_dir = os.path.join(obj_out, f'ep{ep:02d}')
                failed_ep_dir = os.path.join(failed_root, code, f'ep{ep:02d}')
                diag_ep_dir = os.path.join(diag_root, code, f'ep{ep:02d}')
                os.makedirs(ep_dir, exist_ok=True)
                preferred = config['objects']['scale_preferred']
                if ep >= config['run'].get('scale_fallback_after', 99):
                    preferred = config['run'].get('scale_fallback', preferred)
                scale, pose_idx, rest_z, quat = choose_scale_and_pose(
                    obj_dir, preferred, rng, fixed_scale=scale_by_code.get(code))
                x = rng.uniform(*ws['x'])
                y = rng.uniform(*ws['y'])
                pos = [x, y, table_h + rest_z + 0.005]
                meta = {'object': code, 'episode': ep, 'scale': scale, 'stable_pose_idx': pose_idx,
                        'spawn_pos': pos, 'spawn_quat_wxyz': quat, 'place_xy': place_xy,
                        'object_dir': obj_dir, 'collision_approximation': collision,
                        'object_asset': f'{asset_rel}/mesh/simplified.obj', 'language': language}
                print(f'[{code} ep{ep}] reset at ({x:.3f},{y:.3f}) scale={scale:.3f}')

                r = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                                'position': pos, 'orientation_wxyz': quat,
                                'collision_approximation': collision}, timeout=300)
                meta['reset'] = r
                if not r.get('ok') or not r.get('settled'):
                    meta['result'] = 'reset_failed'
                    finalize_dir(ep_dir, failed_ep_dir, diag_ep_dir, meta, keep=False)
                    episodes.append(meta)
                    continue

                scene = {
                    'object_dir': obj_dir,
                    'object_scale': scale,
                    'object_pose_world': r['object_pose_world'],
                    'T_world_base': r['T_world_base'],
                    'start_arm_q': r['start_arm_q'],
                    'ee_pose_world': r['ee_pose_world'],
                    'place_xy': place_xy,
                    'table_height': r['table_height'],
                    'plan_dir': ep_dir,
                }
                p = planw.call({'op': 'plan', 'scene': scene}, timeout=plan_timeout)
                plans = p.get('plans', [])
                meta['plan'] = {k: v for k, v in p.items() if k != 'plans'}
                meta['num_plans'] = len(plans)
                if not p.get('ok'):
                    meta['result'] = f"plan_failed:{p.get('reason')}"
                    print(f'  plan failed: {p.get("reason")}')
                    finalize_dir(ep_dir, failed_ep_dir, diag_ep_dir, meta, keep=False)
                    episodes.append(meta)
                    continue
                print(f'  planned {len(plans)} grasps '
                      f'(cand={p.get("num_candidates")} sel={p.get("num_selected")} '
                      f'try={p.get("attempts")} {p.get("plan_seconds")}s)')

                # 계획은 이 자세를 전제로 세워졌다 — 파지마다 여기로 되돌린 뒤 실행
                plan_pose = r['object_pose_world']
                ep_meta_results = []
                for k, pl in enumerate(plans):
                    g_dir = os.path.join(ep_dir, f'g{k:02d}')
                    failed_g_dir = os.path.join(failed_ep_dir, f'g{k:02d}')
                    diag_g_dir = os.path.join(diag_ep_dir, f'g{k:02d}')
                    os.makedirs(g_dir, exist_ok=True)
                    plan_npz = os.path.join(g_dir, 'plan.npz')
                    os.replace(pl['plan_path'], plan_npz)
                    gmeta = {'object': code, 'episode': ep, 'grasp': k, 'scale': scale,
                             'stable_pose_idx': pose_idx, 'spawn_pos': pos,
                             'spawn_quat_wxyz': quat, 'place_xy': place_xy,
                             'object_pose_world': plan_pose, 'T_world_base': r['T_world_base'],
                             'start_arm_q': r['start_arm_q'], 'start_hand_q': r.get('start_hand_q'),
                             'ee_pose_world': r.get('ee_pose_world'), 'tcp_pose_world': r.get('tcp_pose_world'),
                             'object_asset': f'{asset_rel}/mesh/simplified.obj', 'object_dir': obj_dir,
                             'object_physics': r.get('object'), 'collision_approximation': collision,
                             'language': language, 'robot_cfg': 'robot_cfg.json',
                             'schema': 'schema.json', 'plan_file': 'plan.npz',
                             'plan': {kk: vv for kk, vv in pl.items() if kk != 'plan_path'}}

                    # 모든 파지(k=0 포함)를 "정착 pose 에 재배치 + 속도 0" 상태에서 시작한다. k>0 은 직전 실행이
                    # 물체를 place 위치로 옮겨놨기 때문이고, k=0 도 같은 절차를 거쳐야 낙하 정착 직후의 잔류
                    # 미소 속도/접촉 상태가 사라져 tools/replay_episode 가 같은 절차로 비트 단위 재생을 할 수 있다
                    # (2026-08-29 실측: 재배치 없이 실행한 첫 파지만 replay 오차 10 mm, 나머지는 0.00 mm).
                    if True:
                        rr = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                                         'position': plan_pose[:3],
                                         'orientation_wxyz': plan_pose[3:],
                                         'collision_approximation': collision}, timeout=300)
                        drift = pose_drift(rr.get('object_pose_world'), plan_pose)
                        gmeta['reset'] = rr
                        gmeta['reset_drift'] = drift
                        if (not rr.get('ok') or not rr.get('settled') or drift is None
                                or drift[0] > tol_pos or drift[1] > tol_rot):
                            gmeta['result'] = 'reset_drift'
                            print(f'  g{k}: reset_drift {drift} — skip')
                            finalize_dir(g_dir, failed_g_dir, diag_g_dir, gmeta, keep=False)
                            ep_meta_results.append(gmeta['result'])
                            grasp_results.append(gmeta['result'])
                            continue

                    e = execw.call({'op': 'execute', 'plan_npz': plan_npz, 'out_dir': g_dir,
                                    'place_xy': place_xy}, timeout=600)
                    gmeta['execute'] = e
                    ok = bool(e.get('ok') and e.get('success'))
                    gmeta['result'] = 'success' if ok else 'exec_failed'
                    gmeta['files'] = dict(e.get('files') or {})
                    finalize_dir(g_dir, failed_g_dir, diag_g_dir, gmeta, keep=ok,
                                 keep_meta=dataset_meta(gmeta) if ok else None,
                                 diag_files=('plan.npz',))
                    ep_meta_results.append(gmeta['result'])
                    grasp_results.append(gmeta['result'])
                    print(f'  g{k}: result={gmeta["result"]} lifted={e.get("lifted")} '
                          f'placed={e.get("placed")} moved_early={e.get("moved_early")} '
                          f'place_err={e.get("place_err_xy")}')
                    if ok:
                        successes += 1

                meta['grasp_results'] = ep_meta_results
                ep_ok = 'success' in ep_meta_results
                meta['result'] = 'success' if ep_ok else 'all_grasps_failed'
                finalize_dir(ep_dir, failed_ep_dir, diag_ep_dir, meta, keep=ep_ok)   # 씬 meta 는 데이터셋에 안 씀
                episodes.append(meta)
                if successes >= config['run']['successes_per_object']:
                    break
            if not successes:
                # 전 에피소드 실패 → obj_out 이 비어 있음(전부 failed/ 로 이동)
                try:
                    os.rmdir(obj_out)
                except OSError:
                    pass
            summary['objects'][code] = {
                'episodes': len(episodes), 'successes': successes,
                'demos_attempted': len(grasp_results),
                'episode_results': [m.get('result') for m in episodes],
                'grasp_results': grasp_results,
            }
            write_json_atomic(os.path.join(work_dir, 'summary.json'), summary)
            write_episode_index(data_dir)
    finally:
        execw.shutdown()
        planw.shutdown()
    print('DRIVER DONE')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

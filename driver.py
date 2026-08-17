"""Pick-and-place 데이터 생성 드라이버.

두 워커(isaac601 executor, bodex planner)를 서브프로세스로 띄우고 파일 RPC로
에피소드 루프를 돌린다. 한 에피소드(=씬 1개)마다 플래너가 서로 다른 파지를 최대
planner.num_plans개 계획하고, 드라이버는 그것을 **전부** 실행해 각각 하나의 데모로
저장한다(파지·궤적 다양성이 목적). 2번째 이후 파지는 실행 전에 물체를 계획 당시
자세로 되돌린다(executor reset) — 앞선 실행이 물체를 place 위치로 옮겨놨기 때문.
오브젝트당 최대 episodes_per_object 에피소드, 성공 데모 successes_per_object개
달성 시 다음 오브젝트로.

실행: python3 driver.py                       (아무 env — stdlib + yaml/numpy 불요)
      python3 driver.py --object-set batch2   (config의 objects.codes_batch2 실행)
      python3 driver.py --objects core_can_10c9...   (부분 실행)
산출: {out_dir}/{run_name}/{object}/ep{N}/meta.json               (씬 단위 메타)
      {out_dir}/{run_name}/{object}/ep{N}/g{K}/ {plan.npz, demo_*_True.mp4,
                                                 trace.npz, meta.json}
      {out_dir}/{run_name}/failed/{object}/ep{N}/[g{K}/]          (실패 산출물 전체)
      {out_dir}/{run_name}/summary.json
성공 데모만 {object}/ 아래 남으므로 학습 데이터는 failed/ 만 제외하면 된다.
"""
import argparse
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


def finalize_dir(src_dir, failed_dir, meta, keep):
    """meta.json 기록. keep=False면 산출물을 통째로 failed/ 아래로 옮긴 뒤 거기에 기록.

    성공한 것만 {run}/{object}/... 아래 남는다. 디렉터리 자체를 rename 하지 않고 내용물을
    옮기는 이유: 실패한 파지가 먼저 failed/{object}/ep{N}/g{K}/ 를 만들어 둔 상태에서
    에피소드 전체를 rename 하면 "디렉터리가 비어있지 않음"으로 깨진다.
    """
    if keep:
        write_json_atomic(os.path.join(src_dir, 'meta.json'), meta)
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


def pose_drift(a, b):
    """두 pose(7, wxyz) 사이의 (위치 m, 회전 rad) 차이."""
    if not a or not b:
        return None
    dp = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3])))
    dot = min(1.0, abs(sum(x * y for x, y in zip(a[3:7], b[3:7]))))
    return [round(dp, 6), round(2 * math.acos(dot), 6)]


def choose_scale_and_pose(obj_dir, preferred_scale, rng):
    poses = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))
    scales = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_scale.json')))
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
    obj_root = os.path.join(REPO, config['objects']['root'])
    run_dir = os.path.join(REPO, config['run']['out_dir'], args.run_name)
    rpc_dir = os.path.join(run_dir, 'rpc')
    os.makedirs(rpc_dir, exist_ok=True)

    execw = Worker('exec', ['conda', 'run', '--no-capture-output', '-n', 'isaac601', 'python', '-m',
                            'isaacexec.worker', '--run-dir', rpc_dir, '--config', args.config],
                   rpc_dir, os.path.join(rpc_dir, 'exec_ready.json'), os.path.join(run_dir, 'exec_worker.log'))
    planw = Worker('plan', ['conda', 'run', '--no-capture-output', '-n', 'bodex', 'python', '-m',
                            'planner.worker', '--run-dir', rpc_dir, '--config', args.config],
                   rpc_dir, os.path.join(rpc_dir, 'plan_ready.json'), os.path.join(run_dir, 'plan_worker.log'))
    print('waiting for workers...')
    execw.wait_ready(timeout=900)
    print('executor ready')
    planw.wait_ready(timeout=900)
    print('planner ready')

    ws = config['pickplace']['pick_workspace']
    place_xy = config['pickplace']['place_xy']
    table_h = config['sim']['table_height']
    tol_pos = config['pickplace'].get('reset_drift_tol_pos', 0.005)
    tol_rot = config['pickplace'].get('reset_drift_tol_rot_deg', 5.0) * math.pi / 180
    plan_timeout = config['run'].get('plan_timeout', 1500)
    failed_root = os.path.join(run_dir, 'failed')
    summary = {'objects': {}, 'config_place_xy': place_xy,
               'object_set': 'custom' if args.objects else args.object_set, 'seed': args.seed}

    try:
        for code in codes:
            obj_dir = os.path.join(obj_root, code)
            obj_out = os.path.join(run_dir, code)
            os.makedirs(obj_out, exist_ok=True)
            episodes, grasp_results = [], []
            successes = 0
            for ep in range(config['run']['episodes_per_object']):
                ep_dir = os.path.join(obj_out, f'ep{ep:02d}')
                failed_ep_dir = os.path.join(failed_root, code, f'ep{ep:02d}')
                os.makedirs(ep_dir, exist_ok=True)
                preferred = config['objects']['scale_preferred']
                if ep >= config['run'].get('scale_fallback_after', 99):
                    preferred = config['run'].get('scale_fallback', preferred)
                scale, pose_idx, rest_z, quat = choose_scale_and_pose(obj_dir, preferred, rng)
                x = rng.uniform(*ws['x'])
                y = rng.uniform(*ws['y'])
                pos = [x, y, table_h + rest_z + 0.005]
                meta = {'object': code, 'episode': ep, 'scale': scale, 'stable_pose_idx': pose_idx,
                        'spawn_pos': pos, 'spawn_quat_wxyz': quat, 'place_xy': place_xy}
                print(f'[{code} ep{ep}] reset at ({x:.3f},{y:.3f}) scale={scale:.3f}')

                r = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                                'position': pos, 'orientation_wxyz': quat}, timeout=300)
                meta['reset'] = r
                if not r.get('ok') or not r.get('settled'):
                    meta['result'] = 'reset_failed'
                    finalize_dir(ep_dir, failed_ep_dir, meta, keep=False)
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
                    finalize_dir(ep_dir, failed_ep_dir, meta, keep=False)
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
                    os.makedirs(g_dir, exist_ok=True)
                    plan_npz = os.path.join(g_dir, 'plan.npz')
                    os.replace(pl['plan_path'], plan_npz)
                    gmeta = {'object': code, 'episode': ep, 'grasp': k, 'scale': scale,
                             'stable_pose_idx': pose_idx, 'spawn_pos': pos,
                             'spawn_quat_wxyz': quat, 'place_xy': place_xy,
                             'object_pose_world': plan_pose, 'T_world_base': r['T_world_base'],
                             'start_arm_q': r['start_arm_q'], 'plan_file': 'plan.npz',
                             'plan': {kk: vv for kk, vv in pl.items() if kk != 'plan_path'}}

                    if k > 0:  # 직전 실행이 물체를 place 위치로 옮겨놨다 → 원위치 복구
                        rr = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                                         'position': plan_pose[:3],
                                         'orientation_wxyz': plan_pose[3:]}, timeout=300)
                        drift = pose_drift(rr.get('object_pose_world'), plan_pose)
                        gmeta['reset'] = rr
                        gmeta['reset_drift'] = drift
                        if (not rr.get('ok') or not rr.get('settled') or drift is None
                                or drift[0] > tol_pos or drift[1] > tol_rot):
                            gmeta['result'] = 'reset_drift'
                            print(f'  g{k}: reset_drift {drift} — skip')
                            finalize_dir(g_dir, failed_g_dir, gmeta, keep=False)
                            ep_meta_results.append(gmeta['result'])
                            grasp_results.append(gmeta['result'])
                            continue

                    video_tmp = os.path.join(g_dir, 'demo.mp4')
                    e = execw.call({'op': 'execute', 'plan_npz': plan_npz,
                                    'video_path': video_tmp, 'place_xy': place_xy,
                                    'trace_path': os.path.join(g_dir, 'trace.npz')}, timeout=600)
                    gmeta['execute'] = e
                    ok = bool(e.get('ok') and e.get('success'))
                    gmeta['result'] = 'success' if ok else 'exec_failed'
                    if os.path.exists(video_tmp):
                        os.replace(video_tmp,
                                   os.path.join(g_dir, f'demo_{code}_ep{ep}_g{k}_{ok}.mp4'))
                    finalize_dir(g_dir, failed_g_dir, gmeta, keep=ok)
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
                finalize_dir(ep_dir, failed_ep_dir, meta, keep=ep_ok)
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
            write_json_atomic(os.path.join(run_dir, 'summary.json'), summary)
    finally:
        execw.shutdown()
        planw.shutdown()
    print('DRIVER DONE')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

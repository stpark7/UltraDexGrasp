"""Pick-and-place 데이터 생성 드라이버.

두 워커(isaac601 executor, bodex planner)를 서브프로세스로 띄우고 파일 RPC로
에피소드 루프를 돌린다. 오브젝트당 최대 episodes_per_object 시도, 성공
successes_per_object개 달성 시 다음 오브젝트로.

실행: python3 driver.py                       (아무 env — stdlib + yaml/numpy 불요)
      python3 driver.py --object-set batch2   (config의 objects.codes_batch2 실행)
      python3 driver.py --objects core_can_10c9...   (부분 실행)
산출: {out_dir}/{run_name}/{object}/ep{N}/ {plan.npz, demo_*_True.mp4, trace.npz, meta.json}
      {out_dir}/{run_name}/failed/{object}/ep{N}/   (실패 에피소드 산출물 전체)
      {out_dir}/{run_name}/summary.json
성공 에피소드만 {object}/ 아래 남으므로 학습 데이터는 failed/ 만 제외하면 된다.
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


def finalize_episode(ep_dir, failed_root, code, ep, meta):
    """meta.json 기록 + 실패면 에피소드 디렉터리를 통째로 failed/ 아래로 이동.

    성공(result == 'success')만 {run}/{object}/ep{N}/ 에 남는다. 이동 시 meta 안의
    절대 plan_path도 새 위치로 고쳐 쓴다(옮긴 뒤에도 npz를 바로 열 수 있도록).
    """
    if meta.get('result') == 'success':
        write_json_atomic(os.path.join(ep_dir, 'meta.json'), meta)
        return ep_dir
    dst = os.path.join(failed_root, code, f'ep{ep:02d}')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.replace(ep_dir, dst)
    plan = meta.get('plan')
    if isinstance(plan, dict) and plan.get('plan_path'):
        plan['plan_path'] = os.path.join(dst, os.path.basename(plan['plan_path']))
    write_json_atomic(os.path.join(dst, 'meta.json'), meta)
    return dst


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
    failed_root = os.path.join(run_dir, 'failed')
    summary = {'objects': {}, 'config_place_xy': place_xy,
               'object_set': 'custom' if args.objects else args.object_set, 'seed': args.seed}

    try:
        for code in codes:
            obj_dir = os.path.join(obj_root, code)
            obj_out = os.path.join(run_dir, code)
            os.makedirs(obj_out, exist_ok=True)
            results = []
            successes = 0
            for ep in range(config['run']['episodes_per_object']):
                ep_dir = os.path.join(obj_out, f'ep{ep:02d}')
                os.makedirs(ep_dir, exist_ok=True)
                preferred = config['objects']['scale_preferred']
                if ep >= config['run'].get('scale_fallback_after', 99):
                    preferred = config['run'].get('scale_fallback', preferred)
                scale, pose_idx, rest_z, quat = choose_scale_and_pose(obj_dir, preferred, rng)
                x = rng.uniform(*ws['x'])
                y = rng.uniform(*ws['y'])
                pos = [x, y, table_h + rest_z + 0.005]
                meta = {'object': code, 'scale': scale, 'stable_pose_idx': pose_idx,
                        'spawn_pos': pos, 'spawn_quat_wxyz': quat, 'place_xy': place_xy}
                print(f'[{code} ep{ep}] reset at ({x:.3f},{y:.3f}) scale={scale:.3f}')

                r = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                                'position': pos, 'orientation_wxyz': quat}, timeout=300)
                meta['reset'] = r
                if not r.get('ok') or not r.get('settled'):
                    meta['result'] = 'reset_failed'
                    finalize_episode(ep_dir, failed_root, code, ep, meta)
                    results.append(meta)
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
                    'plan_path': os.path.join(ep_dir, 'plan.npz'),
                }
                p = planw.call({'op': 'plan', 'scene': scene}, timeout=900)
                meta['plan'] = p
                if not p.get('ok'):
                    meta['result'] = f"plan_failed:{p.get('reason')}"
                    print(f'  plan failed: {p.get("reason")}')
                    finalize_episode(ep_dir, failed_root, code, ep, meta)
                    results.append(meta)
                    continue

                video_tmp = os.path.join(ep_dir, 'demo.mp4')
                e = execw.call({'op': 'execute', 'plan_npz': scene['plan_path'],
                                'video_path': video_tmp, 'place_xy': place_xy,
                                'trace_path': os.path.join(ep_dir, 'trace.npz')}, timeout=600)
                meta['execute'] = e
                ok = e.get('ok') and e.get('success')
                meta['result'] = 'success' if ok else 'exec_failed'
                if os.path.exists(video_tmp):
                    os.replace(video_tmp, os.path.join(ep_dir, f'demo_{code}_ep{ep}_{bool(ok)}.mp4'))
                finalize_episode(ep_dir, failed_root, code, ep, meta)
                results.append(meta)
                print(f'  result={meta["result"]} lifted={e.get("lifted")} placed={e.get("placed")} '
                      f'moved_early={e.get("moved_early")} place_err={e.get("place_err_xy")}')
                if ok:
                    successes += 1
                    if successes >= config['run']['successes_per_object']:
                        break
            if not successes:
                # 전 에피소드 실패 → obj_out 이 비어 있음(전부 failed/ 로 이동)
                try:
                    os.rmdir(obj_out)
                except OSError:
                    pass
            summary['objects'][code] = {
                'episodes': len(results), 'successes': successes,
                'results': [m.get('result') for m in results],
            }
            write_json_atomic(os.path.join(run_dir, 'summary.json'), summary)
    finally:
        execw.shutdown()
        planw.shutdown()
    print('DRIVER DONE')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

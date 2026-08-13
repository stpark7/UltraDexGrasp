"""플래너 워커 (bodex env) — 파일 RPC 루프.

실행: conda run -n bodex python -m planner.worker --run-dir outputs/pickplace/run
프로토콜: {run_dir}/plan_cmd_{seq:04d}.json → plan_res_{seq:04d}.json
cmd: {"op": "plan", "scene": {...}} | {"op": "shutdown"}
"""
import argparse
import json
import os
import time


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', default='config/pickplace.yaml')
    args = parser.parse_args()

    import yaml
    config = yaml.safe_load(open(args.config))
    os.makedirs(args.run_dir, exist_ok=True)

    # 무거운 초기화 (BODex 워밍업 → cuRobo 빌드; 순서 불변)
    from planner.pickplace_planner import PickPlacePlanner
    planner = PickPlacePlanner(config, repo_root='.')
    write_json_atomic(os.path.join(args.run_dir, 'plan_ready.json'), {'ready': True})
    print('PLAN WORKER READY', flush=True)

    seq = 0
    while True:
        cmd_path = os.path.join(args.run_dir, f'plan_cmd_{seq:04d}.json')
        res_path = os.path.join(args.run_dir, f'plan_res_{seq:04d}.json')
        if not os.path.exists(cmd_path):
            time.sleep(0.2)
            continue
        cmd = json.load(open(cmd_path))
        op = cmd.get('op')
        print(f'PLAN cmd {seq}: {op}', flush=True)
        try:
            if op == 'plan':
                res = planner.plan(cmd['scene'])
            elif op == 'shutdown':
                write_json_atomic(res_path, {'ok': True})
                break
            else:
                res = {'ok': False, 'reason': f'unknown op {op}'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            res = {'ok': False, 'reason': f'{type(e).__name__}: {e}'}
        write_json_atomic(res_path, res)
        seq += 1
    print('PLAN WORKER SHUTDOWN', flush=True)


if __name__ == '__main__':
    main()

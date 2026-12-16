"""플래너 워커 (bodex env) — 파일 RPC 루프.

실행: conda run -n bodex python -m planner.worker --run-dir outputs/pickplace/run
프로토콜: {run_dir}/plan_cmd_{seq:04d}.json → plan_res_{seq:04d}.json
cmd: {"op": "plan", "scene": {...}} | {"op": "shutdown"}
"""
import argparse
import os

from util.file_rpc import serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', default='config/pickplace.yaml')
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)
    os.makedirs(args.run_dir, exist_ok=True)

    # 무거운 초기화 (BODex 워밍업 → cuRobo 빌드; 순서 불변)
    from planner.pickplace_planner import PickPlacePlanner
    planner = PickPlacePlanner(config, repo_root='.')
    serve(args.run_dir, 'plan', {
        'plan': lambda cmd: planner.plan(cmd['scene']),
        'audit_recording': lambda cmd: planner.audit_recording(cmd['episode_path']),
    })


if __name__ == '__main__':
    main()

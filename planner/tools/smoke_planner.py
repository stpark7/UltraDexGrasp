"""플래너 end-to-end 스모크 (bodex env, Isaac 불필요).

실제 executor reset 응답(JSON)을 scene으로 사용해 plan()을 1회 돌리고
반환된 플랜 전부의 NPZ 형상·스테이지 길이·파지 다양성을 출력한다.

실행: conda run -n bodex python -m planner.tools.smoke_planner <reset_res.json> [object_code]
판정: 'SMOKE_PLANNER RESULT: PASS' 라인.
"""
import json
import os
import sys

import numpy as np
import yaml


def main():
    reset_json = sys.argv[1] if len(sys.argv) > 1 else 'outputs/rpctest/exec_res_0000.json'
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(repo)
    config = yaml.safe_load(open('config/pickplace.yaml'))
    r = json.load(open(reset_json))

    from planner.pickplace_planner import PickPlacePlanner
    planner = PickPlacePlanner(config, repo_root=repo)

    code = sys.argv[2] if len(sys.argv) > 2 else config['objects']['warmup_code']
    obj_dir = os.path.join(repo, config['objects']['root'], code)
    scene = {
        'object_dir': obj_dir,
        'object_scale': 0.08,
        'object_pose_world': r['object_pose_world'],
        'T_world_base': r['T_world_base'],
        'start_arm_q': r['start_arm_q'],
        'ee_pose_world': r['ee_pose_world'],
        'place_xy': config['pickplace']['place_xy'],
        'table_height': r['table_height'],
        'plan_dir': os.path.join(repo, 'outputs', 'smoke_plan'),
    }
    os.makedirs(scene['plan_dir'], exist_ok=True)
    res = planner.plan(scene)
    print('plan result:', json.dumps({k: v for k, v in res.items() if k != 'plans'}))
    if not res.get('ok'):
        print('SMOKE_PLANNER RESULT: FAIL', res.get('reason'))
        return

    ok = True
    poses = []
    for pl in res['plans']:
        d = np.load(pl['plan_path'])
        in_range = bool(np.abs(d['arm_q']).max() < 3.15)
        ok &= in_range
        poses.append(pl['grasp_pose_world'])
        print(f"  g{res['plans'].index(pl):02d} rank={pl['grasp_rank']} "
              f"arm_q={d['arm_q'].shape} hand_q={d['hand_q'].shape} "
              f"range_ok={in_range} stages={pl['stage_lengths']}")
    if len(poses) > 1:  # 저장된 파지들이 실제로 서로 다른지 (다양성 필터 확인)
        p = np.array(poses)[:, :3]
        dmat = np.linalg.norm(p[:, None] - p[None], axis=-1)
        print('pairwise grasp position dist: min=%.4f max=%.4f'
              % (dmat[dmat > 0].min(), dmat.max()))
    print('SMOKE_PLANNER RESULT:', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()

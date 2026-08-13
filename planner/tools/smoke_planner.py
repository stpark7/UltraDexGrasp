"""플래너 end-to-end 스모크 (bodex env, Isaac 불필요).

실제 executor reset 응답(JSON)을 scene으로 사용해 plan()을 1회 돌리고
NPZ 형상과 스테이지 길이를 출력한다.

실행: conda run -n bodex python -m planner.tools.smoke_planner <reset_res.json>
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

    obj_dir = os.path.join(repo, config['objects']['root'], 'core_can_10c9a321485711a88051229d056d81db')
    scene = {
        'object_dir': obj_dir,
        'object_scale': 0.08,
        'object_pose_world': r['object_pose_world'],
        'T_world_base': r['T_world_base'],
        'start_arm_q': r['start_arm_q'],
        'ee_pose_world': r['ee_pose_world'],
        'place_xy': config['pickplace']['place_xy'],
        'table_height': r['table_height'],
        'plan_path': 'outputs/smoke_plan.npz',
    }
    res = planner.plan(scene)
    print('plan result:', json.dumps({k: v for k, v in res.items() if k != 'stage_lengths'}))
    if res.get('ok'):
        d = np.load('outputs/smoke_plan.npz')
        print('arm_q', d['arm_q'].shape, 'hand_q', d['hand_q'].shape)
        print('stage lengths:', res['stage_lengths'])
        print('arm range check:', np.abs(d['arm_q']).max() < 3.15)
        print('SMOKE_PLANNER RESULT: PASS')
    else:
        print('SMOKE_PLANNER RESULT: FAIL', res.get('reason'))


if __name__ == '__main__':
    main()

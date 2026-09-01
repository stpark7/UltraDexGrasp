"""플래너 end-to-end 스모크 (bodex env, Isaac 불필요).

실제 executor reset 응답(JSON)을 scene으로 사용해 plan()을 1회 돌리고
반환된 플랜 전부의 NPZ 형상·스테이지 길이·파지 다양성을 출력한다.

실행: conda run -n bodex python -m planner.tools.smoke_planner [reset_res.json] [object_code] [scale]
      reset_res.json 기본값 planner/tools/smoke_reset_example.json (실제 executor reset 응답 사본).
      object_code 는 objects.root / objects.extra_roots 에서 찾는다(driver.resolve_object_dir).
      scale 생략 시 objects.scale_by_code[code] 또는 0.08. reset JSON 의 object_pose_world 는
      z 만 이 오브젝트의 정착 높이(table_height + tabletop_pose[0].z × scale)로 바꿔 쓴다.
판정: 'SMOKE_PLANNER RESULT: PASS' 라인.
"""
import json
import os
import sys

import numpy as np
import yaml


def main():
    reset_json = sys.argv[1] if len(sys.argv) > 1 else 'planner/tools/smoke_reset_example.json'
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(repo)
    config = yaml.safe_load(open('config/pickplace.yaml'))
    r = json.load(open(reset_json))

    from planner.pickplace_planner import PickPlacePlanner
    planner = PickPlacePlanner(config, repo_root=repo)

    from driver import resolve_object_dir
    code = sys.argv[2] if len(sys.argv) > 2 else config['objects']['warmup_code']
    obj_dir = resolve_object_dir(config, code)
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else \
        float((config['objects'].get('scale_by_code') or {}).get(code, 0.08))
    stable = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))[0]
    obj_pose = list(r['object_pose_world'])
    obj_pose[2] = r['table_height'] + stable[2] * scale
    obj_pose[3:] = stable[3:]
    print(f'object {code} dir={obj_dir} scale={scale} pose={np.round(obj_pose, 4).tolist()}')
    scene = {
        'object_dir': obj_dir,
        'object_scale': scale,
        'object_pose_world': obj_pose,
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

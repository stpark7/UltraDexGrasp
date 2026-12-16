"""플래너 end-to-end 스모크 (bodex env, Isaac 불필요).

성공 데모의 meta.json 또는 기존 executor reset 응답을 사용해 plan()을 1회 돌리고
반환된 플랜 전부의 NPZ 형상·스테이지 길이·파지 다양성을 출력한다.

실행: conda run -n bodex python -m planner.tools.smoke_planner [reset_res.json] [object_code] [scale]
      첫 인자를 생략하면 smoke_reset_example.json을 사용한다.
      object_code 를 지정하면 objects.root 에서 찾고, 생략하면 BODex 예열용 물체를 쓴다.
      scale 생략 시 objects.scale_by_code[code] 또는 0.08. reset JSON 의 object_pose_world 는
      z 만 이 오브젝트의 정착 높이(table_height + tabletop_pose[0].z × scale)로 바꿔 쓴다.
판정: 'SMOKE_PLANNER RESULT: PASS' 라인.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml


def load_reset(path):
    """Recover planning inputs from the first observation or a legacy reset response."""
    path = Path(path)
    record = json.loads(path.read_text())
    if 'T_world_base' in record:
        return record
    robot = json.loads((path.parents[3] / 'robot_cfg.json').read_text())
    with np.load(path.with_name('episode.npz')) as episode:
        return {
            'object_pose_world': record['object_pose_world'],
            'T_world_base': np.asarray(robot['right_arm']['T_world_base']).reshape(-1).tolist(),
            'table_height': robot['scene']['table_height'],
            'start_arm_q': episode['state'][0, :6].tolist(),
            'ee_pose_world': episode['wrist_pose'][0].tolist(),
        }


def main():
    reset_json = sys.argv[1] if len(sys.argv) > 1 else 'planner/tools/smoke_reset_example.json'
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(repo)
    config = yaml.safe_load(open('config/pickplace.yaml'))
    if not os.path.isfile(reset_json):
        raise SystemExit('Pass a demo meta.json or a recorded reset response JSON as the first argument.')
    r = load_reset(reset_json)

    from planner.pickplace_planner import PickPlacePlanner
    planner = PickPlacePlanner(config, repo_root=repo)

    from ultradexgrasp.core.assets import DEFAULT_OBJECT_SCALE, resolve_object_dir, resolve_warmup_object_dir
    if len(sys.argv) > 2:
        code = sys.argv[2]
        obj_dir = resolve_object_dir(config, code)
    else:
        obj_dir = resolve_warmup_object_dir(config)
        code = config['objects'].get('warmup_code') or os.path.basename(obj_dir)
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else \
        float((config['objects'].get('scale_by_code') or {}).get(code, DEFAULT_OBJECT_SCALE))
    stable = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))[0]
    obj_pose = list(r['object_pose_world'])
    obj_pose[2] = r['table_height'] + stable[2] * scale
    obj_pose[3:] = stable[3:]
    print(f'object {code} dir={obj_dir} scale={scale} pose={np.round(obj_pose, 4).tolist()}')
    tray = config['sim'].get('tray')
    scene = {
        'object_dir': obj_dir,
        'object_scale': scale,
        'object_pose_world': obj_pose,
        'T_world_base': r['T_world_base'],
        'start_arm_q': r['start_arm_q'],
        'ee_pose_world': r['ee_pose_world'],
        'place_xy': tray['center_xy'] if tray else config['pickplace']['place_xy'],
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
    if 'bowl_deep' in res['filter_counts']:
        angles = [pl['bowl_yaw_deg'] for pl in res['plans']]
        ok &= len(set(angles)) == len(angles)
        print(f"bowl yaw (deg)={angles}")
    else:
        errors = np.array([pl['grasp_error'] for pl in res['plans']])
        increasing = config['planner'].get('grasp_error_order', 'ascending') == 'ascending'
        ok &= np.isfinite(errors).all() and np.all(np.diff(errors) * (1 if increasing else -1) >= 0)
        print(f"grasp_error first={errors[0]:.6f} last={errors[-1]:.6f} order_ok={ok}")
    poses = []
    for pl in res['plans']:
        d = np.load(pl['plan_path'])
        in_range = bool(np.abs(d['arm_q']).max() < 3.15)
        ok &= in_range
        poses.append(pl['grasp_pose_world'])
        print(f"  g{res['plans'].index(pl):02d} rank={pl['grasp_rank']} "
              f"arm_q={d['arm_q'].shape} hand_q={d['hand_q'].shape} "
              f"range_ok={in_range} stages={pl['stage_lengths']}")
    if len(poses) > 1:
        p = np.array(poses)[:, :3]
        dmat = np.linalg.norm(p[:, None] - p[None], axis=-1)
        distances = dmat[np.triu_indices(len(p), k=1)]
        print('pairwise grasp position dist: min=%.4f max=%.4f'
              % (distances.min(), distances.max()))
    print('SMOKE_PLANNER RESULT:', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()

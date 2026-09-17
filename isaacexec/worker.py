"""Isaac 6.0.1 executor 워커 — 파일 RPC 루프.

실행: conda run -n isaac601 python -m isaacexec.worker --run-dir outputs/pickplace/<run>/rpc
프로토콜: {run_dir}/exec_cmd_{seq:04d}.json 을 폴링 → 처리 → exec_res_{seq:04d}.json 원자적 기록.
ops: robot_cfg / reset / execute / shutdown  (driver.py 참조)
"""
import argparse
import json
import os
import time

from isaacexec.sim_app import launch_app
launch_app()

import numpy as np
import yaml

from isaacexec.episode import (DEPTH_SPEC, FINGERTIP_FORCE_SOURCE, FRAME_CONVENTION, SPEC, TACTILE_SIGN, VEL_REFERENCE,
                               execute_plan, judge)
from isaacexec.pickplace_env import PickPlaceEnv


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def do_robot_cfg(env, cmd, config):
    # frame_convention / vel_reference: 데모마다 episode.npz 에도 들어가지만, run 폴더만 봐도 규약을 알 수 있게 여기에도 남긴다
    return {'ok': True, 'robot_cfg': env.get_robot_cfg(),
            'schema': {'episode.npz': SPEC, 'videos/<cam>_depth.npz': DEPTH_SPEC,
                       'frame_convention': FRAME_CONVENTION, 'vel_reference': VEL_REFERENCE,
                       'fingertip_force_source': FINGERTIP_FORCE_SOURCE if env.tactile_enabled else None,
                       'tactile_sign': TACTILE_SIGN if env.tactile_enabled else None}}


def do_reset(env, cmd, config):
    env.spawn_object(os.path.join(cmd['object_dir'], 'mesh', 'simplified.obj'),
                     cmd['scale'], cmd['position'], cmd['orientation_wxyz'],
                     friction=(1.5, 1.3),  # 파지 슬립 방지 (SAPIEN 기본 2.0에 준함)
                     approximation=cmd.get('collision_approximation', 'convexHull'))
    info = env.reset_to_home(settle_object=True)
    for _ in range(10):
        env.world.render()
    obj_pose = env.get_object_pose()
    _, qr = env.get_qpos()
    return {
        'ok': True,
        'settled': info['settled'],
        'settle_steps': info['steps'],
        'object_pose_world': obj_pose.tolist(),
        'start_arm_q': qr[:6].tolist(),
        'start_hand_q': qr[6:].tolist(),
        'ee_pose_world': env.get_ee_pose().tolist(),
        'tcp_pose_world': env.get_state(link_wrenches=False)['tcp_pose'].tolist(),
        'T_world_base': env.robot_right_transformation.reshape(-1).tolist(),
        'table_height': env.table_height,
        'object': env.object_info,
    }


def do_execute(env, cmd, config):
    plan = np.load(cmd['plan_npz'])
    arm_q, hand_q, stage_ids = plan['arm_q'], plan['hand_q'], plan['stage_ids']
    left_home = env.init_qpos[0]
    rec, info = execute_plan(env, left_home, arm_q, hand_q, stage_ids,
                             record_cfg=config.get('record'), hold_steps=20)
    res = judge(info, cmd['place_xy'], config['pickplace'])
    files = rec.save(cmd['out_dir'], fps=config['run']['video_fps'])  # episode.npz + videos/
    res.update({'ok': True, 'num_frames': len(rec), 'files': files})
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', default='config/pickplace.yaml')
    args, _ = parser.parse_known_args()

    config = yaml.safe_load(open(args.config))
    os.makedirs(args.run_dir, exist_ok=True)
    env = PickPlaceEnv(config)
    write_json_atomic(os.path.join(args.run_dir, 'exec_ready.json'), {'ready': True})
    print('EXEC WORKER READY', flush=True)

    ops = {'robot_cfg': do_robot_cfg, 'reset': do_reset, 'execute': do_execute}
    seq = 0
    while True:
        cmd_path = os.path.join(args.run_dir, f'exec_cmd_{seq:04d}.json')
        res_path = os.path.join(args.run_dir, f'exec_res_{seq:04d}.json')
        if not os.path.exists(cmd_path):
            time.sleep(0.2)
            continue
        cmd = json.load(open(cmd_path))
        op = cmd.get('op')
        print(f'EXEC cmd {seq}: {op}', flush=True)
        try:
            if op == 'shutdown':
                write_json_atomic(res_path, {'ok': True})
                break
            elif op in ops:
                res = ops[op](env, cmd, config)
            else:
                res = {'ok': False, 'reason': f'unknown op {op}'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            res = {'ok': False, 'reason': f'{type(e).__name__}: {e}'}
        write_json_atomic(res_path, res)
        seq += 1
    print('EXEC WORKER SHUTDOWN', flush=True)


if __name__ == '__main__':
    main()

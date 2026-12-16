"""Isaac 6.0.1 executor 워커 — 파일 RPC 루프.

실행: conda run -n isaac601 python -m isaacexec.worker --run-dir outputs/pickplace/<run>/rpc
프로토콜: {run_dir}/exec_cmd_{seq:04d}.json 을 폴링 → 처리 → exec_res_{seq:04d}.json 원자적 기록.
ops: robot_cfg / reset / execute / shutdown  (driver.py 참조)
"""
import argparse
from functools import partial
import os

import numpy as np
import yaml

from isaacexec.episode import assess_carry, execute_plan, judge, recording_schema
from util.file_rpc import serve


def create_environment(config, *, environment_wrapper=None):
    """Isaac을 시작한 뒤에만 시뮬레이터 모듈을 가져온다. RPC 핸들러는 CPU에서도 사용 가능하다."""
    from isaacexec.sim_app import launch_app
    launch_app()
    from isaacexec.pickplace_env import PickPlaceEnv

    env_type = PickPlaceEnv if environment_wrapper is None else environment_wrapper(PickPlaceEnv)
    return env_type(config)


def do_robot_cfg(env, cmd, config):
    return {'ok': True, 'robot_cfg': env.get_robot_cfg(), 'schema': recording_schema(env.tactile_enabled)}


def do_reset(env, cmd, config):
    object_friction = config['sim'].get('object_friction', {})
    object_dir = cmd['object_dir']
    object_code = os.path.basename(os.path.normpath(object_dir))
    mass_by_code = config.get('objects', {}).get('mass_by_code', {})
    env.spawn_object(os.path.join(object_dir, 'mesh', 'simplified.obj'),
                     cmd['scale'], cmd['position'], cmd['orientation_wxyz'],
                     mass=mass_by_code.get(object_code),
                     friction=(object_friction.get('static', 1.5),
                               object_friction.get('dynamic', 1.3)),
                     approximation=cmd.get('collision_approximation', 'convexHull'))
    env.object_code = object_code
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
    with np.load(cmd['plan_npz']) as plan:
        arm_q, hand_q, stage_ids = plan['arm_q'], plan['hand_q'], plan['stage_ids']
    left_home = env.init_qpos[0]
    rec, info = execute_plan(env, left_home, arm_q, hand_q, stage_ids,
                             record_cfg=config.get('record'), hold_steps=round(env.control_hz))
    tray = config.get('sim', {}).get('tray')
    placement = {'tray': tray, 'table_height': env.table_height,
                 'object_vertices': env.object_vertices} if tray else {}
    res = judge(info, cmd['place_xy'], config['pickplace'], **placement)
    limits = config['pickplace'].get('max_carry_drift_by_code') or {}
    limit = limits.get(env.object_code)
    if limit is not None and not res['moved_early']:
        res['carry'] = assess_carry(rec.buf, limit, config['pickplace']['lift_success_thresh'])
        res['success'] = res['success'] and res['carry']['stable']
    if res['success']:
        res.update(rec.save(cmd['out_dir'], fps=env.control_hz, place_xy=cmd['place_xy']))
    res.update(ok=True, num_frames=len(rec), control_hz=env.control_hz)
    return res


def main(*, environment_wrapper=None, handlers=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', default='config/pickplace.yaml')
    args, _ = parser.parse_known_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    os.makedirs(args.run_dir, exist_ok=True)
    env = create_environment(config, environment_wrapper=environment_wrapper)
    if handlers is None:
        handlers = {'robot_cfg': do_robot_cfg, 'reset': do_reset, 'execute': do_execute}
    serve(args.run_dir, 'exec', {op: partial(fn, env, config=config) for op, fn in handlers.items()})


if __name__ == '__main__':
    main()

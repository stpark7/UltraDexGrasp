"""Isaac 6.0.1 executor 워커 — 파일 RPC 루프.

실행: conda run -n isaac601 python -m isaacexec.worker --run-dir outputs/pickplace/run
프로토콜: {run_dir}/exec_cmd_{seq:04d}.json 을 폴링 → 처리 → exec_res_{seq:04d}.json 원자적 기록.
ops: reset / execute / shutdown  (driver.py 참조)
"""
import argparse
import json
import os
import time

from isaacexec.sim_app import launch_app
launch_app()

import numpy as np
import yaml

from isaacexec.pickplace_env import PickPlaceEnv


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_video(images, path, fps=20):
    import subprocess
    h, w, _ = images[0].shape
    cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{w}x{h}',
           '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for im in images:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()


def do_reset(env, cmd, config):
    env.spawn_object(os.path.join(cmd['object_dir'], 'mesh', 'simplified.obj'),
                     cmd['scale'], cmd['position'], cmd['orientation_wxyz'],
                     friction=(1.5, 1.3))  # 파지 슬립 방지 (SAPIEN 기본 2.0에 준함)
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
        'T_world_base': env.robot_right_transformation.reshape(-1).tolist(),
        'table_height': env.table_height,
    }


def do_execute(env, cmd, config):
    plan = np.load(cmd['plan_npz'])
    arm_q, hand_q, stage_ids = plan['arm_q'], plan['hand_q'], plan['stage_ids']
    T = len(arm_q)
    ppcfg = config['pickplace']
    place_xy = np.array(cmd['place_xy'], dtype=float)

    obj0 = env.get_object_pose()
    left_home = env.init_qpos[0]
    images, obj_traj, q_traj = [], [], []
    moved_early = False
    max_z_rise = 0.0

    for t in range(T):
        action = np.concatenate([left_home, arm_q[t], hand_q[t]])
        env.step(action, render=True)
        images.append(env.get_rgb())
        pose = env.get_object_pose()
        obj_traj.append(pose)
        _, qr = env.get_qpos()
        q_traj.append(qr)
        max_z_rise = max(max_z_rise, pose[2] - obj0[2])
        if stage_ids[t] <= 1 and env.check_object_moved():
            moved_early = True
            break

    if not moved_early:
        # 마지막 액션 유지 1 s — 릴리즈된 물체 정착
        action = np.concatenate([left_home, arm_q[-1], hand_q[-1]])
        for _ in range(20):
            env.step(action, render=True)
            images.append(env.get_rgb())
            obj_traj.append(env.get_object_pose())

    final = env.get_object_pose()
    lifted = bool(max_z_rise > ppcfg['lift_success_thresh'])
    placed = bool(np.linalg.norm(final[:2] - place_xy) < ppcfg['place_tol_xy']
                  and abs(final[2] - obj0[2]) < 0.06)
    success = bool(lifted and placed and not moved_early)

    if images:
        save_video(images, cmd['video_path'], fps=config['run']['video_fps'])
    if cmd.get('trace_path'):
        np.savez(cmd['trace_path'],
                 qpos_right=np.array(q_traj) if q_traj else np.zeros((0, 18)),
                 object_pose=np.array(obj_traj), stage_ids=stage_ids[:len(q_traj)],
                 arm_q_cmd=arm_q, hand_q_cmd=hand_q)
    return {
        'ok': True, 'success': success, 'lifted': lifted, 'placed': placed,
        'moved_early': moved_early, 'max_z_rise': float(max_z_rise),
        'final_object_pose': final.tolist(),
        'place_err_xy': float(np.linalg.norm(final[:2] - place_xy)),
        'steps_executed': len(q_traj),
    }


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
            if op == 'reset':
                res = do_reset(env, cmd, config)
            elif op == 'execute':
                res = do_execute(env, cmd, config)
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
    print('EXEC WORKER SHUTDOWN', flush=True)


if __name__ == '__main__':
    main()

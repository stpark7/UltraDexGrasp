"""Create a small 30 Hz format example with no simulator or external assets."""
from pathlib import Path

import numpy as np

from isaacexec.dataset_io import dataset_meta, write_episode_index
from isaacexec.episode import STAGE_SETTLE, execute_plan, judge, recording_schema
from isaacexec.robot_const import (
    RB5_ARM_JOINT_ORDER, RB5_LEFT_HOME_JOINT, RB5_RIGHT_HOME_JOINT,
    XHAND_LEFT_HOME_JOINT, XHAND_RIGHT_DEFAULT_JOINT_ORDER, XHAND_RIGHT_HOME_JOINT,
)
from isaacexec.timing import resolve_timing
from util.file_rpc import write_json_atomic


_STEPS = 10  # per stage, including the settling hold
_LEFT = np.concatenate([RB5_LEFT_HOME_JOINT, XHAND_LEFT_HOME_JOINT])


class _SyntheticScene:
    """Feed scripted poses and perfect joint tracking into the real recorder."""
    control_hz, timestep, frame_skip = resolve_timing({}, control_hz=30)
    arm_joint_names = RB5_ARM_JOINT_ORDER
    hand_joint_names = XHAND_RIGHT_DEFAULT_JOINT_ORDER
    rgb_cameras = depth_cameras = ()
    cameras = {}

    def __init__(self):
        self.frame = 0
        self.q = np.concatenate([RB5_RIGHT_HOME_JOINT, XHAND_RIGHT_HOME_JOINT])
        self.qd = np.zeros(18)
        # The block rises, moves across the table, then comes to rest.
        phase = np.arange((STAGE_SETTLE + 1) * _STEPS + 1) / _STEPS
        x = np.interp(phase, [4, 5], [.2, .5])
        z = np.interp(phase, [3, 4, 5, 6], [.9, 1.05, 1.05, .9])
        self.block = np.column_stack([x, np.full_like(x, -.4), z])
        self.wrist = self.block.copy()
        self.wrist[:, 2] += np.interp(phase, [0, 1, 7, 8], [.2, .08, .08, .2])
        self.block_vel = np.gradient(self.block, axis=0) * self.control_hz
        self.wrist_vel = np.gradient(self.wrist, axis=0) * self.control_hz

    def get_object_pose(self):
        return np.r_[self.block[self.frame], 1., 0., 0., 0.]

    def get_state(self, link_wrenches):
        wrist = self.wrist[self.frame]
        velocity = self.wrist_vel[self.frame]
        return {
            'arm_q': self.q[:6], 'hand_q': self.q[6:], 'left_q': _LEFT,
            'arm_qd': self.qd[:6], 'hand_qd': self.qd[6:], 'left_qd': np.zeros(18),
            'object_pose': self.get_object_pose(), 'object_lin_vel': self.block_vel[self.frame],
            'wrist_pose': np.r_[wrist, 1., 0., 0., 0.], 'wrist_lin_vel': velocity,
            'tcp_pose': np.r_[wrist + [0, 0, .0669], 1., 0., 0., 0.], 'tcp_lin_vel': velocity,
            'object_ang_vel': np.zeros(3), 'wrist_ang_vel': np.zeros(3), 'tcp_ang_vel': np.zeros(3),
            'arm_tau': np.zeros(6), 'hand_tau': np.zeros(12),
            'wrist_wrench': np.zeros(6), 'tcp_wrench': np.zeros(6),
        }

    def step(self, command, render):
        self.frame += 1
        self.qd = (command[18:] - self.q) * self.control_hz
        self.q = command[18:]


def create_example(directory) -> Path:
    """Write one synthetic run for reading and validation. Refuse existing paths."""
    run = Path(directory)
    run.mkdir(parents=True, exist_ok=False)
    scene = _SyntheticScene()
    stages = np.repeat(np.arange(STAGE_SETTLE), _STEPS)
    phase = np.arange(1, len(stages) + 1) / _STEPS
    arm = np.tile(RB5_RIGHT_HOME_JOINT, (len(stages), 1))
    arm[:, 0] += np.interp(phase, [0, 1, 4, 5, 7, 8], [0, .1, .1, .3, .3, 0])
    grip = np.interp(phase, [1, 2, 3, 6, 7], [0, .2, .25, .25, 0])
    hand = XHAND_RIGHT_HOME_JOINT + grip[:, None]
    recorder, info = execute_plan(scene, _LEFT, arm, hand, stages, hold_steps=_STEPS,
                                  check_moved=False)
    target = [.5, -.4]
    result = judge(info, target, {'lift_success_thresh': .08, 'place_tol_xy': .04})
    result.update(num_frames=len(recorder), control_hz=scene.control_hz)
    code = 'synthetic_block'
    demo = run / code / 'ep00' / 'g00'
    result.update(recorder.save(demo, fps=scene.control_hz, place_xy=target))
    meta = dataset_meta({
        'object': code, 'episode': 0, 'grasp': 0, 'execute': result,
        'object_pose_world': info['obj0'].tolist(), 'place_xy': target,
        'object_asset': None, 'scale': 1., 'collision_approximation': None,
        'language': {'object_name': 'synthetic block', 'task': 'Move the synthetic block to the target.'},
    })
    meta['synthetic'] = True
    write_json_atomic(str(demo / 'meta.json'), meta)
    write_json_atomic(str(run / 'schema.json'), recording_schema(tactile_enabled=False))
    write_json_atomic(str(run / 'robot_cfg.json'), {
        'synthetic': True, 'physics': {'control_hz': scene.control_hz, 'physics_dt': scene.timestep,
                                       'frame_skip': scene.frame_skip},
        'right_arm': {'dof_names_canonical': scene.arm_joint_names + scene.hand_joint_names},
    })
    (run / 'config.yaml').write_text(f"""# Synthetic format example for CPU validation only.
synthetic: true
sim:
  control_hz: {scene.control_hz:g}
tactile:
  enable: false
record:
  cameras: {{}}
run:
  out_dir: outputs/examples
""", encoding='utf-8')
    write_episode_index(run)
    return run

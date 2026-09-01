"""에피소드 실행 + 데이터 기록 (executor / replay 공용).

이 모듈은 Isaac을 직접 import하지 않는다(numpy만) — env 객체(PickPlaceEnv)가 센서 읽기를 담당하고,
여기서는 "명령을 한 스텝씩 넣고 → 상태를 캡처하고 → 파일로 저장"하는 루프만 갖는다.
worker.py(데이터 생성)와 tools/replay_episode.py(재생 검증)가 같은 함수를 쓰므로 두 경로의
프레임 정렬·저장 형식이 어긋날 수 없다.

프레임 규약: 인덱스 t 의 모든 값은 "명령 t 를 적용하고 물리 frame_skip 스텝을 돌린 직후"의 측정값.
계획 T 스텝 + 정착 홀드(hold_steps, stage_id 8 'settle') 를 합쳐 N 프레임이며, trace/depth/영상의
프레임 수는 전부 N 으로 같다(moved_early 로 조기 중단되면 N < T).
"""
import os
import subprocess

import numpy as np

STAGE_NAMES = ['approach', 'close', 'squeeze', 'lift', 'transport', 'lower', 'release', 'retreat', 'settle']
STAGE_SETTLE = 8
FINGER_NAMES = ['thumb', 'index', 'mid', 'ring', 'pinky']

# trace.npz 스키마 — 키: (shape 설명, 단위, 프레임, 설명). N = 프레임 수. 자기서술용으로
# run/trace_schema.json 에 그대로 기록되고, replay_episode --check 가 키 존재/모양을 대조한다.
TRACE_SCHEMA = {
    't':                        ['(N,)', 's', '-', '제어 스텝 시각 = (t+1)/control_hz'],
    'stage_ids':                ['(N,)', '-', '-', '0..7 계획 스테이지, 8 = 계획 종료 후 정착 홀드 (stage_names 참조)'],
    'stage_names':              ['(9,)', '-', '-', 'stage_ids 의 이름'],
    'arm_joint_names':          ['(6,)', '-', '-', 'RB5 팔 관절 이름(canonical 순서)'],
    'hand_joint_names':         ['(12,)', '-', '-', 'XHand 관절 이름(XHAND default 순서)'],
    'arm_q_cmd':                ['(N,6)', 'rad', '-', '팔 관절 위치 명령 (plan.npz arm_q, 홀드 구간은 마지막 행 반복)'],
    'hand_q_cmd':               ['(N,12)', 'rad', '-', '손 관절 위치 명령'],
    'left_q_cmd':               ['(N,18)', 'rad', '-', '왼팔(팔6+손12) 위치 명령 = 홈 유지'],
    'arm_q':                    ['(N,6)', 'rad', '-', '팔 관절 위치 측정'],
    'arm_qd':                   ['(N,6)', 'rad/s', '-', '팔 관절 속도 측정'],
    'arm_tau':                  ['(N,6)', 'N·m', '-', '팔 관절 토크 (PhysX measured joint effort, 드라이브+구속 합)'],
    'hand_q':                   ['(N,12)', 'rad', '-', '손 관절 위치 측정'],
    'hand_qd':                  ['(N,12)', 'rad/s', '-', '손 관절 속도 측정'],
    'hand_tau':                 ['(N,12)', 'N·m', '-', '손 관절 토크 측정'],
    'left_q':                   ['(N,18)', 'rad', '-', '왼팔 관절 위치 측정'],
    'left_qd':                  ['(N,18)', 'rad/s', '-', '왼팔 관절 속도 측정'],
    'object_pose':              ['(N,7)', 'm, quat wxyz', 'world', '물체 rigid body 원점 pose (원점 = simplified.obj 원점, 스케일 베이크)'],
    'object_lin_vel':           ['(N,3)', 'm/s', 'world', '물체 선속도'],
    'object_ang_vel':           ['(N,3)', 'rad/s', 'world', '물체 각속도'],
    'wrist_pose':               ['(N,7)', 'm, quat wxyz', 'world', 'right_hand_link(cuRobo ee_link, 손 루트) pose'],
    'wrist_lin_vel':            ['(N,3)', 'm/s', 'world', 'right_hand_link 선속도'],
    'wrist_ang_vel':            ['(N,3)', 'rad/s', 'world', 'right_hand_link 각속도'],
    'tcp_pose':                 ['(N,7)', 'm, quat wxyz', 'world', 'tcp 링크(RB5 플랜지, 손 마운트 부모) pose'],
    'tcp_lin_vel':              ['(N,3)', 'm/s', 'world', 'tcp 선속도'],
    'tcp_ang_vel':              ['(N,3)', 'rad/s', 'world', 'tcp 각속도'],
    'wrist_wrench':             ['(N,6)', 'N, N·m', 'right_hand_link local', 'tcp→right_hand_link 고정조인트(attach_right_hand)를 통해 손에 전달되는 반력 [fx fy fz tx ty tz] = 손목 F/T 센서 등가 (로봇 링크 중력 off 이므로 중력 성분 없음)'],
    'tcp_wrench':               ['(N,6)', 'N, N·m', 'tcp local', 'link6→tcp 고정조인트(tcp_joint) 반력 = 플랜지 F/T'],
    'fingertip_contact_force':  ['(N,5,3)', 'N', 'world', '손가락별 원위지(link2 + tip) net contact force 합, 마지막 물리 서브스텝의 임펄스/physics_dt (*_tip 링크는 콜라이더가 없어 실질적으로 link2 접촉력; 테이블 접촉 포함)'],
    'finger_names':             ['(5,)', '-', '-', 'fingertip_* 의 손가락 순서'],
    'link_wrench':              ['(N,L,6)', 'N, N·m', 'link local', '오른팔 articulation 전 링크 incoming joint 반력 (link_names 순서; record.link_wrenches)'],
    'link_names':               ['(L,)', '-', '-', 'link_wrench 행 순서 (PhysX body 순서)'],
    'camera_names':             ['(C,)', '-', '-', '기록된 카메라 이름'],
    'camera_pose_<cam>':        ['(N,7)', 'm, quat wxyz', 'world (Isaac "world" axes: +X forward, +Z up)', '카메라 pose (고정 카메라도 매 프레임 기록)'],
    'camera_pose_ros_<cam>':    ['(N,7)', 'm, quat wxyz', 'world (ROS optical: +Z forward, +Y down)', '핀홀 역투영용 카메라 pose'],
    'camera_intrinsics_<cam>':  ['(3,3)', 'px', '-', '핀홀 K'],
    'camera_resolution_<cam>':  ['(2,)', 'px', '-', '(width, height)'],
    'control_hz':               ['()', 'Hz', '-', '제어(기록) 주기'],
    'physics_dt':               ['()', 's', '-', '물리 스텝'],
    'frame_skip':               ['()', '-', '-', '제어 스텝당 물리 스텝 수'],
}

DEPTH_SCHEMA = {
    'depth_mm_<cam>': ['(N,H,W)', 'mm (uint16)', 'camera', 'distance_to_image_plane. 0 = 무효/클리핑 밖'],
    'depth_scale':    ['()', 'm/unit', '-', '0.001'],
    'depth_max_m':    ['()', 'm', '-', '이 거리 이상은 0 으로 기록'],
}


def save_video(images, path, fps=20):
    h, w, _ = images[0].shape
    cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{w}x{h}',
           '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for im in images:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()


class EpisodeRecorder:
    """한 에피소드의 프레임별 상태를 버퍼에 모았다가 trace.npz / depth.npz / 영상으로 저장."""

    def __init__(self, env, record_cfg=None):
        self.env = env
        self.cfg = record_cfg or {}
        self.buf = {}
        self.rgb = {cam: [] for cam in env.rgb_cameras}
        self.depth = {cam: [] for cam in env.depth_cameras}
        self.link_wrenches = bool(self.cfg.get('link_wrenches', True))
        self.depth_max_m = float(self.cfg.get('depth_max_m', 5.0))

    def __len__(self):
        return len(self.buf.get('stage_ids', []))

    def _push(self, key, value):
        self.buf.setdefault(key, []).append(np.asarray(value))

    def capture(self, left_q_cmd, arm_q_cmd, hand_q_cmd, stage_id):
        st = self.env.get_state(link_wrenches=self.link_wrenches)
        for k, v in st.items():
            self._push(k, v)
        self._push('left_q_cmd', np.asarray(left_q_cmd, dtype=np.float32))
        self._push('arm_q_cmd', np.asarray(arm_q_cmd, dtype=np.float32))
        self._push('hand_q_cmd', np.asarray(hand_q_cmd, dtype=np.float32))
        self._push('stage_ids', np.int64(stage_id))
        for cam in self.rgb:
            self.rgb[cam].append(self.env.get_rgb(cam))
        for cam in self.depth:
            self.depth[cam].append(self.env.get_depth_mm(cam, self.depth_max_m))
        return st

    def last(self, key):
        return self.buf[key][-1]

    def arrays(self):
        out = {k: np.stack(v) for k, v in self.buf.items()}
        N = len(self)
        out['t'] = (np.arange(N, dtype=np.float64) + 1) / self.env.control_hz
        out['stage_names'] = np.array(STAGE_NAMES)
        out['finger_names'] = np.array(FINGER_NAMES)
        out['link_names'] = np.array(self.env.right_body_names)
        out['arm_joint_names'] = np.array(self.env.arm_joint_names)
        out['hand_joint_names'] = np.array(self.env.hand_joint_names)
        out['camera_names'] = np.array(list(self.env.cameras.keys()))
        for cam in self.env.cameras:
            out[f'camera_intrinsics_{cam}'] = self.env.get_camera_intrinsics(cam)
            out[f'camera_resolution_{cam}'] = np.array(self.env.get_camera_resolution(cam), dtype=np.int64)
        out['control_hz'] = np.float64(self.env.control_hz)
        out['physics_dt'] = np.float64(self.env.timestep)
        out['frame_skip'] = np.int64(self.env.frame_skip)
        return out

    def save(self, out_dir, trace_name='trace.npz', primary_video_path=None, fps=20):
        """저장 후 {상대 파일명: 종류} dict 반환. primary 카메라 영상은 primary_video_path(호출자가 이름 결정),
        나머지 카메라는 out_dir/rgb_<cam>.mp4. record.rgb_npz 면 rgb_<cam>.npz(무손실)도 남긴다."""
        files = {}
        if len(self) == 0:
            return files
        np.savez(os.path.join(out_dir, trace_name), **self.arrays())
        files[trace_name] = 'trace'
        primary = self.env.primary_camera
        for cam, frames in self.rgb.items():
            if not frames:
                continue
            if cam == primary and primary_video_path:
                path = primary_video_path
            else:
                path = os.path.join(out_dir, f'rgb_{cam}.mp4')
            save_video(frames, path, fps=fps)
            files[os.path.basename(path)] = f'rgb:{cam}'
            if self.cfg.get('rgb_npz', False):
                np.savez_compressed(os.path.join(out_dir, f'rgb_{cam}.npz'), rgb=np.stack(frames))
                files[f'rgb_{cam}.npz'] = f'rgb_lossless:{cam}'
        if any(self.depth.values()):
            d = {f'depth_mm_{cam}': np.stack(frames) for cam, frames in self.depth.items() if frames}
            d['depth_scale'] = np.float64(0.001)
            d['depth_max_m'] = np.float64(self.depth_max_m)
            np.savez_compressed(os.path.join(out_dir, 'depth.npz'), **d)
            files['depth.npz'] = 'depth'
        return files


def execute_plan(env, left_q, arm_q, hand_q, stage_ids, record_cfg=None, hold_steps=20,
                 early_stop_stage=1, check_moved=True):
    """plan 을 한 스텝씩 실행하며 기록. 반환 (recorder, info).

    info: moved_early, max_z_rise, obj0(초기 pose), final(최종 pose), steps_executed(계획 스텝 수).
    stage_id <= early_stop_stage 구간에서 물체가 움직이면(check_object_moved) 즉시 중단(홀드 없음).
    """
    T = len(arm_q)
    rec = EpisodeRecorder(env, record_cfg)
    obj0 = env.get_object_pose()
    moved_early = False
    max_z_rise = 0.0
    steps = 0
    for t in range(T):
        action = np.concatenate([left_q, arm_q[t], hand_q[t]])
        env.step(action, render=True)
        st = rec.capture(left_q, arm_q[t], hand_q[t], int(stage_ids[t]))
        steps = t + 1
        max_z_rise = max(max_z_rise, float(st['object_pose'][2] - obj0[2]))
        if check_moved and stage_ids[t] <= early_stop_stage and env.check_object_moved():
            moved_early = True
            break
    if not moved_early:
        # 마지막 액션 유지 — 릴리즈된 물체 정착
        for _ in range(hold_steps):
            action = np.concatenate([left_q, arm_q[-1], hand_q[-1]])
            env.step(action, render=True)
            rec.capture(left_q, arm_q[-1], hand_q[-1], STAGE_SETTLE)
    final = env.get_object_pose()
    return rec, {'moved_early': moved_early, 'max_z_rise': max_z_rise, 'obj0': obj0,
                 'final': final, 'steps_executed': steps}


def judge(info, place_xy, ppcfg):
    final, obj0 = info['final'], info['obj0']
    place_xy = np.asarray(place_xy, dtype=float)
    lifted = bool(info['max_z_rise'] > ppcfg['lift_success_thresh'])
    placed = bool(np.linalg.norm(final[:2] - place_xy) < ppcfg['place_tol_xy'] and abs(final[2] - obj0[2]) < 0.06)
    success = bool(lifted and placed and not info['moved_early'])
    return {'success': success, 'lifted': lifted, 'placed': placed,
            'moved_early': bool(info['moved_early']), 'max_z_rise': float(info['max_z_rise']),
            'final_object_pose': np.asarray(final).tolist(),
            'place_err_xy': float(np.linalg.norm(final[:2] - place_xy)),
            'steps_executed': int(info['steps_executed'])}

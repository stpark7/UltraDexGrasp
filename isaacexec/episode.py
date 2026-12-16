"""에피소드 실행과 데이터 기록.

이 모듈은 Isaac을 직접 import하지 않는다(numpy만) — env 객체(PickPlaceEnv)가 센서 읽기를 담당하고,
여기서는 상태를 캡처한 뒤 명령을 한 스텝씩 실행하고 결과를 파일로 저장한다.

프레임 규약(frame_convention = 'obs_before_action'): 인덱스 i 의 state/영상은 "명령 action[i] 를 넣기 직전"의
측정값이다 — 즉 (state[i], action[i]) 가 그대로 정책의 (관측, 행동) 페어다. 그래서 루프는 캡처 → 스텝 순서로 돌고,
마지막에 종단 관측 1행(stage 8, action 은 직전 명령 반복)을 더 남겨 마지막 명령의 결과도 기록한다.
계획 T 스텝 + 정착 홀드(hold_steps, stage_id 8 'settle') + 종단 1행 = N 프레임이며, episode.npz / depth / 영상의
프레임 수는 전부 N 으로 같다(moved_early 로 조기 중단되면 N < T+1).
2026-09-16 이전 데이터는 규약이 반대('obs_after_action': i 가 action[i] 실행 '직후')이고 episode.npz 에
frame_convention 키가 없다 — 그 데이터로 학습하려면 한 프레임 밀어서 써야 한다.

속도 기준점(vel_reference = 'link_origin'): object_vel/wrist_vel/tcp_vel 의 선속도는 각 pose 와 '같은 점'
(링크 원점 / 물체 메쉬 원점)에서 잰 값이다. PhysX 원값은 COM 기준이라 회전 중 pose 미분과 어긋나므로
(실측 손목 0.19 m/s, 물체 운반 구간 중앙값 0.09 m/s) 기록 시 lin_vel_at_origin 으로 되돌린다.
2026-09-16 이전 데이터는 COM 기준이고 vel_reference 키가 없다 — COM 위치도 기록돼 있지 않아 되돌릴 수 없다.
각속도는 기준점과 무관해 두 규약이 같다.

저장 형식 (에피소드 디렉터리 하나 = 데모 하나):
    episode.npz                  관측, 명령, depth (SPEC)
    meta.json                    장면, 판정, 단계 구간 (수집기가 기록)
    <cam>.mp4                    RGB (H.264, control_hz fps)
"""
import os
import subprocess

import numpy as np

from isaacexec.subtasks import SUBTASK_SPEC, build_subtasks
from isaacexec.tactile_model import TACTILE_SIGN  # numpy 만 (Isaac 무관)

STAGE_NAMES = ['approach', 'close', 'squeeze', 'lift', 'transport', 'lower', 'release', 'retreat', 'settle']
FRAME_CONVENTION = 'obs_before_action'  # episode.npz frame_convention 값 (없으면 구 규약 'obs_after_action')
VEL_REFERENCE = 'link_origin'  # episode.npz vel_reference 값 (없으면 구 규약 'com' — PhysX 원값)
# episode.npz fingertip_force_source 값 (없으면 구 규약 'physx_net_contact' — 월드, 법선만, 지금의 fingertip_physx_normal_force)
FINGERTIP_FORCE_SOURCE = 'joint_reaction'
STAGE_SETTLE = 8
FINGER_NAMES = ['thumb', 'index', 'mid', 'ring', 'pinky']

# episode.npz 스키마 — 키: (shape, 단위, 프레임, 설명). T = 프레임 수. 측정값은 전부 float32.
# 수집 시 run/schema.json에 기록한다.
# 순서 = 데이터셋 요구 항목 순서: 공통 → 행동/상태 → 위치 → 속도 → 힘/토크 → 카메라 → 이름/상수.
SPEC = {
    'timestamp':        ['(T,)', 's', '-', '프레임 시각 = i/control_hz (0부터). 인덱스 i 의 state/영상은 명령 action[i] 를 넣기 직전의 측정 (frame_convention)'],
    'stage_id':         ['(T,)', '-', '-', '0..7 계획 스테이지, 8 = 계획 종료 후 정착 홀드 (stage_names 참조)'],
    'action':           ['(T,18)', 'rad', '-', '관절 위치 명령 = 팔 6 ‖ 손 12 (state_names 순서). 프레임 i 의 관측을 보고 낸 명령 = BC 정답. 정착 홀드·마지막 종단 행은 마지막 계획 행 반복(종단 행은 관측 전용)'],
    'state':            ['(T,18)', 'rad', '-', '관절 위치 측정 = 팔 6 ‖ 손 12 (정책용 proprioception). action[i] 를 넣기 직전 값'],
    'object_pose':      ['(T,7)', 'm, quat wxyz', 'world', '물체 rigid body 원점 pose (원점 = simplified.obj 원점, 스케일 베이크)'],
    'arm_q':            ['(T,6)', 'rad', '-', 'RB5 팔 관절 위치 측정 (arm_joint_names 순서)'],
    'wrist_pose':       ['(T,7)', 'm, quat wxyz', 'world', 'right_hand_link(손 루트) pose. 회전은 USD right_hand_link 프레임 — URDF/cuRobo ee_link 대비 상수 180° 회전(R=[[0,1,0],[1,0,0],[0,0,-1]], 2026-09-15 실측), 위치는 같다'],
    'hand_q':           ['(T,12)', 'rad', '-', 'XHand 관절 위치 측정 (hand_joint_names 순서)'],
    'tcp_pose':         ['(T,7)', 'm, quat wxyz', 'world', 'tcp 링크(RB5 플랜지, 손 마운트 부모) pose'],
    'left_q':           ['(T,18)', 'rad', '-', '왼팔(팔6+손12) 관절 위치 측정 (홈 유지)'],
    'left_action':      ['(T,18)', 'rad', '-', '왼팔 관절 위치 명령 = 홈'],
    'object_vel':       ['(T,6)', 'm/s, rad/s', 'world', '물체 [선속도 3, 각속도 3] (PhysX 순간 속도). 선속도 기준점 = object_pose 와 같은 메쉬 원점 (vel_reference)'],
    'hand_qd':          ['(T,12)', 'rad/s', '-', '손 관절 속도 측정'],
    'arm_qd':           ['(T,6)', 'rad/s', '-', '팔 관절 속도 측정 (열 3:6 = wrist1~3 손목 관절 각속도)'],
    'wrist_vel':        ['(T,6)', 'm/s, rad/s', 'world', 'right_hand_link [선속도 3, 각속도 3]. 선속도 기준점 = wrist_pose 와 같은 링크 원점 (vel_reference)'],
    'tcp_vel':          ['(T,6)', 'm/s, rad/s', 'world', 'tcp 링크 [선속도 3, 각속도 3]. 선속도 기준점 = tcp_pose 와 같은 링크 원점 (vel_reference)'],
    'left_qd':          ['(T,18)', 'rad/s', '-', '왼팔 관절 속도 측정'],
    'wrist_wrench':     ['(T,6)', 'N, N·m', 'right_hand_link local', 'tcp→right_hand_link 고정조인트(attach_right_hand) 반력 [fx fy fz tx ty tz] = 손목 F/T 센서 등가. 부호 = 부모(tcp)가 자식(손)에 가하는 힘·토크, 기준점은 자식 링크 원점. 중력 on 이면 정지 시 |f| = 손 질량·g (robot_cfg.right_arm.hand_mass_kg)'],
    'tcp_wrench':       ['(T,6)', 'N, N·m', 'tcp local', 'link6→tcp 고정조인트(tcp_joint) 반력 = 플랜지 F/T. wrist_wrench 와 같은 규약이며 지탱 질량은 손 + tcp(F/T 커플러) = robot_cfg.right_arm.wrench_frame.tcp_supported_mass_kg'],
    'fingertip_force':  ['(T,5,3)', 'N', 'link2 local', '손가락별 손끝(원위지 link2)이 환경(물체·테이블)에 가하는 접촉 합력 = 법선+마찰 (finger_names 순서). 출처 = link2 incoming joint 반력에서 서브트리 자중을 뺀 값(fingertip_force_source). 월드로는 R(fingertip_pose) @ f. |f| < tactile.f_min 이면 무접촉. 2026-09-17 이전 run 은 의미가 다르다(fingertip_physx_normal_force 참조)'],
    'fingertip_cop':    ['(T,5,3)', 'm', 'link2 local', '압력중심 = 접촉 wrench (fingertip_wrench 기반 F, M) 의 작용선이 taxel 격자와 만나는 점. 무접촉이면 NaN'],
    'fingertip_wrench': ['(T,5,6)', 'N, N·m', 'link2 local', 'link2 incoming joint(joint2) 반력 원값 [fx fy fz tx ty tz] — wrist_wrench 와 같은 규약(부모→자식, 자식 원점·자식 프레임). fingertip_force 의 출처'],
    'fingertip_pose':   ['(T,5,7)', 'm, quat wxyz', 'world', '손가락별 link2(원위지) pose — fingertip_force/cop/tactile 을 월드로 옮길 때'],
    'tactile_force':    ['(T,5,120,3)', 'N', 'taxel local [n, t1, t2]', '손가락별 120 taxel 힘(합성): fingertip_force 를 접촉 기하로 taxel 에 분배. n 성분 = 누를 때 양수(tactile_sign). 링크 프레임에서 Σ_i f_i = fingertip_force 항등. taxel 위치/프레임 = run assets/tactile/taxels_right.npz (12 둘레 × 10 축, index = circ*10 + axial)'],
    'tactile_status':   ['(T,5)', 'bitmask', '-', '1 contact, 2 geometry(침투 기하 Winkler 분배), 4 cop_kernel(기하 없음/불신 → CoP 가우시안), 8 bottomed(δ > skin_h), 16 off_grid(작용선이 격자에서 멀다), 32 cop_mismatch(기하 패치 중심과 CoP 가 멀다 = 한 링크에 접촉 둘 이상, 단일 압력중심 없음) — isaacexec/tactile_model.py STATUS_BITS'],
    'tactile_diag':     ['(T,5,3)', 'm', '-', '진단 [최심 taxel 부호거리 gap_min, 작용선-격자 거리, Winkler 침하 δ]. 열별로 NaN = 해당 없음(무접촉 / 기하 없음 / geometry 분배가 아님)'],
    'fingertip_physx_normal_force': ['(T,5,3)', 'N', 'world', '(선택, record.fingertip_contact_forces) PhysX net contact force (link2+tip, 환경→손끝, 법선 성분만 — SDF 패드 쌍의 마찰은 리포트에 안 잡힘). 2026-09-17 이전 run 에서는 이 값이 fingertip_force 였다'],
    'arm_tau':          ['(T,6)', 'N·m', '-', '팔 관절 토크 (PhysX measured joint effort, 드라이브+중력보상+구속 합). 중력 on 이면 정지 시 arm_tau ≈ arm_tau_ff'],
    'hand_tau':         ['(T,12)', 'N·m', '-', '손 관절 토크 측정'],
    'arm_tau_ff':       ['(T,6)', 'N·m', '-', '(선택, sim.gravity.compensation=feedforward) 팔 중력보상 피드포워드 토크 = 마지막 물리 서브스텝의 PhysX generalized gravity force'],
    'hand_tau_ff':      ['(T,12)', 'N·m', '-', '(선택) 손 중력보상 피드포워드 토크'],
    'camera_pose_<cam>': ['(T,7)', 'm, quat wxyz', 'world (ROS optical: +Z forward, +Y down)', '카메라 pose, 매 프레임 (핀홀 역투영용; 고정 카메라도 기록)'],
    'link_wrench':      ['(T,L,6)', 'N, N·m', 'link local', '(선택, record.link_wrenches) 오른팔 articulation 전 링크 incoming joint 반력 (link_names 순서)'],
    'stage_names':      ['(9,)', '-', '-', 'stage_id 의 이름'],
    'finger_names':     ['(5,)', '-', '-', 'fingertip_* / tactile_* 의 손가락 순서 (thumb index mid ring pinky)'],
    'arm_joint_names':  ['(6,)', '-', '-', 'RB5 팔 관절 이름(canonical 순서)'],
    'hand_joint_names': ['(12,)', '-', '-', 'XHand 관절 이름(XHAND default 순서)'],
    'state_names':      ['(18,)', '-', '-', 'action/state/left_* 의 열 이름 = arm_joint_names + hand_joint_names'],
    'camera_names':     ['(C,)', '-', '-', '기록된 카메라 이름 (<cam>.mp4, camera_*_<cam>)'],
    'link_names':       ['(L,)', '-', '-', '(선택) link_wrench 행 순서 (PhysX body 순서)'],
    'camera_depth_<cam>': ['(T,H,W)', 'mm (uint16)', 'camera', '(depth) distance_to_image_plane. 0 = 무효/클리핑 밖'],
    'depth_scale':      ['()', 'm/unit', '-', '(depth) 0.001'],
    'depth_max_m':      ['()', 'm', '-', '(depth) 이 거리 이상은 0 으로 기록'],
    'camera_rgb_<cam>': ['(T,H,W,3)', 'uint8', 'camera', '(선택, record.rgb_npz) RGB 원본'],
    'camera_intrinsics_<cam>': ['(3,3)', 'px', '-', '핀홀 K'],
    'camera_resolution_<cam>': ['(2,)', 'px', '-', '(width, height)'],
    'control_hz':       ['()', 'Hz', '-', '제어(기록) 주기'],
    'physics_dt':       ['()', 's', '-', '물리 스텝'],
    'frame_skip':       ['()', '-', '-', '제어 스텝당 물리 스텝 수'],
    'frame_convention': ['()', '-', '-', "프레임 정렬 규약. 'obs_before_action' = state/영상 i 는 action[i] 를 넣기 직전의 관측(2026-09-16~). 이 키가 없는 구 데이터는 'obs_after_action' = i 가 action[i] 실행 직후"],
    'vel_reference':    ['()', '-', '-', "object_vel/wrist_vel/tcp_vel 선속도의 기준점. 'link_origin' = 각 pose 와 같은 점(링크 원점/메쉬 원점, 2026-09-16~). 이 키가 없는 구 데이터는 'com' = PhysX 원값(COM 기준)이라 pose 미분과 어긋난다 — 되돌리려면 robot_cfg.right_arm.vel_frame.com_local / meta.object_physics.com_mesh_origin 로 v_com = v_origin + w x (R @ com_local)"],
    'fingertip_force_source': ['()', '-', '-', "fingertip_force 의 출처. 'joint_reaction' = link2 incoming joint 반력 기반, link2 로컬, 법선+마찰 (2026-09-17~). 이 키가 없는 구 데이터의 fingertip_force 는 PhysX net contact force(월드, 환경→손끝, 법선만) = 지금의 fingertip_physx_normal_force"],
    'tactile_sign':     ['()', '-', '-', "'finger_on_environment' — fingertip_force/tactile_force 는 손끝이 환경에 가하는 힘 (센서가 받는 힘은 부호 반전)"],
}
# 설정에 따라 없을 수 있는 키 (record.link_wrenches / record.fingertip_contact_forces / sim.gravity.compensation / tactile.enable)
# frame_convention 은 2026-09-16 부터, fingertip_*·tactile_* 는 2026-09-17 부터 기록 — 구 데이터엔 없으므로 필수에서 뺀다
OPTIONAL_KEYS = ('camera_depth_<cam>', 'camera_rgb_<cam>', 'depth_scale', 'depth_max_m',
                 'link_wrench', 'link_names', 'fingertip_force', 'arm_tau_ff', 'hand_tau_ff', 'frame_convention',
                 'vel_reference', 'fingertip_cop', 'fingertip_wrench', 'fingertip_pose', 'tactile_force',
                 'tactile_status', 'tactile_diag', 'fingertip_physx_normal_force', 'fingertip_force_source', 'tactile_sign')
# 무접촉 프레임에서 NaN이 정상인 키
NAN_OK_KEYS = ('fingertip_cop', 'tactile_diag')


def recording_schema(tactile_enabled):
    return {'episode.npz': SPEC, 'meta.json': {'subtasks': SUBTASK_SPEC},
            'frame_convention': FRAME_CONVENTION, 'vel_reference': VEL_REFERENCE,
            'fingertip_force_source': FINGERTIP_FORCE_SOURCE if tactile_enabled else None,
            'tactile_sign': TACTILE_SIGN if tactile_enabled else None}


def lin_vel_at_origin(v_com, ang_vel, quat_wxyz, com_local):
    """PhysX 선속도(COM 기준) → 바디 원점 기준: v_origin = v_com - w x (R(q) @ com_local).

    PhysX/Isaac 은 pose 를 바디 원점(prim xform = 링크 원점 / 물체 메쉬 원점)으로 주면서 선속도는
    COM 기준으로 준다(omni.physics.tensors: "the linear component is reported with respect to the
    center of mass"). 두 점이 떨어져 있으면 회전 중 속도가 |w||r| 만큼 달라 pose 미분과 어긋나므로,
    기록 시점에 pose 와 같은 점으로 되돌린다(vel_reference = 'link_origin').
    각속도는 강체 어느 점에서 재도 같아 변환이 필요 없다. 역변환은 부호만 뒤집으면 된다.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64)
    r = np.asarray(com_local, dtype=np.float64)
    qv = q[1:]
    t = 2.0 * np.cross(qv, r)
    r_world = r + q[0] * t + np.cross(qv, t)   # R(q) @ com_local
    return np.asarray(v_com, dtype=np.float64) - np.cross(np.asarray(ang_vel, dtype=np.float64), r_world)


def save_video(images, path, fps=20):
    h, w, _ = images[0].shape
    cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{w}x{h}',
           '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for im in images:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise subprocess.CalledProcessError(p.returncode, cmd)


class EpisodeRecorder:
    """한 에피소드의 프레임별 상태를 버퍼에 모았다가 episode.npz / <cam>.mp4 로 저장."""

    def __init__(self, env, record_cfg=None):
        self.env = env
        self.cfg = record_cfg or {}
        self.buf = {}
        self.rgb = {cam: [] for cam in env.rgb_cameras}
        self.depth = {cam: [] for cam in env.depth_cameras}
        self.link_wrenches = bool(self.cfg.get('link_wrenches', False))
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
        """버퍼(env.get_state 키) → SPEC 키의 배열 dict. 측정값은 float32."""
        b = {k: np.stack(v) for k, v in self.buf.items()}
        N = len(self)

        def f32(key):
            return np.asarray(b[key], dtype=np.float32)

        def cat(*keys):
            return np.concatenate([f32(k) for k in keys], axis=-1)

        out = {
            'timestamp': np.arange(N, dtype=np.float64) / self.env.control_hz,
            'stage_id': b['stage_ids'].astype(np.int64),
            'action': cat('arm_q_cmd', 'hand_q_cmd'),
            'state': cat('arm_q', 'hand_q'),
            'object_pose': f32('object_pose'),
            'arm_q': f32('arm_q'),
            'wrist_pose': f32('wrist_pose'),
            'hand_q': f32('hand_q'),
            'tcp_pose': f32('tcp_pose'),
            'left_q': f32('left_q'),
            'left_action': f32('left_q_cmd'),
            'object_vel': cat('object_lin_vel', 'object_ang_vel'),
            'hand_qd': f32('hand_qd'),
            'arm_qd': f32('arm_qd'),
            'wrist_vel': cat('wrist_lin_vel', 'wrist_ang_vel'),
            'tcp_vel': cat('tcp_lin_vel', 'tcp_ang_vel'),
            'left_qd': f32('left_qd'),
            'wrist_wrench': f32('wrist_wrench'),
            'tcp_wrench': f32('tcp_wrench'),
            'arm_tau': f32('arm_tau'),
            'hand_tau': f32('hand_tau'),
        }
        for key in ('arm_tau_ff', 'hand_tau_ff'):
            if key in b:
                out[key] = f32(key)
        if 'fingertip_contact_force' in b:
            out['fingertip_physx_normal_force'] = f32('fingertip_contact_force')
        if 'fingertip_force' in b:
            for key in ('fingertip_wrench', 'fingertip_force', 'fingertip_cop', 'fingertip_pose', 'tactile_force', 'tactile_diag'):
                out[key] = f32(key)
            out['tactile_status'] = b['tactile_status'].astype(np.uint8)
            out['fingertip_force_source'] = np.array(FINGERTIP_FORCE_SOURCE)
            out['tactile_sign'] = np.array(TACTILE_SIGN)
        if 'link_wrench' in b:
            out['link_wrench'] = f32('link_wrench')
            out['link_names'] = np.array(self.env.right_body_names)
        for cam in self.env.cameras:
            out[f'camera_pose_{cam}'] = f32(f'camera_pose_ros_{cam}')
            out[f'camera_intrinsics_{cam}'] = self.env.get_camera_intrinsics(cam)
            out[f'camera_resolution_{cam}'] = np.array(self.env.get_camera_resolution(cam), dtype=np.int64)
        out['stage_names'] = np.array(STAGE_NAMES)
        out['finger_names'] = np.array(FINGER_NAMES)
        out['arm_joint_names'] = np.array(self.env.arm_joint_names)
        out['hand_joint_names'] = np.array(self.env.hand_joint_names)
        out['state_names'] = np.array(list(self.env.arm_joint_names) + list(self.env.hand_joint_names))
        out['camera_names'] = np.array(list(self.env.cameras.keys()))
        out['control_hz'] = np.float64(self.env.control_hz)
        out['physics_dt'] = np.float64(self.env.timestep)
        out['frame_skip'] = np.int64(self.env.frame_skip)
        out['frame_convention'] = np.array(FRAME_CONVENTION)
        out['vel_reference'] = np.array(VEL_REFERENCE)
        return out

    def save(self, out_dir, fps=20, *, place_xy=None):
        """Save sensor data and return the corresponding fields for meta.json."""
        arrays = self.arrays()
        files = {'episode.npz': 'episode'}
        metadata = {'files': files}
        if place_xy is not None:
            metadata['subtasks'] = build_subtasks(arrays['stage_id'], place_xy, FRAME_CONVENTION)
        os.makedirs(out_dir, exist_ok=True)
        for cam, frames in self.rgb.items():
            name = f'{cam}.mp4'
            save_video(frames, os.path.join(out_dir, name), fps=fps)
            files[name] = f'rgb:{cam}'
            if self.cfg.get('rgb_npz', False):
                arrays[f'camera_rgb_{cam}'] = np.stack(frames)
        if self.depth:
            arrays['depth_scale'] = np.float64(0.001)
            arrays['depth_max_m'] = np.float64(self.depth_max_m)
            for cam, frames in self.depth.items():
                arrays[f'camera_depth_{cam}'] = np.stack(frames)
        np.savez_compressed(os.path.join(out_dir, 'episode.npz'), **arrays)
        return metadata


def execute_plan(env, left_q, arm_q, hand_q, stage_ids, record_cfg=None, hold_steps=20,
                 early_stop_stage=1, check_moved=True):
    """plan 을 한 스텝씩 실행하며 기록. 반환 (recorder, info).

    프레임 i = (명령 action[i] 를 넣기 '직전'의 상태·영상, 그 명령) 이 되도록 캡처 → 스텝 순서로 돈다
    (frame_convention = 'obs_before_action', 모듈 docstring 참조). env.step 이 스텝 끝에 render 하므로
    다음 루프 머리에서 읽는 프레임은 이미 렌더된 '명령 직전' 화면이다 — 렌더 횟수는 늘지 않는다.
    리셋 직후 첫 프레임은 worker.do_reset / replay 가 reset 뒤 10회 렌더해 둔 것을 읽는다.

    info: moved_early, max_z_rise, obj0(초기 pose), final(최종 pose), final_vel, steps_executed(계획 스텝 수).
    max_z_rise/final 은 기록된 프레임에서 뽑으므로 episode.npz 와 정확히 일치한다(replay 검증이 대조).
    stage_id <= early_stop_stage 구간에서 물체가 움직이면(check_object_moved) 즉시 중단(홀드 없음).
    """
    T = len(arm_q)
    rec = EpisodeRecorder(env, record_cfg)
    render = bool(rec.rgb or rec.depth)
    obj0 = env.get_object_pose()
    moved_early = False
    steps = 0
    last = T - 1  # 마지막으로 실행한 계획 스텝 (조기 중단 시 그 지점)
    for t in range(T):
        rec.capture(left_q, arm_q[t], hand_q[t], int(stage_ids[t]))
        env.step(np.concatenate([left_q, arm_q[t], hand_q[t]]), render=render)
        steps, last = t + 1, t
        if check_moved and stage_ids[t] <= early_stop_stage and env.check_object_moved():
            moved_early = True
            break
    if not moved_early:
        # 마지막 액션 유지 — 릴리즈된 물체 정착
        for _ in range(hold_steps):
            rec.capture(left_q, arm_q[last], hand_q[last], STAGE_SETTLE)
            env.step(np.concatenate([left_q, arm_q[last], hand_q[last]]), render=render)
    # 종단 관측 — 마지막 명령의 결과. action 은 직전 명령의 반복이라 이 행은 학습 페어로 쓰지 않는다
    rec.capture(left_q, arm_q[last], hand_q[last], STAGE_SETTLE)
    z = np.stack(rec.buf['object_pose'])[:, 2].astype(np.float64)
    max_z_rise = float((z - z[0]).max())
    final = np.asarray(rec.last('object_pose'), dtype=np.float64)
    final_vel = np.concatenate((rec.last('object_lin_vel'), rec.last('object_ang_vel')))
    return rec, {'moved_early': moved_early, 'max_z_rise': max_z_rise, 'obj0': obj0,
                 'final': final, 'final_vel': final_vel, 'steps_executed': steps}


def assess_carry(buf, max_drift, lift_threshold):
    """Measure motion of the object origin in the wrist frame before release."""
    from isaacexec.ostbit import rotation_rows

    if not np.isfinite(max_drift) or max_drift <= 0:
        raise ValueError('max_carry_drift_by_code values must be positive metres')
    stages = np.asarray(buf['stage_ids'])
    # Observations precede commands. Include the observation at the first release
    # command to catch a loss on the last lowering step, then stop tracking.
    first = [np.flatnonzero(stages == sid) for sid in (3, 4, 5, 6)]
    if not all(len(ix) for ix in first):
        return {'stable': False, 'reason': 'incomplete_carry'}
    start, transport, lower, release = (ix[0] for ix in first)
    if not start < transport < lower < release:
        return {'stable': False, 'reason': 'invalid_stage_order'}
    obj = np.asarray(buf['object_pose'], dtype=float)[:, :3]
    wrist = np.asarray(buf['wrist_pose'][start:release + 1], dtype=float)
    rotations = np.array([rotation_rows(q) for q in wrist[:, 3:]])
    relative = np.einsum('nji,nj->ni', rotations, obj[start:release + 1] - wrist[:, :3])
    peak = float(np.linalg.norm(relative - relative[0], axis=1).max())
    min_rise = float(obj[transport:lower + 1, 2].min() - obj[0, 2])
    return {'stable': bool(peak <= max_drift and min_rise > lift_threshold),
            'max_drift_m': peak, 'min_transport_rise_m': min_rise}


def judge(info, place_xy, ppcfg, *, tray=None, table_height=None, object_vertices=None):
    """성공 = lifted ∧ placed ∧ ¬moved_early ∧ z_rise_ok.
    z_rise_ok: 물체가 max_z_rise_success(기본 0.5 m) 보다 높이 튀면 물리 폭발(접촉 불안정)로 보고 실패 처리 —
    계획 lift 높이는 0.15 m 라 정상 데모는 0.25 m 를 넘지 않는다."""
    final, obj0 = info['final'], info['obj0']
    place_xy = np.asarray(place_xy, dtype=float)
    lifted = bool(info['max_z_rise'] > ppcfg['lift_success_thresh'])
    xy_error = float(np.linalg.norm(final[:2] - place_xy))
    tray_placement = None
    if tray:
        from isaacexec.ostbit import FLOOR_HEIGHT, INNER_HALF_XY, mesh_bounds, rotation_rows

        bounds = mesh_bounds(object_vertices, final[3:], 1.)
        clearance = min(half - max(abs(position + lo - center), abs(position + hi - center))
                        for position, center, half, (lo, hi) in zip(final[:2], tray['center_xy'], INNER_HALF_XY, bounds))
        bottom_error = float(final[2] + bounds[2][0] - table_height - FLOOR_HEIGHT)
        upright_cos = np.dot(rotation_rows(obj0[3:])[2], rotation_rows(final[3:])[2])
        tilt_deg = float(np.degrees(np.arccos(np.clip(upright_cos, -1, 1))))
        lin_speed = float(np.linalg.norm(info['final_vel'][:3]))
        ang_speed = float(np.linalg.norm(info['final_vel'][3:]))
        tray_placement = {'clearance_m': float(clearance), 'bottom_error_m': bottom_error,
                          'tilt_deg': tilt_deg, 'linear_speed_m_s': lin_speed, 'angular_speed_rad_s': ang_speed}
        placed = bool(xy_error < ppcfg['place_tol_xy'] and clearance >= 0 and abs(bottom_error) <= .004
                      and tilt_deg <= 10 and lin_speed < .02 and ang_speed < .2)
    else:
        placed = bool(xy_error < ppcfg['place_tol_xy'] and abs(final[2] - obj0[2]) < 0.06)
    z_rise_ok = bool(info['max_z_rise'] <= ppcfg.get('max_z_rise_success', 0.5))
    success = bool(lifted and placed and not info['moved_early'] and z_rise_ok)
    return {'success': success, 'lifted': lifted, 'placed': placed,
            'moved_early': bool(info['moved_early']), 'z_rise_ok': z_rise_ok,
            'max_z_rise': float(info['max_z_rise']),
            'final_object_pose': np.asarray(final).tolist(),
            'place_err_xy': xy_error,
            **({'tray_placement': tray_placement} if tray else {}),
            'steps_executed': int(info['steps_executed'])}

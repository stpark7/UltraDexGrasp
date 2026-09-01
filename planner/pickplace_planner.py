"""BODex + cuRobo pick-and-place 플래너 (bodex conda env 전용, Isaac 비의존).

입력: executor가 준 씬 상태(물체 자세, T_world_base, 시작 관절, EE 포즈)
출력: 씬 하나당 최대 num_plans개의 20 Hz 관절 궤적 NPZ
      (arm 6 + hand 12, 스테이지 경계 포함, plan_g{K:02d}.npz)

파지 선택: EE와의 SE(3) 거리로 정렬한 뒤 grasp_min_sep_pos/rot 로 중복을 걷어낸
'다양한' 후보 목록을 만들고, 그 순서대로 계획해 성공한 것을 전부 저장한다
(하나만 고르지 않는다 — 물체당 파지/궤적 다양성이 목적).

프레임 규약:
- BODex 출력 = 구 UR5E+XHand URDF의 손 루트 링크('base') world pose (quat wxyz).
- X = bodex_wrist_offset.json 의 상수 4×4: T_world_rhl = T_world_oldbase @ X
  (rhl = SNU URDF의 right_hand_link = cuRobo ee_link).
- cuRobo는 로봇 베이스 프레임에서 동작: T_base_* = inv(T_world_base) @ T_world_*.
- 손 관절 순서는 전부 XHAND default(BODex) 순서 [thumb_bend, thumb_rota1, thumb_rota2,
  index_bend, index1, index2, mid1, mid2, ring1, ring2, pinky1, pinky2] — NPZ에 이름 명시.

스테이지: 0 approach(홈→pregrasp) / 1 close(pregrasp→grasp, 손 감김) / 2 squeeze /
3 lift / 4 transport / 5 lower / 6 release / 7 retreat
"""
from contextlib import nullcontext
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from planner.collision_policy import (
    densify_joint_paths,
    scoped_collision_activation_distance,
)

XHAND_RIGHT_DEFAULT_JOINT_ORDER = [
    'right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2',
    'right_hand_index_bend_joint', 'right_hand_index_joint1', 'right_hand_index_joint2',
    'right_hand_mid_joint1', 'right_hand_mid_joint2',
    'right_hand_ring_joint1', 'right_hand_ring_joint2',
    'right_hand_pinky_joint1', 'right_hand_pinky_joint2',
]
RB5_ARM_JOINT_ORDER = ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']
XHAND_HOME = np.array([20, 20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 20]) * np.pi / 180


def _shim_warp_torch():
    """warp 1.15에는 wp.torch 서브모듈이 없다. bodex/curobo의 world_mesh.py가
    wp.torch.device_from_torch를 호출하므로(각 1곳) 동등 API로 심을 심는다."""
    import types
    import warp as wp
    try:
        wp.torch  # noqa: B018
    except AttributeError:
        wp.torch = types.SimpleNamespace(device_from_torch=wp.device_from_torch)


def pq_to_mat(pq):
    m = np.eye(4)
    m[:3, 3] = pq[:3]
    m[:3, :3] = Rot.from_quat(pq[3:7], scalar_first=True).as_matrix()
    return m


def mat_to_pq(m):
    return np.concatenate([m[:3, 3], Rot.from_matrix(m[:3, :3]).as_quat(scalar_first=True)])


class PickPlacePlanner:
    """무거운 초기화(BODex solver, cuRobo)는 1회. plan()을 에피소드마다 호출."""

    def __init__(self, config, repo_root='.'):
        self.config = config
        # BODex는 상대경로를 자기 content/assets 기준으로 해석한다 → 전부 절대경로화
        self.repo_root = repo_root = os.path.abspath(repo_root)
        self.asset_path = os.path.join(repo_root, config['asset_path'])
        pcfg = config['planner']

        # --- BODex (반드시 cuRobo import 이전에 생성 + 1회 워밍업; rollout.py 검증 순서) ---
        _shim_warp_torch()  # bodex/curobo world_mesh가 구 API wp.torch.device_from_torch 사용
        import sys
        sys.path.insert(0, repo_root)
        from util.bodex_util import GraspSynthesizer
        self.grasp_synthesizer = GraspSynthesizer(hand=1, hand_type='xhand', dof=12,
                                                  num_grasp=pcfg['num_grasp'])
        # SAPIEN 순서 퍼뮤테이션 무력화 → 출력 손 q를 BODex(=XHAND default) 순서로 유지
        self.grasp_synthesizer.bodex_2_sim_q_idx = list(range(12))
        warm_obj = os.path.join(repo_root, config['objects']['root'], config['objects']['warmup_code'])
        self.grasp_synthesizer.synthesize_grasp(warm_obj, [0, 0, 0, 1, 0, 0, 0], 1.0)

        # --- cuRobo ---
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.util_file import load_yaml
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
        self.torch = torch
        self.RobotConfig = RobotConfig
        self._last_status = 'unknown'
        self.load_yaml = load_yaml
        self.tensor_args = TensorDeviceType('cuda:0')

        self.robot_yml = os.path.join(self.asset_path, pcfg['curobo_robot_config'])
        off = json.load(open(os.path.join(self.asset_path, pcfg['bodex_wrist_offset'])))
        self.X_wrist = np.array(off['matrix']).reshape(4, 4)

        hand_home_lock = dict(zip(XHAND_RIGHT_DEFAULT_JOINT_ORDER, XHAND_HOME.tolist()))

        cfg = self._robot_cfg_dict(lock_joints=hand_home_lock)
        ik_config = IKSolverConfig.load_from_robot_config(
            RobotConfig.from_dict(cfg), None, tensor_args=self.tensor_args,
            position_threshold=0.001, rotation_threshold=0.01, use_cuda_graph=False)
        self.ik_solver = IKSolver(ik_config)

        dummy_world = {'cuboid': {'table': {'dims': [3.0, 3.0, 0.2], 'pose': [0, 0, -0.1, 1, 0, 0, 0]}}}
        cfg = self._robot_cfg_dict(lock_joints=hand_home_lock)
        mg_config = MotionGenConfig.load_from_robot_config(
            RobotConfig.from_dict(cfg), dummy_world, tensor_args=self.tensor_args,
            interpolation_dt=0.05, collision_activation_distance=0.01, trajopt_tsteps=32,
            self_collision_check=True, position_threshold=0.001, rotation_threshold=0.01,
            collision_cache={'obb': 10, 'mesh': 10}, project_pose_to_goal_frame=False)
        self.motion_gen = MotionGen(mg_config)
        self.motion_gen.warmup()

        cfg = self._robot_cfg_dict(lock_joints=None)  # 18-DoF 충돌 질의용
        audit_activation = float(pcfg.get('near_table_collision_activation_distance', 0.001))
        rw_config = RobotWorldConfig.load_from_config(
            cfg, dummy_world, collision_activation_distance=audit_activation)
        self.robot_world = RobotWorld(rw_config)
        self.robot_world.clear_world_cache()
        self.rw_hand_names = list(self.robot_world.kinematics.joint_names)[-12:]
        self.hand_default_2_rw = [XHAND_RIGHT_DEFAULT_JOINT_ORDER.index(n) for n in self.rw_hand_names]

    def _robot_cfg_dict(self, lock_joints=None):
        cfg = self.load_yaml(self.robot_yml)['robot_cfg']
        cfg['kinematics']['urdf_path'] = os.path.join(self.asset_path, cfg['kinematics']['urdf_path'])
        cfg['kinematics']['asset_root_path'] = os.path.join(self.asset_path, cfg['kinematics']['asset_root_path'])
        if lock_joints is not None:
            cfg['kinematics']['lock_joints'] = dict(lock_joints)
        return cfg

    def _relock_motion_gen_hand(self, hand_q_default):
        lock = dict(zip(XHAND_RIGHT_DEFAULT_JOINT_ORDER, np.asarray(hand_q_default, dtype=float).tolist()))
        cfg = self._robot_cfg_dict(lock_joints=lock)
        robot_cfg = self.RobotConfig.from_dict(cfg, self.motion_gen.tensor_args)
        self.motion_gen.kinematics.update_kinematics_config(robot_cfg.kinematics.kinematics_config)

    def _plan_arm_stage(self, start_q, goal_pq, hand_lock_q, world_dict,
                        Pose, JointState, plan_cfg, WorldConfig,
                        collision_activation_distance=None):
        """Plan one six-DoF arm stage with an explicitly selected world and hand lock."""
        torch = self.torch
        self.motion_gen.reset(reset_seed=False)
        self.motion_gen.clear_world_cache()
        if world_dict is not None:
            self.motion_gen.update_world(WorldConfig.from_dict(world_dict))
        self._relock_motion_gen_hand(hand_lock_q)
        start_np = np.asarray(start_q, dtype=np.float32)
        start = JointState.from_position(torch.from_numpy(start_np).unsqueeze(0).cuda())
        goal = Pose.from_list(np.asarray(goal_pq, dtype=float).tolist())
        activation_scope = (
            scoped_collision_activation_distance(
                self.motion_gen, collision_activation_distance)
            if collision_activation_distance is not None
            else nullcontext()
        )
        with activation_scope:
            res = self.motion_gen.plan_single(start, goal, plan_cfg)
        if not bool(res.success):
            self._last_status = str(
                getattr(res, 'status', None) or 'unknown').split('.')[-1]
            return None
        q = res.get_interpolated_plan().position.cpu().numpy()
        return q[1:] if len(q) > 1 else q

    def _audit_stage_path(self, stage_id, stage_name, arm_q, hand_q,
                          world_dict, WorldConfig):
        """Audit the actual moving arm+hand path against one non-empty world."""
        if world_dict is None:
            raise ValueError('world_dict is required for collision audit')
        max_step = float(
            self.config['planner'].get('collision_audit_max_joint_step', 0.02))
        dense_arm, dense_hand = densify_joint_paths(arm_q, hand_q, max_step)

        self.robot_world.clear_world_cache()
        self.robot_world.update_world(WorldConfig.from_dict(world_dict))
        hand_rw = dense_hand[:, self.hand_default_2_rw]
        q18_np = np.concatenate([dense_arm, hand_rw], axis=-1).astype(np.float32)
        q18 = self.tensor_args.to_device(self.torch.from_numpy(q18_np)).contiguous()
        d_world, d_self = self.robot_world.get_world_self_collision_distance_from_joints(q18)
        prefix = f'audit_s{stage_id}_{stage_name}'
        if bool(self.torch.any(d_world > 0).item()):
            return f'{prefix}_world_collision'
        if bool(self.torch.any(d_self > 0).item()):
            return f'{prefix}_self_collision'
        return None

    # ---------- 메인 ----------

    def plan(self, scene):
        """scene: dict with keys
        object_dir, object_scale, object_pose_world (7 wxyz), T_world_base (4x4 list),
        start_arm_q (6), ee_pose_world (7 wxyz), place_xy (2), table_height,
        plan_dir (NPZ 출력 디렉터리; 없으면 plan_path의 상위 디렉터리)
        returns {ok: True, plans: [{plan_path, grasp_rank, grasp_index, ee_pose_dist,
                 grasp_pose_world, stage_lengths}, ...], num_candidates, num_selected,
                 attempts, failures, plan_seconds}  또는 {ok: False, reason, ...}
        NPZ는 plan_dir/plan_g{K:02d}.npz (K = 성공 순서, 0..num_plans-1).
        """
        torch = self.torch
        from curobo.types.math import Pose
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        from curobo.geom.types import WorldConfig

        pcfg = self.config['planner']
        T_wb = np.array(scene['T_world_base']).reshape(4, 4)
        T_bw = np.linalg.inv(T_wb)
        table_h = scene['table_height']
        obj_pose_w = np.array(scene['object_pose_world'], dtype=float)
        start_arm_q = np.array(scene['start_arm_q'], dtype=float)

        def world_pq_to_base(pq):
            return mat_to_pq(T_bw @ pq_to_mat(pq))

        # 월드 모델(베이스 프레임)
        table_world = np.array([0.55, 0.0, table_h - 0.1, 1, 0, 0, 0], dtype=float)
        table_base = world_pq_to_base(table_world)
        mesh_path = os.path.join(scene['object_dir'], 'mesh', 'simplified.obj')
        obj_base = world_pq_to_base(obj_pose_w)
        world_with_obj = {
            'mesh': {'object': {'pose': obj_base.tolist(), 'file_path': mesh_path,
                                'scale': [scene['object_scale']] * 3}},
            'cuboid': {'table': {'dims': [3.0, 3.0, 0.2], 'pose': table_base.tolist()}},
        }
        world_table_only = {'cuboid': {'table': {'dims': [3.0, 3.0, 0.2], 'pose': table_base.tolist()}}}

        # --- 1) BODex 파지 합성 (world frame, old-base 규약) ---
        data_all = self.grasp_synthesizer.synthesize_grasp(
            scene['object_dir'], obj_pose_w.tolist(), scene['object_scale'])
        if len(data_all) == 0:
            return {'ok': False, 'reason': 'bodex_empty'}

        # pregrasp 보정 (old-base 프레임, rollout.py hand==1 로직 그대로)
        d_hand = -np.array(pcfg['approach_dir_hand_frame'], dtype=float)
        d_hand = d_hand / np.linalg.norm(d_hand)
        grasp_dir = Rot.from_quat(data_all[:, 0, 1, 3:7], scalar_first=True).as_matrix() @ d_hand
        data_all[:, 0, 0, :3] = data_all[:, 0, 1, :3] - pcfg['pregrasp_distance'] * grasp_dir
        data_all[:, 0, 0, 3:7] = data_all[:, 0, 1, 3:7]

        # --- 2) old-base world → rhl base-frame 포즈 변환 ---
        N = data_all.shape[0]
        key_pose_base = np.zeros((N, 3, 7), dtype=float)  # 키프레임 0/1/2 × (pos, quat wxyz)
        for k in range(3):
            for i in range(N):
                key_pose_base[i, k] = mat_to_pq(T_bw @ pq_to_mat(data_all[i, 0, k, :7]) @ self.X_wrist)

        # --- 3) 필터: pregrasp IK → pregrasp 충돌 → grasp IK ---
        self.robot_world.clear_world_cache()
        self.robot_world.update_world(WorldConfig.from_dict(world_with_obj))

        goal = Pose.from_batch_list(key_pose_base[:, 0].tolist(), self.tensor_args)
        res = self.ik_solver.solve_batch(goal)
        keep = res.success.squeeze(-1).cpu().numpy()
        if keep.sum() == 0:
            return {'ok': False, 'reason': 'pregrasp_ik_empty'}
        q_arm_pregrasp = res.solution[res.success].reshape(-1, 6)
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]

        hand_grasp_q = data_all[:, 0, 1, 7:]  # XHAND default 순서
        q_hand_rw = hand_grasp_q[:, self.hand_default_2_rw]
        q18 = torch.cat([q_arm_pregrasp, torch.from_numpy(q_hand_rw).float().cuda()], dim=-1)
        d_world, d_self = self.robot_world.get_world_self_collision_distance_from_joints(q18)
        keep = (d_world <= 0).cpu().numpy()
        if keep.sum() == 0:
            return {'ok': False, 'reason': 'pregrasp_collision_empty'}
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]

        goal = Pose.from_batch_list(key_pose_base[:, 1].tolist(), self.tensor_args)
        res = self.ik_solver.solve_batch(goal)
        keep = res.success.squeeze(-1).cpu().numpy()
        if keep.sum() == 0:
            return {'ok': False, 'reason': 'grasp_ik_empty'}
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]

        # --- 4) 랭킹 (현재 EE와의 포즈 거리; world frame) + 다양성 선별 ---
        ee_w = np.array(scene['ee_pose_world'], dtype=float)
        grasp_rhl_w = np.zeros((len(data_all), 7))
        for i in range(len(data_all)):
            grasp_rhl_w[i] = mat_to_pq(pq_to_mat(data_all[i, 0, 1, :7]) @ self.X_wrist)
        pos_d = np.linalg.norm(grasp_rhl_w[:, :3] - ee_w[:3], axis=-1)
        rot_d = np.abs((Rot.from_quat(ee_w[3:], scalar_first=True).inv()
                        * Rot.from_quat(grasp_rhl_w[:, 3:], scalar_first=True)).magnitude())
        order = np.argsort(pos_d + rot_d)
        selected = self._select_diverse(order, grasp_rhl_w)

        # --- 5) 선별 후보를 순회하며 스테이지 계획, 성공분을 전부 저장 ---
        num_plans = int(pcfg.get('num_plans', 1))
        budget = float(pcfg.get('plan_time_budget', 0)) or float('inf')
        plan_dir = scene.get('plan_dir') or os.path.dirname(os.path.abspath(scene['plan_path']))
        t0 = time.time()
        plans, failures, attempts = [], {}, 0
        status_counts = {}  # '<stage>:<cuRobo MotionGenStatus>' → 횟수 (실패 원인 진단용)

        for cand_rank, ci in enumerate(selected):
            if len(plans) >= num_plans or time.time() - t0 > budget:
                break
            attempts += 1
            traj = self._plan_stages(int(ci), data_all, key_pose_base, start_arm_q,
                                     obj_pose_w, scene, world_with_obj, world_table_only,
                                     Pose, JointState, MotionGenPlanConfig, WorldConfig)
            if not traj.get('ok'):
                reason = traj.get('reason', 'unknown')
                failures[reason] = failures.get(reason, 0) + 1
                key = f"{reason}:{traj.get('status', 'unknown')}"
                status_counts[key] = status_counts.get(key, 0) + 1
                continue
            path = os.path.join(plan_dir, f'plan_g{len(plans):02d}.npz')
            np.savez(path,
                     arm_q=traj['arm_q'], hand_q=traj['hand_q'], stage_ids=traj['stage_ids'],
                     arm_joint_names=np.array(RB5_ARM_JOINT_ORDER),
                     hand_joint_names=np.array(XHAND_RIGHT_DEFAULT_JOINT_ORDER),
                     # 파지 키프레임 [pregrasp, grasp, squeeze]: 손목 world pose(7), 손 q(12), 팔 q(6)
                     key_names=np.array(['pregrasp', 'grasp', 'squeeze']),
                     key_wrist_pose_world=traj['key_wrist_pose_world'],
                     key_hand_q=traj['key_hand_q'], key_arm_q=traj['key_arm_q'])
            plans.append({
                'plan_path': path,
                'grasp_rank': cand_rank,                       # 다양성 선별 목록 내 순위
                'grasp_index': int(ci),                        # 필터 통과 후보 배열 인덱스
                'ee_pose_dist': float(pos_d[ci] + rot_d[ci]),  # 랭킹 점수 (m + rad)
                'grasp_pose_world': np.round(grasp_rhl_w[ci], 6).tolist(),
                'stage_lengths': traj['stage_lengths'],
                'keyframes': {name: {'wrist_pose_world': np.round(traj['key_wrist_pose_world'][k], 6).tolist(),
                                     'hand_q': np.round(traj['key_hand_q'][k], 6).tolist(),
                                     'arm_q': np.round(traj['key_arm_q'][k], 6).tolist()}
                              for k, name in enumerate(['pregrasp', 'grasp', 'squeeze'])},
            })

        common = {'num_candidates': int(len(data_all)), 'num_selected': len(selected),
                  'attempts': attempts, 'failures': failures, 'status_counts': status_counts,
                  'plan_seconds': round(time.time() - t0, 1)}
        if not plans:
            worst = max(failures, key=failures.get) if failures else 'no_candidate'
            return dict(common, ok=False, reason=f'all_candidates_failed:{worst}')
        return dict(common, ok=True, plans=plans)

    def _select_diverse(self, order, grasp_rhl_w):
        """EE 거리순(order)으로 훑되, 이미 뽑은 파지와 위치·회전이 **둘 다** 임계 이내인
        후보는 중복으로 보고 버린다. BODex 100개 중 상위권이 사실상 같은 파지로 채워지는
        것을 막는 장치. 임계 0이면 필터 없이 거리순 상위 max_candidates_try개."""
        pcfg = self.config['planner']
        min_pos = float(pcfg.get('grasp_min_sep_pos', 0.0))
        min_rot = float(pcfg.get('grasp_min_sep_rot_deg', 0.0)) * np.pi / 180
        max_sel = int(pcfg['max_candidates_try'])
        if min_pos <= 0 and min_rot <= 0:
            return [int(i) for i in order[:max_sel]]
        rots = Rot.from_quat(grasp_rhl_w[:, 3:], scalar_first=True)
        sel = []
        for idx in order:
            i = int(idx)
            dup = any(np.linalg.norm(grasp_rhl_w[i, :3] - grasp_rhl_w[j, :3]) < min_pos
                      and abs((rots[j].inv() * rots[i]).magnitude()) < min_rot for j in sel)
            if not dup:
                sel.append(i)
                if len(sel) >= max_sel:
                    break
        return sel

    def _plan_stages(self, ci, data_all, key_pose_base, start_arm_q, obj_pose_w, scene,
                     world_with_obj, world_table_only, Pose, JointState, MotionGenPlanConfig, WorldConfig):
        pcfg = self.config['planner']
        T_wb = np.array(scene['T_world_base']).reshape(4, 4)
        T_bw = np.linalg.inv(T_wb)

        key_qposes = data_all[ci, 0, :, 7:].copy()  # (3,12) XHAND default
        # rollout.py:185-190 손 키프레임 마사지
        more_open = np.where(np.abs(XHAND_HOME) < np.abs(key_qposes[1]), XHAND_HOME, key_qposes[1])
        key_qposes[1] = key_qposes[0]                      # grasp := BODex frame-0 qpos
        key_qposes[0] = key_qposes[1] - (key_qposes[1] - more_open) * 2 / 3  # pregrasp := 2/3-open
        pregrasp_pose, grasp_pose = key_pose_base[ci, 0], key_pose_base[ci, 1]

        def base_translate(pq, dxyz_world):
            m = pq_to_mat(pq)
            m_w = T_wb @ m
            m_w[:3, 3] += np.asarray(dxyz_world)
            return mat_to_pq(T_bw @ m_w)

        lift_pose = base_translate(grasp_pose, [0, 0, pcfg['lift_height']])
        dxy = np.array([scene['place_xy'][0] - obj_pose_w[0], scene['place_xy'][1] - obj_pose_w[1], 0.0])
        transport_pose = base_translate(lift_pose, dxy)
        lower_pose = base_translate(transport_pose, [0, 0, -(pcfg['lift_height'] - pcfg['place_hover'])])
        retreat_pose = base_translate(lower_pose, [0, 0, pcfg['retreat_height']])

        plan_cfg = MotionGenPlanConfig(max_attempts=120, timeout=30.0, enable_graph_attempt=10, ik_fail_return=5)

        def plan_arm(start_q, goal_pq, hand_lock_q, world_dict,
                     collision_activation_distance=None):
            return self._plan_arm_stage(
                start_q, goal_pq, hand_lock_q, world_dict,
                Pose, JointState, plan_cfg, WorldConfig,
                collision_activation_distance=collision_activation_distance)

        def audit_stage(stage_id, stage_name, start_arm, arm, hand_start, hand_end,
                        world_dict):
            audit_arm = np.vstack([np.asarray(start_arm, dtype=float), arm])
            audit_hand = np.linspace(hand_start, hand_end, len(arm) + 1)
            return self._audit_stage_path(
                stage_id, stage_name, audit_arm, audit_hand, world_dict, WorldConfig)

        stages = []  # (stage_id, arm (T,6), hand_target (12), hand_start (12))
        hand_home = XHAND_HOME.copy()
        near_table_activation = float(
            pcfg.get('near_table_collision_activation_distance', 0.001))

        arm0 = plan_arm(start_arm_q, pregrasp_pose, key_qposes[0], world_with_obj)
        if arm0 is None:
            return {'ok': False, 'reason': 'plan_s0_approach', 'status': self._last_status}
        reason = audit_stage(
            0, 'approach', start_arm_q, arm0, hand_home, key_qposes[0], world_with_obj)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((0, arm0, hand_home, key_qposes[0]))

        arm1 = plan_arm(
            arm0[-1], grasp_pose, key_qposes[0], world_table_only,
            collision_activation_distance=near_table_activation)
        if arm1 is None:
            return {'ok': False, 'reason': 'plan_s1_close', 'status': self._last_status}
        reason = audit_stage(
            1, 'close', arm0[-1], arm1, key_qposes[0], key_qposes[1], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((1, arm1, key_qposes[0], key_qposes[1]))

        n2 = 12
        arm2 = np.tile(arm1[-1], (n2, 1))
        reason = audit_stage(
            2, 'squeeze', arm1[-1], arm2, key_qposes[1], key_qposes[2], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((2, arm2, key_qposes[1], key_qposes[2]))

        arm3 = plan_arm(
            arm1[-1], lift_pose, key_qposes[2], world_table_only,
            collision_activation_distance=near_table_activation)
        if arm3 is None:
            return {'ok': False, 'reason': 'plan_s3_lift', 'status': self._last_status}
        reason = audit_stage(
            3, 'lift', arm1[-1], arm3, key_qposes[2], key_qposes[2], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((3, arm3, key_qposes[2], key_qposes[2]))

        arm4 = plan_arm(arm3[-1], transport_pose, key_qposes[2], world_table_only)
        if arm4 is None:
            return {'ok': False, 'reason': 'plan_s4_transport', 'status': self._last_status}
        reason = audit_stage(
            4, 'transport', arm3[-1], arm4,
            key_qposes[2], key_qposes[2], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((4, arm4, key_qposes[2], key_qposes[2]))

        arm5 = plan_arm(
            arm4[-1], lower_pose, key_qposes[2], world_table_only,
            collision_activation_distance=near_table_activation)
        if arm5 is None:
            return {'ok': False, 'reason': 'plan_s5_lower', 'status': self._last_status}
        reason = audit_stage(
            5, 'lower', arm4[-1], arm5,
            key_qposes[2], key_qposes[2], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((5, arm5, key_qposes[2], key_qposes[2]))

        n6 = 15
        arm6 = np.tile(arm5[-1], (n6, 1))
        reason = audit_stage(
            6, 'release', arm5[-1], arm6,
            key_qposes[2], key_qposes[0], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((6, arm6, key_qposes[2], key_qposes[0]))

        arm7 = plan_arm(
            arm5[-1], retreat_pose, key_qposes[0], world_table_only,
            collision_activation_distance=near_table_activation)
        if arm7 is None:
            return {'ok': False, 'reason': 'plan_s7_retreat', 'status': self._last_status}
        reason = audit_stage(
            7, 'retreat', arm5[-1], arm7,
            key_qposes[0], key_qposes[0], world_table_only)
        if reason:
            return {'ok': False, 'reason': reason, 'status': 'collision'}
        stages.append((7, arm7, key_qposes[0], key_qposes[0]))

        arm_q, hand_q, stage_ids, stage_lengths = [], [], [], {}
        for sid, arm, h_start, h_end in stages:
            T = len(arm)
            arm_q.append(arm)
            hand_q.append(np.linspace(h_start, h_end, T + 1)[1:])
            stage_ids.append(np.full(T, sid, dtype=np.int64))
            stage_lengths[sid] = T
        # 키프레임(pregrasp/grasp/squeeze): 손목(right_hand_link) world pose, 손 q(XHAND default), 팔 q
        key_wrist_world = np.stack([mat_to_pq(T_wb @ pq_to_mat(key_pose_base[ci, k])) for k in range(3)])
        key_arm_q = np.stack([arm0[-1], arm1[-1], arm1[-1]])
        return {'ok': True,
                'arm_q': np.concatenate(arm_q).astype(np.float32),
                'hand_q': np.concatenate(hand_q).astype(np.float32),
                'stage_ids': np.concatenate(stage_ids),
                'stage_lengths': stage_lengths,
                'key_wrist_pose_world': key_wrist_world.astype(np.float64),
                'key_hand_q': key_qposes.astype(np.float32),
                'key_arm_q': key_arm_q.astype(np.float32)}

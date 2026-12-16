"""BODex + cuRobo pick-and-place 플래너 (bodex conda env 전용, Isaac 비의존).

입력: executor가 준 씬 상태(물체 자세, T_world_base, 시작 관절, EE 포즈)
출력: 씬별 sim.control_hz 관절 궤적 NPZ (num_plans로 개수 제한 가능)
      (arm 6 + hand 12, 스테이지 경계 포함, plan_g{K:02d}.npz)

파지 선택: BODex는 최대 wrench 잔차 순서, 보정된 그릇 파지는 접근 방향 순서를 사용한다.
기본 설정은 모든 유효 후보를 검사한다. 손목 거리는 진단용으로만 기록한다.

프레임 규약:
- BODex 출력 = XHand 손 루트 링크('base')의 월드 자세 (quat wxyz).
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

from isaacexec.robot_const import (
    RB5_ARM_JOINT_ORDER,
    XHAND_RIGHT_DEFAULT_JOINT_ORDER,
    XHAND_RIGHT_HOME_JOINT as XHAND_HOME,
)
from isaacexec.timing import resolve_timing
from planner.bowl import SQUEEZE_SCALE, bowl_candidates, close_path_ok, use_bowl_profile, wrist_path_ok
from planner.collision_policy import (
    densify_joint_paths,
    scoped_collision_activation_distance,
    select_squeeze_scales,
)


def _shim_warp_torch():
    """warp 1.15에는 wp.torch 서브모듈이 없다. bodex/curobo의 world_mesh.py가
    wp.torch.device_from_torch를 호출하므로(각 1곳) 동등 API로 심을 심는다."""
    import types
    import warp as wp
    try:
        wp.torch  # noqa: B018
    except AttributeError:
        wp.torch = types.SimpleNamespace(device_from_torch=wp.device_from_torch)


CLOSE_HAND_LOCKS = ('grasp', 'pregrasp')
# 키가 없는 옛 run config 는 2026-09-19 이전 동작(pregrasp 잠금, s=1)으로 재현된다.
LEGACY_CLOSE_HAND_LOCK = 'pregrasp'
LEGACY_SQUEEZE_SCALES = (1.0,)


def rank_grasps(grasp_errors, order='ascending'):
    """Rank by worst target wrench residual, retaining BODex order for ties."""
    if order not in ('ascending', 'descending'):
        raise ValueError('planner.grasp_error_order must be ascending or descending')
    scores = np.max(grasp_errors, axis=-1)
    finite = np.flatnonzero(np.isfinite(grasp_errors).all(axis=-1))
    values = scores[finite]
    indices = np.argsort(-values if order == 'descending' else values, kind='stable')
    return finite[indices], scores


def close_hand_lock_q(pcfg, key_qposes):
    """close 스테이지 cuRobo 손 잠금 자세: planner.close_hand_lock = grasp(q0) | pregrasp(2/3-open)."""
    mode = pcfg.get('close_hand_lock', LEGACY_CLOSE_HAND_LOCK)
    if mode not in CLOSE_HAND_LOCKS:
        raise ValueError(f'planner.close_hand_lock must be one of {CLOSE_HAND_LOCKS}, got {mode!r}')
    return key_qposes[1] if mode == 'grasp' else key_qposes[0]


def pq_to_mat(pq):
    m = np.eye(4)
    m[:3, 3] = pq[:3]
    m[:3, :3] = Rot.from_quat(pq[3:7], scalar_first=True).as_matrix()
    return m


def mat_to_pq(m):
    return np.concatenate([m[:3, 3], Rot.from_matrix(m[:3, :3]).as_quat(scalar_first=True)])


class PickPlacePlanner:
    """무거운 초기화(BODex solver, cuRobo)는 1회. plan()을 에피소드마다 호출."""

    fingertip_collision = None

    def __init__(self, config, repo_root='.'):
        self.config = config
        # BODex는 상대경로를 자기 content/assets 기준으로 해석한다 → 전부 절대경로화
        repo_root = os.path.abspath(repo_root)
        self.asset_path = os.path.join(repo_root, config.get('asset_path', 'asset'))
        pcfg = config['planner']

        # --- BODex (cuRobo import 전에 첫 solve까지 완료해야 한다) ---
        from ultradexgrasp.core.assets import resolve_warmup_object_dir

        warm_obj = resolve_warmup_object_dir(config, repo_root=repo_root)
        _shim_warp_torch()  # bodex/curobo world_mesh가 구 API wp.torch.device_from_torch 사용
        from util.bodex_util import GraspSynthesizer
        self.grasp_synthesizer = GraspSynthesizer(num_grasp=pcfg['num_grasp'])
        objects = config['objects']
        warm_scale = (objects.get('scale_by_code') or {}).get(objects.get('warmup_code'), 1.0)
        self.grasp_synthesizer.synthesize_grasp(warm_obj, [0, 0, 0, 1, 0, 0, 0], warm_scale)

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

        tip_mode = pcfg.get('fingertip_self_collision', 'sphere')
        if tip_mode == 'convex_hull':
            from planner.fingertip_collision import FingertipCollision

            sim = config['sim']
            self.fingertip_collision = FingertipCollision(
                self.load_yaml(self.robot_yml)['robot_cfg']['kinematics'],
                os.path.join(self.asset_path, sim['scene_usd']), sim['right_ee_prim'],
                np.asarray(off['basis_change_M'], dtype=float))
        elif tip_mode != 'sphere':
            raise ValueError('planner.fingertip_self_collision must be convex_hull or sphere')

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
            interpolation_dt=1 / resolve_timing(config)[0], collision_activation_distance=0.01, trajopt_tsteps=32,
            # Preserve the legacy optimizer time floor independently of output sampling.
            minimum_trajectory_dt=max(0.05, 1 / resolve_timing(config)[0]),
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
        if self.fingertip_collision is not None:
            self.fingertip_collision.configure(cfg['kinematics'], audit=lock_joints is None)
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
                          world_dict, WorldConfig, *, hold_orientation=False):
        """Audit the planned arm and hand geometry against one non-empty world."""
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
        state = self.robot_world.get_kinematics(q18)
        d_world = self.robot_world.get_collision_distance(state.link_spheres_tensor.unsqueeze(1))
        prefix = f'audit_s{stage_id}_{stage_name}'
        if bool(self.torch.any(d_world > 0).item()):
            return f'{prefix}_world_collision'
        if self._self_collision_mask(state).any():
            return f'{prefix}_self_collision'
        if hold_orientation:
            if not wrist_path_ok(state.ee_quaternion.cpu().numpy()):
                return f'{prefix}_wrist_rotation'
            if stage_name == 'close' and not close_path_ok(state.ee_position.cpu().numpy()):
                return f'{prefix}_approach_deviation'
        return None

    def _self_collision_mask(self, state):
        spheres = state.link_spheres_tensor.unsqueeze(1)
        costs = self.robot_world.get_self_collision_distance(spheres).flatten().cpu().numpy()
        if not np.isfinite(costs).all():
            raise ValueError('Invalid cuRobo self-collision result')
        hits = costs > 0
        if self.fingertip_collision is not None:
            hits |= self.fingertip_collision.collides(state)
        return hits

    def audit_recording(self, episode_path):
        """Check every recorded right-arm and hand observation in cuRobo joint order."""
        with np.load(episode_path, allow_pickle=False) as episode:
            arm = episode['arm_q']
            hand = episode['hand_q']
            if (episode['arm_joint_names'].tolist() != list(RB5_ARM_JOINT_ORDER)
                    or episode['hand_joint_names'].tolist() != list(XHAND_RIGHT_DEFAULT_JOINT_ORDER)):
                raise ValueError('Unexpected recorded joint order')
        if not len(arm) or arm.shape != (len(arm), 6) or hand.shape != (len(arm), 12):
            raise ValueError('Invalid recorded arm or hand shape')
        # Isaac's index abduction axis is reversed relative to the right-hand URDF.
        # Convert observations only. Commands and stored observations stay untouched.
        hand[:, XHAND_RIGHT_DEFAULT_JOINT_ORDER.index('right_hand_index_bend_joint')] *= -1
        joints = np.column_stack((arm, hand[:, self.hand_default_2_rw])).astype(np.float32)
        if not np.isfinite(joints).all():
            raise ValueError('Non-finite joint observation')
        q = self.tensor_args.to_device(self.torch.from_numpy(joints)).contiguous()
        mask = self._self_collision_mask(self.robot_world.get_kinematics(q))
        if len(mask) != len(arm):
            raise ValueError('Invalid cuRobo self-collision result')
        hits = np.flatnonzero(mask)
        return dict(ok=True, frames=len(arm), collision_frames=len(hits),
                    first_frame=int(hits[0]) if len(hits) else None)

    def _hand_self_collides(self, arm_q, q_hand_default, world_dict, WorldConfig):
        """Batch of hand q (M,12, XHAND default) at one arm q → self-collision flags (M,)."""
        self.robot_world.clear_world_cache()
        self.robot_world.update_world(WorldConfig.from_dict(world_dict))
        q_hand_rw = np.asarray(q_hand_default, dtype=np.float32)[:, self.hand_default_2_rw]
        q_arm = np.broadcast_to(np.asarray(arm_q, dtype=np.float32), (len(q_hand_rw), 6))
        q18_np = np.ascontiguousarray(np.concatenate([q_arm, q_hand_rw], axis=-1))
        q18 = self.tensor_args.to_device(self.torch.from_numpy(q18_np)).contiguous()
        return self._self_collision_mask(self.robot_world.get_kinematics(q18))

    # ---------- 메인 ----------

    def plan(self, scene):
        """scene: dict with keys
        object_dir, object_scale, object_pose_world (7 wxyz), T_world_base (4x4 list),
        start_arm_q (6), ee_pose_world (7 wxyz), place_xy (2), table_height,
        plan_dir (NPZ 출력 디렉터리; 없으면 plan_path의 상위 디렉터리),
        optional bodex_archive_path (BODex 원본 결과 NPZ)
        returns {ok: True, plans: [{plan_path, grasp_rank, grasp_index, grasp_error, ee_pose_dist,
                 grasp_pose_world, stage_lengths}, ...], num_candidates, num_selected,
                 attempts, failures, plan_seconds}  또는 {ok: False, reason, ...}
        NPZ는 plan_dir/plan_g{K:02d}.npz (K = 계획 성공 순서, 0부터 시작).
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
        tray = self.config.get('sim', {}).get('tray')
        if tray:
            from isaacexec.ostbit import collision_boxes

            obstacles = {
                f'tray_{name}': {'dims': size, 'pose': world_pq_to_base([*center, 1, 0, 0, 0]).tolist()}
                for name, (center, size) in collision_boxes(tray['center_xy'], table_h).items()
            }
            world_with_obj['cuboid'].update(obstacles)
        world_table_only = {'cuboid': dict(world_with_obj['cuboid'])}

        # --- 1) BODex 파지 합성 및 상위 후보 선별 ---
        archive_path = scene.get('bodex_archive_path')
        for key in ('grasp_top_n', 'grasp_final_top_n', 'num_plans'):
            limit = pcfg.get(key)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError(f'planner.{key} must be a positive integer or null')
        deep = use_bowl_profile(pcfg, scene)
        if deep:
            data_all, angles = bowl_candidates(obj_pose_w[:3], pcfg['num_grasp'])
            indices = np.arange(len(data_all))
        else:
            data_all, grasp_errors = self.grasp_synthesizer.synthesize_grasp(
                scene['object_dir'], obj_pose_w.tolist(), scene['object_scale'],
                archive_path=archive_path, return_grasp_error=True)
        counts = {'synthesized': len(data_all)}
        if deep:
            counts['bowl_deep'] = len(data_all)
        if len(data_all) == 0:
            return {'ok': False, 'reason': 'bodex_empty', 'filter_counts': counts}
        if not deep:
            indices, grasp_scores = rank_grasps(grasp_errors, pcfg.get('grasp_error_order', 'ascending'))
        indices = indices[:pcfg.get('grasp_top_n')]
        counts['ranked'] = len(indices)
        if len(indices) == 0:
            return {'ok': False, 'reason': 'grasp_error_empty', 'filter_counts': counts}
        data_all = data_all[indices]

        # BODex 손 프레임의 접근축을 따라 grasp 자세에서 뒤로 물려 pregrasp를 구한다.
        d_hand = -np.array(pcfg['approach_dir_hand_frame'], dtype=float)
        d_hand = d_hand / np.linalg.norm(d_hand)
        grasp_dir = Rot.from_quat(data_all[:, 0, 1, 3:7], scalar_first=True).as_matrix() @ d_hand
        data_all[:, 0, 0, :3] = data_all[:, 0, 1, :3] - pcfg['pregrasp_distance'] * grasp_dir
        data_all[:, 0, 0, 3:7] = data_all[:, 0, 1, 3:7]

        # --- 2) BODex 손 루트 월드 자세 → 로봇 베이스 기준 right_hand_link 자세 ---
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
        counts['pregrasp_ik'] = int(keep.sum())
        if not counts['pregrasp_ik']:
            return {'ok': False, 'reason': 'pregrasp_ik_empty', 'filter_counts': counts}
        q_arm_pregrasp = res.solution[res.success].reshape(-1, 6)
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]
        indices = indices[keep]

        hand_grasp_q = data_all[:, 0, 1, 7:]  # XHAND default 순서
        q_hand_rw = hand_grasp_q[:, self.hand_default_2_rw]
        q18 = torch.cat([q_arm_pregrasp, torch.from_numpy(q_hand_rw).float().cuda()], dim=-1)
        d_world, _ = self.robot_world.get_world_self_collision_distance_from_joints(q18)
        keep = (d_world <= 0).cpu().numpy()
        counts['pregrasp_clear'] = int(keep.sum())
        if not counts['pregrasp_clear']:
            return {'ok': False, 'reason': 'pregrasp_collision_empty', 'filter_counts': counts}
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]
        indices = indices[keep]

        goal = Pose.from_batch_list(key_pose_base[:, 1].tolist(), self.tensor_args)
        res = self.ik_solver.solve_batch(goal)
        keep = res.success.squeeze(-1).cpu().numpy()
        counts['grasp_ik'] = int(keep.sum())
        if not counts['grasp_ik']:
            return {'ok': False, 'reason': 'grasp_ik_empty', 'filter_counts': counts}
        data_all, key_pose_base = data_all[keep], key_pose_base[keep]
        indices = indices[keep]

        # --- 3.5) squeeze 외삽 제한: 후보마다 손 자기충돌이 없는 가장 큰 s 로 squeeze q = q1 + s(q1 − q0) ---
        # BODex 의 s=1 외삽은 얇은 벽(그릇 림)을 양쪽에서 집는 파지에서 벽 너머로 손가락끼리 겹친다.
        scales = tuple(float(s) for s in pcfg.get('squeeze_scale_candidates', LEGACY_SQUEEZE_SCALES))
        squeeze_s = np.full(len(data_all), SQUEEZE_SCALE if deep else 1.)
        if not deep and scales != LEGACY_SQUEEZE_SCALES:
            squeeze_s, data_all[:, 0, 2, 7:] = select_squeeze_scales(
                data_all[:, 0, 0, 7:], data_all[:, 0, 1, 7:], scales,
                lambda q_hand: self._hand_self_collides(
                    start_arm_q, q_hand, world_table_only, WorldConfig))

        # --- 4) 마스크를 통과한 순서 그대로 계획. EE 거리는 진단용이다. ---
        ee_w = np.array(scene['ee_pose_world'], dtype=float)
        grasp_rhl_w = np.zeros((len(data_all), 7))
        for i in range(len(data_all)):
            grasp_rhl_w[i] = mat_to_pq(pq_to_mat(data_all[i, 0, 1, :7]) @ self.X_wrist)
        pos_d = np.linalg.norm(grasp_rhl_w[:, :3] - ee_w[:3], axis=-1)
        rot_d = np.abs((Rot.from_quat(ee_w[3:], scalar_first=True).inv()
                        * Rot.from_quat(grasp_rhl_w[:, 3:], scalar_first=True)).magnitude())
        ee_dist = pos_d + rot_d
        selected = range(len(data_all))[:pcfg.get('grasp_final_top_n')]

        # --- 5) 선별 후보를 순회하며 스테이지 계획, 성공분을 전부 저장 ---
        num_plans = pcfg.get('num_plans')
        budget = float(pcfg.get('plan_time_budget', 0)) or float('inf')
        plan_dir = scene.get('plan_dir') or os.path.dirname(os.path.abspath(scene['plan_path']))
        t0 = time.time()
        plans, failures, attempts = [], {}, 0
        release_retries = release_recovered = 0
        status_counts = {}  # '<stage>:<cuRobo MotionGenStatus>' → 횟수 (실패 원인 진단용)

        for cand_rank, ci in enumerate(selected):
            if (num_plans is not None and len(plans) >= num_plans) or time.time() - t0 > budget:
                break
            attempts += 1
            traj = self._plan_candidate(
                int(ci), data_all, key_pose_base, start_arm_q, obj_pose_w, scene,
                world_with_obj, world_table_only, Pose, JointState, MotionGenPlanConfig,
                WorldConfig, deadline=t0 + budget)
            if traj.get('release_retried'):
                release_retries += 1
                release_recovered += int(traj['ok'])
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
                'grasp_rank': cand_rank,                       # 계획 대상으로 선별된 목록 내 순위
                'grasp_index': int(ci),                        # 필터 통과 후보 배열 인덱스
                'grasp_error': None if deep else float(grasp_scores[indices[ci]]),
                'ee_pose_dist': float(ee_dist[ci]),           # EE 거리 (m + rad)
                'grasp_pose_world': np.round(grasp_rhl_w[ci], 6).tolist(),
                'squeeze_scale': float(squeeze_s[ci]),         # squeeze q = q1 + s(q1 − q0)
                'stage_lengths': traj['stage_lengths'],
                'release_gap': traj['release_gap'],
                'keyframes': {name: {'wrist_pose_world': np.round(traj['key_wrist_pose_world'][k], 6).tolist(),
                                     'hand_q': np.round(traj['key_hand_q'][k], 6).tolist(),
                                     'arm_q': np.round(traj['key_arm_q'][k], 6).tolist()}
                              for k, name in enumerate(['pregrasp', 'grasp', 'squeeze'])},
            })
            if deep:
                plans[-1]['bowl_yaw_deg'] = int(angles[indices[ci]])
            elif archive_path is not None:
                plans[-1]['bodex_candidate_index'] = int(indices[ci])

        common = {'filter_counts': counts, 'num_candidates': int(len(data_all)), 'num_selected': len(selected),
                  'attempts': attempts, 'failures': failures, 'status_counts': status_counts,
                  'release_retries': release_retries, 'release_recovered': release_recovered,
                  'plan_seconds': round(time.time() - t0, 1)}
        if not plans:
            worst = max(failures, key=failures.get) if failures else 'no_candidate'
            return dict(common, ok=False, reason=f'all_candidates_failed:{worst}')
        return dict(common, ok=True, plans=plans)

    def _plan_candidate(self, *args, deadline):
        """Keep candidate order and count a second tray plan as the same grasp."""
        from isaacexec.ostbit import RELEASE_GAP

        tray = self.config.get('sim', {}).get('tray')
        gap = RELEASE_GAP if tray else None
        retry = self.config['planner'].get('release_retry_gap')
        result = self._plan_stages(*args, release_gap=gap)
        if (tray and retry is not None and result.get('reason') == 'audit_s6_release_world_collision'
                and time.time() < deadline):
            gap = float(retry)
            if not np.isfinite(gap) or gap <= RELEASE_GAP:
                raise ValueError('planner.release_retry_gap must exceed the default tray gap')
            result = self._plan_stages(*args, release_gap=gap)
            result['release_retried'] = True
        result['release_gap'] = gap
        return result

    def _plan_stages(self, ci, data_all, key_pose_base, start_arm_q, obj_pose_w, scene,
                     world_with_obj, world_table_only, Pose, JointState, MotionGenPlanConfig, WorldConfig,
                     *, release_gap=None):
        pcfg = self.config['planner']
        T_wb = np.array(scene['T_world_base']).reshape(4, 4)
        T_bw = np.linalg.inv(T_wb)

        key_qposes = data_all[ci, 0, :, 7:].copy()  # (3,12) XHAND default
        deep = use_bowl_profile(pcfg, scene)
        home = XHAND_HOME.copy()
        index_bend = XHAND_RIGHT_DEFAULT_JOINT_ORDER.index('right_hand_index_bend_joint')
        if deep:
            # Plan and audit in URDF axes. Convert back at the command boundary.
            home[index_bend] *= -1
        contact_hand = key_qposes[1].copy()  # BODex q1, before remapping the close target to q0
        more_open = np.where(np.abs(home) < np.abs(key_qposes[1]), home, key_qposes[1])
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
        hover = pcfg['place_hover']
        if release_gap is not None:
            from isaacexec.ostbit import FLOOR_HEIGHT

            hover = FLOOR_HEIGHT + release_gap
        lower_pose = base_translate(transport_pose, [0, 0, hover - pcfg['lift_height']])
        retreat_pose = base_translate(lower_pose, [0, 0, pcfg['retreat_height']])

        # A failed azimuth has many nearby alternatives on the circular rim.
        plan_cfg = MotionGenPlanConfig(max_attempts=15 if deep else 120, timeout=5.0 if deep else 30.0,
                                        enable_graph_attempt=10, ik_fail_return=5)

        near_table = float(pcfg.get('near_table_collision_activation_distance', 0.001))
        pregrasp_hand, grasp_hand, squeeze_hand = key_qposes
        policy = pcfg.get('squeeze_collision_pose', 'command')
        if policy not in ('contact', 'command'):
            raise ValueError('planner.squeeze_collision_pose must be contact or command')
        held_hand = contact_hand if policy == 'contact' else squeeze_hand
        # The calibrated open hand already clears both walls. Add a little
        # clearance without sweeping the extended thumb into the tray edge.
        release_hand = grasp_hand + .2 * (pregrasp_hand - grasp_hand) if deep else pregrasp_hand
        # name, arm goal, hand command, collision geometry, activation distance, hold seconds
        stages = (
            ('approach', pregrasp_pose, pregrasp_hand, pregrasp_hand, None, None),
            ('close', grasp_pose, grasp_hand, grasp_hand, near_table, None),
            ('squeeze', None, squeeze_hand, held_hand, None, 0.60),
            ('lift', lift_pose, squeeze_hand, held_hand, near_table, None),
            ('transport', transport_pose, squeeze_hand, held_hand, None, None),
            ('lower', lower_pose, squeeze_hand, held_hand, near_table, None),
            ('release', None, release_hand, release_hand, None, 0.75),
            ('retreat', retreat_pose, release_hand, release_hand, near_table, None),
        )

        arm_q, hand_q, stage_ids, stage_lengths = [], [], [], {}
        start_arm, start_hand = start_arm_q, home
        start_geometry = home
        for sid, (name, goal, end_hand, geometry, activation, hold_seconds) in enumerate(stages):
            world = world_with_obj if name == 'approach' else world_table_only
            carrying = deep and name in ('lift', 'transport', 'lower')
            if hold_seconds is None:
                if deep:
                    plan_cfg.pose_cost_metric = None
                if carrying:
                    from curobo.rollout.cost.pose_cost import PoseCostMetric

                    # Base-frame Z is vertical. Hold height on the horizontal leg
                    # and keep XY fixed while lifting and lowering.
                    xyz = [0., 0., 1.] if name == 'transport' else [1., 1., 0.]
                    plan_cfg.pose_cost_metric = PoseCostMetric(
                        hold_partial_pose=True, project_to_goal_frame=False,
                        hold_vec_weight=self.tensor_args.to_device([1., 1., 1., *xyz]))
                # The close arm plan can lock the pregrasp hand, but its executed hand still closes.
                hand_lock = close_hand_lock_q(pcfg, key_qposes) if name == 'close' else geometry
                arm = self._plan_arm_stage(
                    start_arm, goal, hand_lock, world, Pose, JointState, plan_cfg, WorldConfig,
                    collision_activation_distance=activation)
                if arm is None:
                    return {'ok': False, 'reason': f'plan_s{sid}_{name}', 'status': self._last_status}
            else:
                frames = int(np.ceil(hold_seconds * resolve_timing(self.config)[0]))
                arm = np.tile(start_arm, (frames, 1))

            # Audit from the preceding endpoint. The NPZ starts at the first new sample.
            audit_arm = np.vstack([np.asarray(start_arm, dtype=float), arm])
            audit_hand = np.linspace(start_geometry, geometry, len(arm) + 1)
            reason = self._audit_stage_path(sid, name, audit_arm, audit_hand, world, WorldConfig,
                                            hold_orientation=carrying or (deep and name == 'close'))
            if reason:
                status = 'collision' if reason.endswith('_collision') else 'path_deviation'
                return {'ok': False, 'reason': reason, 'status': status}

            arm_q.append(arm)
            hand_q.append(np.linspace(start_hand, end_hand, len(arm) + 1)[1:])
            stage_ids.append(np.full(len(arm), sid, dtype=np.int64))
            stage_lengths[sid] = len(arm)
            start_arm, start_hand, start_geometry = arm[-1], end_hand, geometry

        # 키프레임(pregrasp/grasp/squeeze): 손목(right_hand_link) world pose, 손 q(XHAND default), 팔 q
        key_wrist_world = np.stack([mat_to_pq(T_wb @ pq_to_mat(key_pose_base[ci, k])) for k in range(3)])
        key_arm_q = np.stack([arm[-1] for arm in arm_q[:3]])
        commands = np.concatenate(hand_q).astype(np.float32)
        if deep:
            commands[:, index_bend] *= -1
            key_qposes[:, index_bend] *= -1
        return {'ok': True,
                'arm_q': np.concatenate(arm_q).astype(np.float32),
                'hand_q': commands,
                'stage_ids': np.concatenate(stage_ids),
                'stage_lengths': stage_lengths,
                'key_wrist_pose_world': key_wrist_world.astype(np.float64),
                'key_hand_q': key_qposes.astype(np.float32),
                'key_arm_q': key_arm_q.astype(np.float32)}

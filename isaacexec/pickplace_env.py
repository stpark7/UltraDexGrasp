"""Isaac Sim 6.0.1 executor 환경 — RB5+XHand 듀얼 씬에서 pick-and-place 궤적을 실행한다.

프로세스 규칙: 이 모듈 import 이전에 isaacexec.sim_app.launch_app()이 호출돼 있어야 한다.
cuRobo/BODex는 이 프로세스에 존재하지 않는다(플래너 프로세스 담당) — EE 포즈는
PhysX 물리 뷰(SingleRigidPrim)에서 직접 읽는다.

sibling 체크아웃(/home/lee/sangtae/UltraDexGrasp, Isaac 5.1 M0-M2)에서 실측 검증된
패턴을 이월: libstdc++ 프리로드, Newton 스키마 제거, 로봇 링크 disableGravity,
(물체,스케일)당 1회 저작 + pose-only 리셋, 저작 직후 1스텝 커밋, warm_up 정착 루프,
카메라 빈 프레임 가드, deg(USD)/rad(런타임) 단일 소스(robot_const).
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera

from isaacexec.robot_const import (
    RB5_LEFT_HOME_JOINT, RB5_RIGHT_HOME_JOINT,
    XHAND_LEFT_DEFAULT_JOINT_ORDER, XHAND_RIGHT_DEFAULT_JOINT_ORDER,
    XHAND_LEFT_HOME_JOINT, XHAND_RIGHT_HOME_JOINT, build_canonical_index,
)
from isaacexec.usd_util import (
    get_prim_world_transform, remove_newton_schema,
    set_articulation_self_collision, set_links_disable_gravity,
)
from isaacexec.object_util import author_object_prim


def calculate_angle_between_quat(q1, q2):
    return (R.from_quat(q1, scalar_first=True).inv() * R.from_quat(q2, scalar_first=True)).magnitude()


class PickPlaceEnv:
    def __init__(self, config, control_hz=20, timestep=1 / 240):
        self.control_hz = control_hz
        self.timestep = timestep
        self.frame_skip = int(1 / self.timestep / self.control_hz)

        self.config = config
        self.sim_config = config['sim']
        self.hand_dof = 12
        self.table_height = self.sim_config['table_height']

        self.world = World(physics_dt=self.timestep, rendering_dt=self.timestep,
                           stage_units_in_meters=1.0, backend='numpy')
        scene_usd = os.path.join(config['asset_path'], self.sim_config['scene_usd'])
        add_reference_to_stage(usd_path=scene_usd, prim_path='/World')
        stage = get_current_stage()
        remove_newton_schema(stage)
        self._configure_physics_scene(stage)

        self._set_up_robot(stage)
        self.object = None
        self._authored_object_key = None
        self._set_up_camera()
        self.world.reset()
        self._post_reset_setup()
        self.world.render()

    # ---------- 셋업 ----------

    def _configure_physics_scene(self, stage):
        from pxr import PhysxSchema
        scene_prim = stage.GetPrimAtPath('/World/PhysicsScene')
        physx = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        physx.CreateSolverTypeAttr().Set('TGS')
        physx.CreateEnableGPUDynamicsAttr().Set(False)
        physx.CreateBroadphaseTypeAttr().Set('MBP')
        physx.CreateEnableCCDAttr().Set(False)
        physx.CreateBounceThresholdAttr().Set(2.0)

    def _set_up_robot(self, stage):
        self.robot_left = SingleArticulation(prim_path=self.sim_config['left_articulation_prim'], name='robot_left')
        self.robot_right = SingleArticulation(prim_path=self.sim_config['right_articulation_prim'], name='robot_right')
        self.world.scene.add(self.robot_left)
        self.world.scene.add(self.robot_right)

        if self.sim_config.get('disable_robot_gravity', True):
            set_links_disable_gravity(stage, self.sim_config['left_robot_root_prim'], disable=True)
            set_links_disable_gravity(stage, self.sim_config['right_robot_root_prim'], disable=True)
        if self.sim_config.get('disable_self_collision', True):
            set_articulation_self_collision(stage, self.sim_config['left_articulation_prim'], enabled=False)
            set_articulation_self_collision(stage, self.sim_config['right_articulation_prim'], enabled=False)

    def _set_up_camera(self):
        self.camera_dict = {
            'Primary_0': Camera(prim_path=self.sim_config['head_camera_prim'], name='Primary_0',
                                resolution=(640, 480)),
        }

    def _post_reset_setup(self):
        self.LEFT_CANONICAL_FROM_PHYSX = build_canonical_index(self.robot_left.dof_names, XHAND_LEFT_DEFAULT_JOINT_ORDER)
        self.RIGHT_CANONICAL_FROM_PHYSX = build_canonical_index(self.robot_right.dof_names, XHAND_RIGHT_DEFAULT_JOINT_ORDER)

        props_l, props_r = self.robot_left.dof_properties, self.robot_right.dof_properties
        lower_l = np.array(props_l['lower'])[self.LEFT_CANONICAL_FROM_PHYSX]
        upper_l = np.array(props_l['upper'])[self.LEFT_CANONICAL_FROM_PHYSX]
        lower_r = np.array(props_r['lower'])[self.RIGHT_CANONICAL_FROM_PHYSX]
        upper_r = np.array(props_r['upper'])[self.RIGHT_CANONICAL_FROM_PHYSX]
        home_left = np.clip(np.concatenate([RB5_LEFT_HOME_JOINT, XHAND_LEFT_HOME_JOINT]), lower_l + 1e-3, upper_l - 1e-3)
        home_right = np.clip(np.concatenate([RB5_RIGHT_HOME_JOINT, XHAND_RIGHT_HOME_JOINT]), lower_r + 1e-3, upper_r - 1e-3)
        self.init_qpos = [home_left.astype(np.float32), home_right.astype(np.float32)]
        self.joint_limits_right = (lower_r, upper_r)

        self.robot_left.set_solver_position_iteration_count(25)
        self.robot_left.set_solver_velocity_iteration_count(1)
        self.robot_right.set_solver_position_iteration_count(25)
        self.robot_right.set_solver_velocity_iteration_count(1)

        scale = float(self.sim_config.get('hand_stiffness_scale', 1.0))
        if scale != 1.0:
            for robot, idx in ((self.robot_left, self.LEFT_CANONICAL_FROM_PHYSX),
                               (self.robot_right, self.RIGHT_CANONICAL_FROM_PHYSX)):
                # 손 12관절(canonical 6:18)의 physx 인덱스만 stiffness 배율 (Milestone A 실측:
                # 저작 손 게인이 약해 0.3 s 홀드에서 4.4° 오차 → ×4로 해결)
                kps = np.array(robot.dof_properties['stiffness'], dtype=np.float32)
                kds = np.array(robot.dof_properties['damping'], dtype=np.float32)
                kps[idx[6:]] *= scale
                robot.get_articulation_controller().set_gains(kps=kps, kds=kds)

        stage = get_current_stage()
        self.robot_right_transformation = get_prim_world_transform(stage, self.sim_config['right_base_prim'])
        self.robot_left_transformation = get_prim_world_transform(stage, self.sim_config['left_base_prim'])

        self.ee_right = SingleRigidPrim(prim_path=self.sim_config['right_ee_prim'], name='ee_right')

        for camera in self.camera_dict.values():
            camera.initialize()

    # ---------- 액션/스텝 ----------

    @staticmethod
    def _to_physx(canonical, idx):
        out = np.empty(len(canonical), dtype=np.float64)
        out[idx] = canonical
        return out

    def apply_action(self, action):
        # position control. action 레이아웃: [left 18(팔6+손12), right 18] canonical 순서
        n = 6 + self.hand_dof
        self.robot_left.apply_action(ArticulationAction(joint_positions=self._to_physx(np.asarray(action[:n]), self.LEFT_CANONICAL_FROM_PHYSX)))
        self.robot_right.apply_action(ArticulationAction(joint_positions=self._to_physx(np.asarray(action[n:]), self.RIGHT_CANONICAL_FROM_PHYSX)))

    def step(self, action, render=True):
        self.apply_action(action)
        for _ in range(self.frame_skip):
            self.world.step(render=False)
        if render:
            self.world.render()

    def get_ee_pose(self):
        """right_hand_link의 world pose (pos3 + quat wxyz)."""
        pos, quat = self.ee_right.get_world_pose()
        return np.concatenate([np.asarray(pos), np.asarray(quat)]).astype(np.float64)

    def get_qpos(self):
        qpos_l = np.asarray(self.robot_left.get_joint_positions())[self.LEFT_CANONICAL_FROM_PHYSX]
        qpos_r = np.asarray(self.robot_right.get_joint_positions())[self.RIGHT_CANONICAL_FROM_PHYSX]
        return qpos_l.astype(np.float64), qpos_r.astype(np.float64)

    def get_rgb(self):
        rgba = self.camera_dict['Primary_0'].get_rgba()
        rgba = np.asarray(rgba) if rgba is not None else None
        if rgba is None or rgba.size == 0:
            raise RuntimeError("camera 'Primary_0' returned an empty RGBA frame "
                               "(render products not warmed up — call world.render() a few times)")
        return rgba[..., :3].astype(np.uint8)

    # ---------- 물체 ----------

    def spawn_object(self, mesh_path, scale, position, orientation_wxyz,
                     mass=None, friction=(0.9, 0.8)):
        """(물체,스케일)당 1회 저작 + pose-only 리셋. position/orientation은 호출자가 확정."""
        import trimesh
        key = (mesh_path, float(scale))
        if self._authored_object_key != key:
            mesh = trimesh.load(mesh_path, force='mesh')
            mesh.apply_scale(scale)
            if mass is None:
                if not mesh.is_watertight:
                    raise RuntimeError(f'object mesh not watertight: {mesh_path}')
                mass = min(0.1, float(mesh.volume) * 100)
            self.world.stop()
            if self.world.scene.object_exists('object'):
                self.world.scene.remove_object('object', registry_only=True)
            author_object_prim(get_current_stage(), '/World/object', mesh_path, scale, mass=mass,
                               static_friction=friction[0], dynamic_friction=friction[1])
            self.object = SingleRigidPrim(prim_path='/World/object', name='object')
            self.world.scene.add(self.object)
            self.world.reset()
            # 갓 저작된 rigid body는 첫 물리 스텝 이전의 pose/velocity 쓰기가 커밋되지 않는다
            # (Isaac 5.1 실측 — 6.0.1에서도 유지; 스텝 1회는 무해)
            self.world.step(render=False)
            self._authored_object_key = key

        self.object.set_world_pose(position=np.asarray(position, dtype=np.float64),
                                   orientation=np.asarray(orientation_wxyz, dtype=np.float64))
        self.object.set_linear_velocity(np.zeros(3))
        self.object.set_angular_velocity(np.zeros(3))

    def get_object_pose(self):
        if self.object is None:
            return np.array([0., 0., 0., 1., 0., 0., 0.])
        position, orientation = self.object.get_world_pose()  # wxyz
        return np.concatenate([np.asarray(position), np.asarray(orientation)]).astype(np.float64)

    def reset_to_home(self, settle_object=True):
        """양팔 홈 복귀 + (있으면) 물체 정착. 반환: warm_up 진단 dict."""
        self.robot_left.set_joint_positions(self._to_physx(self.init_qpos[0], self.LEFT_CANONICAL_FROM_PHYSX))
        self.robot_left.set_joint_velocities(np.zeros(18))
        self.robot_right.set_joint_positions(self._to_physx(self.init_qpos[1], self.RIGHT_CANONICAL_FROM_PHYSX))
        self.robot_right.set_joint_velocities(np.zeros(18))
        info = self.warm_up() if settle_object else self.warm_up(max_steps=20)
        self.object_init_pose = self.get_object_pose()
        return info

    def warm_up(self, min_steps=20, max_steps=160, lin_vel_thresh=0.005, ang_vel_thresh=0.05, stable_steps=10):
        # ang 0.05 rad/s: 원통형 물체(jar/can)의 미세 롤 지터는 정착으로 간주 (실측: 100스텝 타임아웃)
        has_object = self.object is not None
        num_steps = max_steps if has_object else min_steps
        stable_count = 0
        settled = not has_object
        last_lin_v = last_ang_v = None
        step = 0

        for step in range(num_steps):
            self.apply_action(np.concatenate(self.init_qpos, axis=-1))
            for _ in range(self.frame_skip):
                self.world.step(render=False)

            if has_object and step + 1 >= min_steps:
                lin_v = np.linalg.norm(self.object.get_linear_velocity())
                ang_v = np.linalg.norm(self.object.get_angular_velocity())
                last_lin_v, last_ang_v = float(lin_v), float(ang_v)
                if lin_v < lin_vel_thresh and ang_v < ang_vel_thresh:
                    stable_count += 1
                else:
                    stable_count = 0
                if stable_count >= stable_steps:
                    settled = True
                    break

        self.world.render()
        return {'settled': settled, 'steps': step + 1, 'lin_vel': last_lin_v, 'ang_vel': last_ang_v}

    def check_object_moved(self, pos_thresh=0.01, ang_thresh=np.pi / 18):
        pose = self.get_object_pose()
        return (np.linalg.norm(pose[:3] - self.object_init_pose[:3]) > pos_thresh
                or calculate_angle_between_quat(pose[3:], self.object_init_pose[3:]) > ang_thresh)

"""Isaac Sim 6.0.1 executor 환경 — RB5+XHand 듀얼 씬에서 pick-and-place 궤적을 실행한다.

프로세스 규칙: 이 모듈 import 이전에 isaacexec.sim_app.launch_app()이 호출돼 있어야 한다.
cuRobo/BODex는 이 프로세스에 존재하지 않는다(플래너 프로세스 담당) — EE 포즈는
PhysX 물리 뷰(SingleRigidPrim)에서 직접 읽는다.

Isaac 5.1 초기 포트에서 실측 검증된
패턴을 이월: libstdc++ 프리로드, Newton 스키마 제거, 로봇 링크 disableGravity,
(물체,스케일)당 1회 저작 + pose-only 리셋, 저작 직후 1스텝 커밋, warm_up 정착 루프,
카메라 빈 프레임 가드, deg(USD)/rad(런타임) 단일 소스(robot_const).

데이터 기록용 센서(추가 센서 프림 없음 — 전부 PhysX 가 이미 계산하는 값을 읽는다):
- 링크 pose/속도: SingleRigidPrim(tcp, right_hand_link, 물체)
- 손목/플랜지 F/T: articulation get_measured_joint_forces (링크 incoming joint 반력)
- 손끝 힘/CoP/촉각: 손가락 원위지(link2) incoming joint 반력(get_measured_joint_forces 행) 에서 서브트리 자중을 뺀
  접촉 wrench → isaacexec.tactile_model (법선+마찰, 120 taxel 분배). 순수 관찰자.
- (보조) PhysX net contact force: RigidPrim(track_contact_forces) — link2 + tip, 법선 성분만 → fingertip_physx_normal_force
- depth: Camera distance_to_image_plane annotator

중력(sim.gravity): 실센서처럼 손 자중이 F/T 에 잡히도록 오른팔 링크 중력을 켜고, 위치 PD 만으로는
팔이 처지므로(실측 1.0 mm) PhysX generalized gravity force 를 매 물리 서브스텝 관절 토크로 더한다
(실측 처짐 0.012 mm). 실제 RB5 컨트롤러의 중력보상과 같은 구조. 옛 설정 키 disable_robot_gravity 도
계속 읽으므로 중력 off 로 기록된 run 은 자기 config.yaml 로 그대로 재생된다.
"""
import glob
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera

from isaacexec.robot_const import (
    RB5_ARM_JOINT_ORDER, RB5_LEFT_HOME_JOINT, RB5_RIGHT_HOME_JOINT,
    XHAND_LEFT_DEFAULT_JOINT_ORDER, XHAND_RIGHT_DEFAULT_JOINT_ORDER,
    XHAND_LEFT_HOME_JOINT, XHAND_RIGHT_HOME_JOINT, build_canonical_index,
)
from isaacexec.usd_util import (
    get_prim_world_transform, remove_newton_schema,
    set_articulation_self_collision, set_links_disable_gravity,
)
from isaacexec.object_util import author_object_prim
from isaacexec.episode import FINGER_NAMES, lin_vel_at_origin
from isaacexec.timing import resolve_timing
from isaacexec.tactile_model import (N_TAXELS, ConvexUnion, FingertipTactileModel, TaxelLayout, action_wrench,
                                     quat_wxyz_to_mat, subtree_mass_com)

# 손가락별 원위지 링크(접촉력 집계 대상)와 tip 링크(incoming 고정조인트 반력) — USD 링크 이름
FINGER_DISTAL_LINKS = {
    'thumb': ['right_hand_thumb_rota_link2', 'right_hand_thumb_rota_tip'],
    'index': ['right_hand_index_rota_link2', 'right_hand_index_rota_tip'],
    'mid': ['right_hand_mid_link2', 'right_hand_mid_tip'],
    'ring': ['right_hand_ring_link2', 'right_hand_ring_tip'],
    'pinky': ['right_hand_pinky_link2', 'right_hand_pinky_tip'],
}
DEFAULT_CAMERAS = {'head': {'prim': '/World/head_camera', 'rgb': True, 'depth': True}}


def calculate_angle_between_quat(q1, q2):
    return (R.from_quat(q1, scalar_first=True).inv() * R.from_quat(q2, scalar_first=True)).magnitude()


def resolve_gravity_cfg(sim_config):
    """sim.gravity 블록 해석 (옛 sim.disable_robot_gravity 하위호환).

    반환 {'right_arm': bool, 'left_arm': bool, 'compensation': 'feedforward'|'none'}.
    옛 키만 있는 run 의 config.yaml 은 기록 당시와 동일하게 재생돼야 하므로 보상은 none 이다.
    """
    block = sim_config.get('gravity')
    if block is not None:
        comp = str(block.get('compensation', 'none'))
        if comp not in ('feedforward', 'none'):
            raise ValueError(f"sim.gravity.compensation must be 'feedforward' or 'none': {comp}")
        return {'right_arm': bool(block.get('right_arm', False)),
                'left_arm': bool(block.get('left_arm', False)), 'compensation': comp}
    on = not sim_config.get('disable_robot_gravity', True)
    return {'right_arm': on, 'left_arm': on, 'compensation': 'none'}


class PickPlaceEnv:
    def __init__(self, config, control_hz=None, timestep=1 / 240):
        self.control_hz, self.timestep, self.frame_skip = resolve_timing(config, control_hz, timestep)

        self.config = config
        self.sim_config = config['sim']
        self.record_config = config.get('record') or {}
        self.tactile_cfg = config.get('tactile') or {}
        self.tactile_enabled = bool(self.tactile_cfg.get('enable', True))
        self.object_geom = None      # spawn_object 에서 (물체,스케일,근사)당 1회 — 촉각 분배용 볼록 합집합
        self.gravity_cfg = resolve_gravity_cfg(self.sim_config)
        self._ff_views = []          # _post_reset_setup 에서 채움: [(로봇, articulation view)]
        self._ff_right = False       # 오른팔이 중력보상 대상인가 (arm_tau_ff 기록 조건)
        self._tau_ff = np.zeros(18)  # 마지막으로 인가한 오른팔 중력보상 토크 (PhysX dof 순서)
        self.hand_dof = 12
        self.table_height = self.sim_config['table_height']
        self.arm_joint_names = list(RB5_ARM_JOINT_ORDER)
        self.hand_joint_names = list(XHAND_RIGHT_DEFAULT_JOINT_ORDER)

        self.world = World(physics_dt=self.timestep, rendering_dt=self.timestep,
                           stage_units_in_meters=1.0, backend='numpy')
        asset_path = config.get('asset_path', 'asset')
        scene_usd = os.path.join(asset_path, self.sim_config['scene_usd'])
        add_reference_to_stage(usd_path=scene_usd, prim_path='/World')
        stage = get_current_stage()
        tray = self.sim_config.get('tray')
        if tray:
            from pxr import Gf, UsdGeom

            path = os.path.join(asset_path, tray['usd'])
            prim = add_reference_to_stage(usd_path=path, prim_path='/World/ostbit_tray')
            UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*tray['center_xy'], self.table_height))
        remove_newton_schema(stage)
        self._configure_physics_scene(stage)

        self._set_up_robot(stage)
        self.object = None
        self.object_info = None
        self.object_vertices = None
        self.object_com_local = np.zeros(3)  # 메쉬 원점 기준 COM (spawn_object 에서 PhysX 실측값으로 교체)
        self._authored_object_key = None
        self._set_up_sensors()
        self._set_up_cameras()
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
        self.physics_scene_cfg = {'solver_type': 'TGS', 'gpu_dynamics': False, 'broadphase': 'MBP',
                                  'ccd': False, 'bounce_threshold': 2.0}

    def _set_up_robot(self, stage):
        self.robot_left = SingleArticulation(prim_path=self.sim_config['left_articulation_prim'], name='robot_left')
        self.robot_right = SingleArticulation(prim_path=self.sim_config['right_articulation_prim'], name='robot_right')
        self.world.scene.add(self.robot_left)
        self.world.scene.add(self.robot_right)

        # 런타임 스테이지 결정성을 위해 켜든 끄든 양팔 모두 명시적으로 저작한다
        set_links_disable_gravity(stage, self.sim_config['left_robot_root_prim'],
                                  disable=not self.gravity_cfg['left_arm'])
        set_links_disable_gravity(stage, self.sim_config['right_robot_root_prim'],
                                  disable=not self.gravity_cfg['right_arm'])
        if self.sim_config.get('disable_self_collision', True):
            set_articulation_self_collision(stage, self.sim_config['left_articulation_prim'], enabled=False)
            set_articulation_self_collision(stage, self.sim_config['right_articulation_prim'], enabled=False)

    def _link_path(self, link_name):
        """오른팔 링크 이름 → 씬 프림 경로 (articulation root prim 의 부모 = geom Xform 아래)."""
        geom_root = os.path.dirname(self.sim_config['right_articulation_prim'])
        return f'{geom_root}/{link_name}'

    def _set_up_sensors(self):
        """world.reset() 이전에 만들어야 하는 물리 뷰. contact report API 는 시뮬 시작 전에 저작돼야 한다."""
        self.ee_right = SingleRigidPrim(prim_path=self.sim_config['right_ee_prim'], name='ee_right')
        self.tcp_right = SingleRigidPrim(prim_path=self._link_path('tcp'), name='tcp_right')
        self.world.scene.add(self.ee_right)
        self.world.scene.add(self.tcp_right)
        self.contact_view = None
        if self.record_config.get('fingertip_contact_forces', True):
            paths = [self._link_path(l) for f in FINGER_NAMES for l in FINGER_DISTAL_LINKS[f]]
            # PhysX tensor API: 센서 패턴이 리스트면 필터도 같은 길이의 리스트-of-리스트여야 한다 (빈 필터 = 전체 접촉)
            self.contact_view = RigidPrim(prim_paths_expr=paths, name='fingertip_contacts',
                                          track_contact_forces=True, prepare_contact_sensors=True,
                                          contact_filter_prim_paths_expr=[[] for _ in paths],
                                          reset_xform_properties=False)
            self.world.scene.add(self.contact_view)

    def _set_up_cameras(self):
        look_at = self.record_config.get('head_look_at')
        if look_at is not None:
            from pxr import Gf, UsdGeom

            stage = get_current_stage()
            head = UsdGeom.Camera.Get(stage, self.sim_config['head_camera_prim'])
            transform = UsdGeom.XformCache().GetLocalToWorldTransform(head.GetPrim())
            view = Gf.Matrix4d().SetLookAt(transform.ExtractTranslation(), Gf.Vec3d(*look_at), Gf.Vec3d(0, 0, 1))
            head.GetPrim().GetAttribute('xformOp:orient').Set(view.GetInverse().ExtractRotationQuat())
            head.GetFocalLengthAttr().Set(self.record_config['head_focal_length'])
        cams = self.record_config.get('cameras') or DEFAULT_CAMERAS
        res = tuple(self.record_config.get('resolution', [640, 480]))
        self.cameras, self.rgb_cameras, self.depth_cameras = {}, [], []
        for name, c in cams.items():
            if not (c.get('rgb') or c.get('depth')):
                continue  # 렌더 프로덕트 자체를 만들지 않는다 (비용 0)
            self.cameras[name] = Camera(prim_path=c['prim'], name=f'cam_{name}', resolution=res)
            if c.get('rgb'):
                self.rgb_cameras.append(name)
            if c.get('depth'):
                self.depth_cameras.append(name)
        if not self.cameras:
            raise ValueError('record.cameras: at least one camera with rgb or depth is required')
        self.primary_camera = self.record_config.get('primary_camera') or next(iter(self.cameras))
        if self.primary_camera not in self.cameras:
            raise ValueError(f'record.primary_camera {self.primary_camera!r} not in {list(self.cameras)}')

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

        # 링크 incoming joint 반력 행 인덱스 (PhysX body 순서)
        self.right_body_names = list(self.robot_right._articulation_view.body_names)
        self._row = {name: i for i, name in enumerate(self.right_body_names)}
        self.wrist_row = self._row['right_hand_link']
        self.tcp_row = self._row['tcp']

        # 중력보상 대상 뷰 + 런타임 질량 (USD 질량 0 인 링크는 PhysX 가 콜라이더 부피로 파생하므로 실측값을 쓴다)
        self._ff_views = []
        if self.gravity_cfg['compensation'] == 'feedforward':
            for robot, on in ((self.robot_right, self.gravity_cfg['right_arm']),
                              (self.robot_left, self.gravity_cfg['left_arm'])):
                if on:
                    self._ff_views.append((robot, robot._articulation_view))
        # arm_tau_ff/hand_tau_ff 는 오른팔 값이므로 오른팔이 보상 대상일 때만 기록한다
        self._ff_right = any(robot is self.robot_right for robot, _ in self._ff_views)
        masses = np.asarray(self.robot_right._articulation_view.get_body_masses(), dtype=np.float64)[0]
        self.body_masses = masses
        self.hand_mass = float(masses[[i for i, n in enumerate(self.right_body_names)
                                       if n.startswith('right_hand')]].sum())
        self.tcp_mass = float(masses[self.tcp_row])
        # 링크 로컬 COM (PhysX 는 선속도를 COM 기준으로 준다 — get_state 에서 링크 원점 기준으로 되돌린다)
        coms = self.robot_right._articulation_view.get_body_coms()
        self.body_coms = np.asarray(coms[0] if isinstance(coms, tuple) else coms, dtype=np.float64)[0]
        self.wrist_com_local = self.body_coms[self.wrist_row]
        self.tcp_com_local = self.body_coms[self.tcp_row]
        self._set_up_fingertips()

        for camera in self.cameras.values():
            camera.initialize()
        for name in self.depth_cameras:
            self.cameras[name].add_distance_to_image_plane_to_frame()

    # ---------- 손끝 힘 / 촉각 (순수 관찰자) ----------

    def _link_transforms(self):
        """오른팔 전 링크 world pose (L,7) = pos + quat wxyz (PhysX 는 xyzw 로 준다)."""
        tf = np.asarray(self.robot_right._articulation_view._physics_view.get_link_transforms(),
                        dtype=np.float64).reshape(-1, 7)
        return np.concatenate([tf[:, :3], tf[:, 6:7], tf[:, 3:6]], axis=1)

    def _set_up_fingertips(self):
        """손가락별 원위지(link2) 행, 서브트리(link2 + tip + rotaback_link2) 질량·COM(링크 프레임), taxel 레이아웃/모델.

        link2 의 incoming joint(joint2) 는 localPos1=0/localRot1=identity(USD 실측) 라 PhysX 반력이 곧 링크 원점·링크 프레임
        wrench 다. tip/rotaback 은 고정조인트 자식이라 링크 프레임 COM 이 상수 — 지금 자세에서 한 번 계산한다.
        """
        self.finger_rows, self.finger_sub_rows, self.finger_sub_mass, self.finger_sub_com = [], [], [], []
        self.gravity_vec = np.array([0.0, 0.0, -9.81]) if self.gravity_cfg['right_arm'] else np.zeros(3)
        if not self.tactile_enabled:
            self.taxel_layout = self.tactile = None
            return
        tf = self._link_transforms()
        for f in FINGER_NAMES:
            l2, tip = FINGER_DISTAL_LINKS[f]
            stem = l2[:-len('_link2')]
            back = (stem.replace('_rota', '_rotaback') if stem.endswith('_rota') else stem + 'back') + '_link2'
            r2 = self._row[l2]
            sub = [r2] + [self._row[n] for n in (tip, back) if n in self._row]
            R2 = quat_wxyz_to_mat(tf[r2, 3:])
            coms_link = [R2.T @ (tf[i, :3] + quat_wxyz_to_mat(tf[i, 3:]) @ self.body_coms[i] - tf[r2, :3]) for i in sub]
            m, c = subtree_mass_com(self.body_masses[sub], coms_link)
            self.finger_rows.append(r2)
            self.finger_sub_rows.append(sub)
            self.finger_sub_mass.append(m)
            self.finger_sub_com.append(c)
        layout_path = self.tactile_cfg.get('layout', 'asset/tactile/taxels_right.npz')
        self.taxel_layout = TaxelLayout.load(layout_path, FINGER_NAMES)
        expect = [FINGER_DISTAL_LINKS[f][0] for f in FINGER_NAMES]
        if self.taxel_layout.link_names != expect:
            raise RuntimeError(f'taxel layout link names {self.taxel_layout.link_names} != {expect}')
        self.tactile = FingertipTactileModel(self.taxel_layout, self.tactile_cfg)

    def _build_object_geometry(self, mesh_path, scale, approximation):
        """촉각 분배용 물체 기하(볼록 합집합, 물체 프레임·스케일 베이크). 콜라이더 근사에 맞춘다:
        convexHull → simplified.obj 의 헐 1개, 그 외 → urdf/meshes 의 coacd 조각(있으면). tactile.object_geometry 로 강제 가능."""
        if not self.tactile_enabled:
            return None
        import trimesh
        mode = str(self.tactile_cfg.get('object_geometry', 'auto'))
        if mode == 'none':
            return None
        obj_dir = os.path.dirname(os.path.dirname(mesh_path))
        pieces = sorted(glob.glob(os.path.join(obj_dir, 'urdf', 'meshes', '*.obj')))
        use_pieces = pieces and (mode == 'coacd' or (mode == 'auto' and approximation != 'convexHull'))
        if use_pieces:
            sets = [np.asarray(trimesh.load(p, force='mesh').vertices, dtype=np.float64) * scale for p in pieces]
            return ConvexUnion.from_vertex_sets(sets, source='coacd_pieces')
        mesh = trimesh.load(mesh_path, force='mesh')
        return ConvexUnion.from_vertex_sets([np.asarray(mesh.vertices, dtype=np.float64) * scale], source='convex_hull')

    def _fingertip_state(self, jf, tf, object_pose):
        """손가락별 link2 incoming joint 반력 → 손끝 힘/CoP/촉각 (isaacexec.tactile_model). 읽기만 하므로 물리에 영향 없음."""
        n = len(FINGER_NAMES)
        out = {'fingertip_wrench': np.zeros((n, 6)), 'fingertip_force': np.zeros((n, 3)),
               'fingertip_cop': np.full((n, 3), np.nan), 'fingertip_pose': np.zeros((n, 7)),
               'tactile_force': np.zeros((n, N_TAXELS, 3), dtype=np.float32),
               'tactile_status': np.zeros(n, dtype=np.uint8), 'tactile_diag': np.full((n, 3), np.nan)}
        geom = self.object_geom if self.object is not None else None
        R_obj = quat_wxyz_to_mat(object_pose[3:]) if geom is not None else None
        p_obj = np.asarray(object_pose[:3], dtype=np.float64) if geom is not None else None
        acc = None
        if self.tactile.inertial:
            # PhysX 링크 가속도 (선가속도는 속도와 같이 COM 기준) — 서브트리 Σ m a ≈ m_sub a_com(link2) (tip/back 질량 무시)
            acc = np.asarray(self.robot_right._articulation_view._physics_view.get_link_accelerations(),
                             dtype=np.float64).reshape(-1, 6)
        for i, r2 in enumerate(self.finger_rows):
            R2 = quat_wxyz_to_mat(tf[r2, 3:])
            F, M = action_wrench(jf[r2], R2, self.finger_sub_mass[i], self.finger_sub_com[i], self.gravity_vec,
                                 a_com_world=None if acc is None else acc[r2, :3])
            res = self.tactile.compute(i, F, M, R2, tf[r2, :3], geom=geom, R_obj=R_obj, p_obj=p_obj,
                                       table_z=self.table_height)
            out['fingertip_wrench'][i] = jf[r2]
            out['fingertip_force'][i] = res['force']
            out['fingertip_cop'][i] = res['cop']
            out['fingertip_pose'][i] = tf[r2]
            out['tactile_force'][i] = res['tactile']
            out['tactile_status'][i] = res['status']
            out['tactile_diag'][i] = (res['gap_min'], res['line_dist'], res['delta'])
        return out

    def _tactile_cfg_block(self):
        if not self.tactile_enabled:
            return {'enable': False}
        fingers = []
        for i, f in enumerate(FINGER_NAMES):
            fingers.append({'name': f, 'link': FINGER_DISTAL_LINKS[f][0], 'row': int(self.finger_rows[i]),
                            'subtree_links': [self.right_body_names[r] for r in self.finger_sub_rows[i]],
                            'subtree_mass_kg': float(self.finger_sub_mass[i]),
                            'subtree_com_link': [float(v) for v in self.finger_sub_com[i]]})
        return {
            'enable': True,
            'fingertip_force': {
                'source': 'link2 incoming joint 반력(get_measured_joint_forces 행) + 서브트리 자중 제거: F = F_j + m_sub g_local',
                'sign': 'finger_on_environment (손끝이 환경에 가하는 힘; 센서가 받는 힘 = −F)',
                'frame': 'link2 로컬 (fingertip_pose 로 월드 변환)',
                'reference_point': 'link2 원점 (= joint2 자식 앵커, localPos1=0/localRot1=identity USD 실측)',
                'includes': '법선 + 마찰 (PhysX 접촉 리포트와 달리 SDF 패드 마찰 포함)',
                'inertial_term': ('m_sub·a_com 제거 (PhysX get_link_accelerations, COM 선가속도)' if self.tactile.inertial
                                  else 'ignored — 상한 m_sub·|a| (0.018/0.037 kg)'),
                'gravity_vec': [float(v) for v in self.gravity_vec]},
            'fingers': fingers,
            'layout': self.taxel_layout.meta(),
            'model': self.tactile.meta(),
            'object_geometry_mode': str(self.tactile_cfg.get('object_geometry', 'auto')),
            'table_z': float(self.table_height),
        }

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

    def _apply_gravity_ff(self):
        """PhysX generalized gravity force 를 관절 actuation force 로 인가 (드라이브 힘에 가산).

        actuation force 는 world.stop() 에서 지워지고 드라이브 maxForce 로 잘리지 않으므로 매 물리
        서브스텝 재인가한다. 값이 비면 조용히 넘기지 않고 즉시 실패시킨다.
        """
        for robot, view in self._ff_views:
            tau = np.asarray(view.get_generalized_gravity_forces(), dtype=np.float64)  # (1,18) PhysX dof 순서
            if not np.isfinite(tau).all():
                raise RuntimeError(f'non-finite generalized gravity forces for {robot.name}: {tau}')
            view.set_joint_efforts(tau)
            if robot is self.robot_right:
                self._tau_ff = tau[0]

    def _physics_substeps(self):
        """제어 스텝 1회분 물리 서브스텝 (중력보상 포함) — step/warm_up/spawn_object 공용."""
        for _ in range(self.frame_skip):
            self._apply_gravity_ff()
            self.world.step(render=False)

    def step(self, action, render=True):
        self.apply_action(action)
        self._physics_substeps()
        if render:
            self.world.render()

    # ---------- 측정 ----------

    @staticmethod
    def _pose7(prim):
        pos, quat = prim.get_world_pose()
        return np.concatenate([np.asarray(pos), np.asarray(quat)]).astype(np.float64)

    @staticmethod
    def _lin_vel_at_origin(prim, com_local, quat_wxyz):
        """프림의 PhysX 속도를 읽어 (선속도@바디원점, 각속도) 로 돌려준다 — episode.lin_vel_at_origin 참조."""
        v_com = np.asarray(prim.get_linear_velocity(), dtype=np.float64)
        w = np.asarray(prim.get_angular_velocity(), dtype=np.float64)
        return lin_vel_at_origin(v_com, w, quat_wxyz, com_local), w

    def get_ee_pose(self):
        """right_hand_link의 world pose (pos3 + quat wxyz)."""
        return self._pose7(self.ee_right)

    def get_qpos(self):
        qpos_l = np.asarray(self.robot_left.get_joint_positions())[self.LEFT_CANONICAL_FROM_PHYSX]
        qpos_r = np.asarray(self.robot_right.get_joint_positions())[self.RIGHT_CANONICAL_FROM_PHYSX]
        return qpos_l.astype(np.float64), qpos_r.astype(np.float64)

    def get_state(self, link_wrenches=True):
        """한 프레임의 전체 측정값 dict (isaacexec.episode.EpisodeRecorder.arrays 가 SPEC 키로 재조립)."""
        il, ir = self.LEFT_CANONICAL_FROM_PHYSX, self.RIGHT_CANONICAL_FROM_PHYSX
        q_r = np.asarray(self.robot_right.get_joint_positions(), dtype=np.float64)[ir]
        qd_r = np.asarray(self.robot_right.get_joint_velocities(), dtype=np.float64)[ir]
        tau_r = np.asarray(self.robot_right.get_measured_joint_efforts(), dtype=np.float64)[ir]
        q_l = np.asarray(self.robot_left.get_joint_positions(), dtype=np.float64)[il]
        qd_l = np.asarray(self.robot_left.get_joint_velocities(), dtype=np.float64)[il]
        jf = np.asarray(self.robot_right.get_measured_joint_forces(), dtype=np.float64)  # (L,6) 링크 순서
        # pose 와 같은 점(링크 원점 / 메쉬 원점)의 속도를 기록한다 — _lin_vel_at_origin 참조
        object_pose = self.get_object_pose()
        wrist_pose = self._pose7(self.ee_right)
        tcp_pose = self._pose7(self.tcp_right)
        if self.object is not None:
            obj_lin, obj_ang = self._lin_vel_at_origin(self.object, self.object_com_local, object_pose[3:])
        else:
            obj_lin, obj_ang = np.zeros(3), np.zeros(3)
        wrist_lin, wrist_ang = self._lin_vel_at_origin(self.ee_right, self.wrist_com_local, wrist_pose[3:])
        tcp_lin, tcp_ang = self._lin_vel_at_origin(self.tcp_right, self.tcp_com_local, tcp_pose[3:])
        st = {
            'arm_q': q_r[:6], 'arm_qd': qd_r[:6], 'arm_tau': tau_r[:6],
            'hand_q': q_r[6:], 'hand_qd': qd_r[6:], 'hand_tau': tau_r[6:],
            'left_q': q_l, 'left_qd': qd_l,
            'object_pose': object_pose,
            'object_lin_vel': obj_lin,
            'object_ang_vel': obj_ang,
            'wrist_pose': wrist_pose,
            'wrist_lin_vel': wrist_lin,
            'wrist_ang_vel': wrist_ang,
            'tcp_pose': tcp_pose,
            'tcp_lin_vel': tcp_lin,
            'tcp_ang_vel': tcp_ang,
            'wrist_wrench': jf[self.wrist_row],
            'tcp_wrench': jf[self.tcp_row],
        }
        if self._ff_right:
            tau_ff = self._tau_ff[ir]
            st['arm_tau_ff'] = tau_ff[:6]
            st['hand_tau_ff'] = tau_ff[6:]
        if link_wrenches:
            st['link_wrench'] = jf
        if self.contact_view is not None:
            # dt 를 안 넘기면 물리 스텝당 '임펄스(N·s)' 가 돌아온다 (Isaac API 기본 dt=1.0) → 물리 dt 로 나눠 N 으로
            f = np.asarray(self.contact_view.get_net_contact_forces(dt=self.timestep), dtype=np.float64)  # (10,3) world, N
            st['fingertip_contact_force'] = f.reshape(len(FINGER_NAMES), -1, 3).sum(axis=1)   # → fingertip_physx_normal_force
        if self.tactile_enabled:
            st.update(self._fingertip_state(jf, self._link_transforms(), object_pose))
        for name, cam in self.cameras.items():
            p, q = cam.get_world_pose(camera_axes='world')
            st[f'camera_pose_{name}'] = np.concatenate([np.asarray(p), np.asarray(q)]).astype(np.float64)
            p, q = cam.get_world_pose(camera_axes='ros')
            st[f'camera_pose_ros_{name}'] = np.concatenate([np.asarray(p), np.asarray(q)]).astype(np.float64)
        return st

    def get_rgb(self, name=None):
        cam = self.cameras[name or self.primary_camera]
        rgba = cam.get_rgba()
        rgba = np.asarray(rgba) if rgba is not None else None
        if rgba is None or rgba.size == 0:
            raise RuntimeError(f"camera {name or self.primary_camera!r} returned an empty RGBA frame "
                               "(render products not warmed up — call world.render() a few times)")
        return rgba[..., :3].astype(np.uint8)

    def get_depth_mm(self, name, max_m=5.0):
        """distance_to_image_plane → uint16 mm. 무효(NaN/inf/클리핑 밖/max 초과)는 0."""
        d = self.cameras[name].get_depth()
        if d is None:
            raise RuntimeError(f"camera {name!r} returned no depth (annotator not warmed up)")
        d = np.asarray(d, dtype=np.float32)
        valid = np.isfinite(d) & (d > 0) & (d < max_m)
        out = np.zeros(d.shape, dtype=np.uint16)
        out[valid] = np.round(d[valid] * 1000.0).astype(np.uint16)
        return out

    def get_camera_intrinsics(self, name):
        return np.asarray(self.cameras[name].get_intrinsics_matrix(), dtype=np.float64)

    def get_camera_resolution(self, name):
        return tuple(int(v) for v in self.cameras[name].get_resolution())

    def get_robot_cfg(self):
        """실제 PhysX 에 적용된 제어기/물리 파라미터 덤프 (run/robot_cfg.json 용)."""
        ff = self.gravity_cfg['compensation'] == 'feedforward'
        drive = 'position (PD: tau = kp*(q_cmd-q) - kd*qd)'
        if ff:
            drive += ' + tau_g(q) feedforward (PhysX generalized gravity force, 매 물리 서브스텝 actuation force 로 가산)'

        def arm_block(robot, idx, names, home):
            props = robot.dof_properties
            blk = {'dof_names_canonical': list(names), 'dof_names_physx': list(robot.dof_names),
                   'canonical_from_physx_index': [int(i) for i in idx],
                   'home_q': [float(v) for v in home], 'drive': drive}
            kps = np.asarray(robot.get_articulation_controller().get_gains()[0], dtype=np.float64)
            kds = np.asarray(robot.get_articulation_controller().get_gains()[1], dtype=np.float64)
            blk['stiffness'] = kps[idx].tolist()
            blk['damping'] = kds[idx].tolist()
            for key, out in (('maxEffort', 'max_effort'), ('maxVelocity', 'max_velocity'),
                             ('lower', 'lower'), ('upper', 'upper')):
                if key in props.dtype.names:
                    blk[out] = np.asarray(props[key], dtype=np.float64)[idx].tolist()
            blk['solver_position_iterations'] = 25
            blk['solver_velocity_iterations'] = 1
            blk['body_names'] = list(robot._articulation_view.body_names)
            return blk

        cams = {}
        for name, cam in self.cameras.items():
            p, q = cam.get_world_pose(camera_axes='world')
            pr, qr = cam.get_world_pose(camera_axes='ros')
            cams[name] = {'prim': cam.prim_path, 'resolution_wh': list(self.get_camera_resolution(name)),
                          'intrinsics': self.get_camera_intrinsics(name).tolist(),
                          'focal_length_mm': float(cam.get_focal_length()),
                          'pose_world_wxyz': np.concatenate([p, q]).tolist(),
                          'pose_ros_wxyz': np.concatenate([pr, qr]).tolist(),
                          'rgb': name in self.rgb_cameras, 'depth': name in self.depth_cameras}
        return {
            'physics': dict(self.physics_scene_cfg, physics_dt=self.timestep, control_hz=self.control_hz,
                            frame_skip=self.frame_skip, rendering_per_control_step=1,
                            gravity_m_s2=9.81, gravity_dir=[0.0, 0.0, -1.0]),
            'right_arm': dict(arm_block(self.robot_right, self.RIGHT_CANONICAL_FROM_PHYSX,
                                        self.arm_joint_names + self.hand_joint_names, self.init_qpos[1]),
                              articulation_prim=self.sim_config['right_articulation_prim'],
                              base_prim=self.sim_config['right_base_prim'],
                              T_world_base=self.robot_right_transformation.tolist(),
                              ee_prim=self.sim_config['right_ee_prim'], tcp_prim=self._link_path('tcp'),
                              hand_stiffness_scale=float(self.sim_config.get('hand_stiffness_scale', 1.0)),
                              self_collision=not self.sim_config.get('disable_self_collision', True),
                              gravity=self.gravity_cfg['right_arm'],
                              gravity_compensation=self.gravity_cfg['compensation'],
                              body_masses_kg=[float(m) for m in self.body_masses],
                              body_coms_local=[[float(v) for v in c] for c in self.body_coms],
                              hand_mass_kg=self.hand_mass, tcp_mass_kg=self.tcp_mass,
                              vel_frame={
                                  'reference_point': '링크 원점 (pose 와 동일)',
                                  'physx_native': 'COM 기준 — 기록 시 v_origin = v_com - w x (R @ com_local) 로 변환',
                                  'com_local': {'right_hand_link': [float(v) for v in self.wrist_com_local],
                                                'tcp': [float(v) for v in self.tcp_com_local]},
                                  'angular': '기준점 무관 (PhysX 값 그대로)'},
                              wrench_frame={
                                  'convention': '부모 링크가 조인트를 통해 자식 링크에 가하는 힘·토크',
                                  'reference_point': '자식측 조인트 앵커 (= 자식 링크 원점, localPos1=0 실측)',
                                  'frame': '자식 링크 로컬',
                                  'joint_local_pose_identity': True,
                                  'wrist_supported_mass_kg': self.hand_mass,
                                  'tcp_supported_mass_kg': self.hand_mass + self.tcp_mass}),
            'left_arm': dict(arm_block(self.robot_left, self.LEFT_CANONICAL_FROM_PHYSX,
                                       self.arm_joint_names + list(XHAND_LEFT_DEFAULT_JOINT_ORDER), self.init_qpos[0]),
                             articulation_prim=self.sim_config['left_articulation_prim'],
                             base_prim=self.sim_config['left_base_prim'],
                             T_world_base=self.robot_left_transformation.tolist(),
                             gravity=self.gravity_cfg['left_arm'],
                             gravity_compensation=self.gravity_cfg['compensation'],
                             role='홈 자세 유지(계획/제어 없음)'),
            'cameras': cams,
            'scene': {'scene_usd': self.sim_config['scene_usd'], 'table_height': self.table_height,
                      **({'tray': self.sim_config['tray']} if self.sim_config.get('tray') else {})},
            'fingers': {'names': FINGER_NAMES, 'distal_links': FINGER_DISTAL_LINKS},
            'tactile': self._tactile_cfg_block(),
        }

    # ---------- 물체 ----------

    def spawn_object(self, mesh_path, scale, position, orientation_wxyz,
                     mass=None, friction=(0.9, 0.8), approximation='convexHull'):
        """형상·질량 설정당 1회 저작 + pose-only 리셋. position/orientation은 호출자가 확정.
        approximation: convexHull(기본) | convexDecomposition | sdf — object_util.author_object_prim 참조."""
        import trimesh
        key = (mesh_path, float(scale), approximation, mass)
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
                               static_friction=friction[0], dynamic_friction=friction[1],
                               approximation=approximation)
            self.object = SingleRigidPrim(prim_path='/World/object', name='object')
            self.world.scene.add(self.object)
            self.world.reset()
            # 갓 저작된 rigid body는 첫 물리 스텝 이전의 pose/velocity 쓰기가 커밋되지 않는다
            # (Isaac 5.1 실측 — 6.0.1에서도 유지; 스텝 1회는 무해)
            self._apply_gravity_ff()  # world.stop() 이 actuation force 를 지웠으므로 재인가
            self.world.step(render=False)
            self._authored_object_key = key
            self.object_geom = self._build_object_geometry(mesh_path, scale, approximation)
            self.object_vertices = mesh.vertices if self.sim_config.get('tray') else None
            # COM 은 콜라이더 근사(convexHull/Decomposition/sdf)와 질량 가정에 따라 달라지므로 저작 후 실측한다
            coms = self.object._rigid_prim_view.get_coms()
            self.object_com_local = np.asarray(coms[0] if isinstance(coms, tuple) else coms,
                                               dtype=np.float64).reshape(-1)[:3]
            self.object_info = {'mesh_path': mesh_path, 'scale': float(scale), 'mass': float(mass),
                                'static_friction': float(friction[0]), 'dynamic_friction': float(friction[1]),
                                'collision_approximation': approximation,
                                'volume_scaled': float(mesh.volume) if mesh.is_watertight else None,
                                'linear_damping': 0.1, 'angular_damping': 0.1,
                                'contact_offset': 0.02, 'rest_offset': 0.0,
                                'com_mesh_origin': [float(v) for v in self.object_com_local],
                                'tactile_geometry': self.object_geom.meta() if self.object_geom is not None else None}

        self.object.set_world_pose(position=np.asarray(position, dtype=np.float64),
                                   orientation=np.asarray(orientation_wxyz, dtype=np.float64))
        self.object.set_linear_velocity(np.zeros(3))
        self.object.set_angular_velocity(np.zeros(3))

    def get_object_pose(self):
        if self.object is None:
            return np.array([0., 0., 0., 1., 0., 0., 0.])
        return self._pose7(self.object)  # wxyz

    def reset_to_home(self, settle_object=True):
        """양팔 홈 복귀 + (있으면) 물체 정착. 반환: warm_up 진단 dict."""
        self.robot_left.set_joint_positions(self._to_physx(self.init_qpos[0], self.LEFT_CANONICAL_FROM_PHYSX))
        self.robot_left.set_joint_velocities(np.zeros(18))
        self.robot_right.set_joint_positions(self._to_physx(self.init_qpos[1], self.RIGHT_CANONICAL_FROM_PHYSX))
        self.robot_right.set_joint_velocities(np.zeros(18))
        info = self.warm_up() if settle_object else self.warm_up(max_steps=round(self.control_hz))
        self.object_init_pose = self.get_object_pose()
        return info

    def warm_up(self, min_steps=None, max_steps=None, lin_vel_thresh=0.005, ang_vel_thresh=0.05, stable_steps=None):
        # Preserve the historical 1 s minimum, 8 s limit and 0.5 s stable window.
        min_steps = round(self.control_hz) if min_steps is None else min_steps
        max_steps = round(8 * self.control_hz) if max_steps is None else max_steps
        stable_steps = round(0.5 * self.control_hz) if stable_steps is None else stable_steps
        # ang 0.05 rad/s: 원통형 물체(jar/can)의 미세 롤 지터는 정착으로 간주 (실측: 100스텝 타임아웃)
        has_object = self.object is not None
        num_steps = max_steps if has_object else min_steps
        stable_count = 0
        settled = not has_object
        last_lin_v = last_ang_v = None
        step = 0

        for step in range(num_steps):
            self.apply_action(np.concatenate(self.init_qpos, axis=-1))
            self._physics_substeps()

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

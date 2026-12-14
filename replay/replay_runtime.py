"""Adapter for the recorded Isaac environment; importing this file needs no Isaac.

The effective profile is applied to the context's active physics scene. The
reference scene remains present because it is part of the delivered USD.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np


def _resolve(config, path):
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (Path(config['_root']) / value).resolve()


def translate_config(config):
    """Translate the unified profile without importing or launching Isaac."""
    from isaacexec.robot_const import (
        RB5_ARM_JOINT_ORDER, XHAND_LEFT_DEFAULT_JOINT_ORDER,
        XHAND_RIGHT_DEFAULT_JOINT_ORDER,
    )
    simulation, robot = config['simulation'], config['robot']
    dt, control_dt = float(simulation['physics_dt_s']), float(simulation['control_dt_s'])
    substeps = simulation['substeps_per_action']
    if (not math.isfinite(dt) or not math.isfinite(control_dt) or dt <= 0 or control_dt <= 0
            or isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1
            or not math.isclose(dt * substeps, control_dt, rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError('simulation timing must satisfy control_dt_s = physics_dt_s * integer substeps_per_action')
    for side, hand in (('left', XHAND_LEFT_DEFAULT_JOINT_ORDER), ('right', XHAND_RIGHT_DEFAULT_JOINT_ORDER)):
        arm = robot[side]
        expected = list(RB5_ARM_JOINT_ORDER) + list(hand)
        if arm['joint_names'] != expected:
            raise ValueError(f'robot.{side}.joint_names must use the recorded canonical order {expected}')
        for key in ('home_q', 'stiffness', 'damping', 'max_effort', 'max_velocity', 'lower', 'upper'):
            values = np.asarray(arm[key], dtype=float)
            if values.shape != (18,) or not np.isfinite(values).all():
                raise ValueError(f'robot.{side}.{key} must contain 18 finite values')
        if (np.any(np.asarray(arm['lower']) >= np.asarray(arm['upper']))
                or np.any(np.asarray(arm['home_q']) < np.asarray(arm['lower']))
                or np.any(np.asarray(arm['home_q']) > np.asarray(arm['upper']))):
            raise ValueError(f'robot.{side} home_q must be inside valid limits')
        for key in ('stiffness', 'damping', 'max_effort', 'max_velocity'):
            if np.any(np.asarray(arm[key]) < 0):
                raise ValueError(f'robot.{side}.{key} must be nonnegative')
    compensation = robot['gravity_compensation']
    if compensation not in ('none', 'feedforward'):
        raise ValueError('robot.gravity_compensation must be none or feedforward')
    cameras = copy.deepcopy(config['replay']['cameras'])
    tactile = copy.deepcopy(config['sensors']['tactile'])
    selected = config['replay']['observations']
    reaction_observer = any(k.startswith(('fingertip_', 'tactile_'))
                            and k != 'fingertip_physx_normal_force' for k in selected)
    tactile['enable'] = bool(tactile.get('enable', True) or reaction_observer)
    tactile['layout'] = str(_resolve(config, tactile['layout']))
    return {
        'asset_path': str(Path(config['_root']).resolve()),
        'sim': dict(copy.deepcopy(robot['prims']), scene_usd=robot['scene_usd'],
                    table_height=simulation['table_height'], hand_stiffness_scale=1.,
                    disable_self_collision=not robot['self_collision'],
                    gravity={'left_arm': bool(robot['left']['gravity']),
                             'right_arm': bool(robot['right']['gravity']),
                             'compensation': compensation}),
        'record': {'cameras': cameras,
                   'fingertip_contact_forces': bool(config['sensors']['fingertip_contact_forces'])},
        'tactile': tactile,
    }


def strict_json(value):
    """Convert tensor/USD values, including schema nonfinite defaults, to JSON."""
    if isinstance(value, dict):
        return {str(key): strict_json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return strict_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [strict_json(item) for item in value]
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    # Gf vectors, quaternions and USD arrays expose iterable Python values.
    try:
        return [strict_json(item) for item in value]
    except TypeError:
        return str(value)


def object_descriptor_key(descriptor):
    """Physical cache identity includes every declared descriptor field."""
    return json.dumps(strict_json(descriptor), sort_keys=True, separators=(',', ':'), allow_nan=False)


_PHYSICS_GETTERS = {
    'physics_dt': 'get_physics_dt', 'solver_type': 'get_solver_type',
    'gpu_dynamics': 'is_gpu_dynamics_enabled', 'broadphase': 'get_broadphase_type',
    'ccd': 'is_ccd_enabled', 'bounce_threshold': 'get_bounce_threshold',
    'stabilization': 'is_stablization_enabled',
    'friction_offset_threshold': 'get_friction_offset_threshold',
    'friction_correlation_distance': 'get_friction_correlation_distance',
    'scene_query_support': 'get_enable_scene_query_support',
}


def _context_snapshot(env):
    context = env.world.get_physics_context()
    result = {key: getattr(context, getter)() for key, getter in _PHYSICS_GETTERS.items()}
    result['active_scene'] = str(context.get_current_physics_scene_prim().GetPath())
    direction, magnitude = context.get_gravity()
    result.update(gravity_dir=list(direction), gravity_m_s2=float(magnitude),
                  control_hz=env.control_hz, frame_skip=env.frame_skip,
                  rendering_per_control_step=env.rendering_per_control_step,
                  rendering_count_source='last_camera_capture')
    return strict_json(result)


def _apply_physics_profile(env):
    context = env.world.get_physics_context()
    active = str(context.get_current_physics_scene_prim().GetPath())
    simulation = env.replay_config['simulation']
    if active != simulation['active_scene']:
        raise ValueError(f"simulation.active_scene {simulation['active_scene']!r} differs from context scene {active!r}")
    scene = simulation['scene']
    context.set_physics_dt(float(simulation['physics_dt_s']))
    # GPU switching can disable CCD, so set CCD after the dynamics selection.
    for key, setter in (
            ('solver_type', 'set_solver_type'), ('gpu_dynamics', 'enable_gpu_dynamics'),
            ('broadphase', 'set_broadphase_type'), ('ccd', 'enable_ccd'),
            ('bounce_threshold', 'set_bounce_threshold'), ('stabilization', 'enable_stabilization'),
            ('friction_offset_threshold', 'set_friction_offset_threshold'),
            ('friction_correlation_distance', 'set_friction_correlation_distance')):
        getattr(context, setter)(scene[key])
    for key in scene:
        actual = getattr(context, _PHYSICS_GETTERS[key])()
        expected = scene[key]
        equal = math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8) if isinstance(expected, float) else actual == expected
        if not equal:
            raise RuntimeError(f'active scene refused simulation.scene.{key}: declared={expected!r}, effective={actual!r}')


def _apply_robot_profile(env):
    """Apply canonical values through PhysX's tensor API, once per world reset."""
    env.init_qpos = []
    for side, robot, canonical in (
            ('left', env.robot_left, env.LEFT_CANONICAL_FROM_PHYSX),
            ('right', env.robot_right, env.RIGHT_CANONICAL_FROM_PHYSX)):
        profile = env.replay_config['robot'][side]
        physics = robot._articulation_view._physics_view
        indices = np.array([0], dtype=np.uint32)
        def mapped(values):
            result = np.empty(18, dtype=np.float32)
            result[canonical] = values
            return result.reshape(1, 18)
        for key, setter in (('stiffness', 'set_dof_stiffnesses'), ('damping', 'set_dof_dampings'),
                            ('max_effort', 'set_dof_max_forces'), ('max_velocity', 'set_dof_max_velocities')):
            getattr(physics, setter)(mapped(profile[key]), indices)
        limits = np.stack([mapped(profile['lower']), mapped(profile['upper'])], axis=-1)
        physics.set_dof_limits(limits, indices)
        robot.set_solver_position_iteration_count(int(profile['solver_position_iterations']))
        robot.set_solver_velocity_iteration_count(int(profile['solver_velocity_iterations']))
        robot.set_enabled_self_collisions(bool(env.replay_config['robot']['self_collision']))
        env.init_qpos.append(np.asarray(profile['home_q'], dtype=np.float32))
        if side == 'right':
            env.joint_limits_right = (np.asarray(profile['lower']), np.asarray(profile['upper']))


def prepare_episode(env, config, demo_id):
    """Reset the recorded scene, then execute the original settling procedure."""
    scene_id = demo_id.rsplit('/', 1)[0]
    scene = config['scenes'][scene_id]
    descriptor = copy.deepcopy(config['objects'][scene['object']])
    descriptor['mesh'] = str(_resolve(config, descriptor['mesh']))
    env.spawn_configured_object(descriptor, scene['object_pose_world'])
    env.object.set_linear_velocity(np.asarray(scene['object_linear_velocity'], dtype=float))
    env.object.set_angular_velocity(np.asarray(scene['object_angular_velocity'], dtype=float))
    env.init_qpos = [np.asarray(config['robot'][side]['home_q'], dtype=np.float32) for side in ('left', 'right')]
    for robot, home, indices in (
            (env.robot_left, env.init_qpos[0], env.LEFT_CANONICAL_FROM_PHYSX),
            (env.robot_right, env.init_qpos[1], env.RIGHT_CANONICAL_FROM_PHYSX)):
        robot.set_joint_positions(env._to_physx(home, indices))
        robot.set_joint_velocities(np.zeros(18))
    reset = config['simulation']['reset']
    stable_count, settled = 0, False
    last_lin, last_ang = None, None
    for step in range(int(reset['max_steps'])):
        env.apply_action(np.concatenate(env.init_qpos))
        env._physics_substeps()
        if step + 1 >= reset['min_steps']:
            last_lin = float(np.linalg.norm(env.object.get_linear_velocity()))
            last_ang = float(np.linalg.norm(env.object.get_angular_velocity()))
            if last_lin < reset['lin_vel_thresh'] and last_ang < reset['ang_vel_thresh']:
                stable_count += 1
            else:
                stable_count = 0
            if stable_count >= reset['stable_steps']:
                settled = True
                break
    env.object_init_pose = env.get_object_pose()
    env._rendering_diagnostics = _new_rendering_diagnostics()
    renders = int(reset['camera_warmup_renders']) if env.cameras else 0
    if env.cameras:
        env.world.render()  # The original warm_up terminal render.
        for _ in range(renders):
            env.world.render()
        _render_current_cameras(env)  # Guarantee the initial RGB/depth capture too.
    # stop/reset can invalidate SDK subscription handles. Ensure the observer
    # is attached after every reset and before the first observation/action.
    _attach_simulation_clock(env)
    return {'settled': settled, 'steps': step + 1, 'lin_vel': last_lin, 'ang_vel': last_ang,
            'camera_warmup_renders': renders, 'scene_id': scene_id,
            'object_pose_after_reset': strict_json(env.object_init_pose),
            'initial_state': _current_state_snapshot(env),
            'simulation_clock': simulation_clock(env),
            'global_post_step_clock': _global_post_step_clock(env),
            'rendering': _rendering_snapshot(env)}


def _attach_simulation_clock(env):
    """Subscribe to actual pre-step events without changing physics state."""
    name = 'replay_simulation_clock'
    if not hasattr(env, '_simulation_clock'):
        env._simulation_clock = {'current_time_s': 0., 'current_time_step_index': 0}
    if env.world.physics_callback_exists(name):
        return
    clock = env._simulation_clock
    def record_step(dt):
        clock['current_time_s'] += float(dt)
        clock['current_time_step_index'] += 1
    env.world.add_physics_callback(name, record_step)


def simulation_clock(env):
    """Read a pre-step observer: one event per actual global physics step.

    Isaac 6.0.1 post-step events fire once per PhysicsScene, including the empty
    reference scene. Its World/SimulationManager clocks therefore double-count
    this delivered scene. The pre-step stream was verified against one-step
    rigid-body motion and an isolated stage with the reference scene inactive.
    """
    return {'current_time_s': float(env._simulation_clock['current_time_s']),
            'current_time_step_index': int(env._simulation_clock['current_time_step_index']),
            'source': 'physics_pre_step_events'}


def _global_post_step_clock(env):
    """Retain the SDK's per-scene post-event clock as an explicit diagnostic."""
    return {'current_time_s': float(env.world.current_time),
            'current_time_step_index': int(env.world.current_time_step_index),
            'source': 'world_post_step_events_all_physics_scenes'}


def _current_state_snapshot(env):
    state = {}
    for side, robot, indices in (('left', env.robot_left, env.LEFT_CANONICAL_FROM_PHYSX),
                                 ('right', env.robot_right, env.RIGHT_CANONICAL_FROM_PHYSX)):
        state[f'{side}_q'] = np.asarray(robot.get_joint_positions())[indices]
        state[f'{side}_qd'] = np.asarray(robot.get_joint_velocities())[indices]
    if env.object is not None:
        state.update(object_pose_world=env.get_object_pose(),
                     object_linear_velocity_com=env.object.get_linear_velocity(),
                     object_angular_velocity=env.object.get_angular_velocity())
    return strict_json(state)


def _new_rendering_diagnostics():
    return {
        'policy': 'camera_render_reference_barrier',
        'clock_source': 'world_post_step_events_all_physics_scenes',
        'target_source': 'post_step_index_times_nominal_physics_dt',
        'frame_match_tolerance_ns': 1,
        'status': 'not_captured', 'max_updates_per_capture': 8,
        'last_update_count': 0, 'capture_count': 0, 'total_update_count': 0,
        'min_update_count': None, 'max_update_count': None,
        'target_reference_time_ns': None, 'camera_frames': {},
    }


def _rendering_snapshot(env):
    """Report observed camera completion separately from the physics clock."""
    return copy.deepcopy(getattr(env, '_rendering_diagnostics', _new_rendering_diagnostics()))


def _reset_camera_epoch(env):
    """Reset unregistered cameras after World resets its render-reference clock."""
    for camera in env.cameras.values():
        camera.post_reset()  # Clear elapsed/previous time used by frequency gating.
        camera.initialize(attach_rgb_annotator=False)  # Clear cached frame; retain RGB/depth annotators.


def _render_current_cameras(env):
    """Drain rendering until every camera represents the final physics state.

    Camera rendering_time is an SDK render-reference clock, not physical time.
    Its nominal post-step grid avoids float32 callback accumulation drift. The
    physical interval is measured independently by the pre-step observer.
    """
    if not env.cameras:
        return
    world = env.world
    diagnostics = _rendering_snapshot(env)
    target = round(world.current_time_step_index
                   * world.get_physics_context().get_physics_dt() * 1_000_000_000)
    diagnostics.update(target_reference_time_ns=target,
                       raw_world_post_step_time_s=float(world.current_time),
                       raw_world_post_step_index=int(world.current_time_step_index))
    for count in range(1, diagnostics['max_updates_per_capture'] + 1):
        world.render()
        frames = {}
        for name, camera in env.cameras.items():
            frame = camera.get_current_frame()
            time = frame.get('rendering_time')
            valid = time is not None and math.isfinite(float(time))
            frames[name] = {
                'rendering_time_s': float(time) if valid else None,
                'rendering_time_ns': round(float(time) * 1_000_000_000) if valid else None,
                'reference_time': frame.get('rendering_frame'),
                'sdk_frequency_setting': camera.get_frequency(),
                'acquisition_mode': 'every_render' if camera.get_frequency() < 0 else 'frequency_gated',
            }
        diagnostics.update(last_update_count=count, camera_frames=frames)
        if all(frame['rendering_time_ns'] is not None
               and abs(frame['rendering_time_ns'] - target) <= 1 for frame in frames.values()):
            diagnostics['status'] = 'current'
            diagnostics['capture_count'] += 1
            diagnostics['total_update_count'] += count
            previous_min, previous_max = diagnostics['min_update_count'], diagnostics['max_update_count']
            diagnostics['min_update_count'] = count if previous_min is None else min(previous_min, count)
            diagnostics['max_update_count'] = count if previous_max is None else max(previous_max, count)
            env._rendering_diagnostics = diagnostics
            return
    diagnostics['status'] = 'timeout'
    env._rendering_diagnostics = diagnostics
    raise RuntimeError(f"camera frames did not match render reference {target} ns after "
                       f"{diagnostics['last_update_count']} render updates: {strict_json(frames)}")


def create_environment(config):
    """Launch Isaac, then import and construct the replay-specific environment."""
    legacy = translate_config(config)
    from isaacexec.sim_app import launch_app
    launch_app(headless=True)
    return _build_environment_type()(config, legacy)


def _build_environment_type():
    # Every simulator import stays below launch_app in create_environment.
    from isaacexec.pickplace_env import PickPlaceEnv
    from isaacexec.object_util import author_object_prim
    from isaacsim.core.prims import SingleRigidPrim
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.sensors.camera import Camera
    from pxr import PhysxSchema

    class ReplayEnv(PickPlaceEnv):
        def __init__(self, config, legacy):
            self.replay_config = config
            super().__init__(legacy, control_hz=1 / config['simulation']['control_dt_s'],
                             timestep=config['simulation']['physics_dt_s'])
            self.frame_skip = int(config['simulation']['substeps_per_action'])
            self._stage = get_current_stage()

        def _configure_physics_scene(self, stage):
            super()._configure_physics_scene(stage)  # Preserve the inactive reference scene.
            _apply_physics_profile(self)

        def _set_up_cameras(self):
            self.cameras, self.rgb_cameras, self.depth_cameras = {}, [], []
            for name, camera in self.record_config['cameras'].items():
                if not (camera.get('rgb') or camera.get('depth')):
                    continue
                self.cameras[name] = Camera(prim_path=camera['prim'], name=f'cam_{name}',
                                            resolution=tuple(camera['resolution']), frequency=-1)
                if self.cameras[name].get_frequency() != -1:
                    raise RuntimeError(f"camera {name!r} refused every-render acquisition: "
                                       f"SDK frequency setting {self.cameras[name].get_frequency()}")
                if camera.get('rgb'):
                    self.rgb_cameras.append(name)
                if camera.get('depth'):
                    self.depth_cameras.append(name)
            self.primary_camera = next(iter(self.cameras), None)

        def _post_reset_setup(self):
            super()._post_reset_setup()
            _apply_robot_profile(self)

        @property
        def rendering_per_control_step(self):
            return _rendering_snapshot(self)['last_update_count'] if self.cameras else 0

        def step(self, action, render=True):
            super().step(action, render=False)
            if render:
                _render_current_cameras(self)

        def spawn_configured_object(self, descriptor, pose):
            """Author all descriptor values; reuse only physically identical bodies."""
            import trimesh
            key = object_descriptor_key(descriptor)
            mesh_path, scale = descriptor['mesh'], float(descriptor['scale'])
            approximation = descriptor['collision_approximation']
            if self._authored_object_key != key:
                self.world.stop()
                if self.world.scene.object_exists('object'):
                    self.world.scene.remove_object('object', registry_only=True)
                names = ('mass', 'static_friction', 'dynamic_friction', 'restitution',
                         'linear_damping', 'angular_damping', 'contact_offset', 'rest_offset',
                         'solver_position_iterations', 'solver_velocity_iterations')
                author_object_prim(get_current_stage(), '/World/object', mesh_path, scale,
                                   approximation=approximation,
                                   **{name: descriptor[name] for name in names})
                prim = get_current_stage().GetPrimAtPath('/World/object')
                if approximation == 'convexDecomposition':
                    cooking = PhysxSchema.PhysxConvexDecompositionCollisionAPI(prim)
                    cooking.CreateMaxConvexHullsAttr().Set(int(descriptor['max_convex_hulls']))
                    cooking.CreateHullVertexLimitAttr().Set(int(descriptor['hull_vertex_limit']))
                self.object = SingleRigidPrim(prim_path='/World/object', name='object')
                # SingleRigidPrim's RigidPrim wrapper prepares contact reporting
                # by setting sleepThreshold=0 even with contact tracking disabled.
                # Apply the unified profile after that constructor, before reset.
                PhysxSchema.PhysxRigidBodyAPI(prim).CreateSleepThresholdAttr().Set(float(descriptor['sleep_threshold']))
                self.world.scene.add(self.object)
                self.world.reset()
                _reset_camera_epoch(self)
                # Reapply editable drive settings before the original commit step.
                _apply_robot_profile(self)
                self._apply_gravity_ff()
                self.world.step(render=False)
                self._authored_object_key = key
                self.object_geom = self._build_object_geometry(mesh_path, scale, approximation)
                coms = self.object._rigid_prim_view.get_coms()
                self.object_com_local = np.asarray(coms[0] if isinstance(coms, tuple) else coms,
                                                   dtype=float).reshape(-1)[:3]
                mesh = trimesh.load(mesh_path, force='mesh')
                mesh.apply_scale(scale)
                self.object_info = dict(copy.deepcopy(descriptor), mesh_path=mesh_path,
                                        volume_scaled=float(mesh.volume) if mesh.is_watertight else None,
                                        com_mesh_origin=self.object_com_local.tolist(),
                                        tactile_geometry=self.object_geom.meta() if self.object_geom is not None else None)
            pose = np.asarray(pose, dtype=float)
            self.object.set_world_pose(position=pose[:3], orientation=pose[3:])
            self.object.set_linear_velocity(np.zeros(3))
            self.object.set_angular_velocity(np.zeros(3))

    return ReplayEnv


def _tensor_shapes(physics):
    """Read resolved per-shape values without constructing another physics view."""
    return {
        'shape_material_properties': physics.get_material_properties(),
        'shape_material_columns': ['static_friction', 'dynamic_friction', 'restitution'],
        'shape_contact_offsets': physics.get_contact_offsets(),
        'shape_rest_offsets': physics.get_rest_offsets(),
    }


def _scene_statistics(scene_path):
    """Read native scene membership; unsupported SDKs report unavailability."""
    try:
        from omni.usd import get_context
        from omni.physx.bindings._physx import (
            PhysicsSceneStats, acquire_physx_statistics_interface,
        )
        from pxr import PhysicsSchemaTools, Sdf

        stats = PhysicsSceneStats()
        available = acquire_physx_statistics_interface().get_physx_scene_statistics(
            get_context().get_stage_id(), PhysicsSchemaTools.sdfPathToInt(Sdf.Path(scene_path)), stats)
        if not available:
            return {'status': 'unavailable', 'reason': 'PhysX returned no statistics for this scene'}
        return {'status': 'available', 'nb_articulations': int(stats.nb_articulations),
                'nb_dynamic_rigids': int(stats.nb_dynamic_rigids),
                'nb_static_rigids': int(stats.nb_static_rigids)}
    except Exception as exc:
        return {'status': 'unavailable', 'reason': f'{type(exc).__name__}: {exc}'}


def _stage_snapshot(stage):
    scenes, owners, colliders = [], [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        attrs = {str(attr.GetName()): strict_json(attr.Get()) for attr in prim.GetAttributes()
                 if str(attr.GetName()).startswith(('physics:', 'physx'))}
        if prim.GetTypeName() == 'PhysicsScene':
            scenes.append({'path': path, 'attrs': attrs,
                           'native_statistics': _scene_statistics(path)})
        for relation in prim.GetRelationships():
            name = str(relation.GetName())
            if 'simulationOwner' in name:
                owners.append({'path': path, 'relation': name,
                               'targets': [str(target) for target in relation.GetTargets()]})
        schemas = list(prim.GetAppliedSchemas())
        ancestor, rigid = prim, False
        while ancestor and ancestor.IsValid():
            if 'PhysicsRigidBodyAPI' in ancestor.GetAppliedSchemas():
                rigid = True
                break
            ancestor = ancestor.GetParent()
        if 'PhysicsCollisionAPI' in schemas and not rigid:
            colliders.append({'path': path, 'schema_attributes': attrs,
                              'physics_material_relationships': [
                                  {'name': str(rel.GetName()), 'targets': [str(target) for target in rel.GetTargets()]}
                                  for rel in prim.GetRelationships() if 'material:binding' in str(rel.GetName())]})
    return {'scenes': scenes, 'simulation_owner_relations': owners,
            'static_colliders': {'effective_material_status': 'unresolved_without_new_physics_view',
                                 'provenance': 'Composed USD schema attributes and authored material bindings; no physics view was added.',
                                 'colliders': colliders}}


def runtime_snapshot(env):
    """Return effective runtime and composed-stage settings as strict JSON data."""
    robot_cfg = env.get_robot_cfg()
    physics_cfg = _context_snapshot(env)
    robot_cfg['physics'] = physics_cfg
    articulations = {}
    for side, robot, canonical, home in (
            ('left', env.robot_left, env.LEFT_CANONICAL_FROM_PHYSX, env.init_qpos[0]),
            ('right', env.robot_right, env.RIGHT_CANONICAL_FROM_PHYSX, env.init_qpos[1])):
        physics = robot._articulation_view._physics_view
        block = robot_cfg[f'{side}_arm']
        for key, getter in (('stiffness', 'get_dof_stiffnesses'), ('damping', 'get_dof_dampings'),
                            ('max_effort', 'get_dof_max_forces'), ('max_velocity', 'get_dof_max_velocities')):
            block[key] = np.asarray(getattr(physics, getter)())[0, canonical].tolist()
        limits = np.asarray(physics.get_dof_limits())[0, canonical]
        block.update(lower=limits[:, 0].tolist(), upper=limits[:, 1].tolist(),
                     home_q=np.asarray(home).tolist(),
                     solver_position_iterations=robot.get_solver_position_iteration_count(),
                     solver_velocity_iterations=robot.get_solver_velocity_iteration_count(),
                     self_collision=bool(robot.get_enabled_self_collisions()))
        details = dict(_tensor_shapes(physics), body_names=list(robot._articulation_view.body_names))
        details['body_disable_gravity'] = physics.get_disable_gravities()
        articulations[side] = details
    cameras = copy.deepcopy(robot_cfg['cameras'])
    for name, block in cameras.items():
        block['resolution'] = list(env.get_camera_resolution(name))
        block['sdk_frequency_setting'] = env.cameras[name].get_frequency()
        block['acquisition_mode'] = 'every_render' if block['sdk_frequency_setting'] < 0 else 'frequency_gated'
    result = dict(_stage_snapshot(env._stage), physics=physics_cfg, robot_cfg=robot_cfg,
                  articulations=articulations, cameras=cameras,
                  right_body_names=list(env.right_body_names), link_names=list(env.right_body_names),
                  current_state=_current_state_snapshot(env),
                  simulation_clock=simulation_clock(env),
                  global_post_step_clock=_global_post_step_clock(env),
                  rendering=_rendering_snapshot(env),
                  declared_profile={key: copy.deepcopy(env.replay_config[key])
                                    for key in ('robot', 'simulation', 'objects', 'sensors')},
                  object=None)
    if env.object is not None:
        view = env.object._rigid_prim_view
        prim = env._stage.GetPrimAtPath('/World/object')
        result['object'] = {
            'declared': copy.deepcopy(env.object_info),
            'effective': dict(_tensor_shapes(view._physics_view), mass=view.get_masses(),
                              com_mesh_origin=env.object_com_local,
                              coms=view.get_coms(), inertias=view.get_inertias(),
                              sleep_threshold=view.get_sleep_thresholds()),
            'schema_attributes': {str(attr.GetName()): strict_json(attr.Get()) for attr in prim.GetAttributes()
                                  if str(attr.GetName()).startswith(('physics:', 'physx'))},
        }
    return strict_json(result)

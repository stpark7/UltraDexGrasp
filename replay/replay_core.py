"""Portable replay contract and observation collection, without Isaac imports.

Actions are absolute canonical right-arm/hand positions.  A run captures before
all T commands, then captures their final result: T commands, T+1 observations.
All filesystem paths are relative to the single editable config's directory.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

from isaacexec.episode import (
    FINGER_NAMES, FINGERTIP_FORCE_SOURCE, FRAME_CONVENTION, NAN_OK_KEYS, SPEC,
    VEL_REFERENCE,
)
from isaacexec.robot_const import (
    RB5_ARM_JOINT_ORDER, XHAND_LEFT_DEFAULT_JOINT_ORDER,
    XHAND_RIGHT_DEFAULT_JOINT_ORDER,
)
from isaacexec.tactile_model import STATUS_BITS, TACTILE_SIGN, TaxelLayout

# Only measured channels are selectable. Names, units, timing and camera
# calibration live in metadata; actions and stages remain immutable inputs.
OBSERVATION_SHAPES = {
    'state': (18,), 'arm_q': (6,), 'hand_q': (12,), 'left_q': (18,),
    'arm_qd': (6,), 'hand_qd': (12,), 'left_qd': (18,),
    'object_pose': (7,), 'wrist_pose': (7,), 'tcp_pose': (7,),
    'object_vel': (6,), 'wrist_vel': (6,), 'tcp_vel': (6,),
    'wrist_wrench': (6,), 'tcp_wrench': (6,), 'arm_tau': (6,), 'hand_tau': (12,),
    'arm_tau_ff': (6,), 'hand_tau_ff': (12,),
    'fingertip_force': (5, 3), 'fingertip_cop': (5, 3),
    'fingertip_wrench': (5, 6), 'fingertip_pose': (5, 7),
    'tactile_force': (5, 120, 3), 'tactile_status': (5,), 'tactile_diag': (5, 3),
    'fingertip_physx_normal_force': (5, 3), 'link_wrench': (None, 6),
}
OBSERVATION_CHANNELS = tuple(OBSERVATION_SHAPES)
TACTILE_CHANNELS = frozenset(k for k in OBSERVATION_SHAPES
                             if k.startswith(('fingertip_', 'tactile_'))
                             and k != 'fingertip_physx_normal_force')


def load_config(path):
    """Read YAML and remember its parent so a relocated bundle stays usable."""
    path = Path(path).expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f'cannot read config {path}: {exc}') from exc
    if not isinstance(config, dict):
        raise ValueError('config must be a YAML mapping')
    config['_root'] = str(path.parent)
    return config


def resolve_path(config, path):
    """Resolve a config-owned path against the config parent, never the CWD."""
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError(f'expected nonempty path, got {path!r}')
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(config['_root']) / candidate
    return candidate.resolve()


def _mapping(config, key):
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'{key} must be a mapping')
    return value


def _number(value, label, *, minimum=None, strictly_positive=False):
    if isinstance(value, (bool, str)):
        raise ValueError(f'{label} must be a finite number')
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} must be a finite number') from exc
    if not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if strictly_positive and value <= 0:
        raise ValueError(f'{label} must be positive')
    if minimum is not None and value < minimum:
        raise ValueError(f'{label} must be >= {minimum}')
    return value


def _integer(value, label, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return int(value)


def _vector(value, length, label):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label} must contain {length} finite numbers') from exc
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f'{label} must contain {length} finite numbers')
    return array


def _boolean(value, label):
    if not isinstance(value, bool):
        raise ValueError(f'{label} must be boolean')


def _selected_channels(config):
    observations = _mapping(config, 'replay').get('observations')
    if not isinstance(observations, list) or not all(isinstance(k, str) for k in observations):
        raise ValueError('replay.observations must be a list of channel names')
    unknown = sorted(set(observations) - set(OBSERVATION_CHANNELS))
    if unknown:
        raise ValueError(f'unknown observation channels: {unknown}; allowed: {list(OBSERVATION_CHANNELS)}')
    if len(observations) != len(set(observations)):
        raise ValueError('duplicate replay observation channels')
    return observations


def enabled_cameras(config):
    """Return cameras with at least one requested image channel."""
    cameras = _mapping(config, 'replay').get('cameras', {})
    if not isinstance(cameras, dict):
        raise ValueError('replay.cameras must be a mapping')
    enabled = {}
    for name, camera in cameras.items():
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name):
            raise ValueError(f'invalid camera name {name!r}')
        if not isinstance(camera, dict):
            raise ValueError(f'camera {name} must be a mapping')
        for channel in ('rgb', 'depth'):
            _boolean(camera.get(channel, False), f'camera {name}.{channel}')
        if not (camera.get('rgb', False) or camera.get('depth', False)):
            continue
        if not isinstance(camera.get('prim'), str) or not camera['prim'].startswith('/'):
            raise ValueError(f'camera {name}.prim must be an absolute prim path')
        resolution = camera.get('resolution')
        if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
            raise ValueError(f'camera {name}.resolution must be [width, height]')
        for dimension in resolution:
            _integer(dimension, f'camera {name}.resolution', minimum=1)
        if camera.get('rgb', False) and any(dimension % 2 for dimension in resolution):
            raise ValueError(f'camera {name}: RGB MP4 requires even width and height')
        enabled[name] = camera
    return enabled


def _timing(config):
    simulation = _mapping(config, 'simulation')
    dt = _number(simulation.get('control_dt_s'), 'simulation.control_dt_s', strictly_positive=True)
    physics_dt = _number(simulation.get('physics_dt_s'), 'simulation.physics_dt_s', strictly_positive=True)
    substeps = _integer(simulation.get('substeps_per_action'), 'simulation.substeps_per_action', minimum=1)
    if not math.isclose(dt, physics_dt * substeps, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError('control_dt_s must equal physics_dt_s * integral substeps_per_action')
    return dt, physics_dt, substeps


def _validate_profile(config):
    if config.get('schema_version') != 1 or isinstance(config.get('schema_version'), bool):
        raise ValueError('unsupported config schema_version (expected 1)')
    _selected_channels(config)
    enabled_cameras(config)
    _timing(config)
    robot = _mapping(config, 'robot')
    for side, hand_names in (('left', XHAND_LEFT_DEFAULT_JOINT_ORDER),
                             ('right', XHAND_RIGHT_DEFAULT_JOINT_ORDER)):
        arm = _mapping(robot, side)
        names = arm.get('joint_names')
        expected = list(RB5_ARM_JOINT_ORDER) + list(hand_names)
        if names != expected:
            raise ValueError(f'robot.{side}.joint_names must match unique canonical mapping {expected}')
        for key in ('home_q', 'stiffness', 'damping', 'max_effort', 'max_velocity', 'lower', 'upper'):
            value = _vector(arm.get(key), 18, f'robot.{side}.{key}')
            if key in ('stiffness', 'damping', 'max_effort', 'max_velocity') and (value < 0).any():
                raise ValueError(f'robot.{side}.{key} must be nonnegative')
        lower, upper, home = (np.asarray(arm[key]) for key in ('lower', 'upper', 'home_q'))
        if (lower >= upper).any():
            raise ValueError(f'robot.{side} lower must be below upper joint limits')
        if (home < lower).any() or (home > upper).any():
            raise ValueError(f'robot.{side} home_q must be inside joint limits')
        for key in ('solver_position_iterations', 'solver_velocity_iterations'):
            _integer(arm.get(key), f'robot.{side}.{key}', minimum=1)
        _boolean(arm.get('gravity'), f'robot.{side}.gravity')
    if robot.get('gravity_compensation') not in ('feedforward', 'none'):
        raise ValueError('robot.gravity_compensation must be feedforward or none')
    if any(k.endswith('_tau_ff') for k in _selected_channels(config)) and (
            robot['gravity_compensation'] != 'feedforward' or not robot['right']['gravity']):
        raise ValueError('selected feedforward torque requires right gravity and feedforward compensation')
    _boolean(robot.get('self_collision'), 'robot.self_collision')
    sensors = _mapping(config, 'sensors')
    tactile = _mapping(sensors, 'tactile')
    _boolean(sensors.get('fingertip_contact_forces'), 'sensors.fingertip_contact_forces')
    _boolean(tactile.get('enable', True), 'sensors.tactile.enable')
    if 'inertial_correction' in tactile:
        _boolean(tactile['inertial_correction'], 'sensors.tactile.inertial_correction')
    if not isinstance(tactile.get('layout'), str) or not tactile['layout']:
        raise ValueError('sensors.tactile.layout must be a nonempty path')
    prims = _mapping(robot, 'prims')
    for key in ('left_articulation_prim', 'right_articulation_prim', 'left_base_prim',
                'right_base_prim', 'right_ee_prim', 'left_robot_root_prim', 'right_robot_root_prim'):
        if not isinstance(prims.get(key), str) or not prims[key].startswith('/'):
            raise ValueError(f'robot.prims.{key} must be an absolute prim path')
    simulation = config['simulation']
    if not isinstance(simulation.get('active_scene'), str) or not simulation['active_scene'].startswith('/'):
        raise ValueError('simulation.active_scene must be an absolute prim path')
    _number(simulation.get('table_height'), 'simulation.table_height')
    scene = _mapping(simulation, 'scene')
    if scene.get('solver_type') not in ('TGS', 'PGS'):
        raise ValueError('simulation.scene.solver_type must be TGS or PGS')
    if scene.get('broadphase') not in ('MBP', 'SAP', 'GPU'):
        raise ValueError('simulation.scene.broadphase must be MBP, SAP or GPU')
    for key in ('gpu_dynamics', 'ccd', 'stabilization'):
        _boolean(scene.get(key), f'simulation.scene.{key}')
    for key in ('bounce_threshold', 'friction_offset_threshold', 'friction_correlation_distance'):
        _number(scene.get(key), f'simulation.scene.{key}', minimum=0)
    reset = _mapping(simulation, 'reset')
    for key in ('min_steps', 'max_steps', 'stable_steps'):
        _integer(reset.get(key), f'simulation.reset.{key}', minimum=1)
    _integer(reset.get('camera_warmup_renders'), 'simulation.reset.camera_warmup_renders')
    if reset['max_steps'] < reset['min_steps']:
        raise ValueError('simulation.reset.max_steps must be >= min_steps')
    for key in ('lin_vel_thresh', 'ang_vel_thresh'):
        _number(reset.get(key), f'simulation.reset.{key}', strictly_positive=True)
    evaluation = _mapping(config, 'evaluation')
    for key in ('lift_success_thresh', 'place_tol_xy', 'place_tol_z', 'max_z_rise_success'):
        _number(evaluation.get(key), f'evaluation.{key}', strictly_positive=True)
    if evaluation.get('moved_early_check') is not False:
        raise ValueError('v1 requires evaluation.moved_early_check: false (execute every input action)')
    replay = config['replay']
    _number(replay.get('depth_max_m', 5.), 'replay.depth_max_m', strictly_positive=True)
    if replay.get('depth_max_m', 5.) > 65.535:
        raise ValueError('replay.depth_max_m exceeds uint16 millimeter range')
    _boolean(replay.get('rgb_npz', False), 'replay.rgb_npz')
    objects = _mapping(config, 'objects')
    if not objects:
        raise ValueError('objects must not be empty')
    for name, obj in objects.items():
        if not isinstance(obj, dict):
            raise ValueError(f'objects.{name} must be a mapping')
        for key in ('scale', 'mass'):
            _number(obj.get(key), f'objects.{name}.{key}', strictly_positive=True)
        for key in ('static_friction', 'dynamic_friction', 'restitution', 'linear_damping',
                    'angular_damping', 'contact_offset', 'sleep_threshold'):
            _number(obj.get(key), f'objects.{name}.{key}', minimum=0)
        _number(obj.get('rest_offset'), f'objects.{name}.rest_offset')
        if obj['rest_offset'] >= obj['contact_offset']:
            raise ValueError(f'objects.{name}.rest_offset must be smaller than contact_offset')
        if obj['restitution'] > 1:
            raise ValueError(f'objects.{name}.restitution must be <= 1')
        for key in ('solver_position_iterations', 'solver_velocity_iterations', 'max_convex_hulls', 'hull_vertex_limit'):
            _integer(obj.get(key), f'objects.{name}.{key}', minimum=1)
        if obj.get('collision_approximation') not in ('convexHull', 'convexDecomposition', 'sdf', 'none', 'meshSimplification'):
            raise ValueError(f'objects.{name}.collision_approximation is unsupported')
    scenes = _mapping(config, 'scenes')
    for scene_id, initial in scenes.items():
        if not isinstance(initial, dict) or initial.get('object') not in objects:
            raise ValueError(f'scene {scene_id}: unknown object reference')
        pose = _vector(initial.get('object_pose_world'), 7, f'scene {scene_id}.object_pose_world')
        if not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-4):
            raise ValueError(f'scene {scene_id}: object quaternion must be unit wxyz')
        for key in ('object_linear_velocity', 'object_angular_velocity'):
            velocity = _vector(initial.get(key), 3, f'scene {scene_id}.{key}')
            if np.any(velocity != 0):
                raise ValueError(f'scene {scene_id}.{key} must be zero for recorded reset')
        _vector(initial.get('place_xy'), 2, f'scene {scene_id}.place_xy')


def _demo_parts(demo_id):
    if not isinstance(demo_id, str):
        raise ValueError('demo ID must be a string')
    parts = demo_id.split('/')
    if len(parts) != 3 or any(not p or p in ('.', '..') for p in parts) or '\\' in demo_id:
        raise ValueError(f'invalid demo ID {demo_id!r}: expected object/scene/demo')
    return parts


def load_actions(config, demo_id):
    """Read immutable T-row commands, with optional T-row integer stage labels."""
    _demo_parts(demo_id)
    path = resolve_path(config, f'episodes/{demo_id}/actions.npz')
    try:
        with np.load(path, allow_pickle=False) as data:
            if 'action' not in data:
                raise ValueError(f'{path}: missing action')
            action = np.array(data['action'], copy=True)
            stages = np.array(data['stage_id'], copy=True) if 'stage_id' in data else None
            unknown = set(data.files) - {'action', 'stage_id'}
            if unknown:
                raise ValueError(f'{path}: unsupported input arrays {sorted(unknown)}')
    except (OSError, TypeError, EOFError) as exc:
        raise ValueError(f'cannot load actions {path}: {exc}') from exc
    _validate_actions(action, stages)
    return action, stages


def _validate_actions(action, stages=None):
    if not isinstance(action, np.ndarray) or action.dtype != np.float32:
        raise ValueError('action must be float32 (T,18)')
    if action.ndim != 2 or action.shape[1] != 18 or len(action) == 0:
        raise ValueError('action must be nonempty float32 (T,18)')
    if not np.isfinite(action).all():
        raise ValueError('action contains non-finite values')
    if stages is not None:
        stages = np.asarray(stages)
        if stages.shape != (len(action),) or stages.dtype.kind not in 'iu':
            raise ValueError('stage_id must be an integer (T,) array matching action')
        if (stages < 0).any() or (stages > 8).any():
            raise ValueError('stage_id must lie in 0..8')


def _read_manifest(config):
    path = resolve_path(config, 'manifest.json')
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read manifest {path}: {exc}') from exc
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ValueError('manifest schema_version must be 1')
    if not isinstance(manifest.get('files'), dict) or not isinstance(manifest.get('episodes'), dict):
        raise ValueError('manifest requires files and episodes mappings')
    return manifest


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _manifest_asset(config, manifest, path, label):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'{label} missing: {path}')
    try:
        relative = path.relative_to(Path(config['_root']).resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f'{label} must be inside the portable bundle: {path}') from exc
    if relative not in manifest['files']:
        raise ValueError(f'{label} lacks manifest hash: {relative}')
    return relative


def _validate_asset_tree(config, manifest):
    scene = resolve_path(config, config['robot'].get('scene_usd'))
    seen = set()

    def usd_refs(path):
        path = path.resolve()
        if path in seen:
            return
        seen.add(path)
        _manifest_asset(config, manifest, path, 'scene USD/reference asset')
        if path.suffix.lower() not in ('.usda', '.usd'):
            return
        # USDA dependencies can be checked before loading Isaac. Binary USD
        # files are still hash-checked and their exported siblings are listed.
        try:
            body = path.read_text()
        except UnicodeDecodeError:
            return
        for reference in re.findall(r'@([^@]+)@', body):
            reference_path = Path(reference)
            if not reference_path.is_absolute():
                reference_path = path.parent / reference_path
            usd_refs(reference_path)

    usd_refs(scene)
    for name, obj in config['objects'].items():
        _manifest_asset(config, manifest, resolve_path(config, obj.get('mesh')), f'object {name} mesh')
    selected = set(_selected_channels(config))
    if selected & TACTILE_CHANNELS or config['sensors']['tactile'].get('enable', True):
        sensors = _mapping(config, 'sensors')
        tactile = _mapping(sensors, 'tactile')
        # Selecting a sensor output activates its observer dependencies; the
        # legacy enable flag only controls otherwise unrequested computation.
        layout_path = resolve_path(config, tactile.get('layout'))
        _manifest_asset(config, manifest, layout_path, 'taxel layout')
        try:
            layout = TaxelLayout.load(layout_path, FINGER_NAMES)
            if len(set(layout.link_names)) != 5:
                raise ValueError('layout requires five distinct finger link names')
            for array in (layout.pos, layout.normal, layout.tan1, layout.tan2, layout.area):
                if not np.isfinite(array).all():
                    raise ValueError('layout contains non-finite geometry')
            if (layout.area <= 0).any():
                raise ValueError('layout taxel area must be positive')
        except (OSError, KeyError, ValueError, IndexError) as exc:
            raise ValueError(f'invalid taxel layout {layout_path}: {exc}') from exc
        mode = tactile.get('object_geometry', 'auto')
        if mode not in ('auto', 'coacd', 'none', 'hull'):
            raise ValueError(f'unsupported tactile object_geometry {mode!r}')
        for name, obj in config['objects'].items():
            need_coacd = mode == 'coacd' or (mode == 'auto' and obj['collision_approximation'] == 'convexDecomposition')
            if need_coacd:
                mesh = resolve_path(config, obj['mesh'])
                pieces = sorted((mesh.parent.parent / 'urdf' / 'meshes').glob('*.obj'))
                if not pieces:
                    raise ValueError(f'object {name}: requested tactile coacd geometry is missing')
                for piece in pieces:
                    _manifest_asset(config, manifest, piece, 'tactile coacd geometry')
    if 'fingertip_physx_normal_force' in selected:
        sensors = _mapping(config, 'sensors')
        if sensors.get('fingertip_contact_forces') is not True:
            raise ValueError('selected fingertip_physx_normal_force requires fingertip_contact_forces')


def validate_bundle(config, check_output=True):
    """Validate the full portable profile and hashes before any Isaac startup."""
    _validate_profile(config)
    if check_output and resolve_path(config, config['replay'].get('output')).exists():
        raise ValueError(f'replay output already exists: {config["replay"]["output"]}')
    manifest = _read_manifest(config)
    _validate_asset_tree(config, manifest)
    root = Path(config['_root']).resolve()
    for relative, entry in manifest['files'].items():
        if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError(f'invalid manifest path: {relative!r}')
        path = root / relative
        expected = entry.get('sha256') if isinstance(entry, dict) else entry
        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError(f'invalid manifest sha256: {relative}')
        if not path.is_file():
            raise ValueError(f'manifest asset missing: {relative}')
        if _sha256(path) != expected:
            raise ValueError(f'manifest hash mismatch: {relative}')
        if isinstance(entry, dict) and 'size' in entry and path.stat().st_size != entry['size']:
            raise ValueError(f'manifest size mismatch: {relative}')
    # Editable YAML is deliberately excluded; executable code must remain
    # covered even when users enable a previously unused observation.
    for path in (root / 'replay.py', root / 'replay_core.py', root / 'replay_runtime.py'):
        if path.is_file():
            _manifest_asset(config, manifest, path, 'replay runtime code')
    for code_dir in (root / 'runtime',):
        for path in code_dir.rglob('*.py'):
            _manifest_asset(config, manifest, path, 'runtime code')
    patterns = config['replay'].get('episodes')
    if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
        raise ValueError('replay.episodes must be a nonempty list of demo IDs or glob patterns')
    all_ids = sorted(manifest['episodes'])
    selected = set()
    for pattern in patterns:
        matches = [demo_id for demo_id in all_ids if fnmatch.fnmatchcase(demo_id, pattern)]
        if not matches:
            raise ValueError(f'episode pattern matched no demos: {pattern}')
        selected.update(matches)
    for demo_id in sorted(selected):
        parts = _demo_parts(demo_id)
        scene_id = '/'.join(parts[:2])
        if scene_id not in config['scenes']:
            raise ValueError(f'demo {demo_id}: missing scene reference {scene_id}')
        entry = manifest['episodes'][demo_id]
        if not isinstance(entry, dict):
            raise ValueError(f'invalid manifest episode {demo_id}')
        input_path = resolve_path(config, f'episodes/{demo_id}/actions.npz')
        _manifest_asset(config, manifest, input_path, f'demo {demo_id} actions')
        actions, stages = load_actions(config, demo_id)
        action_hash = hashlib.sha256(actions.tobytes(order='C')).hexdigest()
        if entry.get('action_sha256') != action_hash:
            raise ValueError(f'demo {demo_id}: action sha256 mismatch')
        if not re.fullmatch('[0-9a-f]{64}', str(entry.get('source_action_sha256', ''))):
            raise ValueError(f'demo {demo_id}: missing source action sha256')
        # Modern source archives repeat their last command in an observation-
        # only terminal row. Reconstruct that row to verify the source hash
        # without shipping original observations.
        source_action = np.concatenate([actions, actions[-1:]], axis=0)
        if hashlib.sha256(source_action.tobytes(order='C')).hexdigest() != entry['source_action_sha256']:
            raise ValueError(f'demo {demo_id}: source action sha256 mismatch')
        if entry.get('command_count', entry.get('executed_actions')) != len(actions):
            raise ValueError(f'demo {demo_id}: manifest command_count mismatch')
        if 'source_observation_count' in entry and entry['source_observation_count'] != len(actions) + 1:
            raise ValueError(f'demo {demo_id}: source_observation_count must include one terminal observation')
        if 'scene' in entry and entry['scene'] != scene_id:
            raise ValueError(f'demo {demo_id}: manifest scene mismatch')
    return sorted(selected)


def _measurement(channel, raw):
    """Convert raw PickPlaceEnv channel names to the existing SPEC contract."""
    pairs = {'state': ('arm_q', 'hand_q'), 'object_vel': ('object_lin_vel', 'object_ang_vel'),
             'wrist_vel': ('wrist_lin_vel', 'wrist_ang_vel'), 'tcp_vel': ('tcp_lin_vel', 'tcp_ang_vel')}
    try:
        if channel in pairs:
            return np.concatenate([np.asarray(raw[key]) for key in pairs[channel]])
        key = 'fingertip_contact_force' if channel == 'fingertip_physx_normal_force' else channel
        return np.asarray(raw[key])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f'selected observation {channel} unavailable or malformed: {exc}') from exc


def _check_measurement(channel, value, shape):
    if value.ndim != len(shape) or any(expected is not None and actual != expected
                                       for actual, expected in zip(value.shape, shape)):
        raise ValueError(f'observation {channel}: expected shape {shape}, got {value.shape}')
    if value.dtype.kind not in 'fiu':
        raise ValueError(f'observation {channel}: expected numeric measurement')
    if np.isinf(value).any() or (channel not in NAN_OK_KEYS and not np.isfinite(value).all()):
        raise ValueError(f'observation {channel}: non-finite/infinite measurement')
    if channel == 'tactile_status':
        if value.dtype.kind not in 'iu' or (value < 0).any() or (value > 63).any():
            raise ValueError('tactile_status must be integer status bits 0..63')
    with np.errstate(over='ignore', invalid='ignore'):
        converted = np.array(value, dtype=np.uint8 if channel == 'tactile_status' else np.float32, copy=True)
    if np.isinf(converted).any():
        raise ValueError(f'observation {channel}: non-finite float32 conversion')
    return converted


def _check_tactile_nan(channel, value, raw):
    if channel not in NAN_OK_KEYS:
        return
    if 'tactile_status' not in raw:
        raise ValueError('tactile NaN validation requires tactile_status')
    status = np.asarray(raw['tactile_status'])
    if status.shape != (5,) or status.dtype.kind not in 'iu':
        raise ValueError('tactile NaN validation requires integer (5,) tactile_status')
    contact = (status & STATUS_BITS['contact']) != 0
    if channel == 'fingertip_cop' and not np.isfinite(value[contact]).all():
        raise ValueError('fingertip_cop contains NaN for a contacting finger')
    if channel == 'tactile_diag':
        if not np.isfinite(value[contact, 1]).all():
            raise ValueError('tactile_diag contains NaN line distance for a contacting finger')
        geometry = (status & STATUS_BITS['geometry']) != 0
        if not np.isfinite(value[geometry][:, [0, 2]]).all():
            raise ValueError('tactile_diag contains NaN geometry gap or indentation')


def run_episode(env, config, demo_id, actions, stages=None):
    """Execute exactly the supplied commands and collect selected observations."""
    _validate_actions(actions, stages)
    parts = _demo_parts(demo_id)
    scene_id = '/'.join(parts[:2])
    try:
        scene = config['scenes'][scene_id]
    except KeyError as exc:
        raise ValueError(f'demo {demo_id}: missing scene {scene_id}') from exc
    dt, _, _ = _timing(config)
    channels = _selected_channels(config)
    cameras = enabled_cameras(config)
    left_home = _vector(config['robot']['left']['home_q'], 18, 'left home_q').astype(np.float32)
    buffers = {channel: [] for channel in channels}
    for name in cameras:
        buffers[f'camera_pose_{name}'] = []
        buffers[f'camera_pose_world_{name}'] = []
    rgb = {name: [] for name, camera in cameras.items() if camera.get('rgb', False)}
    depth = {name: [] for name, camera in cameras.items() if camera.get('depth', False)}
    reference_buffers = {key: [] for key in ('state', 'object_pose', 'wrist_pose')} if config.get('_reference_capture', False) else {}
    initial_pose = None
    final_pose = None
    max_z_rise = 0.

    def capture():
        nonlocal initial_pose, final_pose, max_z_rise
        raw = env.get_state(link_wrenches='link_wrench' in channels)
        pose = _measurement('object_pose', raw)
        _check_measurement('object_pose', pose, (7,))
        pose = np.array(pose, dtype=np.float64, copy=True)
        if initial_pose is None:
            initial_pose = pose
        final_pose = pose
        max_z_rise = max(max_z_rise, float(pose[2] - initial_pose[2]))
        for channel in channels:
            value = _measurement(channel, raw)
            value = _check_measurement(channel, value, OBSERVATION_SHAPES[channel])
            _check_tactile_nan(channel, value, raw)
            buffers[channel].append(value)
        for key in reference_buffers:
            value = _measurement(key, raw)
            reference_buffers[key].append(_check_measurement(key, value, OBSERVATION_SHAPES[key]))
        for name, camera in cameras.items():
            for output_key, input_key in ((f'camera_pose_{name}', f'camera_pose_ros_{name}'),
                                          (f'camera_pose_world_{name}', f'camera_pose_{name}')):
                if input_key not in raw:
                    raise ValueError(f'camera observation missing {input_key}')
                buffers[output_key].append(_check_measurement(output_key, np.asarray(raw[input_key]), (7,)))
            width, height = camera['resolution']
            if name in rgb:
                frame = np.asarray(env.get_rgb(name))
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError(f'camera {name}: RGB must be uint8 ({height},{width},3)')
                rgb[name].append(frame.copy())
            if name in depth:
                frame = np.asarray(env.get_depth_mm(name, float(config['replay'].get('depth_max_m', 5.))))
                if frame.shape != (height, width) or frame.dtype != np.uint16:
                    raise ValueError(f'camera {name}: depth must be uint16 ({height},{width})')
                depth[name].append(frame.copy())

    for action in actions:
        capture()
        env.step(np.concatenate([left_home, action]), render=bool(cameras))
    capture()
    arrays = {key: np.stack(values) for key, values in buffers.items()}
    arrays['timestamp'] = np.arange(len(actions) + 1, dtype=np.float64) * dt
    evaluation = config['evaluation']
    place_err_xy = float(np.linalg.norm(final_pose[:2] - np.asarray(scene['place_xy'], dtype=np.float64)))
    lifted = bool(max_z_rise > evaluation['lift_success_thresh'])
    placed = bool(place_err_xy < evaluation['place_tol_xy']
                  and abs(final_pose[2] - initial_pose[2]) < evaluation['place_tol_z'])
    z_rise_ok = bool(max_z_rise <= evaluation['max_z_rise_success'])
    success = lifted and placed and z_rise_ok
    report = dict(demo_id=demo_id, scene_id=scene_id, executed_actions=len(actions),
                  observation_count=len(actions) + 1, simulated_duration_s=float(len(actions) * dt),
                  terminal_action_replayed=False, task_success=success, success=success,
                  lifted=lifted, placed=placed, moved_early=False, z_rise_ok=z_rise_ok,
                  max_z_rise=float(max_z_rise), initial_object_pose=initial_pose.tolist(),
                  final_object_pose=final_pose.tolist(), place_err_xy=place_err_xy,
                  steps_executed=len(actions))
    result = dict(arrays=arrays, rgb=rgb, depth=depth, report=report)
    if reference_buffers:
        result['reference_arrays'] = {key: np.stack(values) for key, values in reference_buffers.items()}
    return result


def observation_metadata(config, arrays, runtime):
    """Describe selected outputs using SPEC units/frames and runtime calibration."""
    dt, physics_dt, substeps = _timing(config)
    names = list(config['robot']['right']['joint_names'])
    channels = {}
    for key, array in arrays.items():
        spec_key = key
        if key.startswith('camera_pose_world_'):
            description = ('m, quat wxyz', 'world (camera world axes)', 'Camera pose in Isaac world-axis convention')
        else:
            if key.startswith('camera_pose_'):
                spec_key = 'camera_pose_<cam>'
            if spec_key not in SPEC:
                raise ValueError(f'output {key} lacks a known metadata specification')
            description = SPEC[spec_key][1:]
        channels[key] = dict(shape=list(np.shape(array)), dtype=str(np.asarray(array).dtype),
                             units=description[0], frame=description[1], description=description[2])
    cameras = {}
    for name, configured in enabled_cameras(config).items():
        effective = runtime.get('cameras', {}).get(name, {})
        try:
            intrinsics = np.asarray(effective.get('intrinsics'), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'camera {name}: missing effective intrinsics calibration') from exc
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError(f'camera {name}: invalid effective intrinsics calibration')
        resolution = effective.get('resolution')
        if not isinstance(resolution, (list, tuple, np.ndarray)) or len(resolution) != 2:
            raise ValueError(f'camera {name}: missing effective resolution calibration')
        for dimension in resolution:
            _integer(dimension, f'camera {name} effective resolution', minimum=1)
        cameras[name] = dict(rgb=bool(configured.get('rgb', False)), depth=bool(configured.get('depth', False)),
                             prim=configured.get('prim'),
                             resolution=[int(dimension) for dimension in resolution],
                             intrinsics=intrinsics.tolist(),
                             pose_channel=f'camera_pose_{name}', pose_frame='ROS optical (+Z forward, +Y down)',
                             world_pose_channel=f'camera_pose_world_{name}',
                             depth_units='mm', depth_scale=0.001,
                             depth_max_m=float(config['replay'].get('depth_max_m', 5.)),
                             invalid_depth=0)
    meta = dict(schema_version=1, channels=channels, state_names=names,
                arm_joint_names=names[:6], hand_joint_names=names[6:],
                left_joint_names=list(config['robot']['left']['joint_names']),
                finger_names=list(FINGER_NAMES), frame_convention=FRAME_CONVENTION,
                vel_reference=VEL_REFERENCE, control_dt_s=dt, control_hz=1. / dt,
                physics_dt_s=physics_dt, substeps_per_action=substeps,
                input_semantics='absolute joint-position targets; T commands and T+1 observations; no terminal command',
                cameras=cameras, nan_allowed_channels=[key for key in arrays if key in NAN_OK_KEYS])
    if any(key in TACTILE_CHANNELS for key in arrays):
        meta.update(fingertip_force_source=FINGERTIP_FORCE_SOURCE, tactile_sign=TACTILE_SIGN,
                    tactile_status_bits=STATUS_BITS, tactile_model=config.get('sensors', {}).get('tactile', {}))
    if 'fingertip_physx_normal_force' in arrays:
        meta['fingertip_physx_normal_force_source'] = 'PhysX net normal contact; environment_on_finger'
    if 'link_wrench' in arrays:
        meta['link_names'] = runtime.get('right_body_names', runtime.get('link_names', []))
    return meta

"""Convert recorded actions and required assets into a self-contained replay folder.

Only 20 Hz obs_before_action datasets with a repeated terminal command are supported.
Run from the source repository with ``python -m replay.export --output DIR``.
The destination must be new or empty; installation into an existing user folder is
deliberately a separate operation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import yaml


DEFAULT_RUNS = ('ycb_bowl_20260919', 'ycb_mug_20260919')
RUNTIME_MODULES = ('__init__', 'sim_app', 'pickplace_env', 'robot_const',
                   'usd_util', 'object_util', 'tactile_model', 'episode',
                   'subtasks', 'timing', 'ostbit')
PRIM_KEYS = ('left_articulation_prim', 'right_articulation_prim', 'left_base_prim',
             'right_base_prim', 'right_ee_prim', 'left_robot_root_prim',
             'right_robot_root_prim', 'head_camera_prim')
ARM_KEYS = ('home_q', 'stiffness', 'damping', 'max_effort', 'max_velocity',
            'lower', 'upper', 'solver_position_iterations',
            'solver_velocity_iterations', 'gravity')
REPLAY_SCENE = {'solver_type': 'TGS', 'gpu_dynamics': False, 'broadphase': 'MBP',
                'ccd': True, 'bounce_threshold': 0., 'stabilization': False,
                'friction_offset_threshold': .04, 'friction_correlation_distance': .025}
OBJECT_DEFAULTS = {'restitution': 0., 'linear_damping': .1, 'angular_damping': .1,
                   'contact_offset': .02, 'rest_offset': 0., 'sleep_threshold': 0.,
                   'solver_position_iterations': 25, 'solver_velocity_iterations': 1,
                   'max_convex_hulls': 64, 'hull_vertex_limit': 64}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')


def _require_file(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'required source file is missing: {path}')
    return path


def _shared(existing, key, value, description):
    if key in existing and existing[key] != value:
        raise ValueError(f'conflicting {description} for {key}')
    existing[key] = value


def _load_demo(run, episode_path, robot):
    demo_id = episode_path.parent.relative_to(run).as_posix()
    parts = demo_id.split('/')
    if (len(parts) != 3 or not re.fullmatch(r'[A-Za-z0-9_-]+', parts[0])
            or not re.fullmatch(r'ep\d+', parts[1]) or not re.fullmatch(r'g\d+', parts[2])):
        raise ValueError(f'invalid demo path: {demo_id}')
    meta_path = _require_file(episode_path.with_name('meta.json'))
    meta = _read_json(meta_path)
    if meta.get('object') != parts[0] or int(meta.get('episode', -1)) != int(parts[1][2:]):
        raise ValueError(f'{demo_id}: meta object/episode disagrees with source path')
    with np.load(episode_path, allow_pickle=False) as data:
        required = {'action', 'left_action', 'timestamp', 'frame_convention',
                    'physics_dt', 'control_hz', 'frame_skip', 'state_names'}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f'{demo_id}: missing source fields {sorted(missing)}; obs_before_action required')
        if data['frame_convention'].shape != () or str(data['frame_convention'].item()) != 'obs_before_action':
            raise ValueError(f'{demo_id}: frame_convention must be obs_before_action')
        source_action = data['action']
        if (source_action.dtype != np.dtype('float32') or source_action.ndim != 2
                or source_action.shape[1] != 18 or len(source_action) < 2
                or not np.isfinite(source_action).all()):
            raise ValueError(f'{demo_id}: action must be finite float32 (N,18), N >= 2')
        n = len(source_action)
        if int(meta.get('num_frames', -1)) != n:
            raise ValueError(f'{demo_id}: meta.num_frames disagrees with action')
        if source_action[-1].tobytes() != source_action[-2].tobytes():
            raise ValueError(f'{demo_id}: terminal action must repeat the preceding command')
        left_home = np.asarray(robot['left_arm']['home_q'], dtype=np.float32)
        left = data['left_action']
        if left.shape != (n, 18) or not np.array_equal(left, np.broadcast_to(left_home, left.shape)):
            raise ValueError(f'{demo_id}: left_action must equal the shared left home at every row')
        if data['state_names'].tolist() != robot['right_arm']['dof_names_canonical']:
            raise ValueError(f'{demo_id}: action joint mapping disagrees with robot_cfg')
        timing = robot['physics']
        for key in ('physics_dt', 'control_hz', 'frame_skip'):
            value = data[key]
            if value.shape != () or not np.isclose(float(value.item()), float(timing[key]), rtol=0., atol=1e-12):
                raise ValueError(f'{demo_id}: timing {key} disagrees with robot_cfg')
        timestamps = data['timestamp']
        if (timestamps.shape != (n,) or not np.isfinite(timestamps).all()
                or not np.allclose(timestamps, np.arange(n) / timing['control_hz'], rtol=0., atol=1e-8)):
            raise ValueError(f'{demo_id}: timestamp does not follow the source control timing')
        action = np.array(source_action[:-1], dtype=np.float32, copy=True, order='C')
        arrays = {'action': action}
        if 'stage_id' in data:
            stage = data['stage_id']
            if (stage.shape != (n,) or stage.dtype.kind not in 'iu'
                    or np.any(stage < 0) or np.any(stage > 8)):
                raise ValueError(f'{demo_id}: invalid source stage_id')
            arrays['stage_id'] = stage[:-1].copy()
        hashes = {'source_action_sha256': _array_hash(source_action), 'action_sha256': _array_hash(action)}
    obj = dict(OBJECT_DEFAULTS, mesh=f'objects/{parts[0]}/mesh/simplified.obj',
               scale=meta['scale'], collision_approximation=meta['collision_approximation'])
    for key in ('mass', 'static_friction', 'dynamic_friction'):
        obj[key] = meta['object_physics'][key]
    scene = {'object': parts[0], 'object_pose_world': meta['object_pose_world'],
             'object_linear_velocity': [0., 0., 0.], 'object_angular_velocity': [0., 0., 0.],
             'place_xy': meta['place_xy']}
    pose = np.asarray(scene['object_pose_world'], dtype=float)
    place = np.asarray(scene['place_xy'], dtype=float)
    if (pose.shape != (7,) or place.shape != (2,) or not np.isfinite(pose).all()
            or not np.isfinite(place).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-5)):
        raise ValueError(f'{demo_id}: invalid scene pose or place target')
    source_mesh = _require_file(run / meta['object_asset'])
    provenance = dict(hashes, source_episode_sha256=_sha256(episode_path),
                      source_meta_sha256=_sha256(meta_path), source_run=run.name,
                      source_path=demo_id + '/episode.npz', source_observation_count=n,
                      command_count=n - 1, scene='/'.join(parts[:2]),
                      input=f'episodes/{demo_id}/actions.npz')
    return demo_id, arrays, obj, scene, source_mesh, provenance


def _make_config(robot, legacy, objects, scenes):
    physics = robot['physics']
    if not np.isclose(physics['physics_dt'], 1 / 240, rtol=0., atol=1e-12):
        raise ValueError('source timing requires physics_dt = 1/240')
    if physics['control_hz'] != 20 or physics['frame_skip'] != 12:
        raise ValueError('source timing requires control_hz = 20 and frame_skip = 12')
    if not np.isclose(physics['physics_dt'] * physics['frame_skip'], 1 / physics['control_hz']):
        raise ValueError('source timing physics_dt, control_hz and frame_skip disagree')
    profile = {'scene_usd': 'usd/recorded_scene.usda',
               'prims': {key: legacy['sim'][key] for key in PRIM_KEYS},
               'gravity_compensation': robot['right_arm'].get('gravity_compensation', 'feedforward'),
               'self_collision': robot['right_arm'].get('self_collision', False)}
    for arm in ('left', 'right'):
        source = robot[arm + '_arm']
        profile[arm] = {key: copy.deepcopy(source[key]) for key in ARM_KEYS}
        profile[arm]['joint_names'] = list(source['dof_names_canonical'])
    tactile = copy.deepcopy(legacy.get('tactile', {}))
    tactile['layout'] = 'sensors/taxels_right.npz'
    evaluation = {key: legacy['pickplace'][key] for key in (
        'lift_success_thresh', 'place_tol_xy', 'max_z_rise_success')}
    evaluation.update(place_tol_z=.06, moved_early_check=False)
    return {'schema_version': 1, 'robot': profile,
            'simulation': {'control_dt_s': 1 / physics['control_hz'],
                           'physics_dt_s': physics['physics_dt'],
                           'substeps_per_action': physics['frame_skip'],
                           'active_scene': '/physicsScene', 'scene': copy.deepcopy(REPLAY_SCENE),
                           'table_height': legacy['sim']['table_height'],
                           'reset': {'min_steps': 20, 'max_steps': 160,
                                     'lin_vel_thresh': .005, 'ang_vel_thresh': .05,
                                     'stable_steps': 10, 'camera_warmup_renders': 10}},
            'objects': objects, 'scenes': scenes,
            'sensors': {'tactile': tactile,
                        'fingertip_contact_forces': legacy.get('record', {}).get('fingertip_contact_forces', True)},
            'evaluation': evaluation,
            'replay': {'episodes': [code + '/*/*' for code in objects],
                       'observations': ['state', 'object_pose', 'tcp_pose', 'tcp_wrench'],
                       'cameras': {'head': {'prim': profile['prims']['head_camera_prim'],
                                            'rgb': True, 'depth': True, 'resolution': [320, 240]}},
                       'output': 'results/default',
                       'depth_max_m': legacy.get('record', {}).get('depth_max_m', 5.),
                       'rgb_npz': False}}


def export_bundle(source_runs, output_dir, package_source=None):
    """Export audited source runs to a new/empty directory and return byte/count totals.

    ``package_source`` is the source repository (or its replay directory).
    This parameter makes source discovery explicit for temporary fixtures and copies.
    Relative source_runs are anchored to that repository, never the caller's cwd.
    """
    repo = Path(package_source or Path(__file__).resolve().parent.parent).resolve()
    if repo.name == 'replay':
        repo = repo.parent
    output = Path(output_dir).absolute()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'export destination must be new or empty: {output}')
    runs = [Path(p) if Path(p).is_absolute() else repo / p for p in source_runs]
    if not runs:
        raise ValueError('at least one source run is required')
    robot = legacy = None
    objects, scenes, demos, object_meshes, provenance_runs = {}, {}, {}, {}, {}
    for run in runs:
        run = run.resolve()
        cfg_path = _require_file(run / 'config.yaml')
        robot_path = _require_file(run / 'robot_cfg.json')
        candidate_robot = _read_json(robot_path)
        candidate_legacy = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        if robot is None:
            robot, legacy = candidate_robot, candidate_legacy
        elif candidate_robot != robot:
            raise ValueError(f'shared robot_cfg differs in {run}')
        # Run/planner fields may differ; physics/sensor/evaluation owners must agree.
        for key in ('sim', 'tactile', 'pickplace'):
            if candidate_legacy.get(key) != legacy.get(key):
                raise ValueError(f'shared source config {key} differs in {run}')
        files = sorted(run.glob('*/*/*/episode.npz'))
        if not files:
            raise ValueError(f'no recorded demos in {run}')
        for path in files:
            demo_id, arrays, obj, scene, mesh, info = _load_demo(run, path, robot)
            if demo_id in demos:
                raise ValueError(f'duplicate demo {demo_id}')
            code = scene['object']
            _shared(objects, code, obj, 'object profile')
            _shared(scenes, info['scene'], scene, 'scene reset')
            if code in object_meshes and _sha256(mesh) != _sha256(object_meshes[code]):
                raise ValueError(f'conflicting source mesh for {code}')
            object_meshes[code] = mesh
            demos[demo_id] = (arrays, info)
        # Keep local workspace/user paths out of the distributed manifest.
        source_root = run.relative_to(repo).as_posix() if run.is_relative_to(repo) else run.name
        provenance_runs[run.name] = {'source_root': source_root, 'config_sha256': _sha256(cfg_path),
                                     'robot_cfg_sha256': _sha256(robot_path)}
        if (run / 'schema.json').is_file():
            provenance_runs[run.name]['schema_sha256'] = _sha256(run / 'schema.json')
    config = _make_config(robot, legacy, objects, scenes)

    # Build and verify the entire copy list before writing a destination.
    copies = {}
    for code, mesh in object_meshes.items():
        copies[objects[code]['mesh']] = mesh
        pieces = mesh.parent.parent / 'urdf/meshes'
        if not list(pieces.glob('convex_piece_*.obj')):
            run_name = next(info['source_run'] for _, info in demos.values()
                            if info['scene'].split('/')[0] == code)
            pieces = (repo / 'outputs/snu_delivery/snu_bowl_cup_20261006/data' / run_name
                      / 'assets' / code / 'urdf/meshes')
        piece_files = sorted(pieces.glob('convex_piece_*.obj'))
        if config['sensors']['tactile'].get('object_geometry', 'auto') in ('auto', 'coacd') and not piece_files:
            raise ValueError(f'missing tactile CoACD observer geometry for {code}: {pieces}')
        for piece in piece_files:
            copies[f'objects/{code}/urdf/meshes/{piece.name}'] = piece
    layouts = [_require_file(run / 'assets/tactile/taxels_right.npz') for run in runs]
    if len({_sha256(layout) for layout in layouts}) != 1:
        raise ValueError('source tactile layouts differ')
    copies['sensors/taxels_right.npz'] = layouts[0]
    scene_src = _require_file(repo / legacy.get('asset_path', 'asset') / legacy['sim']['scene_usd'])
    scene_text = scene_src.read_text(encoding='utf-8')
    left_name = 'rb_xhand_watertight_tactile_clean_v2_left.usd'
    recorded_left = 'rb_xhand_watertight_tactile_clean_v2_left_recorded.usd'
    left_ref = '@./' + left_name + '@'
    if scene_text.count(left_ref) != 1:
        raise ValueError('source scene must reference the recorded left robot once')
    for name in (left_name, 'rb_xhand_watertight_tactile_clean_v2_right.usd', 'env_prop_static.usd'):
        copies['usd/' + (recorded_left if name == left_name else name)] = _require_file(scene_src.parent / name)
    for name in RUNTIME_MODULES:
        copies['runtime/isaacexec/' + name + '.py'] = _require_file(repo / 'isaacexec' / (name + '.py'))
    for name in ('replay_core.py', 'replay_runtime.py', 'replay.py'):
        copies[name] = _require_file(repo / 'replay' / name)
    readme = repo / 'replay/README.md'
    if readme.is_file():
        copies['README.md'] = readme
    manifest = {'schema_version': 1, 'files': {},
                'episodes': {demo_id: info for demo_id, (_, info) in demos.items()},
                'provenance': {'source_runs': provenance_runs,
                               'recorded_physics': copy.deepcopy(robot['physics']),
                               'replay_physics': dict(REPLAY_SCENE, active_scene='/physicsScene',
                                                      physics_dt=1 / 240, control_hz=20, frame_skip=12),
                               'physics_note': 'Recorded robot_cfg.physics is a historical declaration, not an effective readback. '
                                               'The context active /physicsScene readback uses CCD=true, bounce=0, stabilization=false; '
                                               '/World/PhysicsScene is an inactive referenced scene. Each replay stores fresh runtime readbacks.',
                               'object_defaults': {
                                   'source': 'isaacexec/object_util.py::author_object_prim; '
                                             'isaacsim.core.prims.SingleRigidPrim initialization',
                                   'values': copy.deepcopy(OBJECT_DEFAULTS),
                                   'sleep_threshold_provenance': {
                                       'authoring_value': .005, 'effective_value': 0.,
                                       'reason': 'SingleRigidPrim constructs RigidPrim with '
                                                 'prepare_contact_sensors=True; _apply_rigid_body_apis '
                                                 'sets sleep_threshold=0 after object authoring and before world.reset. '
                                                 'Confirmed by original-path effective readback.'}},
                               'frame_convention': 'obs_before_action',
                               'conversion': 'action[:-1] and optional stage_id[:-1]; settling commands retained; '
                                             'one repeated terminal command removed; no source observations copied'}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.replay-export-', dir=output.parent) as temp:
        stage = Path(temp)
        for relative, source in copies.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        (stage / 'usd/recorded_scene.usda').write_text(scene_text.replace(left_ref, '@./' + recorded_left + '@'),
                                                     encoding='utf-8')
        for demo_id, (arrays, _) in demos.items():
            target = stage / 'episodes' / demo_id / 'actions.npz'
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **arrays)
        for file in sorted(stage.rglob('*')):
            if file.is_file():
                manifest['files'][file.relative_to(stage).as_posix()] = {
                    'sha256': _sha256(file), 'size': file.stat().st_size}
        (stage / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
        _write_json(stage / 'manifest.json', manifest)
        entries = [(file.relative_to(stage).as_posix(), file.stat().st_size)
                   for file in stage.rglob('*') if file.is_file()]
        summary = {'output': str(output), 'episodes': len(demos), 'scenes': len(scenes),
                   'commands': sum(len(arrays['action']) for arrays, _ in demos.values()),
                   'action_bytes': sum(arrays['action'].nbytes for arrays, _ in demos.values()),
                   'input_bytes': sum(size for path, size in entries if path.startswith('episodes/')),
                   'asset_bytes': sum(size for path, size in entries if path.startswith(('usd/', 'objects/', 'sensors/'))),
                   'runtime_bytes': sum(size for path, size in entries if path.startswith('runtime/') or path.endswith('.py')),
                   'total_bytes': sum(size for _, size in entries)}
        # Recheck after source work; a concurrent user-created file must stay intact.
        if output.exists():
            if not output.is_dir() or any(output.iterdir()):
                raise FileExistsError(f'export destination is no longer empty: {output}')
            output.rmdir()
        stage.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='new/empty portable replay directory')
    parser.add_argument('--source-run', action='append', help='source run directory; repeat for multiple runs')
    args = parser.parse_args(argv)
    runs = args.source_run or [Path('datasets/raw') / name for name in DEFAULT_RUNS]
    summary = export_bundle(runs, args.output)
    print(json.dumps(summary, indent=2))
    print(f"EXPORT RESULT: PASS {summary['episodes']} demos / {summary['commands']} commands")


if __name__ == '__main__':
    main()

"""Replay minimal YCB action inputs using one config.yaml.

  python replay.py --check-only
  python replay.py --config config.yaml
  python replay.py --episodes 'ycb_mug/ep00/g01' --output results/mug

Observation names and cameras are selected in config.yaml, not CLI flags.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
import subprocess
import tempfile
import traceback
from pathlib import Path


def _json_ready(value):
    """Keep engine fallback sentinels explicit while writing standard JSON."""
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if hasattr(value, 'tolist'):
        return _json_ready(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value > 0 else '-Infinity' if value < 0 else 'NaN'
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    text = json.dumps(_json_ready(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def save_rgb_video(frames, path, fps):
    """Stream RGB to FFmpeg and propagate encoder failures to the demo report."""
    import numpy as np
    path = Path(path)
    height, width, channels = frames[0].shape
    if channels != 3 or any(frame.shape != (height, width, 3) or frame.dtype != np.uint8 for frame in frames):
        raise ValueError('RGB frames must have one consistent uint8 HxWx3 shape')
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-vcodec', 'rawvideo', '-s', f'{width}x{height}', '-pix_fmt', 'rgb24',
               '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)]
    with tempfile.TemporaryFile() as diagnostics:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=diagnostics)
        try:
            for frame in frames:
                process.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass  # Read the encoder's error after it exits.
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        status = process.wait()
        if status != 0 or not path.is_file() or path.stat().st_size == 0:
            diagnostics.seek(0)
            detail = diagnostics.read().decode('utf-8', errors='replace').strip()
            path.unlink(missing_ok=True)
            raise RuntimeError(f'FFmpeg failed ({status}) for {path.name}: {detail}')


def save_episode(result, output_dir, metadata):
    """Write only collected measurements; reserve each demo output exclusively."""
    import numpy as np
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / 'observations.npz', **result['arrays'])
    files = ['observations.npz', 'metadata.json', 'replay_report.json']
    cameras = set(result.get('rgb', {})) | set(result.get('depth', {}))
    if cameras:
        videos = output_dir / 'videos'
        videos.mkdir()
        for camera, frames in result.get('rgb', {}).items():
            if not frames:
                continue
            save_rgb_video(frames, videos / f'{camera}.mp4', fps=metadata['control_hz'])
            files.append(f'videos/{camera}.mp4')
            if metadata.get('rgb_npz', False):
                np.savez_compressed(videos / f'{camera}_rgb.npz', rgb=np.stack(frames))
                files.append(f'videos/{camera}_rgb.npz')
        for camera, frames in result.get('depth', {}).items():
            if frames:
                np.savez_compressed(videos / f'{camera}_depth.npz', depth=np.stack(frames),
                                    depth_scale=np.float64(0.001),
                                    depth_max_m=np.float64(metadata.get('depth_max_m', 5.0)))
                files.append(f'videos/{camera}_depth.npz')
    metadata = dict(metadata, files=files)
    write_json(output_dir / 'metadata.json', metadata)
    write_json(output_dir / 'replay_report.json', result['report'])
    return files


def check_physics_execution(reset, snapshot, command_count, simulation):
    """Check simulator time, including any unintended step during sensor capture."""
    start, end = reset['simulation_clock'], snapshot['simulation_clock']
    steps = int(end['current_time_step_index']) - int(start['current_time_step_index'])
    duration = float(end['current_time_s']) - float(start['current_time_s'])
    expected_steps = command_count * simulation['substeps_per_action']
    expected_duration = command_count * simulation['control_dt_s']
    # PhysX emits a float32 dt; allow its rounding while requiring exact step count.
    if steps != expected_steps or not math.isclose(duration, expected_duration, rel_tol=1e-6, abs_tol=1e-7):
        raise RuntimeError(f'physics timing differs: {steps}/{expected_steps} steps, '
                           f'{duration}/{expected_duration} seconds')
    return {'initial_clock': start, 'terminal_clock': end, 'physics_steps': steps,
            'duration_s': duration, 'expected_physics_steps': expected_steps,
            'expected_duration_s': expected_duration,
            'measured_control_hz': command_count / duration,
            'measured_physics_hz': steps / duration}


def compare_reference(source_path, result):
    """Compare same-run replay measurements to original pre-action observations."""
    import numpy as np
    measured = dict(result.get('reference_arrays') or {})
    measured.update(result['arrays'])
    report = {'source': str(source_path), 'numerical_agreement': None, 'measurement_diffs': {}}

    def vector_stats(delta):
        values = np.asarray(delta, dtype=np.float64)
        values = values.reshape(-1, values.shape[-1])
        finite = np.isfinite(values).all(axis=1)
        errors = np.linalg.norm(values[finite], axis=-1)
        stats = {'samples': int(len(errors)), 'excluded_nonfinite': int((~finite).sum())}
        if len(errors):
            stats.update(max=float(errors.max()), p50=float(np.median(errors)),
                         p95=float(np.percentile(errors, 95)), rmse=float(np.sqrt(np.mean(errors ** 2))))
        return stats

    with np.load(source_path, allow_pickle=False) as source:
        for key in sorted(set(source.files) & set(measured)):
            a, b = np.asarray(source[key]), np.asarray(measured[key])
            if a.shape != b.shape:
                report['measurement_diffs'][key] = {'comparable': False, 'reason': 'shape mismatch',
                                                     'recorded_shape': list(a.shape), 'replay_shape': list(b.shape)}
                continue
            if key in ('object_vel', 'wrist_vel', 'tcp_vel') and str(source.get('vel_reference', 'com')) != 'link_origin':
                report['measurement_diffs'][key] = {'comparable': False, 'reason': 'velocity reference differs'}
                continue
            if key == 'fingertip_force' and (str(source.get('fingertip_force_source', 'physx_net_contact')) != 'joint_reaction'
                                           or str(source.get('tactile_sign', 'finger_on_environment')) != 'finger_on_environment'):
                report['measurement_diffs'][key] = {'comparable': False, 'reason': 'force source/frame/sign differs'}
                continue
            if a.dtype.kind not in 'fiu' or b.dtype.kind not in 'fiu':
                continue
            delta = b.astype(np.float64) - a.astype(np.float64)
            if key == 'object_pose':
                pos = np.linalg.norm(delta[:, :3], axis=-1)
                qa = a[:, 3:].astype(np.float64)
                qb = b[:, 3:].astype(np.float64)
                qa /= np.linalg.norm(qa, axis=-1, keepdims=True)
                qb /= np.linalg.norm(qb, axis=-1, keepdims=True)
                angle = 2 * np.arccos(np.clip(np.abs(np.sum(qa * qb, axis=-1)), 0, 1))
                report['object_position_error_m'] = {'max': float(pos.max()), 'final': float(pos[-1])}
                report['object_rotation_error_rad'] = {'max': float(angle.max()), 'final': float(angle[-1])}
            elif key == 'state':
                report['joint_error_rad'] = {'max': float(np.abs(delta).max())}
            elif key.endswith('wrench'):
                report['measurement_diffs'][key] = {'force_N': vector_stats(delta[..., :3]),
                                                     'torque_Nm': vector_stats(delta[..., 3:])}
            elif key in ('object_vel', 'wrist_vel', 'tcp_vel'):
                report['measurement_diffs'][key] = {'linear_m_s': vector_stats(delta[..., :3]),
                                                     'angular_rad_s': vector_stats(delta[..., 3:])}
            elif 'force' in key:
                report['measurement_diffs'][key] = {'force_N': vector_stats(delta)}
        if all(key in report for key in ('object_position_error_m', 'object_rotation_error_rad', 'joint_error_rad')):
            report['thresholds'] = {'object_position_m': 0.005, 'object_rotation_deg': 5.0, 'joint_rad': 0.01}
            report['numerical_agreement'] = bool(report['object_position_error_m']['max'] <= 0.005
                                                and report['object_rotation_error_rad']['max'] <= np.deg2rad(5)
                                                and report['joint_error_rad']['max'] <= 0.01)
        else:
            report['agreement_note'] = 'Complete matching state/object_pose trajectories are required.'
    report['measurement_note'] = 'Local force components require the same link frames and joint anchors; pose agreement does not imply force agreement.'
    return report


def _import_modules():
    here = Path(__file__).resolve().parent
    runtime = here / 'runtime'
    sys.path.insert(0, str(runtime if runtime.is_dir() else here.parent))
    if __package__:
        from . import replay_core, replay_runtime
    else:
        import replay_core
        import replay_runtime
    return replay_core, replay_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')), help='Unified YAML config')
    parser.add_argument('--episodes', nargs='+', help='Demo patterns inside episodes/, e.g. ycb_mug/ep00/g01')
    parser.add_argument('--max', type=int, default=0, help='Limit demo count; 0 runs all selected demos')
    parser.add_argument('--output', help='New output directory, relative to the current working directory')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs/config/assets without starting Isaac')
    parser.add_argument('--reference-data', help='Optional parent directory containing original run folders')
    args = parser.parse_args(argv)
    if args.max < 0:
        parser.error('--max must be nonnegative')
    try:
        core, runtime = _import_modules()
        config = core.load_config(args.config)
        if args.episodes:
            config['replay']['episodes'] = args.episodes
        if args.output:
            config['replay']['output'] = str(Path(args.output).expanduser().resolve())
        demo_ids = core.validate_bundle(config)
        runtime.translate_config(config)
        if args.max:
            demo_ids = demo_ids[:args.max]
        inputs = {demo: core.load_actions(config, demo) for demo in demo_ids}
        commands = sum(len(value[0]) for value in inputs.values())
        manifest = json.loads(core.resolve_path(config, 'manifest.json').read_text())
        references = {}
        if args.reference_data:
            reference_root = Path(args.reference_data).expanduser().resolve()
            for demo in demo_ids:
                entry = manifest['episodes'][demo]
                source_run = Path(entry.get('source_run', '')).name
                candidates = [reference_root / source_run / demo / 'episode.npz',
                              reference_root / demo / 'episode.npz']
                reference = next((p for p in candidates if p.is_file()), None)
                if reference is None:
                    raise FileNotFoundError(f'{demo}: original reference episode not found under {reference_root}')
                references[demo] = reference
            config['_reference_capture'] = True
        print(f'CHECK RESULT: PASS {len(demo_ids)} demos, {commands} actions, {commands + len(demo_ids)} observations', flush=True)
    except Exception as error:
        print(f'CHECK RESULT: FAIL {type(error).__name__}: {error}', flush=True)
        return 2
    if args.check_only:
        return 0

    output_root = core.resolve_path(config, config['replay']['output'])
    summaries = []
    output_created = False
    try:
        output_root.mkdir(parents=True, exist_ok=False)
        output_created = True
        effective = {k: copy.deepcopy(v) for k, v in config.items() if not k.startswith('_')}
        import yaml
        (output_root / 'config.resolved.yaml').write_text(yaml.safe_dump(effective, sort_keys=False, allow_unicode=True))
        write_json(output_root / 'manifest.snapshot.json', manifest)
        from isaacexec.sim_app import launch_app
        launch_app()
        env = runtime.create_environment(config)
        for index, demo in enumerate(demo_ids, 1):
            out_dir = output_root / demo
            try:
                reset = runtime.prepare_episode(env, config, demo)
                actions, stages = inputs[demo]
                result = core.run_episode(env, config, demo, actions, stages)
                result['report'].update(demo_id=demo, reset=reset, runtime_completed=True)
                if demo in references:
                    result['report']['reference_comparison'] = compare_reference(references[demo], result)
                else:
                    result['report']['reference_comparison'] = {'numerical_agreement': None, 'reason': 'No original reference requested.'}
                snapshot = runtime.runtime_snapshot(env)
                result['report']['physics_execution'] = check_physics_execution(reset, snapshot, len(actions), config['simulation'])
                metadata = core.observation_metadata(config, result['arrays'], snapshot)
                metadata.update(demo_id=demo, input_action=f'episodes/{demo}/actions.npz',
                                dataset_root=config['_root'], runtime=snapshot,
                                control_hz=1 / config['simulation']['control_dt_s'],
                                depth_max_m=config['replay'].get('depth_max_m', 5),
                                rgb_npz=config['replay'].get('rgb_npz', False),
                                manifest_sha256=hashlib.sha256((output_root / 'manifest.snapshot.json').read_bytes()).hexdigest(),
                                config_sha256=hashlib.sha256((output_root / 'config.resolved.yaml').read_bytes()).hexdigest())
                save_episode(result, out_dir, metadata)
                summary = result['report']
                agreement = summary['reference_comparison'].get('numerical_agreement')
                print(f'[{index}/{len(demo_ids)}] {demo}: task_success={summary["task_success"]} '
                      f'actions={len(actions)} observations={summary["observation_count"]} agreement={agreement}', flush=True)
            except Exception as error:
                traceback.print_exc()
                summary = {'demo_id': demo, 'runtime_completed': False, 'task_success': False,
                           'error': f'{type(error).__name__}: {error}'}
                write_json(out_dir / 'replay_report.json', summary)
                print(f'[{index}/{len(demo_ids)}] {demo}: ERROR {summary["error"]}', flush=True)
            summaries.append(summary)
    except Exception as error:
        traceback.print_exc()
        print(f'REPLAY ERROR: {type(error).__name__}: {error}', flush=True)
    finally:
        completed = sum(bool(s.get('runtime_completed')) for s in summaries)
        success = sum(bool(s.get('task_success')) for s in summaries)
        comparisons = [s['reference_comparison']['numerical_agreement'] for s in summaries
                       if isinstance(s.get('reference_comparison', {}).get('numerical_agreement'), bool)]
        summary = {'target': len(demo_ids), 'runtime_completed': completed, 'task_success': success,
                   'agreement_measured': len(comparisons), 'numerical_agreement': sum(comparisons), 'episodes': summaries}
        if output_created:
            write_json(output_root / 'summary.json', summary)
        ok = completed == len(demo_ids) and success == len(demo_ids)
        print(f'REPLAY RESULT: {"PASS" if ok else "FAIL"} runtime={completed}/{len(demo_ids)} '
              f'task={success}/{len(demo_ids)} agreement={sum(comparisons)}/{len(comparisons)}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

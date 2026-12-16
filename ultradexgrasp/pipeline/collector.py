"""Collect demonstrations through the two workers using a shared run configuration."""
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import subprocess
from tempfile import TemporaryDirectory
import time

from isaacexec.dataset_io import (copy_object_asset, copy_tactile_layout, copy_tray_asset,
                                 dataset_meta, write_episode_index)
from isaacexec.ostbit import load_obj_vertices
from isaacexec.timing import resolve_timing
from ultradexgrasp.core.assets import DEFAULT_OBJECT_SCALE, missing_inputs, required_inputs, resolve_object_dir
from ultradexgrasp.bundles import file_hash
from ultradexgrasp.core.config import REPO, load_config, save_config
from ultradexgrasp.core.geometry import pose_drift
from util.file_rpc import conda_python, write_json_atomic

from .sampling import (choose_scale_and_pose, language_label, pick_grid_shape,
                       sample_grid_pick, sample_place_xy)
from .worker import Worker, terminate_run


def execute_grasp(execw, plan, k, scene, scratch, tol_pos, tol_rot, *, audit_worker=None):
    """Stage one recording and its metadata only if the executor confirms success."""
    # Reset even the first grasp so replay starts with the same settled contact state.
    pose = scene['object_pose_world']
    reset = execw.call({'op': 'reset', 'object_dir': scene['object_dir'], 'scale': scene['scale'],
                        'position': pose[:3], 'orientation_wxyz': pose[3:],
                        'collision_approximation': scene['collision_approximation']}, timeout=300)
    drift = pose_drift(reset.get('object_pose_world'), pose)
    if (not reset.get('ok') or not reset.get('settled') or drift is None
            or drift[0] > tol_pos or drift[1] > tol_rot):
        print(f'  g{k}: reset_drift {drift} — skip')
        return 'reset_drift'

    staged = os.path.join(scratch, f'g{k:02d}')
    execution = execw.call({'op': 'execute', 'plan_npz': plan['plan_path'], 'out_dir': staged,
                            'place_xy': scene['place_xy']}, timeout=600)
    ok = bool(execution.get('ok') and execution.get('success'))
    result = 'success' if ok else 'exec_failed'
    if execution.get('lifted') and execution.get('carry', {}).get('stable') is False:
        result = 'unstable_carry'
        print(f'  g{k}: carry={execution["carry"]}')
    if ok and audit_worker is not None:
        audit = audit_worker.call({'op': 'audit_recording', 'episode_path': os.path.join(staged, 'episode.npz')})
        if not audit.get('ok') or audit.get('frames') != execution['num_frames']:
            raise RuntimeError(f'Observed self-collision check failed: {audit}')
        if audit['collision_frames']:
            print(f'  g{k}: result=observed_self_collision first_frame={audit["first_frame"]} '
                  f'collision_frames={audit["collision_frames"]}')
            return 'observed_self_collision'
        execution['self_collision_audit'] = audit
    if ok:
        meta = dataset_meta({**scene, 'grasp': k, 'plan': plan, 'execute': execution})
        write_json_atomic(os.path.join(staged, 'meta.json'), meta)
    print(f'  g{k}: result={result} lifted={execution.get("lifted")} '
          f'placed={execution.get("placed")} moved_early={execution.get("moved_early")} '
          f'place_err={execution.get("place_err_xy")}')
    return result


def placement_seed(seed):
    """Keep historical pick poses while separating tray sampling from yaw and grid draws."""
    return f'ultradexgrasp/place/v1/{seed}'


def collect_run(config, codes, obj_dirs, scene_count, grid_shape, work_dir, data_dir, execw, planw,
                *, seed, object_set, cover_pick_grid):
    """Collect demos with initialized workers and return the per-object summary."""
    rng = random.Random(seed)
    place_rng = random.Random(placement_seed(seed))
    scale_by_code = config['objects'].get('scale_by_code') or {}
    collision_by_code = config['objects'].get('collision_by_code') or {}
    collision_default = config['sim'].get('object_collision_approximation', 'convexHull')
    tray = config['sim'].get('tray')
    ws = config['pickplace']['pick_workspace']
    cell_m = config['pickplace'].get('pick_grid_cell_m')
    # run 단위 공통 파일(데이터셋 폴더): 설정 사본, 실제 PhysX 제어기/물리 파라미터, episode.npz 스키마
    rc = execw.call({'op': 'robot_cfg'}, timeout=120)
    if not rc.get('ok'):
        raise RuntimeError(f"robot_cfg failed: {rc.get('reason')}")
    write_json_atomic(os.path.join(data_dir, 'robot_cfg.json'), rc['robot_cfg'])
    write_json_atomic(os.path.join(data_dir, 'schema.json'), rc['schema'])

    table_h = config['sim']['table_height']
    tol_pos = config['pickplace'].get('reset_drift_tol_pos', 0.005)
    tol_rot = config['pickplace'].get('reset_drift_tol_rot_deg', 5.0) * math.pi / 180
    plan_timeout = config['run'].get('plan_timeout', 1500)
    audit_worker = planw if config['planner'].get('squeeze_collision_pose') == 'contact' else None
    summary = {'objects': {}, 'config_place_xy': tray['center_xy'] if tray else config['pickplace']['place_xy'],
               'object_set': object_set, 'seed': seed}

    for code in codes:
        obj_dir = obj_dirs[code]
        vertices = load_obj_vertices(os.path.join(obj_dir, 'mesh', 'simplified.obj')) if tray else None
        cells = list(range(math.prod(grid_shape))) if grid_shape else []
        obj_out = os.path.join(data_dir, code)
        collision = collision_by_code.get(code, collision_default)
        asset_rel = os.path.join('assets', code)
        language = language_label(code, config)
        episode_results, grasp_results, planning = [], [], []
        successes = 0
        for ep in range(scene_count):
            ep_dir = os.path.join(obj_out, f'ep{ep:02d}')
            preferred = config['objects'].get('scale_preferred', DEFAULT_OBJECT_SCALE)
            if ep >= config['run'].get('scale_fallback_after', 99):
                preferred = config['run'].get('scale_fallback', preferred)
            scale, _, rest_z, quat = choose_scale_and_pose(
                obj_dir, preferred, rng, fixed_scale=scale_by_code.get(code))
            if grid_shape:
                slot = ep % len(cells)
                if slot == 0:
                    rng.shuffle(cells)
                cell = cells[slot]
                x, y = sample_grid_pick(ws, cell_m, grid_shape, cell, rng)
            else:
                x, y = rng.uniform(*ws['x']), rng.uniform(*ws['y'])
            pos = [x, y, table_h + rest_z + 0.005]
            print(f'[{code} ep{ep}] reset at ({x:.3f},{y:.3f}) scale={scale:.3f}')

            r = execw.call({'op': 'reset', 'object_dir': obj_dir, 'scale': scale,
                            'position': pos, 'orientation_wxyz': quat,
                            'collision_approximation': collision}, timeout=300)
            if not r.get('ok') or not r.get('settled'):
                episode_results.append('reset_failed')
                continue
            try:
                place_xy = sample_place_xy(config, vertices, scale, r['object_pose_world'], place_rng)
            except ValueError as exc:
                print(f'  tray_footprint_does_not_fit: {exc}')
                episode_results.append('tray_footprint_does_not_fit')
                continue

            scene = {
                'object_dir': obj_dir,
                'object_scale': scale,
                'object_pose_world': r['object_pose_world'],
                'T_world_base': r['T_world_base'],
                'start_arm_q': r['start_arm_q'],
                'ee_pose_world': r['ee_pose_world'],
                'place_xy': place_xy,
                'table_height': r['table_height'],
            }
            if config['run'].get('archive_bodex_candidates'):
                archive = Path(work_dir) / 'meta' / code / f'ep{ep:02d}'
                archive.mkdir(parents=True, exist_ok=True)
                scene['bodex_archive_path'] = str(archive / 'bodex_candidates.npz')

            # Stage on the dataset filesystem so each successful grasp can be renamed atomically.
            with TemporaryDirectory(dir=Path(data_dir).parent, prefix='.scene-') as scratch:
                scene['plan_dir'] = scratch
                p = planw.call({'op': 'plan', 'scene': scene}, timeout=plan_timeout)
                planning.append({'episode': ep, 'planned': len(p.get('plans', [])),
                                 **{key: value for key, value in p.items() if key != 'plans'}})
                print(f'  filters={p.get("filter_counts")} planning_failures={p.get("status_counts")}')
                if not p.get('ok'):
                    print(f'  plan failed: {p.get("reason")}')
                    episode_results.append(f"plan_failed:{p.get('reason')}")
                    continue
                plans = p.get('plans', [])
                print(f'  planned {len(plans)} grasps '
                      f'(cand={p.get("num_candidates")} sel={p.get("num_selected")} '
                      f'try={p.get("attempts")} {p.get("plan_seconds")}s)')
                grasp_scene = {
                    'object': code, 'episode': ep, 'object_dir': obj_dir, 'scale': scale,
                    'collision_approximation': collision, 'object_asset': f'{asset_rel}/mesh/simplified.obj',
                    'language': language, 'place_xy': place_xy, 'object_pose_world': r['object_pose_world'],
                    'object_physics': r.get('object'),
                }
                if grid_shape:
                    grasp_scene['pick_cell'] = [cell % grid_shape[0], cell // grid_shape[0]]
                scene_success = False
                for k, plan in enumerate(plans):
                    result = execute_grasp(execw, plan, k, grasp_scene, scratch, tol_pos, tol_rot,
                                           audit_worker=audit_worker)
                    grasp_results.append(result)
                    if result != 'success':
                        continue
                    if not successes:
                        if not os.path.exists(os.path.join(data_dir, 'assets')):
                            copy_tactile_layout(config, data_dir)
                            copy_tray_asset(config, data_dir)
                        copy_object_asset(obj_dir, os.path.join(data_dir, asset_rel))
                    os.makedirs(ep_dir, exist_ok=True)
                    name = f'g{k:02d}'
                    os.rename(os.path.join(scratch, name), os.path.join(ep_dir, name))
                    successes += 1
                    scene_success = True
                episode_results.append('success' if scene_success else 'all_grasps_failed')
            if not cover_pick_grid and successes >= config['run']['successes_per_object']:
                break
        summary['objects'][code] = {
            'episodes': len(episode_results), 'successes': successes,
            'demos_attempted': len(grasp_results),
            'episode_results': episode_results,
            'grasp_results': grasp_results,
            'planning': planning,
        }
        write_json_atomic(os.path.join(work_dir, 'summary.json'), summary)
        write_episode_index(data_dir)
    return summary


def _revision():
    """A source export can run without Git or inside an unrelated repository."""
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=REPO, timeout=10,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    try:
        if (Path(REPO) / '.git').exists():
            return {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain'))}
    except (OSError, subprocess.SubprocessError):
        pass
    return None


@dataclass(frozen=True)
class CollectionResult:
    work_dir: Path
    dataset_dir: Path
    summary: dict

    @property
    def success_count(self):
        return sum(row['successes'] for row in self.summary['objects'].values())


def _check_name(value, label):
    if not isinstance(value, str) or not value or value in ('.', '..') or Path(value).name != value:
        raise ValueError(f'{label} must be a single directory name: {value!r}')


def _select_objects(config, objects, object_set):
    settings = config['objects']
    if objects:
        if isinstance(objects, str):
            raise ValueError("Pass a list of object codes, e.g. ['ycb_mug']")
        codes, object_set = objects, 'custom'
    else:
        if object_set is None:
            object_set = next((key for key in ('batch1', 'accessory') if 'codes_' + key in settings), None)
        if object_set is None:
            raise ValueError('Specify an object, e.g. --objects ycb_mug')
        codes = settings.get(f'codes_{object_set}')
    if not isinstance(codes, (list, tuple)) or not codes:
        raise ValueError(f'Empty or undefined object set: {object_set!r}')
    for code in codes:
        _check_name(code, 'object code')
    if len(set(codes)) != len(codes):
        raise ValueError('Object codes must be unique within a run')
    return codes, object_set


class Collector:
    """Own the full lifecycle of a single pair of workers per call to run()."""

    def __init__(self, config):
        self.config = config

    @classmethod
    def from_config(cls, path):
        return cls(load_config(path))

    def run(self, objects=None, *, seed=42, run_name=None, object_set=None, cover_pick_grid=False):
        config = self.config
        codes, object_set = _select_objects(config, objects, object_set)
        if run_name is None:
            run_name = time.strftime('run_%m%d_%H%M%S')
        _check_name(run_name, 'run name')
        resolve_timing(config)
        workspace = config['pickplace']['pick_workspace']
        cell = config['pickplace'].get('pick_grid_cell_m')
        grid = pick_grid_shape(workspace, cell) if cell is not None else None
        if cover_pick_grid and not grid:
            raise ValueError('--cover-pick-grid requires pickplace.pick_grid_cell_m')
        run = config['run']
        count = math.prod(grid) if cover_pick_grid else run['episodes_per_object']
        work = Path(REPO) / run['out_dir'] / run_name
        data = Path(REPO) / run['dataset_dir'] / run_name if run.get('dataset_dir') else work
        for path in (work, data):
            if os.path.lexists(path):
                raise FileExistsError(f'run directory already exists: {path}. Choose a new --run-name.')
        missing = missing_inputs(config, codes)
        if missing:
            detail = '\n'.join(str(p) for p in missing)
            raise FileNotFoundError(f'Missing collection inputs. See README.md for asset setup.\n{detail}')
        obj_dirs = {code: resolve_object_dir(config, code) for code in codes}
        work.mkdir(parents=True)
        if data != work:
            try:
                data.mkdir(parents=True)
            except OSError:
                work.rmdir()
                raise
        print(f'work dir: {os.path.relpath(work, REPO)}\ndataset dir: {os.path.relpath(data, REPO)}')
        # A resolved config also lets workers and replay read presets without an include loader.
        snapshot = data / 'config.yaml'
        save_config(snapshot, config)
        provenance = {
            'seed': seed, 'placement_seed': placement_seed(seed),
            'objects': list(codes), 'cover_pick_grid': cover_pick_grid,
            'source': _revision(), 'config_sha256': file_hash(snapshot),
            'input_sha256': {os.path.relpath(path, REPO): file_hash(path)
                             for path in sorted(set(required_inputs(config, codes)))},
        }
        with ExitStack() as stack:
            previous_handler = signal.signal(signal.SIGTERM, terminate_run)
            stack.callback(signal.signal, signal.SIGTERM, previous_handler)
            # ExitStack stops both workers before removing the shared RPC directory.
            rpc = Path(stack.enter_context(TemporaryDirectory(dir=work, prefix='.rpc-')))
            workers = []
            for name, env, module in (('exec', 'isaac601', 'isaacexec.worker'),
                                      ('plan', 'bodex', 'planner.worker')):
                cmd = [*conda_python(env), '-m', module, '--run-dir', str(rpc), '--config', str(snapshot)]
                worker = Worker(name, cmd, str(rpc), str(rpc / f'{name}_ready.json'),
                                str(work / f'{name}_worker.log'))
                stack.callback(worker.shutdown)
                workers.append(worker)
            print('waiting for workers...')
            for worker, label in zip(workers, ('executor', 'planner')):
                worker.wait_ready(timeout=900)
                print(f'{label} ready')
            provenance['workers'] = {w.name: w.versions for w in workers}
            write_json_atomic(str(data / 'provenance.json'), provenance)
            summary = collect_run(config, codes, obj_dirs, count, grid, str(work), str(data), *workers,
                                  seed=seed, object_set=object_set, cover_pick_grid=cover_pick_grid)
        return CollectionResult(work, data, summary)

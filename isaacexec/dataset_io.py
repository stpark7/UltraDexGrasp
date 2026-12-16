"""Archive successful demos and their replay inputs using only the standard library."""
import csv
import glob
import json
import os
import shutil

from isaacexec.ostbit import ASSET_FILES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def dataset_meta(gmeta):
    """Keep the scene and annotations needed for training and replay."""
    ex = gmeta.get('execute') or {}
    phys = gmeta.get('object_physics') or {}
    result = {
        'object': gmeta['object'], 'episode': gmeta['episode'], 'grasp': gmeta['grasp'],
        'language': gmeta['language'],
        'num_frames': ex.get('num_frames'),
        'files': ex['files'],
        'subtasks': ex['subtasks'],
        'object_asset': gmeta['object_asset'], 'scale': gmeta['scale'],
        'collision_approximation': gmeta['collision_approximation'],
        # com_mesh_origin: 선속도를 COM 기준으로 되돌릴 때 필요
        'object_physics': {k: phys[k] for k in ('mass', 'static_friction', 'dynamic_friction',
                                                'com_mesh_origin') if k in phys},
        'object_pose_world': gmeta['object_pose_world'], 'place_xy': gmeta['place_xy'],
        'grasp_keyframes': (gmeta.get('plan') or {}).get('keyframes'),
        'execute': {k: ex[k] for k in ('success', 'lifted', 'placed', 'max_z_rise', 'place_err_xy', 'steps_executed', 'control_hz')
                    if k in ex},
    }
    if 'pick_cell' in gmeta:
        result['pick_cell'] = gmeta['pick_cell']
    if 'bowl_yaw_deg' in (gmeta.get('plan') or {}):
        result['bowl_yaw_deg'] = gmeta['plan']['bowl_yaw_deg']
    release_gap = (gmeta.get('plan') or {}).get('release_gap')
    if release_gap is not None:
        result['release_gap'] = release_gap
    if 'tray_placement' in ex:
        result['execute']['tray_placement'] = ex['tray_placement']
    if 'carry' in ex:
        result['execute']['carry'] = ex['carry']
    if 'self_collision_audit' in ex:
        result['execute']['self_collision_audit'] = ex['self_collision_audit']
    return result


def write_episode_index(data_dir):
    """Rebuild episodes.csv from successful demonstrations."""
    rows = []
    for meta_path in sorted(glob.glob(os.path.join(data_dir, '*', 'ep*', 'g*', 'meta.json'))):
        try:
            with open(meta_path) as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        g_dir = os.path.dirname(meta_path)
        ex = m.get('execute') or {}
        if not ex.get('success'):
            continue
        cams = sorted(v.split(':', 1)[1] for v in (m.get('files') or {}).values() if v.startswith('rgb:'))
        rows.append({
            'episode_id': f"{m['object']}__ep{m['episode']:02d}_g{m['grasp']:02d}",
            'path': os.path.relpath(g_dir, data_dir),
            'object_code': m['object'],
            'object_name': (m.get('language') or {}).get('object_name', ''),
            'task': (m.get('language') or {}).get('task', ''),
            'num_frames': m.get('num_frames', ex.get('num_frames', '')),   # 구 형식은 execute 안에
            'scale': m.get('scale', ''),
            'max_z_rise': round(ex['max_z_rise'], 4) if 'max_z_rise' in ex else '',
            'place_err_xy': round(ex['place_err_xy'], 4) if 'place_err_xy' in ex else '',
            'cameras': ' '.join(cams),
        })
    fields = ['episode_id', 'path', 'object_code', 'object_name', 'task', 'num_frames', 'scale',
              'max_z_rise', 'place_err_xy', 'cameras']
    tmp = os.path.join(data_dir, 'episodes.csv.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(data_dir, 'episodes.csv'))
    return len(rows)


def copy_object_asset(obj_dir, dst_dir):
    """Copy only the replay mesh and its optional material and texture."""
    src = os.path.join(obj_dir, 'mesh')
    dst = os.path.join(dst_dir, 'mesh')
    os.makedirs(dst, exist_ok=True)
    for name in ('simplified.obj', 'material.mtl', 'material_0.png'):
        path = os.path.join(src, name)
        if name == 'simplified.obj' or os.path.isfile(path):
            shutil.copy2(path, dst)


def copy_tactile_layout(config, data_dir):
    """The layout defines the positions and frames of the recorded taxels."""
    tcfg = config.get('tactile') or {}
    layout = tcfg.get('layout', 'asset/tactile/taxels_right.npz')
    if tcfg.get('enable', True) and layout:
        dst = os.path.join(data_dir, 'assets', 'tactile')
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(REPO, layout), dst)


def copy_tray_asset(config, data_dir):
    tray = config['sim'].get('tray')
    if tray:
        source = os.path.dirname(os.path.join(REPO, config.get('asset_path', 'asset'), tray['usd']))
        destination = os.path.join(data_dir, 'assets', 'tray')
        os.makedirs(destination, exist_ok=True)
        for name in ASSET_FILES:
            shutil.copy2(os.path.join(source, name), os.path.join(destination, name))

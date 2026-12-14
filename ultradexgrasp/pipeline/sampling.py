"""Scene sampling, tray placement and language labels."""
import json
import math
import os

from isaacexec.ostbit import mesh_bounds, target_region
from ultradexgrasp.core.geometry import quat_mul_wxyz


_CODE_PREFIXES = ('core', 'sem', 'ddg', 'mujoco', 'ycb', 'bigbird', 'kit')


def object_name_from_code(code, config):
    """언어 라벨용 물체 이름. objects.labels_by_code 우선, 없으면 코드에서 휴리스틱 생성:
    데이터셋 접두 토큰·해시(16자 이상 hex)·숫자 토큰 제거, CamelCase 분리, 소문자."""
    labels = (config['objects'].get('labels_by_code') or {})
    if code in labels:
        return str(labels[code])
    import re
    words = []
    for tok in code.split('_'):
        if not tok or (tok.lower() in _CODE_PREFIXES and not words):
            continue
        if tok.isdigit() or (len(tok) >= 16 and re.fullmatch(r'[0-9a-f]+', tok)):
            continue
        words += re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+', tok)
    return ' '.join(w.lower() for w in words) or code


def language_label(code, config):
    name = object_name_from_code(code, config)
    template = (config.get('record') or {}).get('task_template') or 'Pick up the {object} and place it at the target location.'
    return {'object_name': name, 'task': template.format(object=name)}


def pick_grid_shape(workspace, cell_m):
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError('pick_grid_cell_m must be positive')
    widths = [(workspace[axis][1] - workspace[axis][0]) / cell_m for axis in ('x', 'y')]
    shape = tuple(round(width) for width in widths)
    if any(count < 1 or not math.isclose(width, count) for width, count in zip(widths, shape)):
        raise ValueError('pick_workspace must consist of whole pick_grid_cell_m cells')
    return shape


def sample_grid_pick(workspace, cell_m, shape, index, rng):
    cell_x, cell_y = index % shape[0], index // shape[0]
    return (workspace['x'][0] + (cell_x + rng.random()) * cell_m,
            workspace['y'][0] + (cell_y + rng.random()) * cell_m)


def sample_place_xy(config, vertices, scale, settled_pose, rng):
    tray = config['sim'].get('tray')
    if not tray:
        return config['pickplace']['place_xy']
    bounds = mesh_bounds(vertices, settled_pose[3:], scale)
    return [rng.uniform(*interval) for interval in target_region(tray['center_xy'], bounds)]


def choose_scale_and_pose(obj_dir, preferred_scale, rng, fixed_scale=None):
    """scale 과 안정 자세(tabletop_pose) 선택. fixed_scale(objects.scale_by_code) 이 있으면 클램핑 없이
    그 값을 쓰고 자세는 index 0 (import_object 가 저작 자세를 0번에 둔다). 요(yaw)는 항상 랜덤."""
    with open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')) as f:
        poses = json.load(f)
    with open(os.path.join(obj_dir, 'info', 'tabletop_scale.json')) as f:
        scales = json.load(f)
    if fixed_scale is not None:
        scale, pose_idx, pose = float(fixed_scale), 0, poses[0]
    else:
        candidates = []
        for i, (pose, (lo, hi)) in enumerate(zip(poses, scales)):
            s = min(max(preferred_scale, lo), hi)
            candidates.append((abs(s - preferred_scale), s, i, pose))
        candidates.sort(key=lambda c: c[0])
        _, scale, pose_idx, pose = candidates[0]
    yaw = rng.uniform(-math.pi, math.pi)
    qz = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    quat = quat_mul_wxyz(qz, pose[3:])
    return scale, pose_idx, pose[2] * scale, quat

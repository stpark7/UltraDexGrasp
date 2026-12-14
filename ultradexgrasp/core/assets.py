"""Locate collection assets without importing the driver or external libraries."""
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .config import REPO

DEFAULT_OBJECT_SCALE = 0.08
DEFAULT_WARMUP_OBJECT_DIR = (
    'asset/object_mesh/BODex/DGN_2k/processed_data/core_can_10c9a321485711a88051229d056d81db'
)


def resolve_object_dir(config, code, *, repo_root=REPO):
    """objects.root → objects.extra_roots 순서로 <root>/<code>/mesh/simplified.obj 를 찾는다."""
    roots = [config['objects']['root']] + list(config['objects'].get('extra_roots') or [])
    for root in roots:
        d = os.path.join(repo_root, root, code)
        if os.path.exists(os.path.join(d, 'mesh', 'simplified.obj')):
            return d
    raise FileNotFoundError(f'object {code!r} not found under {roots} '
                            f'(need <root>/{code}/mesh/simplified.obj, see TEAM_HANDOFF.md)')


def resolve_warmup_object_dir(config, *, repo_root=REPO):
    code = config['objects'].get('warmup_code')
    if code is not None:
        return resolve_object_dir(config, code, repo_root=repo_root)
    return os.path.join(repo_root, DEFAULT_WARMUP_OBJECT_DIR)


def required_inputs(config, codes, *, repo_root=REPO):
    """Resolve configured inputs for collection, including custom object roots."""
    from isaacexec.ostbit import ASSET_FILES

    root = Path(repo_root)
    assets = root / config.get('asset_path', 'asset')
    sim, planner = config['sim'], config['planner']
    scene = assets / sim['scene_usd']
    yield scene
    if scene.is_file() and scene.suffix == '.usda':
        for dependency in re.findall(r'@\./([^@]+\.usd[ac]?)@', scene.read_text(encoding='utf-8')):
            yield scene.parent / dependency
    if planner['curobo_robot_config'] == 'curobo_rb5/rb5_xhand_right.yml':
        yield assets / 'curobo_rb5/rb_xhand_right_arm.urdf'
    for key in ('curobo_robot_config', 'bodex_wrist_offset'):
        yield assets / planner[key]
    if sim.get('tray'):
        tray = assets / sim['tray']['usd']
        yield tray
        for name in ASSET_FILES:
            yield tray.parent / name
    tactile = config.get('tactile') or {}
    if tactile.get('enable', True):
        yield root / tactile.get('layout', 'asset/tactile/taxels_right.npz')

    def object_path(code):
        try:
            return Path(resolve_object_dir(config, code, repo_root=repo_root))
        except FileNotFoundError:
            return root / config['objects']['root'] / code

    warmup = config['objects'].get('warmup_code')
    paths = [object_path(warmup) if warmup is not None else root / DEFAULT_WARMUP_OBJECT_DIR]
    for code in codes:
        obj = object_path(code)
        paths.append(obj)
        yield obj / 'info/tabletop_pose.json'
        yield obj / 'info/tabletop_scale.json'
    for obj in dict.fromkeys(paths):
        for file in ('mesh/simplified.obj', 'info/simplified.json', 'urdf/coacd.urdf'):
            yield obj / file
        urdf = obj / 'urdf/coacd.urdf'
        if urdf.is_file():
            try:
                geometry = ET.parse(urdf)
            except ET.ParseError as exc:
                raise ValueError(f'Invalid object URDF {urdf}: {exc}') from exc
            for mesh in geometry.iter('mesh'):
                name = mesh.get('filename')
                if name and '://' not in name:
                    yield urdf.parent / name


def missing_inputs(config, codes, *, repo_root=REPO):
    return sorted({path for path in required_inputs(config, codes, repo_root=repo_root) if not path.is_file()})

"""Check local dependencies without starting Isaac Sim, planning or collecting data."""
from importlib.util import find_spec
import shutil
import subprocess
import sys

from isaacexec.timing import resolve_timing
from util.file_rpc import conda_python
from .core.assets import missing_inputs
from .core.config import load_config, REPO


def _probe(cmd):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    text = (proc.stdout if proc.returncode == 0 else proc.stderr or proc.stdout).strip()
    return proc.returncode == 0, text.splitlines()[-1] if text else f'exit {proc.returncode}'


def checks(cpu, config_path, objects):
    yield 'Python', sys.version_info >= (3, 10), sys.version.split()[0]
    for name in ('numpy', 'yaml'):
        yield name, find_spec(name) is not None, 'host Python'
    if cpu:
        return
    config = load_config(config_path)
    hz, _, steps = resolve_timing(config)
    yield 'timing', True, f'{hz:g} Hz, {steps} physics steps per command'
    for tool in ('ffmpeg', 'ffprobe', 'conda'):
        path = shutil.which(tool)
        yield tool, bool(path), path or 'missing'
    yield 'NVIDIA driver', *_probe(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
    if shutil.which('conda'):
        planner_modules = ['bodex', 'curobo', 'torch', 'torch_scatter', 'coal_openmp_wrapper',
                           'numpy', 'scipy', 'yaml', 'trimesh']
        if config['planner'].get('fingertip_self_collision') == 'convex_hull':
            planner_modules.extend(['coal', 'pxr.Usd', 'pxr.UsdGeom'])
        for env, version, modules in [('isaac601', (3, 12), ['isaacsim', 'yaml', 'numpy', 'scipy', 'trimesh']),
                                      ('bodex', (3, 10), planner_modules)]:
            code = ('import sys, importlib.util as u; '
                    f'missing=[m for m in {modules!r} if u.find_spec(m) is None]; '
                    'print(sys.version.split()[0], "missing:", missing); '
                    f'sys.exit(int(bool(missing) or sys.version_info[:2] != {version!r}))')
            yield env, *_probe([*conda_python(env), '-c', code])
    codes = objects or config['objects'].get('codes_batch1') or ['ycb_mug']
    missing = missing_inputs(config, codes)
    if missing:
        for path in missing:
            yield 'asset', False, str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)
    else:
        yield 'configured inputs', True, ', '.join(codes)


def diagnose(cpu, config_path, objects):
    success = True
    for label, ok, detail in checks(cpu, config_path, objects):
        print(f'[{"PASS" if ok else "FAIL"}] {label}  {detail}', flush=True)
        success &= ok
    if not success:
        print('See README.md for setup instructions.')
    return 0 if success else 1

"""Load a collection config once, then give both workers the same concrete YAML."""
import json
from pathlib import Path
import subprocess

from util.file_rpc import conda_python

REPO = str(Path(__file__).resolve().parents[2])


def _read_yaml(path):
    try:
        import yaml
    except ImportError:
        # Preserve the stdlib-only host driver on machines with PyYAML in bodex.
        text = subprocess.check_output([
            *conda_python('bodex'), '-c',
            'import json, sys, yaml; print(json.dumps(yaml.safe_load(sys.stdin)))',
        ], input=path.read_bytes())
        return json.loads(text)
    try:
        return yaml.safe_load(path.read_text(encoding='utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid YAML in {path}: {exc}') from exc


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path, *, _parents=()):
    """Merge a preset over its relative parent. Lists and scalar values replace."""
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError(f'Circular config inheritance at {path}')
    config = _read_yaml(path)
    if not isinstance(config, dict):
        raise ValueError(f'Expected a YAML mapping in {path}')
    if 'extends' not in config:
        return config
    parent = config.pop('extends')
    if not isinstance(parent, str) or not parent:
        raise ValueError(f'Expected an extends path in {path}')
    return _merge(load_config(path.parent / parent, _parents=(*_parents, path)), config)


def save_config(path, config):
    try:
        import yaml
    except ImportError:
        text = subprocess.check_output([
            *conda_python('bodex'), '-c',
            'import json, sys, yaml; print(yaml.safe_dump(json.load(sys.stdin), sort_keys=False))',
        ], input=json.dumps(config), text=True)
    else:
        text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    Path(path).write_text(text, encoding='utf-8')

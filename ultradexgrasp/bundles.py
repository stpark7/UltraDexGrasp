"""Verify or install authorized assets from a local directory using the project manifest."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _member(root, name):
    path = root / name
    if Path(name).is_absolute() or '..' in Path(name).parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Invalid asset path: {name}')
    return path


def manage(action, root, names=(), source=None):
    root = Path(root)
    spec = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if spec.get('version', 1) != 1 or spec.get('algorithm', 'sha256') != 'sha256':
        raise ValueError('Unsupported asset manifest version or checksum algorithm')
    manifest = spec['groups']
    selected = names or list(manifest)
    unknown = set(selected) - manifest.keys()
    if unknown:
        raise ValueError(f'Unknown groups: {sorted(unknown)}. Run udg assets list.')
    if action == 'list':
        for name in selected:
            print(f'{name:15} {len(manifest[name]):4} files')
        return 0
    if action == 'install' and source is None:
        raise ValueError('Use --source to select an authorized asset directory.')
    if action == 'verify' and source is not None:
        raise ValueError('Use --source with install only.')
    pending = {}
    errors = []
    for group in selected:
        missing, changed = [], []
        for name, expected in manifest[group].items():
            target = _member(root, name)
            candidate = target
            if action == 'install' and not os.path.lexists(target):
                candidate = _member(Path(source), name)
                pending[target] = (candidate, expected)
            if not candidate.is_file():
                missing.append(name)
            elif file_hash(candidate) != expected:
                changed.append(name)
        if missing or changed:
            errors.append(group)
            print(f'[FAIL] {group}  missing={len(missing)} changed={len(changed)}  '
                  f'first issue: {(missing or changed)[0]}')
        else:
            print(f'[PASS] {group}')
    if errors:
        return 1
    # Only publish complete, verified files. Never replace a user's model.
    for target, (candidate, expected) in pending.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
            with candidate.open('rb') as src:
                shutil.copyfileobj(src, temp)
            temp.flush()
            if file_hash(Path(temp.name)) != expected:
                raise ValueError(f'Asset changed during copy: {candidate}')
            os.link(temp.name, target)
    if action == 'install':
        print(f'Installed {len(pending)} files.')
    return 0

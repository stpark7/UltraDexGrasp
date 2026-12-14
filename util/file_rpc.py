"""Sequential file-based RPC shared by the driver and its two worker processes."""
from importlib import metadata
import json
import platform
import os
import signal
import time
import traceback


def conda_python(env):
    """Run the named environment's Python without relying on its install location."""
    # An active host venv can precede the Conda env in PATH even after conda run.
    # Resolve the prefix after activation and pass all user arguments positionally.
    command = ('unset VIRTUAL_ENV; export PATH="${CONDA_PREFIX:?}/bin:$PATH"; '
               'exec "$CONDA_PREFIX/bin/python" -u "$@"')
    return ['conda', 'run', '--no-capture-output', '-n', env, 'sh', '-c', command, 'udg']


def stop_worker_process(proc):
    """Stop a worker started in its own session, including children of conda run."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def message_paths(run_dir, name, seq):
    return (os.path.join(run_dir, f'{name}_cmd_{seq:04d}.json'),
            os.path.join(run_dir, f'{name}_res_{seq:04d}.json'))


def serve(run_dir, name, handlers):
    """Publish readiness after initialization and process commands in sequence."""
    versions = {'python': platform.python_version()}
    for package in ('torch', 'numpy', 'isaacsim', 'bodex', 'curobo', 'warp-lang'):
        try:
            versions[package] = metadata.version('nvidia_curobo' if package == 'curobo' else package)
        except metadata.PackageNotFoundError:
            continue
    write_json_atomic(os.path.join(run_dir, f'{name}_ready.json'), {'ready': True, 'versions': versions})
    label = name.upper()
    print(f'{label} WORKER READY', flush=True)
    seq = 0
    while True:
        cmd_path, res_path = message_paths(run_dir, name, seq)
        while not os.path.exists(cmd_path):
            time.sleep(0.2)
        with open(cmd_path) as f:
            cmd = json.load(f)
        op = cmd.get('op')
        print(f'{label} cmd {seq}: {op}', flush=True)
        if op == 'shutdown':
            write_json_atomic(res_path, {'ok': True})
            break
        try:
            handler = handlers.get(op)
            res = handler(cmd) if handler else {'ok': False, 'reason': f'unknown op {op}'}
        except Exception as e:
            traceback.print_exc()
            res = {'ok': False, 'reason': f'{type(e).__name__}: {e}'}
        write_json_atomic(res_path, res)
        seq += 1
    print(f'{label} WORKER SHUTDOWN', flush=True)

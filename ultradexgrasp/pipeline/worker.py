"""Process management for the two independent Conda environments."""
import json
import os
import subprocess
import time

from ultradexgrasp.core.config import REPO
from util.file_rpc import message_paths, stop_worker_process, write_json_atomic


class Worker:
    """Launch a worker and exchange one file RPC command at a time."""

    def __init__(self, name, cmd, run_dir, ready_file, log_path):
        self.name = name
        self.run_dir = run_dir
        self.seq = 0
        self.awaiting_response = False
        self.log_path = log_path
        with open(log_path, 'w') as log:
            self.proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        self.ready_file = ready_file
        self.versions = {}

    def wait_ready(self, timeout=600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.exists(self.ready_file):
                with open(self.ready_file) as ready:
                    self.versions = json.load(ready).get('versions', {})
                return True
            if self.proc.poll() is not None:
                raise RuntimeError(f'{self.name} worker died during startup: {self.log_path}')
            time.sleep(1.0)
        raise RuntimeError(f'{self.name} worker not ready after {timeout}s: {self.log_path}')

    def call(self, cmd_obj, timeout=600):
        if self.awaiting_response:
            raise RuntimeError(f'{self.name} worker has an unanswered command: {self.log_path}')
        cmd_path, res_path = message_paths(self.run_dir, self.name, self.seq)
        self.awaiting_response = True
        write_json_atomic(cmd_path, cmd_obj)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.exists(res_path):
                self.seq += 1
                self.awaiting_response = False
                with open(res_path) as f:
                    response = json.load(f)
                os.unlink(cmd_path)
                os.unlink(res_path)
                return response
            if self.proc.poll() is not None:
                raise RuntimeError(f'{self.name} worker died: {self.log_path}')
            time.sleep(0.3)
        raise RuntimeError(f'{self.name} call timeout: {cmd_obj.get("op")} ({self.log_path})')

    def shutdown(self):
        if self.proc.poll() is not None:
            return
        try:
            if not self.awaiting_response and os.path.exists(self.ready_file):
                self.call({'op': 'shutdown'}, timeout=15)
                self.proc.wait(timeout=30)
                return
        except Exception:
            pass
        stop_worker_process(self.proc)


def terminate_run(signum, _frame):
    raise SystemExit(128 + signum)

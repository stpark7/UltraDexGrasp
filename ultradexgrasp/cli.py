"""Commands for local datasets and the two isolated GPU workers."""
import argparse
from pathlib import Path
import subprocess
import sys

from .core.config import REPO
from util.file_rpc import conda_python

# Host-side operations never need to import Isaac, BODex or PyTorch.
WORKER_COMMANDS = {
    'bringup': ('isaac601', 'isaacexec.bringup_check', 'Check the configured Isaac scene'),
    'check-planner': ('bodex', 'planner.tools.validate_rb5_curobo', 'Run RB5 planner GPU checks'),
    'replay': ('isaac601', 'tools.replay_episode', 'Replay a recorded run in Isaac Sim'),
    'import-object': ('bodex', 'tools.import_object', 'Register a mesh for collection'),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='udg', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor', help='Check CPU or collection prerequisites')
    doctor.add_argument('--cpu', action='store_true', help='Only check the offline environment')
    doctor.add_argument('--config', default='config/pickplace.yaml')
    doctor.add_argument('--objects', '--object', nargs='+')
    example = sub.add_parser('example', help='Create a synthetic 30 Hz run without Isaac')
    example.add_argument('directory', type=Path, help='New output directory')
    validate = sub.add_parser('validate', help='Check recorded arrays, annotations and videos on CPU')
    validate.add_argument('directory', type=Path)
    validate.add_argument('--max', type=int, default=0, help='Limit episode count (0 means all)')
    validate.add_argument('--include-failed', action='store_true')
    validate.add_argument('--report-dir', type=Path)
    assets = sub.add_parser('assets', help='Inspect or install reference assets from a local source')
    assets.add_argument('action', choices=('list', 'verify', 'install'))
    assets.add_argument('groups', nargs='*', help='Group names (default all)')
    assets.add_argument('--source', type=Path, help='Authorized copy of the asset/ directory')
    # Forward tool-specific options, including --help, to the original parsers.
    sub.add_parser('collect', add_help=False, help='Collect demonstrations with two workers')
    sub.add_parser('visualize', add_help=False, help='Plot tactile forces (requires the plot extra)')
    for name, (_, _, description) in WORKER_COMMANDS.items():
        sub.add_parser(name, add_help=False, help=description)
    try:
        verb = args[0] if args else None
        if verb == 'collect':
            from driver import main as collect
            return collect(args[1:], prog='udg collect')
        if verb == 'visualize':
            return subprocess.call([sys.executable, '-m', 'tools.plot_fingertip_tactile', *args[1:]])
        if verb in WORKER_COMMANDS:
            env, module, _ = WORKER_COMMANDS[verb]
            if not Path.cwd().samefile(REPO):
                parser.error(f'Run udg {verb} from the repository root after pip install -e .')
            return subprocess.call([*conda_python(env), '-m', module, *args[1:]])
        opts = parser.parse_args(args)
        if opts.command == 'doctor':
            from .doctor import diagnose
            return diagnose(opts.cpu, opts.config, opts.objects)
        if opts.command == 'assets':
            from .bundles import manage
            return manage(opts.action, Path(REPO) / 'asset', opts.groups, opts.source)
        if opts.command == 'example':
            from .example import create_example
            run = create_example(opts.directory)
            print(f'Created a synthetic format example at {run}. Use udg validate to check it.')
            return 0
        if opts.command == 'validate':
            from tools.replay_episode import main as check
            if opts.max < 0:
                parser.error('--max must be nonnegative')
            reports = opts.report_dir or Path('outputs/validation') / opts.directory.resolve().name
            flags = ['--include-failed'] if opts.include_failed else []
            print(f'Validation reports: {reports}')
            return check([str(opts.directory), '--check-only', '--max', str(opts.max),
                          '--report-dir', str(reports), *flags])
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))

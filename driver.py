"""Pick-and-place 데이터 생성 CLI.

Isaac과 플래너 워커를 시작하고, 한 씬에서 계획된 파지를 모두 실행한다.
파지마다 계획 당시 물체 자세로 되돌린 후 실행하고 성공한 데모만 저장한다.

    python3 driver.py --objects ycb_mug --run-name mug_demo

준비물과 예시는 TEAM_HANDOFF.md, 데이터 스키마는 datasets/README.md에 있다.
"""
import argparse
import json

# Retain the historical Python imports for existing experiments.
from ultradexgrasp.core.assets import (DEFAULT_OBJECT_SCALE, DEFAULT_WARMUP_OBJECT_DIR,
                                      resolve_object_dir, resolve_warmup_object_dir)
from ultradexgrasp.core.config import REPO, load_config
from ultradexgrasp.core.geometry import pose_drift, quat_mul_wxyz
from ultradexgrasp.pipeline.collector import Collector, execute_grasp
from ultradexgrasp.pipeline.sampling import (choose_scale_and_pose, language_label, object_name_from_code,
                                            pick_grid_shape, sample_grid_pick, sample_place_xy)
from ultradexgrasp.pipeline.worker import Worker

__all__ = [
    'Collector', 'Worker', 'REPO', 'DEFAULT_OBJECT_SCALE', 'DEFAULT_WARMUP_OBJECT_DIR',
    'load_config', 'resolve_object_dir', 'resolve_warmup_object_dir', 'pose_drift', 'quat_mul_wxyz',
    'choose_scale_and_pose', 'language_label', 'object_name_from_code', 'pick_grid_shape',
    'sample_grid_pick', 'sample_place_xy', 'execute_grasp', 'main',
]


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description='Collect RB5 + XHand demonstrations.')
    parser.add_argument('--config', default='config/pickplace.yaml')
    parser.add_argument('--run-name', help='A new directory name for this run')
    parser.add_argument('--objects', '--object', nargs='+', help='Object codes, e.g. ycb_mug')
    parser.add_argument('--object-set', help='Batch defined by objects.codes_<name>')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cover-pick-grid', action='store_true',
                        help='Attempt one scene per grid cell regardless of success count')
    args = vars(parser.parse_args(argv))
    try:
        collector = Collector(load_config(args.pop('config')))
        result = collector.run(**args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    print('DRIVER DONE')
    print(json.dumps(result.summary, indent=1))


if __name__ == '__main__':
    main()

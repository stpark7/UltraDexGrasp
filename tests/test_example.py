"""Exercise the installed CLI's dataset format without GPU workers or private assets."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ultradexgrasp.cli import main


class ExampleTest(unittest.TestCase):
    def test_read_synthetic_demo_from_index(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / 'demo'
            self.assertEqual(main(['example', str(run)]), 0)
            with (run / 'episodes.csv').open(newline='') as index:
                row, = csv.DictReader(index)
            demo = run / row['path']
            meta = json.loads((demo / 'meta.json').read_text())
            frames = int(row['num_frames'])
            self.assertTrue(meta['synthetic'])
            self.assertEqual(meta['num_frames'], frames)
            self.assertEqual(meta['subtasks']['segments'][-1]['end_frame'], frames)
            with np.load(demo / 'episode.npz') as episode:
                self.assertEqual(episode['state'].shape, (frames, 18))
                self.assertEqual(episode['action'].shape, (frames, 18))
                self.assertEqual(episode['frame_convention'].item(), 'obs_before_action')
                np.testing.assert_allclose(episode['timestamp'], np.arange(frames) / 30)
                np.testing.assert_allclose(episode['state'][1:], episode['action'][:-1])

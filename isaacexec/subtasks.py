"""Semantic pick-and-place segments indexed by recorded episode frames."""
import numpy as np


SUBTASK_SPEC = {
    'schema_version': '1',
    'num_frames': 'Number of recorded rows in episode.npz and video frames',
    'frame_convention': 'Observation timing relative to each action row',
    'action_end_frame': 'Exclusive end of executable action rows',
    'task_end_frame': 'Exclusive end of the release segment',
    'references': 'Pick object pose key in episode.npz and placement target XY in world meters',
    'segments': 'Ordered name, stage_id, start_frame (inclusive), end_frame (exclusive), reference',
}
SEGMENTS = (
    ('translate_to_pick', 'pick_object'),
    ('approach_pick', 'pick_object'),
    ('grasp', 'pick_object'),
    ('lift', 'pick_object'),
    ('translate_to_place', 'place_target'),
    ('approach_place', 'place_target'),
    ('release', 'place_target'),
    ('retreat', None),
    ('settle', None),
)


def build_subtasks(stage_ids, place_xy, frame_convention):
    """Build annotations for a complete successful pick-and-place recording."""
    stages = np.asarray(stage_ids)
    if stages.ndim != 1 or stages.dtype.kind not in 'iu' or not stages.size:
        raise ValueError('stage_id must be a nonempty one-dimensional integer array')
    starts = [0, *(np.flatnonzero(stages[1:] != stages[:-1]) + 1).tolist()]
    if stages[starts].tolist() != list(range(len(SEGMENTS))):
        raise ValueError('stage_id must contain contiguous stages 0 through 8 in order')
    place_xy = np.asarray(place_xy, dtype=float)
    if place_xy.shape != (2,) or not np.isfinite(place_xy).all():
        raise ValueError('place_xy must contain two finite world coordinates')
    if frame_convention not in ('obs_before_action', 'obs_after_action'):
        raise ValueError(f'unsupported frame_convention: {frame_convention}')

    ends = starts[1:] + [len(stages)]
    segments = [
        {'name': name, 'stage_id': stage_id, 'start_frame': start, 'end_frame': end, 'reference': reference}
        for stage_id, ((name, reference), start, end) in enumerate(zip(SEGMENTS, starts, ends))
    ]
    return {
        'schema_version': 1,
        'num_frames': len(stages),
        'frame_convention': frame_convention,
        'action_end_frame': len(stages) - int(frame_convention == 'obs_before_action'),
        'task_end_frame': ends[6],
        'references': {
            'pick_object': {'pose_key': 'object_pose'},
            'place_target': {'position_xy_world_m': place_xy.tolist()},
        },
        'segments': segments,
    }

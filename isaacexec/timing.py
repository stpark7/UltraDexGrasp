"""Shared control timing for the planner and simulator; no runtime dependencies."""
import math


def resolve_timing(config, control_hz=None, timestep=1 / 240):
    # Missing keys belong to historical 20 Hz runs and must replay unchanged.
    hz = float(config.get('sim', {}).get('control_hz', 20) if control_hz is None else control_hz)
    dt = float(timestep)
    if not math.isfinite(hz) or not math.isfinite(dt) or hz <= 0 or dt <= 0:
        raise ValueError('control_hz and physics timestep must be finite and positive')
    ratio = 1 / (dt * hz)
    substeps = round(ratio)
    if substeps < 1 or not math.isclose(ratio, substeps, rel_tol=0, abs_tol=1e-8):
        raise ValueError('control_hz must divide the physics frequency into integer substeps')
    return hz, dt, substeps

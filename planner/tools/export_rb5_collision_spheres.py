"""Export exact RB5 + XHand cuRobo collision-sphere trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO / "asset"
ROBOT_YML = ASSET_DIR / "curobo_rb5" / "rb5_xhand_right.yml"
ORBIT_FRAME_COUNT = 241


def _repo_imports():
    """Import the pure helpers when this file is executed as a script."""
    repo = str(REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from tools.collision_sphere_viz_common import (
        assemble_joint_frames,
        validate_sphere_frames,
    )

    return assemble_joint_frames, validate_sphere_frames


def build_pickplace_payload(trace, target_joint_names):
    """Assemble every measured trace frame in cuRobo's joint order."""
    assemble_joint_frames, _ = _repo_imports()
    q = assemble_joint_frames(
        trace["arm_q"],
        trace["hand_q"],
        trace["arm_joint_names"],
        trace["hand_joint_names"],
        target_joint_names,
    )
    frame_count = q.shape[0]
    for key in ("stage_ids", "object_pose"):
        if len(trace[key]) != frame_count:
            raise ValueError(f"{key} has {len(trace[key])} frames; expected {frame_count}")
    return {
        "q": np.asarray(q, dtype=np.float32),
        "stage_ids": np.asarray(trace["stage_ids"]),
        "stage_names": np.asarray(trace["stage_names"]),
        "object_pose": np.asarray(trace["object_pose"], dtype=np.float32),
        "source_indices": np.arange(frame_count, dtype=np.int64),
        "fps": np.float32(np.asarray(trace["control_hz"]).item()),
    }


def build_orbit_payload(robot_cfg):
    """Create the fixed configured retract-pose orbit payload."""
    cspace = robot_cfg["kinematics"]["cspace"]
    joint_names = list(cspace["joint_names"])
    retract = np.asarray(cspace["retract_config"], dtype=np.float32)
    if retract.shape != (len(joint_names),):
        raise ValueError("retract_config does not match cspace.joint_names")
    q = np.repeat(retract[None, :], ORBIT_FRAME_COUNT, axis=0)
    return {
        "q": q,
        "stage_ids": np.zeros(ORBIT_FRAME_COUNT, dtype=np.int64),
        "stage_names": np.array(["home"]),
        "object_pose": np.tile(
            np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            (ORBIT_FRAME_COUNT, 1),
        ),
        "source_indices": np.arange(ORBIT_FRAME_COUNT, dtype=np.int64),
        "fps": np.float32(30.0),
        "joint_names": joint_names,
    }


def load_robot_model():
    """Load the repository robot config and its CUDA FK model."""
    try:
        from . import curobo_warp_compat  # noqa: F401
    except ImportError:
        import curobo_warp_compat  # noqa: F401

    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
    from curobo.types.base import TensorDeviceType
    from curobo.types.robot import RobotConfig
    from curobo.util_file import load_yaml

    cfg = load_yaml(str(ROBOT_YML))["robot_cfg"]
    kinematics = cfg["kinematics"]
    kinematics["urdf_path"] = str(ASSET_DIR / kinematics["urdf_path"])
    kinematics["asset_root_path"] = str(ASSET_DIR / kinematics["asset_root_path"])
    tensor_args = TensorDeviceType()
    model = CudaRobotModel(RobotConfig.from_dict(cfg, tensor_args).kinematics)
    return cfg, model, tensor_args


def evaluate_spheres(q, model, tensor_args, batch_size=64):
    """Evaluate exact cuRobo link spheres in bounded CUDA batches."""
    import torch

    _, validate_sphere_frames = _repo_imports()
    sphere_chunks = []
    with torch.no_grad():
        for start in range(0, len(q), batch_size):
            q_batch = np.asarray(q[start : start + batch_size], dtype=np.float32)
            state = model.get_state(tensor_args.to_device(q_batch).contiguous())
            sphere_chunks.append(state.link_spheres_tensor.detach().cpu().numpy())
    spheres = np.concatenate(sphere_chunks, axis=0).astype(np.float32)
    validate_sphere_frames(spheres)
    return spheres


def export(mode, output, trace_path=None):
    """Export one pickplace trace or the static home orbit to an NPZ."""
    cfg, model, tensor_args = load_robot_model()
    if mode == "pickplace":
        if trace_path is None:
            raise ValueError("--trace is required for pickplace mode")
        with np.load(trace_path) as trace_file:
            trace = {key: trace_file[key] for key in trace_file.files}
        payload = build_pickplace_payload(trace, list(model.joint_names))
    else:
        payload = build_orbit_payload(cfg)
        yaml_joint_names = payload.pop("joint_names")
        if list(model.joint_names) != yaml_joint_names:
            payload["q"] = payload["q"][:, [yaml_joint_names.index(n) for n in model.joint_names]]

    payload["spheres_base"] = evaluate_spheres(payload["q"], model, tensor_args)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **payload)
    print(
        f"EXPORT RESULT: PASS mode={mode} q={payload['q'].shape} "
        f"spheres_base={payload['spheres_base'].shape} fps={float(payload['fps']):g}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pickplace", "orbit"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace")
    args = parser.parse_args(argv)
    if args.mode == "pickplace" and args.trace is None:
        parser.error("--trace is required for pickplace mode")
    return args


def main(argv=None):
    args = parse_args(argv)
    export(args.mode, args.output, args.trace)


if __name__ == "__main__":
    main()

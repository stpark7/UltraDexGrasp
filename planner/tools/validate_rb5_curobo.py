"""Gate script for the RB5-850E + XHand-right cuRobo configuration.

Run from the repo root:

    conda run -n bodex python planner/tools/validate_rb5_curobo.py

Gates:
  V1  asset/curobo_rb5/rb5_xhand_right.yml loads through RobotConfig.from_dict and
      builds a CudaRobotModel; prints the joint order cuRobo reports.
  V2  FK parity against the URDF (forward kinematics composed directly from the
      yourdfpy-parsed joint origins, see planner/tools/urdf_fk.py) over 20 random
      18-DoF configurations, for link6, right_hand_link and the five fingertips.
  V3  IK, hand locked at the home pose: the home EE pose, then 32 random reachable
      targets.
  V4  Table cuboid (dims [3,3,0.2] at z=0.745, top at z=0.845): RobotWorld must
      report zero world and self penetration at the home configuration, then
      MotionGen must plan home arm pose -> 10 cm above the home EE pose.
  V5  home EE pose of right_hand_link, in the robot base frame and in the world
      frame (T_world_base = RotZ(-90 deg)).

Also reports, as a diagnostic, any collision-sphere pair that overlaps at the home
pose without being listed in self_collision_ignore; a non-empty list fails V1.

Last line is `VALIDATE_RB5 RESULT: ALL PASS` or `VALIDATE_RB5 RESULT: FAIL <gates>`.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import curobo_warp_compat  # noqa: E402,F401  (must precede cuRobo collision imports)
import urdf_fk as fk  # noqa: E402

from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel  # noqa: E402
from curobo.geom.types import Cuboid, WorldConfig  # noqa: E402
from curobo.types.base import TensorDeviceType  # noqa: E402
from curobo.types.math import Pose  # noqa: E402
from curobo.types.robot import RobotConfig  # noqa: E402
from curobo.types.state import JointState  # noqa: E402
from curobo.util_file import load_yaml  # noqa: E402
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig  # noqa: E402
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig  # noqa: E402
from curobo.wrap.reacher.motion_gen import (  # noqa: E402
    MotionGen, MotionGenConfig, MotionGenPlanConfig,
)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSET_DIR = os.path.join(REPO, "asset")
ROBOT_YML = os.path.join(ASSET_DIR, "curobo_rb5", "rb5_xhand_right.yml")
URDF_PATH = os.path.join(ASSET_DIR, "curobo_rb5", "rb_xhand_right_arm.urdf")

FK_LINKS = ["link6", "right_hand_link", "right_hand_thumb_rota_tip",
            "right_hand_index_rota_tip", "right_hand_mid_tip", "right_hand_pinky_tip"]

TABLE_TOP_Z = 0.845  # in the robot base frame; the base link sits on the floor

# T_world_base: the robot base yawed -90 deg in the scene.
WORLD_BASE_QUAT_WXYZ = np.array([0.70710677, 0.0, 0.0, -0.70710677])


def load_robot_dict(lock_hand: bool = False, fk_links: "list | None" = None) -> dict:
    """Load the YAML and apply the asset-path prefixing the consumer is expected to do.

    env/base_env.py prefixes with the repo-relative "asset"; an absolute prefix is
    used here so the script works from any CWD (cuRobo's join_path keeps absolute
    paths as-is, while a relative one would be resolved against cuRobo's own
    content directory).
    """
    cfg = load_yaml(ROBOT_YML)["robot_cfg"]
    k = cfg["kinematics"]
    k["urdf_path"] = os.path.join(ASSET_DIR, k["urdf_path"])
    k["asset_root_path"] = os.path.join(ASSET_DIR, k["asset_root_path"])
    if fk_links:
        # Only ever on a plain CudaRobotModel: link_names turns every listed link
        # into an IK goal link, which breaks IKSolver and MotionGen.
        k["link_names"] = list(fk_links)
    if lock_hand:
        names = k["cspace"]["joint_names"]
        retract = k["cspace"]["retract_config"]
        k["lock_joints"] = {n: float(retract[i]) for i, n in enumerate(names)
                            if n.startswith("right_hand_")}
    return cfg


def home_config(cfg: dict) -> "tuple[list, np.ndarray]":
    c = cfg["kinematics"]["cspace"]
    return list(c["joint_names"]), np.asarray(c["retract_config"], dtype=float)


def sphere_link_index(model: CudaRobotModel) -> "dict[str, np.ndarray]":
    """collision link name -> indices into link_spheres_tensor."""
    kc = model.kinematics_config
    sphere_link = kc.link_sphere_idx_map.cpu().numpy()
    out = {}
    for name, link_idx in kc.link_name_to_idx_map.items():
        idx = np.nonzero(sphere_link == link_idx)[0]
        if len(idx):
            out[name] = idx
    return out


def home_self_collisions(model: CudaRobotModel, cfg: dict, q_home: np.ndarray,
                         tensor_args: TensorDeviceType) -> list:
    """Sphere pairs overlapping at the home pose that self_collision_ignore misses."""
    ignore = cfg["kinematics"]["self_collision_ignore"]
    ignored = set()
    for a, bs in ignore.items():
        for b in bs:
            ignored.add(tuple(sorted((a, b))))

    state = model.get_state(tensor_args.to_device(q_home).view(1, -1))
    spheres = state.link_spheres_tensor[0].cpu().numpy()
    idx = sphere_link_index(model)
    names = sorted(idx)
    bad = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if tuple(sorted((a, b))) in ignored:
                continue
            sa, sb = spheres[idx[a]], spheres[idx[b]]
            d = np.linalg.norm(sa[:, None, :3] - sb[None, :, :3], axis=-1)
            gap = float(np.min(d - sa[:, None, 3] - sb[None, :, 3]))
            if gap < 0.0:
                bad.append((a, b, gap))
    return sorted(bad, key=lambda r: r[2])


def gate_v1(tensor_args):
    print("\n=== V1  config load + kinematics ===")
    cfg = load_robot_dict()
    robot_cfg = RobotConfig.from_dict(cfg, tensor_args)
    model = CudaRobotModel(robot_cfg.kinematics)
    names, q_home = home_config(cfg)
    print("yaml link_names is null (required for IK/MotionGen):",
          load_yaml(ROBOT_YML)["robot_cfg"]["kinematics"]["link_names"] is None)
    print("kinematics.joint_names:", model.joint_names)
    print("yaml cspace.joint_names matches kinematics order:", model.joint_names == names)
    print("dof:", model.get_dof(), " collision spheres:",
          int(model.kinematics_config.total_spheres))
    ok = model.joint_names == names and model.get_dof() == 18

    bad = home_self_collisions(model, cfg, q_home, tensor_args)
    if bad:
        print("home-pose sphere overlaps not covered by self_collision_ignore:")
        for a, b, gap in bad:
            print(f"    {a:32s} {b:32s} penetration {-gap * 1000:.2f} mm")
        ok = False
    else:
        print("home-pose self-collision check: clean")
    return ok, cfg, robot_cfg, model, names, q_home


def gate_v2(tensor_args):
    print("\n=== V2  FK parity vs URDF ===")
    # A separate model: link_names is what makes cuRobo report fingertip poses, and
    # it also permutes the joint order (requesting the pinky tip before the ring tip
    # moves the pinky joints ahead of the ring joints), so this model's own
    # joint_names -- not the YAML cspace order -- drive the comparison.
    cfg = load_robot_dict(fk_links=FK_LINKS)
    model = CudaRobotModel(RobotConfig.from_dict(cfg, tensor_args).kinematics)
    names = model.joint_names
    print("fk-model joint order (permuted by link_names):", names)

    urdf = fk.load(URDF_PATH)
    # Confirm the hand-rolled FK agrees with yourdfpy's own scene-graph transform,
    # so this is a parity check against the URDF and not against itself.
    import yourdfpy
    sg = yourdfpy.URDF.load(
        URDF_PATH, load_meshes=False, build_scene_graph=True, load_collision_meshes=False,
        filename_handler=yourdfpy.filename_handler_null)
    probe = {n: 0.3 for n in names}
    sg.update_cfg(np.array([probe[n] for n in [j.name for j in sg.actuated_joints]]))
    sg_err = max(
        float(np.max(np.abs(sg.get_transform(frame_to=l, frame_from="base")
                            - fk.relative_transform(urdf, "base", l, probe))))
        for l in FK_LINKS)
    print(f"urdf_fk vs yourdfpy scene graph: max abs matrix diff {sg_err:.3e}")

    limits = model.get_joint_limits().position.cpu().numpy()
    rng = np.random.default_rng(0)
    qs = rng.uniform(limits[0], limits[1], size=(20, len(names)))
    max_pos = max_rot = 0.0
    for q in qs:
        state = model.get_state(tensor_args.to_device(q).view(1, -1))
        poses = state.link_poses
        cfgmap = dict(zip(names, q))
        for link in FK_LINKS:
            p = poses[link].position[0].cpu().numpy()
            quat = poses[link].quaternion[0].cpu().numpy()
            T = fk.relative_transform(urdf, "base", link, cfgmap)
            max_pos = max(max_pos, float(np.linalg.norm(p - T[:3, 3])))
            max_rot = max(max_rot, fk.rotation_error(fk.quat_wxyz_to_matrix(quat), T[:3, :3]))
    print(f"20 random configs x {len(FK_LINKS)} links: "
          f"max pos err {max_pos:.3e} m   max rot err {max_rot:.3e} rad")
    return sg_err < 1e-6 and max_pos < 1e-4 and max_rot < 1e-3, max_pos, max_rot


def gate_v3(tensor_args, model, names, q_home):
    print("\n=== V3  IK (hand locked at home) ===")
    cfg = load_robot_dict(lock_hand=True)
    robot_cfg = RobotConfig.from_dict(cfg, tensor_args)
    ik = IKSolver(IKSolverConfig.load_from_robot_config(
        robot_cfg, None, rotation_threshold=0.05, position_threshold=0.001,
        self_collision_check=True, self_collision_opt=True, tensor_args=tensor_args,
        use_cuda_graph=True))
    print("ik joint order:", ik.kinematics.joint_names)

    home_state = model.get_state(tensor_args.to_device(q_home).view(1, -1))
    goal = Pose(home_state.ee_position, home_state.ee_quaternion)
    res = ik.solve_single(goal)
    home_ok = bool(res.success[0].item())
    home_err = float(res.position_error[0].item()) if home_ok else float("nan")
    print(f"home EE pose: success={home_ok}  position error={home_err * 1000:.3f} mm")

    # Random reachable targets: FK of random arm configurations that are themselves
    # self-collision free and keep the hand above the table, so a solution exists.
    arm_names = ik.kinematics.joint_names
    arm_idx = [names.index(n) for n in arm_names]
    limits = model.get_joint_limits().position.cpu().numpy()
    rng = np.random.default_rng(1)
    targets, tries = [], 0
    ignore = cfg["kinematics"]["self_collision_ignore"]
    ignored = {tuple(sorted((a, b))) for a, bs in ignore.items() for b in bs}
    sph_idx = sphere_link_index(model)
    link_names = sorted(sph_idx)
    while len(targets) < 32 and tries < 4000:
        tries += 1
        q = q_home.copy()
        q[arm_idx] = rng.uniform(limits[0][arm_idx], limits[1][arm_idx])
        st = model.get_state(tensor_args.to_device(q).view(1, -1))
        if float(st.ee_position[0, 2].item()) < TABLE_TOP_Z + 0.06:
            continue
        sp = st.link_spheres_tensor[0].cpu().numpy()
        clean = True
        for i, a in enumerate(link_names):
            for b in link_names[i + 1:]:
                if tuple(sorted((a, b))) in ignored:
                    continue
                sa, sb = sp[sph_idx[a]], sp[sph_idx[b]]
                d = np.linalg.norm(sa[:, None, :3] - sb[None, :, :3], axis=-1)
                if float(np.min(d - sa[:, None, 3] - sb[None, :, 3])) < 0.0:
                    clean = False
                    break
            if not clean:
                break
        if clean:
            targets.append((st.ee_position[0].clone(), st.ee_quaternion[0].clone()))
    # Solved one at a time: the solver's CUDA graph is captured for a single-pose
    # goal by the home-pose check above, and cuRobo cannot switch goal type after
    # capture on CUDA < 12.
    n_ok, worst = 0, 0.0
    for p, qt in targets:
        r = ik.solve_single(Pose(p.view(1, -1), qt.view(1, -1)))
        if bool(r.success[0].item()):
            n_ok += 1
            worst = max(worst, float(r.position_error[0].item()))
    rate = n_ok / len(targets)
    print(f"{len(targets)} random reachable targets ({tries} samples drawn): "
          f"{n_ok} solved = {rate * 100:.1f}%  "
          f"max position error {worst * 1000:.3f} mm")
    return home_ok and home_err < 0.002 and rate >= 0.80, home_err, rate


def gate_v4(tensor_args, model, names, q_home):
    print("\n=== V4  MotionGen smoke test ===")
    cfg = load_robot_dict(lock_hand=True)
    robot_cfg = RobotConfig.from_dict(cfg, tensor_args)
    world = WorldConfig(cuboid=[Cuboid(name="table", dims=[3.0, 3.0, 0.2],
                                       pose=[0.3, -0.4, 0.745, 1.0, 0.0, 0.0, 0.0])])
    print(f"table cuboid dims [3,3,0.2] at z=0.745 -> top at z={0.745 + 0.1:.3f} "
          f"(expected {TABLE_TOP_Z})")

    # Before planning: the home configuration must not be permanently stuck inside
    # the table. cuRobo's RobotWorld reports a collision *cost*, so clear means 0.0
    # and any positive value is penetration depth; activation distance is 0 here so
    # only real overlap registers. This is what `base`/`link0` spheres used to trip.
    rw = RobotWorld(RobotWorldConfig.load_from_config(
        load_robot_dict(), world, tensor_args,
        collision_activation_distance=0.0, self_collision_activation_distance=0.0))
    d_world, d_self = rw.get_world_self_collision_distance_from_joints(
        tensor_args.to_device(q_home).view(1, -1))
    pen_world = float(d_world.max().item())
    pen_self = float(d_self.max().item())
    print(f"home q vs table: world penetration {pen_world:.6f}  "
          f"self penetration {pen_self:.6f}  (0.0 = clear)")
    no_penetration = pen_world <= 0.0 and pen_self <= 0.0
    if not no_penetration:
        print("  home configuration is already in collision -- planning cannot succeed")
    del rw
    torch.cuda.empty_cache()

    motion_gen = MotionGen(MotionGenConfig.load_from_robot_config(
        robot_cfg, world, tensor_args, interpolation_dt=0.05))
    motion_gen.warmup(warmup_js_trajopt=False)

    arm_names = motion_gen.kinematics.joint_names
    arm_idx = [names.index(n) for n in arm_names]
    start = JointState.from_position(
        tensor_args.to_device(q_home[arm_idx]).view(1, -1), joint_names=arm_names)

    home_state = model.get_state(tensor_args.to_device(q_home).view(1, -1))
    goal_pos = home_state.ee_position.clone()
    goal_pos[0, 2] += 0.10
    goal = Pose(goal_pos, home_state.ee_quaternion.clone())

    result = motion_gen.plan_single(start, goal, MotionGenPlanConfig(
        max_attempts=60, timeout=30.0, enable_graph_attempt=10))
    ok = bool(result.success.item())
    n = 0
    if ok:
        traj = result.get_interpolated_plan()
        n = int(traj.position.shape[0])
        print(f"plan found: {n} interpolated waypoints, "
              f"motion time {float(result.motion_time.item()):.3f} s, "
              f"solve time {result.solve_time:.3f} s")
    else:
        print("plan FAILED:", result.status)
    del motion_gen
    torch.cuda.empty_cache()
    return ok and no_penetration, n


def gate_v5(model, q_home, tensor_args):
    print("\n=== V5  home EE pose ===")
    st = model.get_state(tensor_args.to_device(q_home).view(1, -1))
    p = st.ee_position[0].cpu().numpy()
    q = st.ee_quaternion[0].cpu().numpy()
    print(f"right_hand_link in base frame : position {np.round(p, 6).tolist()}  "
          f"quaternion wxyz {np.round(q, 6).tolist()}")
    T_base_ee = np.eye(4)
    T_base_ee[:3, :3] = fk.quat_wxyz_to_matrix(q)
    T_base_ee[:3, 3] = p
    T_world_base = np.eye(4)
    T_world_base[:3, :3] = fk.quat_wxyz_to_matrix(WORLD_BASE_QUAT_WXYZ)
    T_world_ee = T_world_base @ T_base_ee
    wp = T_world_ee[:3, 3]
    wq = fk.matrix_to_quat_wxyz(T_world_ee)
    print(f"right_hand_link in world frame: position {np.round(wp, 6).tolist()}  "
          f"quaternion wxyz {np.round(wq, 6).tolist()}")
    print("  (T_world_base = RotZ(-90 deg), zero translation)")
    return True


def main() -> int:
    torch.manual_seed(0)
    tensor_args = TensorDeviceType()
    failed = []

    ok1, cfg, robot_cfg, model, names, q_home = gate_v1(tensor_args)
    if not ok1:
        failed.append("V1")

    ok2, _, _ = gate_v2(tensor_args)
    if not ok2:
        failed.append("V2")

    ok3, _, _ = gate_v3(tensor_args, model, names, q_home)
    if not ok3:
        failed.append("V3")

    ok4, _ = gate_v4(tensor_args, model, names, q_home)
    if not ok4:
        failed.append("V4")

    if not gate_v5(model, q_home, tensor_args):
        failed.append("V5")

    print()
    if failed:
        print("VALIDATE_RB5 RESULT: FAIL " + ",".join(failed))
        return 1
    print("VALIDATE_RB5 RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

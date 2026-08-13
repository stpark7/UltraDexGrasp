# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

UltraDexGrasp (ICRA 2026) — a **synthetic grasp-demonstration generator**, not a policy-training repo. It drives a bimanual UR5E + XHand (12-DoF) setup in SapienSim, synthesizing grasps with BODex and planning the reach/lift with cuRobo. There is no training code, no dataset writer, and no test suite here; the only artifact produced is one MP4 per episode.

## Running

This repository uses the **`ultradexgrasp` conda environment**. Activate it before
running scripts or use `conda run -n ultradexgrasp ...` for non-interactive
commands.

```bash
conda activate ultradexgrasp

# from the repo root (config is opened with a CWD-relative path)
python rollout.py --hand 0 --object_scale_list '[0.08]'
```

`rollout.sh` lists the five canonical invocations. `--hand` selects the grasp strategy:

| `--hand` | strategy | typical scale |
|---|---|---|
| 0 / 1 | left / right whole-hand grasp | 0.08 |
| 2 | bimanual grasp | 0.25 |
| 3 / 4 | left / right three-finger tripod | 0.04 |

**`--hand` must be the first CLI option.** `rollout.py:9` reads `sys.argv[2]` directly to build the `GraspSynthesizer` before click parses anything; reordering the flags silently feeds the wrong value (or crashes) at import time.

Requires a CUDA GPU, `ffmpeg` on PATH, and three deps that are **not** in `requirements.txt` — PyTorch3D, cuRobo, and [BODex_api](https://github.com/yangsizhe/BODex_api) (see README for the install order). `h5py`/`hydra-core` in `requirements.txt` are unused leftovers.

## Pipeline

Per episode, `rollout_for_an_object` (`rollout.py:37`) runs:

1. **Place** — `BaseEnv.reset(episode_idx)` drops the object at grid cell `episode_idx` of the x/y meshgrid built from `xy_step_str` (default `[10, 15]` → 150 episodes), with a randomized orientation. Retries until the object settles inside the boundary.
2. **Synthesize** — `GraspSynthesizer.synthesize_grasp` (`util/bodex_util.py`) returns `num_grasp` (100, hard-coded at `rollout.py:10`) candidates shaped `(N, hands, 3, 7+dof)`, where the 3 key frames are **pregrasp / grasp / squeeze** (squeeze is extrapolated past the grasp by `squeeze_scale`).
3. **Filter** — pregrasp IK → pregrasp collision (`RobotWorld.get_world_self_collision_distance_from_joints`) → grasp IK. Any stage emptying the candidate set aborts the episode. Survivors are ranked by `sort_grasp_for_single_hand` / `sort_grasp_for_dual_hand` (pose distance from the current EE; the bimanual version also penalizes x/z asymmetry between the two hands) and the best one wins.
4. **Plan + execute** — four stages, replanned one at a time inside the same `while` loop: `0` init→pregrasp, `1` pregrasp→grasp, `2` grasp→squeeze, `3` squeeze→lift (+15 cm, with `PoseCostMetric(hold_partial_pose=True)` freeing only yaw). Each cuRobo plan is resampled to a fixed `traj_length` per stage, then trailing near-stationary waypoints are collapsed ("remove the pause"). Hand joints are interpolated linearly toward the stage's key qpos, independent of the arm trajectory.
5. **Record** — frames from camera `Primary_0` are muxed to `demo_{episode_idx}_{success}.mp4` in the CWD (`*.mp4` is gitignored). `success` = object COM rose >0.1 m.

Episodes are also discarded mid-flight when the object moves before stage 2 (`check_object_moved`) or the EE drifts backward/upward ("redundant motion"). A discarded episode leaves no file, so the MP4 count is well below the grid size.

## Things that will bite you

**Import order in `rollout.py` is load-bearing.** BODex is imported and a throwaway `synthesize_grasp` runs at module top level, *before* torch/cuRobo/Sapien are imported. Moving `from env.base_env import BaseEnv` (or the cuRobo imports) above that block breaks initialization.

**Three different hand-joint orderings exist and are mapped by index arrays, never by name at call sites:**
- *BODex order* → *Sapien order*: `GraspSynthesizer.bodex_2_sim_q_idx`
- *XHand default order* → *Sapien order*: `BaseEnv.{LEFT,RIGHT}_HAND_DEFAULT_2_SIM_INDEX` (only used to permute the home pose)
- *Sapien order* → *cuRobo RobotWorld order*: `BaseEnv.{LEFT,RIGHT}_HAND_SIM_2_ROBOT_WORLD_INDEX`

Sapien order is whatever the URDF loader reports, so editing a URDF's joint order silently rewires all three. For bimanual XHand, BODex packs **right hand first** in its solution vector (`bodex_util.py:135`).

**Robot base placement is encoded as six locked virtual joints**, not as a root transform. The cuRobo URDFs start at `base_link_for_offset` with `pos_{x,y,z}_joint` / `rot_{x,y,z}_joint`; every solver's kinematics config is rebuilt from the Sapien root pose via `RobotConfig.from_dict(...)` + `update_kinematics_config(...)` at reset. Moving a robot means updating `robot_{left,right}_transformation` in `BaseEnv.init_robot` **and** re-locking those joints on the IK solver, motion gen, and `RobotWorld` — `rollout.py` does this in several places and they must stay in sync.

**Each arm has three distinct cuRobo configs** (`env/config/env.yaml`), and they are not interchangeable:
- `curobo_ik_solver_config_path` (`ur5e_with_base_*.yaml`) — arm only, no hand links. Used for IK and for the FK `CudaRobotModel`.
- `curobo_motion_gen_config_path` (`ur5e_with_xhand_*.yaml`) — arm DoF with the hand **locked at the current stage's key qpos**, so hand geometry participates in collision checking. Re-locked at the start of every episode's stage 0.
- `robot_world_config_path` (`*_without_lock.yaml`) — full 18 DoF, used for collision distance queries and EE FK in `BaseEnv.get_obs`.

Two `MotionGen` instances per arm: `motion_gen_common` (world-aware) and `motion_gen_lift` (no world model — the lift stage deliberately ignores the table/object).

**Object assets need a fixed layout.** `object_mesh_path` must contain `mesh/simplified.obj`, `urdf/coacd.urdf`, and `info/simplified.json` (`gravity_center`, `obb`) — BODex's output format. The mesh must be watertight or `init_object` raises; mass is `min(0.1, volume * 100)`.

**Observations are expensive.** `obs_type: ['rgb', 'point_cloud']` makes every `get_obs()` render both cameras, build synthetic robot point clouds from a second headless Sapien scene per arm (`env/util/synthetic_pc_util.py`, 8 ray-traced cameras each), and run farthest-point sampling to 2400 points — and `rollout.py` only consumes `color_image`. Dropping `point_cloud` from `env.yaml` is the single biggest speedup when iterating.

## Config knobs

`env/config/env.yaml` holds the object path, the `xy_step_str` episode grid, and per-arm robot/URDF paths. Grasp-strategy specifics (contact model, seeds, three-finger vs whole-hand) live in the **BODex_api install**, not here — `manip/sim_xhand_sim2real/fc_{left,right,dual,left_three_finger,right_three_finger}.yml`, selected in `GraspSynthesizer.__init__`.

`pregrasp_distance` (0.1 m) and the hand-frame approach direction used to back the pregrasp off the object are hard-coded near the top of `rollout.py` and in the `hand == 0/1` branch; the current values are tuned for XHand (the commented-out ones are the older LEAP values).

## `docs/`

Untracked working notes for a *different* project (AutoDex, Korean-language requirements and pipeline status). They describe a separate codebase and do not document anything in this repo — don't treat them as a spec for this code.

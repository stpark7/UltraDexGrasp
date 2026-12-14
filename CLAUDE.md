# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

**Isaac pick-and-place** (`driver.py`, `isaacexec/`, `planner/`, `tools/`, `config/pickplace.yaml`).
   Isaac Sim 6.0.1 + SNU's RB5 + XHand dual-arm USD, **right arm only**, 8-stage pick-and-place.
   BODex synthesizes grasps, cuRobo plans, PhysX executes at `sim.control_hz` (default 30 Hz; legacy runs 20 Hz), and each successful grasp is
   written as one demo (`episode.npz`, `meta.json`, RGB videos) under `datasets/raw/<run>/`.

Keep the Korean storage guide in `README.md` in sync with `isaacexec/episode.py::SPEC`,
which is emitted per run as `schema.json`.

## Conda environments

The workers run in two Conda environments with different Python and PyTorch versions.
Always run from the repo root.

| env | contains | used by |
|---|---|---|
| `isaac601` | py3.12 + Isaac Sim 6.0.1 | `isaacexec.*`, `tools.replay_episode` (sim replay) |
| `bodex` | py3.10 + BODex + cuRobo + torch/scipy | `planner.*`, `tests/`, `tools.import_object`, `--check-only` replay |

`driver.py` itself is stdlib-only and runs under any interpreter (it shells out to `conda run -n bodex`
if `yaml` is missing). Anaconda base `python3` has yaml but **no numpy**; `/usr/bin/python3` has both,
which is why the repo docs invoke the driver and `--check-only` replay with it. Anything importing
numpy under base python needs `/usr/bin/python3` or `conda run -n bodex ...`.

`third_party/` (cuRobo, BODex_api, pytorch3d) is gitignored, installed editable into `bodex`, and
**locally patched** — e.g. `curobo/geom/sdf/world_mesh.py` calls `wp.device_from_torch` directly
because warp 1.15 dropped `wp.torch`. The planner also shims that same call at runtime
(`_shim_warp_torch`), so the two overlap; reinstalling or re-cloning third_party loses the patch but
not the shim.

## Commands

```bash
# --- generate data (spawns both workers itself) ---
/usr/bin/python3 driver.py --objects ycb_mug --seed 11 --run-name mug_demo

# --- pre-flight gates (verdict is the RESULT line; kit swallows exit codes) ---
conda run -n isaac601 python -m isaacexec.bringup_check          # BRINGUP RESULT: ALL PASS
conda run -n bodex python planner/tools/validate_rb5_curobo.py   # VALIDATE_RB5 RESULT: ALL PASS
conda run -n bodex python -m planner.tools.smoke_planner         # SMOKE_PLANNER RESULT: PASS

# --- validate recorded data ---
conda run -n bodex python -m tools.replay_episode datasets/raw/<run> --check-only
conda run -n isaac601 python -m tools.replay_episode datasets/raw/<run>/<obj>/ep00/g00 --video
                                                                 # REPLAY RESULT: PASS k/n

# --- add a custom object mesh ---
conda run -n bodex python -m tools.import_object <mesh> --code <code>
conda run -n bodex python -m tools.import_object --verify asset/object_mesh/custom/<code>
```

### Tests

Pure-unit (no GPU, no Isaac), run in `bodex`:

```bash
conda run -n bodex python -m unittest discover -s tests
conda run -n bodex python -m unittest tests.test_collision_policy  # one module
conda run -n bodex python -m unittest tests.test_pickplace_stage_policy.PickPlaceStagePolicyTest.test_close_uses_table_world_and_audits_actual_hand_motion
RUN_CUROBO_GPU_REGRESSION=1 conda run -n bodex python -m unittest tests.test_recorded_bowl_collision_gpu
```

`pytest` is **not installed** in `bodex`, and bare `pytest` at the repo root collects
`third_party/curobo/tests` — use `unittest` with `-s tests` as above. The GPU regression test is
env-gated and needs a recorded episode at `outputs/pickplace/batch1_20260828/core_bowl_…/ep00/g00`,
which is **not present on this machine** (`outputs/` is gitignored); it skips by default.

## Isaac pipeline architecture

Two long-lived worker processes, one per conda env, talking to `driver.py` through **JSON files** in
a temporary `{work_dir}/.rpc-*/` directory (`{exec,plan}_cmd_NNNN.json` → `{exec,plan}_res_NNNN.json`, written atomically via
`os.replace`). Each worker polls, dispatches on `op`, and never exits on error — failures come back
as `{ok: false, reason}`. A worker signals startup by touching `{exec,plan}_ready.json`.

```
driver.py                       any python; owns the episode loop, foldering, summary.json
 ├─ isaacexec/worker.py          [isaac601]  ops: robot_cfg | reset | execute | shutdown
 │    PickPlaceEnv (scene, PhysX, cameras, sensors) + episode.execute_plan/judge
 └─ planner/worker.py            [bodex]     ops: plan | shutdown
      PickPlacePlanner: BODex synth → IK/collision filter → diversity select → 8-stage cuRobo plan
```

**One scene yields many demos.** Per episode (= one object drop), the planner returns up to
`planner.num_plans` (default 30) different grasps. The driver executes all of them, resetting the object to
the planned pose before each (including `k=0`, which is what makes replay bit-reproducible).
`run.successes_per_object` counts successful **grasps**, not episodes.

**Collection output** is split between the dataset and worker logs.

- `datasets/raw/<run>/` holds successful demos under `<obj>/epNN/gKK/`. Each demo has
  `episode.npz` (including `camera_depth_<cam>`), `meta.json` (including `subtasks`), and one
  `<cam>.mp4` per RGB camera. Shared files include `config.yaml`, `provenance.json`, `robot_cfg.json`,
  `schema.json`, `episodes.csv`, and `assets/`.
- `outputs/pickplace/<run>/` keeps `summary.json` and two worker logs by default. Failed attempts
  are summarized without recordings. Plans and RPC messages are temporary. Only an explicit
  `run.archive_bodex_candidates` request retains candidate archives under `meta/`.

Stages, success criteria, per-stage collision worlds, and measured batch results are tabulated in
`ISAAC_PICKPLACE.md`; don't restate them here, read that file.

## Landmines

**Joint orders are remapped by index arrays, never by name at call sites.** Canonical order is
`[arm 6, hand 12]` where hand = XHAND *default* order (`isaacexec/robot_const.py`, the single rad
source — USD authored values are degrees). PhysX reports a BFS order, so `build_canonical_index()`
maps by name and raises on any mismatch. `GraspSynthesizer` returns the native BODex right XHand
order, which matches XHAND default. Plan NPZs ship the joint-name arrays.

**Frames.** BODex emits the world pose of its XHand hand root (`base`). The SNU `right_hand_link`
(cuRobo `ee_link`) is `T_world_bodexbase @ X` with constant `X` from
`asset/curobo_rb5/bodex_wrist_offset.json`. cuRobo works in the robot base frame, so the planner
converts goals and collision geometry with `inv(T_world_base)`. Table top is `z = 0.845` and
quaternions use **wxyz** order.

**BODex must be constructed and warmed up before cuRobo is imported.**
`PickPlacePlanner.__init__` performs this warmup.
`_shim_warp_torch()` patches `wp.torch.device_from_torch`
because warp 1.15 dropped that submodule (see the third_party note above).

`GraspSynthesizer` loads `manip/sim_xhand_sim2real/fc_right.yml` from BODex_api. Its object
assets use a watertight `mesh/simplified.obj`, `urdf/coacd.urdf`, and `info/simplified.json`.

**Two frame-alignment conventions exist in recorded data.** Since 2026-09-16 `execute_plan` captures
*before* stepping, so `state[i]`/images are the observation taken just **before** `action[i]` — `(state[i],
action[i])` is the BC pair with no shift, and `T` = plan steps + hold + 1 terminal observation row (whose
`action` repeats the previous one). Runs recorded earlier have the opposite convention and no
`frame_convention` key; `episode.npz`, `schema.json` and `replay_episode` (`compare_offset`) carry/detect it,
and old runs verified bit-exact at offset 1. No converter was written — the split is by run.

**PhysX reports linear velocity at the COM, pose at the body origin.** `omni.physics.tensors`
(`RigidBodyView.get_velocities`, `ArticulationView.get_link_velocities`) documents this explicitly, so a
raw `get_linear_velocity()` never matches `d(pose)/dt` while the body rotates (measured: wrist 0.19 m/s,
grasped object 0.09 m/s median). Since 2026-09-16 `get_state` converts all three linear velocities back to
the pose's own point via `episode.lin_vel_at_origin` and records `vel_reference='link_origin'`; the COM
offsets go to `robot_cfg.right_arm.{body_coms_local,vel_frame}` and `meta.object_physics.com_mesh_origin`
so the COM value stays recoverable. Runs without the key are COM-referenced **and unrecoverable** (no COM
recorded). `replay_episode --check-only` audits it through the wrist/tcp rigid-body identity
(`v_a - v_b = ω × (p_a - p_b)`, exact only at link origins) and prints `vel_ref_offset_err_mm` — ~22 mm on
old runs, ~0.05 mm on new ones. Angular velocity is reference-point independent and unchanged.
Separately, recorded velocity is PhysX's *instantaneous* post-substep value, not the 20 Hz average, and the
gap is large: in joint space (no reference-point ambiguity) `|arm_qd - Δarm_q/Δt|` is ~40 % on fast segments.
Fixing the reference point does not make velocity equal `d(pose)/dt`; consumers who need the real-robot-like
signal difference `state`/`*_pose` themselves. Do not record the difference — it is derivable.

**Isaac specifics.** `isaacexec/sim_app.py::launch_app()` must run before any `omni.*`/`isaacsim.*`/
`pxr` import (it preloads the env's libstdc++ and shields `-h/--help` from kit). Kit swallows stdout
and exit codes — every gate/tool decides by printing a final `... RESULT:` line, so parse that, not
the return code. A freshly authored rigid body ignores pose writes until one physics step has
committed; objects are authored once per (object, scale) and reset pose-only afterwards.

**Collision policy is encoded in tests.** Which world each stage plans against (object+table vs.
table-only), the 1 mm activation distance for close/lift/lower/retreat, and the post-plan audit that
re-densifies the arm+hand path to 0.02 rad and re-checks it (`planner/collision_policy.py`,
`_audit_stage_path`) are asserted stage-by-stage in `tests/test_pickplace_stage_policy.py`. Changing a
stage's world or margin means updating those tests deliberately. No stage retries in an empty world.

**`fingertip_force` changed meaning on 2026-09-17, and the tactile array is synthetic.** PhysX's contact
report/tensor net force is normal-only and its friction anchors read ≈0 for the SDF finger pads (2026-09-15 spike:
friction/normal 1.6e-4, object force balance short by 7–37 N), so `fingertip_force` is now derived from each
distal link's (`*_link2`) incoming-joint reaction minus the subtree weight — `isaacexec/tactile_model.py::action_wrench`,
same validated path as `wrist_wrench`. It is expressed in the **link2 frame** with **finger→environment** sign
(`fingertip_force_source: 'joint_reaction'`, `tactile_sign`), and the old world-frame normal-only PhysX value is
kept as `fingertip_physx_normal_force`. Old runs lack these keys and their `fingertip_force` is the PhysX value.
The 120-taxel `tactile_force` is the resultant distributed over `asset/tactile/taxels_right.npz` by penetration
geometry (Winkler with relative gap; CoP-kernel fallback) — it always sums to `fingertip_force` exactly, but taxel
shape and stiffness are model assumptions. The tactile code reads the simulation state. The layout file lists fingers
as `[index mid ring pinky thumb]`; `TaxelLayout.load` reorders to `FINGER_NAMES` — never index it raw.

**Gravity is on for the right arm** (`sim.gravity`) so wrist/tcp wrenches read real self-weight
(≈10.93 N at rest). Position PD alone sags ~1 mm, so PhysX generalized gravity force is re-applied as
`set_joint_efforts` **every physics substep** (it is actuation force: not clipped by drive `maxForce`,
and cleared by `world.stop()`). Old runs recorded with `disable_robot_gravity` replay unchanged via
`resolve_gravity_cfg` back-compat. Drive `maxForce` comes from the USD, **not** from URDF `effort`
(the URDF's arm 10 N·m is a physically impossible placeholder).

**Yield beats audit strictness.** Demo yield is the metric the user optimizes, not audit purity: in
2026-08 a 55-commit audit/refactor series that zeroed the yield for objects lying on their side was
discarded wholesale rather than fixed. Before proposing any change to a filter, threshold, or
collision policy, (1) replay the `batch2_top10` corpus to measure the new rejection rate against its
352-plans/480-attempts baseline, and (2) run a one-object sanity generation (include a lying 0.08
`core_can`) for end-to-end yield. Report yield per small step instead of stacking a large refactor.
Neither corpus lives in this tree (`outputs/` is gitignored) — ask where it is before assuming. As of 2026-09-19
`batch2_top10` is gone from this machine entirely (last seen 08-30), and its 352/480 predates the 09-01 collision policy
anyway; the substitute used for the squeeze-limit/close-lock change is a paired re-plan of stored scenes on identical BODex
candidates (`outputs/pickplace/fix_yield_check_20260919/replan_pairs.py` + `exec_pairs.py`).

**Large inputs and all outputs are gitignored**: `asset/` (the RB5+XHand scene USD, the 2397-object
DGN_2k mesh corpus, `asset/object_mesh/custom/`), `third_party/`, `outputs/`, `datasets/raw/`, `*.mp4`.
Git history says nothing about them; check the filesystem before assuming an asset or a past run exists.

`TEAM_HANDOFF.md` lists the exact local assets needed for collection and shows how to register a custom mesh.

## Config

`config/pickplace.yaml` is read by all three processes and copied into every run's dataset folder.
Choose the object with `--objects` and use a distinct run name for each collection.
Set fixed scale, mass, and collision approximation per object in `objects`.
Tune the plan count and grasp selection in `planner`, the head camera in `record`,
and the scene and demo limits in `run`. The tactile model parameters default to the values in
`isaacexec/tactile_model.py`.

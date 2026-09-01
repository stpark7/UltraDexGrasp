# RB5+XHand Collision-Sphere Videos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a successful pick-and-place replay video and a static 360-degree orbit video that show the Isaac RB5+XHand mesh beside its exact 86-sphere cuRobo collision model.

**Architecture:** A pure NumPy module owns joint ordering, validation, display transforms, and camera math. A `bodex`-environment exporter evaluates cuRobo FK into an intermediate NPZ; an `isaac601`-environment renderer consumes that NPZ, replays the existing USD robot and object, and streams labeled RGB frames to ffmpeg.

**Tech Stack:** Python 3, NumPy, `unittest`, cuRobo 0.7.8, Isaac Sim 6.0.1/USD, ffmpeg/ffprobe.

## Global Constraints

- Write both requested files under `outputs/visualization/` at 1280x720.
- Pick-and-place source is `outputs/pickplace/batch2_rec_20260830/sem_SodaCan_744a65dd5c5fec90289ae987a66e0b37/ep00/g00/trace.npz` and has 228 frames at 20 FPS.
- Orbit output is approximately eight seconds at 30 FPS and uses the robot YAML `retract_config`.
- Every rendered collision frame has exactly 86 finite spheres with positive radii.
- The sphere copy receives a display-only world translation after cuRobo FK; FK inputs and results remain in the right robot base frame.
- Do not modify robot spheres, planning, physics, or recorded demonstrations.

---

### Task 1: Pure visualization geometry and validation

**Files:**
- Create: `tools/collision_sphere_viz_common.py`
- Create: `tests/__init__.py`
- Create: `tests/test_collision_sphere_viz_common.py`

**Interfaces:**
- Produces: `assemble_joint_frames(arm_q, hand_q, arm_names, hand_names, target_names) -> np.ndarray`
- Produces: `validate_sphere_frames(spheres, expected_count=86) -> None`
- Produces: `transform_sphere_centers(spheres, T_world_base, display_offset_xyz) -> np.ndarray`
- Produces: `orbit_camera_poses(frame_count, center_xyz, radius, height) -> tuple[np.ndarray, np.ndarray]`

- [ ] **Step 1: Write failing tests for joint ordering and validation**

```python
class CommonTest(unittest.TestCase):
    def test_assemble_joint_frames_uses_names(self):
        out = assemble_joint_frames(
            np.array([[1., 2.]]), np.array([[3., 4.]]),
            ["a1", "a0"], ["h1", "h0"], ["a0", "a1", "h0", "h1"])
        np.testing.assert_allclose(out, [[2., 1., 4., 3.]])

    def test_validate_sphere_frames_requires_86_positive_spheres(self):
        good = np.ones((2, 86, 4), dtype=np.float32)
        validate_sphere_frames(good)
        with self.assertRaisesRegex(ValueError, "expected 86"):
            validate_sphere_frames(good[:, :-1])
        good[0, 0, 3] = 0.0
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_sphere_frames(good)
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `conda run -n bodex python -m unittest tests.test_collision_sphere_viz_common -v`

Expected: import failure for `tools.collision_sphere_viz_common`.

- [ ] **Step 3: Implement the name-based assembly and sphere validation**

```python
def assemble_joint_frames(arm_q, hand_q, arm_names, hand_names, target_names):
    source = list(arm_names) + list(hand_names)
    if len(source) != len(set(source)) or set(source) != set(target_names):
        raise ValueError(f"joint name mismatch: source={source}, target={list(target_names)}")
    q = np.concatenate([np.asarray(arm_q), np.asarray(hand_q)], axis=-1)
    return q[:, [source.index(name) for name in target_names]]


def validate_sphere_frames(spheres, expected_count=86):
    value = np.asarray(spheres)
    if value.ndim != 3 or value.shape[1:] != (expected_count, 4):
        raise ValueError(f"expected 86 spheres per frame, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("sphere data contains non-finite values")
    if np.any(value[..., 3] <= 0):
        raise ValueError("sphere radii must be positive")
```

- [ ] **Step 4: Add failing tests for world transforms and orbit closure**

```python
def test_transform_applies_base_then_display_offset(self):
    spheres = np.array([[[1., 0., 0., .2]]])
    T = np.eye(4); T[:3, 3] = [0., 2., 3.]
    out = transform_sphere_centers(spheres, T, [10., 0., 0.])
    np.testing.assert_allclose(out[0, 0], [11., 2., 3., .2])

def test_orbit_is_closed_and_looks_at_center(self):
    pos, quat = orbit_camera_poses(241, [0.55, 0., 0.9], 2.4, 1.4)
    np.testing.assert_allclose(pos[0], pos[-1], atol=1e-6)
    self.assertEqual(quat.shape, (241, 4))
    np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1., atol=1e-6)
```

- [ ] **Step 5: Implement homogeneous sphere transforms and look-at camera poses**

Use one homogeneous matrix multiplication for all centers. Build the camera forward
axis from `center - position`, construct an orthonormal rotation with world `+Z` as
the preferred up vector, and return normalized `wxyz` quaternions. Generate orbit
angles with `np.linspace(0, 2*np.pi, frame_count, endpoint=True)`.

- [ ] **Step 6: Run all common tests and commit**

Run: `conda run -n bodex python -m unittest tests.test_collision_sphere_viz_common -v`

Expected: all tests pass.

Commit: `git commit -m "feat: add collision sphere visualization geometry" -- tools/collision_sphere_viz_common.py tests/__init__.py tests/test_collision_sphere_viz_common.py`

### Task 2: Export exact cuRobo sphere frames

**Files:**
- Create: `planner/tools/export_rb5_collision_spheres.py`
- Modify: `tests/test_collision_sphere_viz_common.py`

**Interfaces:**
- Consumes: Task 1 common functions.
- Produces CLI: `python planner/tools/export_rb5_collision_spheres.py --mode {pickplace,orbit} --output PATH [--trace PATH]`
- Produces NPZ keys: `q`, `spheres_base`, `stage_ids`, `stage_names`, `object_pose`, `source_indices`, `fps`.

- [ ] **Step 1: Add failing tests for trace payload construction**

```python
def test_build_pickplace_payload_preserves_measured_frames(self):
    trace = {"arm_q": np.zeros((3, 6)), "hand_q": np.ones((3, 12)),
             "arm_joint_names": np.array(RB5_ARM_JOINT_ORDER),
             "hand_joint_names": np.array(XHAND_RIGHT_DEFAULT_JOINT_ORDER),
             "stage_ids": np.array([0, 1, 8]), "object_pose": np.ones((3, 7)),
             "stage_names": np.array(STAGE_NAMES), "control_hz": np.array(20.)}
    payload = build_pickplace_payload(trace, RB5_ARM_JOINT_ORDER + XHAND_RIGHT_DEFAULT_JOINT_ORDER)
    self.assertEqual(payload["q"].shape, (3, 18))
    np.testing.assert_array_equal(payload["source_indices"], [0, 1, 2])
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `conda run -n bodex python -m unittest tests.test_collision_sphere_viz_common.CommonTest.test_build_pickplace_payload_preserves_measured_frames -v`

Expected: import failure for `build_pickplace_payload`.

- [ ] **Step 3: Implement exporter loading and FK**

Load `asset/curobo_rb5/rb5_xhand_right.yml`, prefix `urdf_path` and
`asset_root_path` with the repository `asset/` directory, and build
`CudaRobotModel(RobotConfig.from_dict(cfg, tensor_args).kinematics)`. Evaluate in
batches under `torch.no_grad()`:

```python
state = model.get_state(tensor_args.to_device(q_batch).contiguous())
sphere_chunks.append(state.link_spheres_tensor.detach().cpu().numpy())
spheres = np.concatenate(sphere_chunks, axis=0).astype(np.float32)
validate_sphere_frames(spheres)
```

For orbit mode, read the YAML `cspace.joint_names` and `retract_config`, repeat that
one frame 241 times, and store FPS `30.0`. For pickplace mode, preserve all 228
measured trace frames and store the trace control rate `20.0`.

- [ ] **Step 4: Run unit tests and both exporter modes**

```bash
conda run -n bodex python -m unittest tests.test_collision_sphere_viz_common -v
conda run -n bodex python planner/tools/export_rb5_collision_spheres.py --mode pickplace --trace outputs/pickplace/batch2_rec_20260830/sem_SodaCan_744a65dd5c5fec90289ae987a66e0b37/ep00/g00/trace.npz --output outputs/visualization/pickplace_spheres.npz
conda run -n bodex python planner/tools/export_rb5_collision_spheres.py --mode orbit --output outputs/visualization/orbit_spheres.npz
```

Expected: `228 x 86 x 4` and `241 x 86 x 4` validated sphere arrays.

- [ ] **Step 5: Commit the exporter**

Commit: `git commit -m "feat: export RB5 cuRobo sphere trajectories" -- planner/tools/export_rb5_collision_spheres.py tests/test_collision_sphere_viz_common.py`

### Task 3: Render mesh and sphere copies in Isaac

**Files:**
- Create: `isaacexec/render_rb5_collision_spheres.py`

**Interfaces:**
- Consumes: Task 2 NPZ and, for pickplace, the selected episode `meta.json`.
- Produces CLI: `python -m isaacexec.render_rb5_collision_spheres --mode {pickplace,orbit} --sphere-data PATH --output PATH [--episode-dir PATH] [--max-frames N]`

- [ ] **Step 1: Implement CLI validation before launching Isaac**

Parse arguments before calling `launch_app()`. Reject missing sphere data, missing
episode metadata in pickplace mode, mismatched frame counts, and any non-86 sphere
array. `--max-frames 3` limits rendering only and is the smoke-test seam.

- [ ] **Step 2: Launch the existing scene and prepare the comparison layout**

After `launch_app()`, construct `PickPlaceEnv` from `config/pickplace.yaml`, hide
`/World/left_arm`, and retain `/World/right_arm` as the mesh copy. Define 86
`UsdGeom.Sphere` prims below `/World/CuroboSphereRobot`; bind a bright green opaque
material once and set each prim radius from the first NPZ frame.

Use the measured `env.robot_right_transformation` for the mesh base. Transform the
base-frame sphere centers with that rotation and a display translation of
`[1.1, 0.0, 0.0]`, placing the sphere copy in the hidden left-arm slot.

- [ ] **Step 3: Replay mesh, object, spheres, camera, and labels per frame**

For each source frame, map canonical right-arm joints through
`env.RIGHT_CANONICAL_FROM_PHYSX`, call `set_joint_positions`, and set the recorded
object pose in pickplace mode. Update all sphere translations. Use a fixed overview
camera for pickplace and Task 1 orbit poses for orbit mode. Render, obtain the
1280x720 RGB image, and add these labels before encoding:

```text
Robot mesh                         cuRobo collision spheres (86)
Stage: <recorded stage name>       base/link0 intentionally excluded
```

- [ ] **Step 4: Stream frames to ffmpeg and validate termination**

Use the same raw RGB24/H.264 command shape as `isaacexec.episode.save_video`, but
stream each frame immediately instead of buffering all frames. Write to a temporary
`*.partial.mp4`, require ffmpeg return code zero, then `os.replace` it with the
requested output. Remove only that partial file on failure.

- [ ] **Step 5: Run three-frame smoke renders**

```bash
conda run -n isaac601 python -m isaacexec.render_rb5_collision_spheres --mode pickplace --sphere-data outputs/visualization/pickplace_spheres.npz --episode-dir outputs/pickplace/batch2_rec_20260830/sem_SodaCan_744a65dd5c5fec90289ae987a66e0b37/ep00/g00 --output outputs/visualization/pickplace_smoke.mp4 --max-frames 3
conda run -n isaac601 python -m isaacexec.render_rb5_collision_spheres --mode orbit --sphere-data outputs/visualization/orbit_spheres.npz --output outputs/visualization/orbit_smoke.mp4 --max-frames 3
```

Expected: both commands print `RENDER RESULT: PASS`, and ffprobe reports 3 frames at
1280x720.

- [ ] **Step 6: Inspect smoke frames and commit**

Extract the first frame with ffmpeg, inspect it for both full models and readable
labels, then commit:

`git commit -m "feat: render RB5 mesh and collision sphere videos" -- isaacexec/render_rb5_collision_spheres.py`

### Task 4: Produce and verify both requested MP4 files

**Files:**
- Create output: `outputs/visualization/rb5_xhand_pickplace_spheres.mp4`
- Create output: `outputs/visualization/rb5_xhand_home_orbit_spheres.mp4`

**Interfaces:**
- Consumes: Task 2 intermediate NPZ files and Task 3 renderer.
- Produces: the two user-facing MP4 artifacts.

- [ ] **Step 1: Render both complete videos**

```bash
conda run -n isaac601 python -m isaacexec.render_rb5_collision_spheres --mode pickplace --sphere-data outputs/visualization/pickplace_spheres.npz --episode-dir outputs/pickplace/batch2_rec_20260830/sem_SodaCan_744a65dd5c5fec90289ae987a66e0b37/ep00/g00 --output outputs/visualization/rb5_xhand_pickplace_spheres.mp4
conda run -n isaac601 python -m isaacexec.render_rb5_collision_spheres --mode orbit --sphere-data outputs/visualization/orbit_spheres.npz --output outputs/visualization/rb5_xhand_home_orbit_spheres.mp4
```

- [ ] **Step 2: Verify codec, dimensions, FPS, frame count, and duration**

Run `ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration -of json <file>` for each file.

Expected pickplace: H.264, 1280x720, 20/1 FPS, 228 frames, about 11.4 seconds.

Expected orbit: H.264, 1280x720, 30/1 FPS, 241 frames, about 8.03 seconds.

- [ ] **Step 3: Inspect representative frames**

Extract first/middle/final PNGs from both videos. Verify full-body framing, matching
mesh/sphere pose, green spheres, correct stage label transitions, and a closed orbit.
If framing alone needs adjustment, change only camera constants and repeat Task 3's
smoke render before rerendering the complete files.

- [ ] **Step 4: Run final regression verification**

Run: `conda run -n bodex python -m unittest tests.test_collision_sphere_viz_common -v`

Run: `git diff --check`

Expected: tests pass and no whitespace errors are reported.

# RB5+XHand collision-sphere visualization videos

## Goal

Create two MP4 files that make the cuRobo collision representation of the current
RB5-850E + right XHand easy to understand. Each video shows the real Isaac USD
mesh beside the 86 collision spheres computed from the same joint configuration.

## Outputs

Both files are written under `outputs/visualization/`:

- `rb5_xhand_pickplace_spheres.mp4`: replay of an existing successful
  pick-and-place trace at 1280x720 and 20 FPS.
- `rb5_xhand_home_orbit_spheres.mp4`: the configured retract pose held fixed while
  the camera makes one full orbit, at 1280x720 and 30 FPS for about eight seconds.

The videos label the USD model as `Robot mesh` and the collision model as
`cuRobo collision spheres (86)`. The orbit video also notes that the static
`base` and `link0` links are intentionally excluded from the collision-sphere
model.

## Rendering design

Use a single Isaac scene for both representations so lighting, projection, timing,
and camera motion are identical. The right-arm USD robot is the mesh reference.
The sphere copy is placed beside it using a fixed display-only translation; the
sphere centers are otherwise the exact cuRobo FK result for the displayed joint
state. The display offset must never be applied while computing FK.

For the trajectory video, use the verified successful soda-can episode at
`outputs/pickplace/batch2_rec_20260830/sem_SodaCan_744a65dd5c5fec90289ae987a66e0b37/ep00/g00/`.
Its `trace.npz` contains 228 frames at 20 Hz and its `meta.json` records
`success: true`. Replay the recorded robot and object state without advancing task
physics. Display the stage name derived from the recorded stage identifiers:
approach, close/grasp, squeeze, lift, transport, lower/place, release, and retreat.

For the orbit video, use the 18-DoF `retract_config` from
`asset/curobo_rb5/rb5_xhand_right.yml`. Both representations remain static while
the camera follows a smooth 360-degree path aimed at the shared visual center.

## Data flow

The two required environments remain separated:

1. A preprocessing command in the `bodex` environment loads the repository robot
   YAML, combines each frame's six arm and twelve hand joints by joint name, and
   uses `CudaRobotModel` to generate an `(F, 86, 4)` array of sphere centers and
   radii. It writes a temporary visualization NPZ under the output directory.
2. A rendering command in the `isaac601` environment loads the existing robot USD,
   applies the same joint frames to the mesh robot, creates 86 green sphere prims,
   updates their transforms per frame, renders RGB frames, and encodes them with
   ffmpeg.

The renderer accepts explicit input and output paths so the same workflow can be
reused with another successful episode later.

## Error handling

Preprocessing fails with a clear message if joint names cannot be mapped, a frame
does not contain 18 joint values, the robot config does not produce exactly 86
spheres, or any sphere value is non-finite. Rendering fails if the USD or trace is
missing, frame counts differ, an RGB frame has the wrong resolution, or ffmpeg
returns a nonzero exit code. Partial MP4 files are not reported as successful.

## Verification

Automated tests cover joint-name assembly, the display-only offset, frame sampling,
camera orbit closure, and the invariant that every generated frame has 86 spheres
with positive radii. A short three-frame render serves as the Isaac smoke test.

Final verification uses `ffprobe` to confirm both outputs are H.264 MP4 files with
the specified resolution and frame rate. Representative first, middle, and final
frames are inspected to confirm mesh/sphere pose agreement, readable labels, and
the expected camera motion.

## Scope

This work creates visualization tooling and the two requested videos. It does not
change robot collision spheres, planning behavior, Isaac physics, or recorded
demonstration data. Overlay rendering and arbitrary trajectory selection remain
possible future extensions but are not part of these outputs.

# Stage 4–7 Collision Policy Design

## Goal

Remove the unconditional empty-world policy from lower and retreat, and audit the actual 18-DoF trajectories of transport, lower, release, and retreat against the table and for robot self-collision.

## Scope

This change covers stages 4–7 only:

4. transport
5. lower
6. release
7. retreat

The existing stage goals, stage lengths, 20 Hz trajectory output, and hand key poses remain unchanged. The existing stages 0–3 policy is not changed.

## Collision model

All four stages use the existing table-only world for collision auditing. Robot self-collision remains enabled. No stage may plan or audit with an empty external world.

The grasped object is deliberately not registered as either a static obstacle or an attached collision object. This matches the current clear-table operating assumption and keeps the change minimal. Consequently, this policy detects robot–table and robot self-collision but does not detect carried-object–table collision or hand re-entry into the placed object.

## Stage policies

### Stage 4: transport

- Plan once with the table-only world.
- Keep the existing default 10 mm MotionGen collision activation distance.
- Lock the planning hand at `squeeze_q`.
- Audit the generated arm path together with the constant `squeeze_q` hand path against the table and for self-collision.
- A planning or audit failure rejects the candidate; there is no weaker retry.

### Stage 5: lower

- Replace the unconditional empty world with the table-only world.
- Plan once with the scoped 1 mm near-table activation distance.
- Lock the planning hand at `squeeze_q`.
- Audit the generated arm path together with the constant `squeeze_q` hand path against the table and for self-collision.
- A planning or audit failure rejects the candidate; there is no empty-world fallback.

### Stage 6: release

- Keep the arm stationary for the existing 15 samples.
- Keep the existing `squeeze_q → pregrasp_q` linear hand interpolation.
- Do not call MotionGen because only the hand moves.
- Audit the stationary-arm, moving-hand 18-DoF path against the table and for self-collision.
- A release audit failure rejects the candidate before retreat planning.

### Stage 7: retreat

- Replace the unconditional empty world with the table-only world.
- Plan once with the scoped 1 mm near-table activation distance.
- Lock the planning hand at `pregrasp_q`, matching execution after release.
- Audit the generated arm path together with the constant `pregrasp_q` hand path against the table and for self-collision.
- A planning or audit failure rejects the candidate; there is no empty-world fallback.

## Activation distances

Transport keeps MotionGen's default 10 mm activation distance because it moves at the lifted height. Lower and retreat use the configured 1 mm near-table activation distance because their goals can be physically clear while lying inside the default 10 mm band.

The shared `RobotWorld` post-plan audit uses the existing configured 1 mm activation distance for every stage. Transport planning is therefore stricter than its post-plan audit; the audit still rejects actual collision and near-table states inside its 1 mm band.

## Dense 18-DoF audit

Reuse the existing audit mechanism from stages 0–3. For audit only, interpolate consecutive arm and hand waypoints so that no joint changes by more than `collision_audit_max_joint_step` (0.02 rad). Do not alter the published trajectory.

Every audit failure reports the existing stage-specific reason format, such as:

- `audit_s4_transport_world_collision`
- `audit_s5_lower_self_collision`
- `audit_s6_release_world_collision`
- `audit_s7_retreat_self_collision`

## Candidate and fallback behavior

The eight-stage candidate remains all-or-nothing. A failure in stages 4–7 rejects the candidate and lets the outer planner try the next grasp candidate under the same collision policy.

This change does not modify MotionGen's internal attempts, candidate selection, or the episode-index-based object-scale fallback in `driver.py`.

## Testing

CPU unit tests use the existing stage-policy harness and fake cuRobo boundaries. They verify:

- transport plans and audits with the table-only world and the default MotionGen activation distance;
- lower plans and audits with the table-only world and 1 mm activation;
- release performs no MotionGen call and audits the actual stationary-arm, opening-hand path;
- retreat plans and audits with the table-only world and 1 mm activation;
- a stage 4–7 audit failure stops the candidate before the following stage;
- no stage 4–7 plan or audit receives `None` as its world.

The existing collision-policy and stages 0–3 tests must continue to pass.

## Non-goals

- Carried-object attachment or carried-object collision checking
- Placed-object contact classification or retreat swept-volume checks
- Cartesian straight-line constraints for transport or lower
- Changes to stage poses, timing, or hand key poses
- Changes to Isaac PhysX contact parameters
- Removal or redesign of the object-scale fallback

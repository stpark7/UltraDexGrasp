# Stage 0–3 Collision Policy Design

## Goal

Make approach, close, squeeze, and lift planning reject robot–table collisions without using an empty world or a hand pose that differs from execution.

## Scope

This change covers stages 0–3 only:

0. approach
1. close
2. squeeze
3. lift

Transport, lower, release, retreat, and carried-object attachment are deliberately deferred. Existing output trajectory timing and stage lengths remain unchanged.

## Collision model

cuRobo represents the robot with collision spheres. The planning world is selected per stage rather than treated as an all-or-nothing obstacle set.

- `pick`: table plus the ungrasped object
- `table`: table only

The object is present during approach because contact is forbidden. It is absent from close and squeeze because hand–object contact is intentional. Lift also uses the table-only world in this scoped change; modeling the grasped object as attached geometry is deferred.

Robot self-collision remains enabled in every stage. An empty external world is never accepted.

## Stage policies

### Stage 0: approach

- Plan with the `pick` world: table plus object.
- Lock the planning hand geometry at `pregrasp_q`.
- Remove the current table-only retry. A failure rejects the candidate.
- Audit the generated arm path together with the actual `home_q → pregrasp_q` hand path against the `pick` world.

### Stage 1: close

- Plan with the `table` world.
- Keep the MotionGen hand lock at `pregrasp_q`; MotionGen still optimizes only the six arm joints.
- Audit the generated arm path together with the actual `pregrasp_q → grasp_q` hand path against the table.
- Ignore the object during this audit because object contact is intended.

### Stage 2: squeeze

- Keep the arm stationary as today.
- Generate the existing `grasp_q → squeeze_q` hand interpolation.
- Audit the full 18-DoF path against the table and for robot self-collision.
- Ignore the object because object contact is intended.

### Stage 3: lift

- Plan once with the `table` world and the hand locked at `squeeze_q`.
- Remove `empty_world`, `grasp_lock`, and `grasp_lock_empty_world` retries.
- Execute and audit the same `squeeze_q` hand geometry used for planning.
- A planning or audit failure rejects the candidate.

## Near-table activation distance

The default MotionGen collision activation distance is 10 mm. That buffer can reject configurations that are physically clear but close to the table. Close and lift therefore use a scoped 1 mm activation distance while planning. The original value is restored after each call.

The post-plan 18-DoF audit also uses a 1 mm table clearance threshold. Reducing the threshold replaces the old workaround of deleting the table; it does not permit physical penetration.

## Dense 18-DoF audit

MotionGen plans only the arm while the executor moves arm and hand together. Each stage must therefore be audited using the combined `arm_q + hand_q` trajectory.

For audit only, consecutive waypoints are linearly subdivided until every arm or hand joint changes by at most 0.02 rad. The published 20 Hz trajectory is not changed.

For every dense waypoint:

- compute the table/object world-collision cost for the stage policy;
- compute robot self-collision cost;
- reject the candidate if either cost is positive.

Failure reasons identify the stage and collision class, for example `audit_s1_close_world_collision` and `audit_s2_squeeze_self_collision`.

## Candidate behavior

Stage planning remains all-or-nothing. If any of stages 0–3 fails planning or audit:

- do not save its plan;
- record the failure reason in the existing candidate failure counters;
- continue with the next selected grasp candidate.

There is no safety fallback that weakens the world or substitutes a different hand pose.

## Configuration

Add two planner settings:

```yaml
near_table_collision_activation_distance: 0.001
collision_audit_max_joint_step: 0.02
```

Both values are expressed in SI units: meters and radians respectively.

## Testing

CPU unit tests use fake cuRobo boundaries so they can run without Isaac Sim or CUDA. They verify:

- approach makes one `pick`-world attempt and never retries without the object;
- close uses the table world;
- squeeze runs a moving-hand 18-DoF audit;
- lift makes one table-world attempt with `squeeze_q` and never substitutes `grasp_q`;
- audit densification respects the 0.02 rad maximum joint step;
- world or self collision rejects the candidate with a stage-specific reason;
- scoped collision activation is restored after planning.

A GPU regression check reuses the recorded bowl plan that currently penetrates the table. The new audit must reject that candidate during close.

## Non-goals

- Modeling the grasped object as attached cuRobo geometry
- Allowing or classifying individual hand–object contact links
- Changing stages 4–7
- Changing Isaac PhysX contact parameters
- Retrofitting existing generated datasets


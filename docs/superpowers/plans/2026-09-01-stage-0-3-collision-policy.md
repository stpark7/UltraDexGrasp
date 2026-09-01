# Stage 0–3 Collision Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development while implementing every task. If the user explicitly chooses delegated execution, use superpowers:subagent-driven-development; otherwise execute inline.

**Goal:** Make approach, close, squeeze, and lift reject table/self collisions without deleting required obstacles or planning with a hand pose different from the executed pose.

**Architecture:** Keep the existing eight-stage trajectory generator and its 20 Hz output unchanged. Add small, testable collision-policy helpers for audit-only joint-path densification and scoped MotionGen activation margins; expose the arm-planning and 18-DoF audit boundaries as planner methods; then enforce the approved world and hand-lock policy at stages 0–3. cuRobo remains behind injected/fakeable boundaries for CPU tests, while one opt-in GPU regression evaluates the recorded bowl trajectory with the real collision model.

**Tech Stack:** Python 3, NumPy, `unittest`, PyYAML, PyTorch, cuRobo 0.7.8, `bodex` conda environment.

## Global constraints

- Preserve all pre-existing worktree changes, especially the current diagnostics and keyframe metadata in `planner/pickplace_planner.py`.
- Do not change the generated trajectory's sampling rate, stage lengths, or hand interpolation.
- Do not alter stages 4–7 in this patch. In particular, their current world policy remains deferred work.
- Never use an empty world in stages 0–3.
- Stage 0 gets exactly one `pick`-world attempt; stages 1 and 3 get exactly one `table`-world attempt.
- Stage 3 plans and executes `squeeze_q`; it never substitutes `grasp_q`.
- Audit the actual combined arm and hand command path, including the source waypoint omitted from the published stage array.
- Use 1 mm collision activation for close/lift planning and for the 18-DoF audit; restore MotionGen's prior values even on exceptions.
- Densify only the audit path until every joint changes by at most 0.02 rad between adjacent samples.
- A stage audit failure rejects the grasp candidate and is counted through the existing `failures`/`status_counts` path.
- Do not stage or commit unrelated dirty files. Because `planner/pickplace_planner.py` already contains uncommitted work, implementation commits are optional in the shared checkout and must never absorb pre-existing hunks.

---

### Task 1: Add pure collision-policy helpers

**Files:**

- Create: `planner/collision_policy.py`
- Create: `tests/__init__.py`
- Create: `tests/test_collision_policy.py`

**Interfaces:**

- Produces: `densify_joint_paths(arm_q, hand_q, max_joint_step) -> tuple[np.ndarray, np.ndarray]`
- Produces: `scoped_collision_activation_distance(motion_gen, distance)` context manager

- [ ] **Step 1: Write failing densification tests**

Cover these behaviors with `unittest`:

```python
class DensifyJointPathsTest(unittest.TestCase):
    def test_subdivides_until_every_arm_or_hand_delta_is_bounded(self):
        arm = np.array([[0.0, 0.0], [0.05, 0.0]])
        hand = np.array([[0.0], [0.03]])
        dense_arm, dense_hand = densify_joint_paths(arm, hand, 0.02)
        dense = np.concatenate([dense_arm, dense_hand], axis=-1)
        self.assertLessEqual(np.abs(np.diff(dense, axis=0)).max(), 0.02 + 1e-12)
        np.testing.assert_allclose(dense_arm[[0, -1]], arm)
        np.testing.assert_allclose(dense_hand[[0, -1]], hand)

    def test_rejects_mismatched_lengths_and_nonpositive_step(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            densify_joint_paths(np.zeros((2, 6)), np.zeros((3, 12)), 0.02)
        with self.assertRaisesRegex(ValueError, "positive"):
            densify_joint_paths(np.zeros((2, 6)), np.zeros((2, 12)), 0.0)
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
conda run -n bodex python -m unittest tests.test_collision_policy.DensifyJointPathsTest -v
```

Expected: import failure for `planner.collision_policy`.

- [ ] **Step 3: Implement audit-only interpolation**

Convert inputs to floating NumPy arrays, validate that both are rank-2 and share the same nonzero waypoint count, then process each adjacent pair:

```python
joint_delta = np.concatenate([arm_q[i] - arm_q[i - 1],
                              hand_q[i] - hand_q[i - 1]])
substeps = max(1, int(np.ceil(np.max(np.abs(joint_delta)) / max_joint_step)))
for step in range(1, substeps + 1):
    alpha = step / substeps
    dense_arm.append((1.0 - alpha) * arm_q[i - 1] + alpha * arm_q[i])
    dense_hand.append((1.0 - alpha) * hand_q[i - 1] + alpha * hand_q[i])
```

Append the first input waypoint exactly once and preserve both endpoints exactly. Do not resample or return stage IDs because this helper is audit-only.

- [ ] **Step 4: Write failing scoped-activation tests**

Use fake rollout objects with `primitive_collision_cost` and `primitive_collision_constraint` terms. Each fake activation value must support `clone()`, `fill_()`, and `copy_()` so the test checks the same mutation protocol used by cuRobo.

```python
def test_sets_every_rollout_term_and_restores_after_success(self):
    motion_gen = FakeMotionGen([FakeRollout(0.01), FakeRollout(0.02)])
    with scoped_collision_activation_distance(motion_gen, 0.001):
        self.assertEqual(motion_gen.values(), [0.001, 0.001, 0.001, 0.001])
    self.assertEqual(motion_gen.values(), [0.01, 0.01, 0.02, 0.02])

def test_restores_after_exception(self):
    motion_gen = FakeMotionGen([FakeRollout(0.01)])
    with self.assertRaisesRegex(RuntimeError, "boom"):
        with scoped_collision_activation_distance(motion_gen, 0.001):
            raise RuntimeError("boom")
    self.assertEqual(motion_gen.values(), [0.01, 0.01])
```

- [ ] **Step 5: Run the activation tests and verify RED**

Run:

```bash
conda run -n bodex python -m unittest tests.test_collision_policy -v
```

Expected: densification tests pass and scoped-activation tests fail because the context manager is absent.

- [ ] **Step 6: Implement scoped activation and verify GREEN**

Iterate over `motion_gen.get_all_rollout_instances()` and both term names:

```python
term_names = ("primitive_collision_cost", "primitive_collision_constraint")
saved = []
for rollout in motion_gen.get_all_rollout_instances():
    for name in term_names:
        term = getattr(rollout, name, None)
        if term is not None:
            saved.append((term, term.activation_distance.clone()))
            term.activation_distance.fill_(distance)
try:
    yield
finally:
    for term, old_value in saved:
        term.activation_distance.copy_(old_value)
```

Run:

```bash
conda run -n bodex python -m unittest tests.test_collision_policy -v
```

Expected: all Task 1 tests pass.

---

### Task 2: Add fakeable arm-planning and 18-DoF audit boundaries

**Files:**

- Modify: `planner/pickplace_planner.py`
- Modify: `config/pickplace.yaml`
- Create: `tests/test_pickplace_collision_audit.py`

**Interfaces:**

- Produces planner method: `_plan_arm_stage(start_q, goal_pq, hand_lock_q, world_dict, Pose, JointState, plan_cfg, WorldConfig, collision_activation_distance=None) -> np.ndarray | None`
- Produces planner method: `_audit_stage_path(stage_id, stage_name, arm_q, hand_q, world_dict, WorldConfig) -> str | None`

- [ ] **Step 1: Write failing audit tests with fake cuRobo boundaries**

Construct `PickPlacePlanner` with `__new__` so tests do not initialize BODex, CUDA, or Isaac. Supply:

- a fake `WorldConfig.from_dict` recorder;
- a fake `robot_world` that records `clear_world_cache()`/`update_world()` and returns chosen world/self distance tensors;
- an identity `hand_default_2_rw` permutation;
- `config['planner']` containing `collision_audit_max_joint_step: 0.02`;
- a small tensor adapter or real CPU torch tensors for `tensor_args.to_device`.

Tests must prove:

```python
def test_audit_queries_dense_combined_18dof_path_in_requested_world(self):
    # A 0.05-rad hand move must create intermediate samples.
    reason = planner._audit_stage_path(
        2, "squeeze", arm_with_source, hand_with_source, table_world, FakeWorldConfig)
    self.assertIsNone(reason)
    self.assertGreater(fake_robot_world.last_q.shape[0], arm_with_source.shape[0])
    self.assertEqual(fake_robot_world.last_q.shape[1], 18)
    self.assertEqual(fake_robot_world.updated_world, table_world)

def test_world_collision_returns_stage_specific_reason(self):
    fake_robot_world.world_distance = positive_at_one_sample
    self.assertEqual(reason, "audit_s1_close_world_collision")

def test_self_collision_returns_stage_specific_reason(self):
    fake_robot_world.self_distance = positive_at_one_sample
    self.assertEqual(reason, "audit_s2_squeeze_self_collision")
```

Also assert that world collision takes precedence when both arrays contain a positive value, yielding one stable failure reason.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
conda run -n bodex python -m unittest tests.test_pickplace_collision_audit -v
```

Expected: `PickPlacePlanner` has no `_audit_stage_path` method.

- [ ] **Step 3: Extract the existing nested arm planner into `_plan_arm_stage`**

Move the current `reset → clear world → update world → relock hand → plan_single` sequence without changing its result shape. Preserve the current `_last_status` diagnostic. Wrap only the `plan_single` call when an override is supplied:

```python
context = (scoped_collision_activation_distance(self.motion_gen, collision_activation_distance)
           if collision_activation_distance is not None else nullcontext())
with context:
    result = self.motion_gen.plan_single(start, goal, plan_cfg)
```

Keep `world_dict=None` support because stages 5 and 7 are explicitly outside this patch; stages 0–3 will never pass `None` after Task 3.

- [ ] **Step 4: Implement `_audit_stage_path`**

The caller passes paths that already include the source waypoint. The method:

1. calls `densify_joint_paths(..., collision_audit_max_joint_step)`;
2. clears and updates `robot_world` with the requested non-`None` world;
3. permutes the 12 default-order hand joints into `rw_hand_names` order;
4. concatenates arm and hand into `(N, 18)` float32 values;
5. moves them through `self.tensor_args` and calls `get_world_self_collision_distance_from_joints`;
6. returns `audit_s{stage_id}_{stage_name}_world_collision` if any world cost is positive;
7. otherwise returns `audit_s{stage_id}_{stage_name}_self_collision` if any self cost is positive;
8. otherwise returns `None`.

Reject `world_dict=None` with `ValueError`; an audit must never silently become an empty-world check.

- [ ] **Step 5: Configure the approved thresholds**

Add under `planner:` in `config/pickplace.yaml`:

```yaml
  near_table_collision_activation_distance: 0.001  # m; close/lift MotionGen margin
  collision_audit_max_joint_step: 0.02             # rad; audit-only subdivision
```

Change the full 18-DoF `RobotWorldConfig` construction from the hard-coded 5 mm activation distance to:

```python
audit_activation = float(pcfg.get('near_table_collision_activation_distance', 0.001))
rw_config = RobotWorldConfig.load_from_config(
    cfg, dummy_world, collision_activation_distance=audit_activation)
```

This makes audit distance semantics match the approved 1 mm clearance threshold.

- [ ] **Step 6: Run Tasks 1–2 tests and verify GREEN**

Run:

```bash
conda run -n bodex python -m unittest \
  tests.test_collision_policy \
  tests.test_pickplace_collision_audit -v
```

Expected: all tests pass without constructing real cuRobo or requiring a GPU.

---

### Task 3: Enforce the approved policy in stages 0–3

**Files:**

- Modify: `planner/pickplace_planner.py`
- Create: `tests/test_pickplace_stage_policy.py`

**Interfaces:**

- Consumes: `_plan_arm_stage` and `_audit_stage_path` from Task 2.
- Preserves: `_plan_stages(...)` return schema except obsolete `lift_fallback` reporting is removed.

- [ ] **Step 1: Write failing stage-policy tests**

Build a planner with `__new__`, a minimal valid `data_all`/`key_pose_base` candidate, and bound fake methods:

- `_plan_arm_stage` records start, goal, hand lock, world object identity, and activation override;
- `_audit_stage_path` records stage name, combined path endpoints, and world identity;
- successful arm plans return deterministic two-waypoint arrays.

Add these tests:

```python
def test_approach_failure_makes_one_pick_world_attempt_and_no_audit(self):
    # First planning call returns None.
    # Assert one call total, world is world_with_obj, no table-only retry.
    # Assert result reason == "plan_s0_approach".

def test_close_uses_table_world_and_audits_actual_hand_motion(self):
    # Assert stage-1 planning world is world_table_only and lock is pregrasp_q.
    # Assert the audit hand path starts at pregrasp_q and ends at grasp_q.
    # Assert activation override is 0.001.

def test_squeeze_audits_grasp_to_squeeze_with_stationary_arm(self):
    # Assert audit stage id/name is 2/"squeeze", world is table-only,
    # arm endpoints match, and hand endpoints are grasp_q/squeeze_q.

def test_lift_failure_has_one_table_attempt_locked_at_squeeze(self):
    # Make only the lift planning call fail.
    # Assert no empty-world retry and no grasp-lock retry.
    # Assert result reason == "plan_s3_lift".

def test_stage_audit_failure_is_returned_before_next_stage(self):
    # Return "audit_s1_close_world_collision" from the close audit.
    # Assert lift/transport are never planned and the exact reason is returned.
```

Every audit recording must also assert its arm and hand arrays have equal lengths and include one source sample followed by exactly the existing published samples.

- [ ] **Step 2: Run the stage tests and verify RED**

Run:

```bash
conda run -n bodex python -m unittest tests.test_pickplace_stage_policy -v
```

Expected failures: approach still retries, close still passes `None`, squeeze is not audited, and lift still has fallback attempts.

- [ ] **Step 3: Apply the stage 0 approach policy**

Replace the nested planner call with `_plan_arm_stage` using `world_with_obj` and no activation override. Delete the table-only retry. Build the unchanged published hand stage with `np.linspace`, but audit:

```python
audit_arm = np.vstack([start_arm_q, arm0])
audit_hand = np.linspace(hand_home, key_qposes[0], len(arm0) + 1)
reason = self._audit_stage_path(
    0, 'approach', audit_arm, audit_hand, world_with_obj, WorldConfig)
if reason:
    return {'ok': False, 'reason': reason, 'status': 'collision'}
```

- [ ] **Step 4: Apply the stage 1 close policy**

Plan once with `world_table_only`, locked `key_qposes[0]`, and `near_table_collision_activation_distance`. Audit `[arm0[-1], *arm1]` against the matching `[pregrasp_q, ..., grasp_q]` interpolation in the table-only world. Return the exact audit reason immediately on failure.

- [ ] **Step 5: Apply the stage 2 squeeze policy**

Keep `n2 = 12` and the current stationary-arm/published hand interpolation. Audit one source waypoint plus those 12 samples, using `grasp_q → squeeze_q` and the table-only world. This is the required moving-hand 18-DoF collision check; it must evaluate both world and self costs.

- [ ] **Step 6: Apply the stage 3 lift policy and remove obsolete fallbacks**

Plan once with:

```python
arm3 = self._plan_arm_stage(
    arm1[-1], lift_pose, key_qposes[2], world_table_only,
    Pose, JointState, plan_cfg, WorldConfig,
    collision_activation_distance=near_table_activation)
```

Delete the `empty_world`, `grasp_lock`, and `grasp_lock_empty_world` branches. Audit the lift arm with a constant `squeeze_q` hand path in the table-only world. Use `key_qposes[2]` directly for stage 4 and 5 hand locks so planning and execution cannot diverge through a `hold_q` fallback variable.

Remove only the now-obsolete fallback metadata:

- local `lift_fallbacks` aggregation;
- `lift_fallback` in plan metadata and `_plan_stages` success output;
- fallback comments that claim physical execution will correct a planner mismatch.

Preserve the existing `status_counts`, saved keyframe arrays, and unrelated diagnostics.

- [ ] **Step 7: Run all CPU tests and verify GREEN**

Run:

```bash
conda run -n bodex python -m unittest \
  tests.test_collision_policy \
  tests.test_pickplace_collision_audit \
  tests.test_pickplace_stage_policy -v
```

Expected: all policy, audit, and restoration tests pass.

---

### Task 4: Add and run the real bowl regression

**Files:**

- Create: `tests/test_recorded_bowl_collision_gpu.py`
- Read fixture: `outputs/pickplace/batch1_20260828/core_bowl_12ddb18397a816c8948bef6886fb4ac/ep00/g00/plan.npz`
- Read fixture: `outputs/pickplace/batch1_20260828/core_bowl_12ddb18397a816c8948bef6886fb4ac/ep00/g00/meta.json`

- [ ] **Step 1: Write an opt-in real cuRobo regression test**

Decorate the class with:

```python
@unittest.skipUnless(
    os.environ.get('RUN_CUROBO_GPU_REGRESSION') == '1',
    'set RUN_CUROBO_GPU_REGRESSION=1 for real cuRobo regression',
)
```

In `setUpClass`, load `config/pickplace.yaml` and construct one real `PickPlacePlanner`. Load the recorded metadata and rebuild the table cuboid in robot-base coordinates using the same `T_world_base`, `table_height`, `pq_to_mat`, and `mat_to_pq` convention as `plan()`.

The test loads `arm_q`, `hand_q`, and `stage_ids` from the old plan, selects stage 1, prepends the final stage-0 waypoint, and calls:

```python
reason = planner._audit_stage_path(
    1, 'close', close_arm_with_source, close_hand_with_source,
    world_table_only, WorldConfig)
self.assertEqual(reason, 'audit_s1_close_world_collision')
```

This fixture is intentionally an old nominally successful demonstration; the regression proves the new safety gate rejects its close trajectory rather than treating the old `True` label as collision-free.

- [ ] **Step 2: Confirm the GPU test is skipped in the normal CPU suite**

Run:

```bash
conda run -n bodex python -m unittest discover -s tests -v
```

Expected: all CPU tests pass and exactly the bowl GPU regression is skipped.

- [ ] **Step 3: Run the bowl regression with real cuRobo**

Run:

```bash
RUN_CUROBO_GPU_REGRESSION=1 conda run -n bodex \
  python -m unittest tests.test_recorded_bowl_collision_gpu -v
```

Expected: the test passes with the exact reason `audit_s1_close_world_collision`.

- [ ] **Step 4: Run planner smoke verification**

Run the existing smoke planner to ensure the new candidate rejection path still allows valid candidates to be saved:

```bash
conda run -n bodex python -m planner.tools.smoke_planner
```

Expected: `SMOKE_PLANNER RESULT: PASS`, or a clearly reported `all_candidates_failed:<stage-specific reason>` if all generated candidates violate the stricter policy. The latter is a safety-correct outcome but must be reported with its failure histogram rather than silently weakened by a fallback.

- [ ] **Step 5: Inspect the final diff and run syntax checks**

Run:

```bash
python3 -m compileall -q planner/collision_policy.py planner/pickplace_planner.py tests
git diff --check
git diff -- planner/collision_policy.py planner/pickplace_planner.py config/pickplace.yaml tests
```

Verify manually that:

- no stage 0 table-only fallback remains;
- stages 1 and 3 never pass `None` as their world;
- stage 2 calls the 18-DoF audit;
- no lift fallback name or alternate hand lock remains;
- stages 4–7 are otherwise unchanged;
- only the two new planner config keys were added among existing user config edits.

- [ ] **Step 6: Commit only isolated implementation changes, if safe**

If execution occurs in an isolated worktree with a clean index:

```bash
git add planner/collision_policy.py planner/pickplace_planner.py config/pickplace.yaml \
        tests/__init__.py tests/test_collision_policy.py \
        tests/test_pickplace_collision_audit.py tests/test_pickplace_stage_policy.py \
        tests/test_recorded_bowl_collision_gpu.py
git commit -m "fix: enforce early-stage pickplace collision policy"
```

If execution occurs in the current dirty checkout, do not use the command above because it would absorb pre-existing changes in shared files. Leave the implementation uncommitted for user review unless exact index-only hunks can be proven to contain only this task.

---

## Completion criteria

- All CPU tests pass in `bodex` via `unittest`.
- The old bowl close trajectory is rejected by the real 18-DoF cuRobo audit.
- MotionGen activation values are restored after both success and exceptions.
- There is exactly one planning attempt for each of approach and lift.
- Approach uses table+object; close/squeeze/lift use table-only.
- Lift planning and execution both use `squeeze_q`.
- No stage 0–3 empty-world or alternate-hand fallback remains.
- Existing output timing, keyframe diagnostics, and unrelated user changes are preserved.

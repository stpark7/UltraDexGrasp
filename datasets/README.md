# RB5 + XHand Pick-and-Place 데이터셋 형식 (Isaac Sim 6.0.1)

이 문서가 데이터셋 **형식의 단일 출처**다. 코드 쪽 정의는 `isaacexec/episode.py::SPEC`(→ 각 run 의 `schema.json`)이고,
둘이 어긋나면 코드와 이 문서를 같이 고친다. 파이프라인 동작·측정치는 `ISAAC_PICKPLACE.md`, 실행법은 `CLAUDE.md`.

한 데모 = 물체 하나를 오른팔(RB5 + XHand)로 집어 목표 위치에 놓는 20 Hz 시계열 + 카메라 영상. 한 씬(물체 낙하 1회)에서
서로 다른 파지를 여러 개 실행하므로 `epNN`(씬) 아래 `gKK`(파지)가 각각 하나의 데모다.

## 1. 폴더 구조

데이터셋 폴더(`run.dataset_dir`, 기본 `datasets/raw/<run>/`)에는 **성공한 데모와 run 단위 메타만** 있다. 실패 산출물,
RPC 파일, 워커 로그, 수율 집계(`summary.json`), 전체 진단 meta, 계획 원본 `plan.npz`, 검증 리포트(`replay_report.json`)는
전부 작업 폴더 `outputs/pickplace/<run>/` 에 있다(`failed/`, `rpc/`, `meta/<obj>/epNN/gKK/`).

```
datasets/raw/<run>/
├── config.yaml                 실행 당시 config/pickplace.yaml 사본
├── robot_cfg.json              PhysX 에 실제 적용된 로봇/카메라/촉각 파라미터 (§7)
├── schema.json                 episode.npz / depth npz 스키마 + 규약 상수 (SPEC 그대로)
├── episodes.csv                성공 데모 목록 (§7)
├── assets/
│   ├── <object_code>/mesh/simplified.obj (+ material.mtl, material_0.png)   물체 메쉬 (스케일 전)
│   ├── <object_code>/info/*.json                                            tabletop_pose/scale 등
│   └── tactile/taxels_right.npz (+ taxels_right_meta.json, taxels_right_render.png)   taxel 레이아웃 (§5)
└── <object_code>/epNN/gKK/
    ├── meta.json               데모 최소 메타 (§7)
    ├── episode.npz             저차원 시계열 전부 (§4)
    └── videos/
        ├── <cam>.mp4           RGB (H.264, control_hz fps, T 프레임)
        ├── <cam>_depth.npz     depth uint16 mm (§6)
        └── <cam>_rgb.npz       (record.rgb_npz 일 때만) 무손실 RGB
```

`<cam>` 은 `episode.npz` 의 `camera_names` (기본 `head` 하나). `run.dataset_dir` 을 비우면 데이터셋도 작업 폴더에 같이 쓰인다.

## 2. 로딩 예제

```python
import numpy as np
ep = np.load('datasets/raw/<run>/ycb_mug/ep00/g00/episode.npz')
T = len(ep['stage_id'])                       # 프레임 수 = 영상 프레임 수 = depth 프레임 수
obs, act = ep['state'][:-1], ep['action'][:-1]   # (state[i], action[i]) 가 곧 BC 페어 (frame_convention 참조); 마지막 행은 관측 전용
wrench, tactile = ep['wrist_wrench'], ep['tactile_force']   # (T,6), (T,5,120,3)
```

## 3. 규약

| 항목 | 값 | 비고 |
|---|---|---|
| 좌표계 | world = 오른팔 베이스 원점, Z up | 오른팔 base 는 월드 원점 RotZ(−90°), 테이블 상판 z = 0.845 m |
| 쿼터니언 | **wxyz** 전부 | pose 7 = [x y z qw qx qy qz] |
| 단위 | m, rad, s, N, N·m | 관절값은 rad (USD 저작값은 deg지만 기록은 rad) |
| 제어/기록 주기 | `control_hz` 20 Hz, `physics_dt` 1/240 s, `frame_skip` 12 | 값은 모두 순간값 = 제어 스텝 마지막 물리 서브스텝 직후 |
| 관절 순서 | `state_names` = RB5 팔 6 ‖ XHand 12 (XHAND default 순서) | 이름으로 매핑, 인덱스 가정 금지 |
| 손가락 순서 | `finger_names` = thumb, index, mid, ring, pinky | `fingertip_*`, `tactile_*` 의 축 1 |

### 3.1 frame_convention

`'obs_before_action'` (2026-09-16~, 키 `frame_convention`): 프레임 `i` 의 `state`·영상·센서는 **`action[i]` 를 넣기 직전**의 관측이다.
`(state[i], action[i])` 가 그대로 (관측, 행동) 페어이고 shift 가 필요 없다. 루프는 캡처 → 스텝 순서이며, 마지막에 종단 관측
1행(stage 8, `action` 은 직전 명령 반복)이 붙는다 → `T` = 계획 스텝 + 정착 홀드(20) + 1.

키가 **없는** 구 데이터(2026-09-16 이전)는 `'obs_after_action'`: 프레임 `i` 가 `action[i]` 를 실행한 **직후**. 그 데이터로 학습하려면
`(state[i-1], action[i])` 로 한 프레임 밀어 써야 한다. 변환기는 없고 run 단위로 갈린다.

### 3.2 vel_reference

`'link_origin'` (2026-09-16~, 키 `vel_reference`): `object_vel`/`wrist_vel`/`tcp_vel` 의 선속도는 각 `*_pose` 와 **같은 점**(링크 원점 /
물체 메쉬 원점)에서 잰 값이다. PhysX 원값은 질량중심(COM) 기준이라 회전 중 pose 미분과 어긋나므로 기록 시
`v_origin = v_com − ω × (R · com_local)` 로 되돌렸다. 각속도는 기준점과 무관하다.

키가 없는 구 데이터는 `'com'` = PhysX 원값. COM 위치가 기록돼 있지 않아 되돌릴 수 없다(새 run 은 `robot_cfg.right_arm.vel_frame.com_local`,
`meta.object_physics.com_mesh_origin` 을 남긴다: `v_com = v_origin + ω × (R · com_local)`).

기록된 속도는 PhysX **순간** 속도라 20 Hz 평균(`Δpose/Δt`)과 다르다(빠른 구간 관절속도 기준 ~40 %). 실기체식 신호가 필요하면
`*_pose`/`state` 를 직접 차분한다 — 차분값은 기록하지 않는다.

### 3.3 wrench 부호 (wrist_wrench, tcp_wrench, fingertip_wrench, link_wrench)

PhysX `get_measured_joint_forces()` 값 그대로: **부모 링크가 조인트를 통해 자식 링크에 가하는 힘·토크**, 기준점 = 자식측 조인트 앵커
(= 자식 링크 원점; 해당 조인트들은 `localPos1=0`, `localRot1=identity` 실측), 프레임 = 자식 링크 로컬. 오른팔 중력이 켜져 있어
자중이 포함된다: 정지 시 월드로 돌리면 `(0, 0, +m·g)` (wrist 10.93 N = 손 1.1146 kg, tcp 14.33 N = 손 + F/T 커플러 0.3467 kg).
ATI 식 "센서가 받는 힘" 규약은 부호 반전(`−wrist_wrench`).

`wrist_pose`/`wrist_wrench` 의 프레임은 **USD `right_hand_link`** 다. URDF/cuRobo `ee_link`(플래너, `meta.grasp_keyframes` 의
wrist pose) 와는 상수 180° 회전(R = [[0,1,0],[1,0,0],[0,0,−1]]) 차이가 있다(2026-09-15 실측). 학습 데이터 안에서는 일관되므로
문제없지만 플래너 프레임과 섞을 때 주의.

### 3.4 fingertip_force_source, tactile_sign

`fingertip_force_source = 'joint_reaction'` (2026-09-17~): `fingertip_force` 는 link2 incoming joint 반력 기반, link2 로컬, 법선 + 마찰.
키가 없는 구 데이터의 `fingertip_force` 는 PhysX net contact force(월드, 환경→손끝, **법선만**) — 지금의 `fingertip_physx_normal_force` 와 같은 양.

`tactile_sign = 'finger_on_environment'`: `fingertip_force`, `tactile_force` 는 **손끝이 환경에 가하는 힘**. 실센서식 "센서가 받는 힘" 은 부호 반전.
자세한 내용은 §5.

## 4. episode.npz 키

`T` = 프레임 수, `C` = 카메라 수, `L` = 오른팔 링크 수(39). 측정 시계열은 전부 float32, `stage_id`/`frame_skip` 은 int64,
`tactile_status` 는 uint8, 이름 배열은 유니코드 문자열. 순서는 SPEC 과 같다. **(선택)** 은 설정에 따라 없을 수 있는 키
(`OPTIONAL_KEYS`) — 로더는 `key in ep.files` 로 확인해야 한다.

### 4.1 공통 / 행동·상태

| 키 | shape | 단위 | 프레임 | 설명 |
|---|---|---|---|---|
| `timestamp` | (T,) | s | – | `i / control_hz`. 프레임 i 의 state/영상은 `action[i]` 직전 측정 |
| `stage_id` | (T,) | – | – | 0..7 계획 스테이지, 8 = 정착 홀드 (`stage_names`) |
| `action` | (T,18) | rad | – | 관절 위치 명령 = 팔 6 ‖ 손 12 (`state_names`). 정착 홀드·종단 행은 마지막 계획 행 반복 |
| `state` | (T,18) | rad | – | 관절 위치 측정 (proprioception). `action[i]` 직전 값 |

### 4.2 위치

| 키 | shape | 단위 | 프레임 | 설명 |
|---|---|---|---|---|
| `object_pose` | (T,7) | m, quat wxyz | world | 물체 rigid body 원점 pose (원점 = `simplified.obj` 원점, 스케일 베이크) |
| `arm_q` | (T,6) | rad | – | RB5 팔 관절 위치 (`arm_joint_names`) |
| `wrist_pose` | (T,7) | m, quat wxyz | world | `right_hand_link`(손 루트) pose — 프레임 주의 §3.3 |
| `hand_q` | (T,12) | rad | – | XHand 관절 위치 (`hand_joint_names`) |
| `tcp_pose` | (T,7) | m, quat wxyz | world | `tcp` 링크(RB5 플랜지, 손 마운트 부모) pose |
| `left_q` | (T,18) | rad | – | 왼팔(팔 6 + 손 12) 관절 위치 (홈 유지) |
| `left_action` | (T,18) | rad | – | 왼팔 관절 명령 = 홈 |

### 4.3 속도

| 키 | shape | 단위 | 프레임 | 설명 |
|---|---|---|---|---|
| `object_vel` | (T,6) | m/s, rad/s | world | 물체 [선속도 3, 각속도 3]. 선속도 기준점 = 메쉬 원점 (`vel_reference`) |
| `hand_qd` | (T,12) | rad/s | – | 손 관절 속도 |
| `arm_qd` | (T,6) | rad/s | – | 팔 관절 속도 (열 3:6 = wrist1~3 손목 관절 각속도) |
| `wrist_vel` | (T,6) | m/s, rad/s | world | `right_hand_link` [선속도 3, 각속도 3], 기준점 = 링크 원점 |
| `tcp_vel` | (T,6) | m/s, rad/s | world | `tcp` [선속도 3, 각속도 3], 기준점 = 링크 원점 |
| `left_qd` | (T,18) | rad/s | – | 왼팔 관절 속도 |

### 4.4 힘 / 토크 / 촉각

| 키 | shape | 단위 | 프레임 | 설명 |
|---|---|---|---|---|
| `wrist_wrench` | (T,6) | N, N·m | `right_hand_link` local | tcp→손 고정조인트(`attach_right_hand`) 반력 [fx fy fz tx ty tz] = 손목 F/T 등가. 정지 시 \|f\| = 손 질량·g |
| `tcp_wrench` | (T,6) | N, N·m | `tcp` local | link6→tcp 고정조인트(`tcp_joint`) 반력 = 플랜지 F/T. 지탱 질량 = 손 + tcp 커플러 (`robot_cfg.right_arm.wrench_frame.tcp_supported_mass_kg`) |
| `fingertip_force` (선택) | (T,5,3) | N | link2 local | 손끝(원위지 link2)이 환경에 가하는 접촉 합력 = 법선 + 마찰. 월드 = `R(fingertip_pose) @ f`. \|f\| < `f_min` 이면 무접촉. §5 |
| `fingertip_cop` (선택) | (T,5,3) | m | link2 local | 압력중심 = 접촉 wrench 작용선 ∩ taxel 격자. 무접촉이면 **NaN** |
| `fingertip_wrench` (선택) | (T,5,6) | N, N·m | link2 local | link2 incoming joint(joint2) 반력 원값 — wrist_wrench 와 같은 규약. `fingertip_force` 의 출처 |
| `fingertip_pose` (선택) | (T,5,7) | m, quat wxyz | world | 손가락별 link2 pose — fingertip/tactile 을 월드로 옮길 때 |
| `tactile_force` (선택) | (T,5,120,3) | N | taxel local [n, t1, t2] | 120 taxel 힘(합성). n 성분 = 누를 때 양수. 링크 프레임에서 Σ_i f_i = `fingertip_force`. taxel 위치 = `assets/tactile/taxels_right.npz` |
| `tactile_status` (선택) | (T,5) | bitmask | – | 1 contact, 2 geometry, 4 cop_kernel, 8 bottomed, 16 off_grid (§5.5) |
| `tactile_diag` (선택) | (T,5,3) | m | – | [최심 taxel 부호거리 gap_min, 작용선–격자 거리, Winkler 침하 δ]. 해당 없으면 **NaN** |
| `fingertip_physx_normal_force` (선택) | (T,5,3) | N | world | PhysX net contact force (link2+tip, 환경→손끝, **법선만**). `record.fingertip_contact_forces`. 구 run 의 `fingertip_force` 가 이것 |
| `arm_tau` | (T,6) | N·m | – | 팔 관절 토크 (PhysX measured effort = 드라이브 + 중력보상 + 구속). 정지 시 ≈ `arm_tau_ff` |
| `hand_tau` | (T,12) | N·m | – | 손 관절 토크 |
| `arm_tau_ff` (선택) | (T,6) | N·m | – | 팔 중력보상 피드포워드 토크 (`sim.gravity.compensation=feedforward`) |
| `hand_tau_ff` (선택) | (T,12) | N·m | – | 손 중력보상 피드포워드 토크 |
| `link_wrench` (선택) | (T,L,6) | N, N·m | link local | 오른팔 전 링크 incoming joint 반력 (`record.link_wrenches`, `link_names` 순서) |

`fingertip_cop`, `tactile_diag` 는 무접촉 프레임에서 NaN 이 정상이다(`NAN_OK_KEYS`). 그 외 float 키는 전부 유한해야 하며 `--check-only` 가 검사한다.

### 4.5 카메라 (카메라마다 `<cam>` 치환)

| 키 | shape | 단위 | 프레임 | 설명 |
|---|---|---|---|---|
| `camera_pose_<cam>` | (T,7) | m, quat wxyz | world (ROS optical: +Z forward, +Y down) | 매 프레임 카메라 pose (고정 카메라도 기록) |
| `camera_intrinsics_<cam>` | (3,3) | px | – | 핀홀 K |
| `camera_resolution_<cam>` | (2,) | px | – | (width, height) |

### 4.6 이름 / 상수

| 키 | shape | 설명 |
|---|---|---|
| `stage_names` | (9,) | `stage_id` 이름: approach close squeeze lift transport lower release retreat settle |
| `finger_names` | (5,) | thumb index mid ring pinky |
| `arm_joint_names` | (6,) | RB5 팔 관절 이름 (canonical 순서) |
| `hand_joint_names` | (12,) | XHand 관절 이름 (XHAND default 순서) |
| `state_names` | (18,) | `action`/`state`/`left_*` 열 이름 = `arm_joint_names` + `hand_joint_names` |
| `camera_names` | (C,) | 기록된 카메라 이름 |
| `link_names` (선택) | (L,) | `link_wrench` 행 순서 (PhysX body 순서) |
| `control_hz`, `physics_dt`, `frame_skip` | () | 20, 1/240, 12 |
| `frame_convention` (선택) | () | `'obs_before_action'` — 없으면 구 규약 (§3.1) |
| `vel_reference` (선택) | () | `'link_origin'` — 없으면 `'com'` (§3.2) |
| `fingertip_force_source` (선택) | () | `'joint_reaction'` — 없으면 구 의미 (§3.4) |
| `tactile_sign` (선택) | () | `'finger_on_environment'` |

## 5. 손끝 힘 + 120 taxel 촉각 (2026-09-17)

구현: `isaacexec/tactile_model.py`(순수 numpy) + `PickPlaceEnv._fingertip_state`. **순수 관찰자** — 물리 설정·콜라이더·뷰를 추가하지
않고 PhysX 가 이미 계산한 값만 읽으므로 수율과 재생 결정성에 영향이 없다. 설정은 `config/pickplace.yaml` `tactile:` 블록, 실제 적용값은
`robot_cfg.json` `tactile` 블록.

### 5.1 물리 출처 — 왜 joint 반력인가

손가락 원위지 link2 의 incoming joint(joint2) 반력 `fingertip_wrench` 는 부모가 자식 서브트리(link2 + `*_tip` + `*back_link2`)에 가하는
6D wrench 다. 서브트리에 작용하는 외력은 이 반력, 중력, 접촉력뿐이므로 뉴턴 법칙으로 접촉 wrench 가 정확히 나온다:

```
F_env→link = Σ m a − m g − F_j     ⇒   손끝이 환경에 가하는 힘  F = F_j + m_sub · g_local
M (link2 원점 기준)                       M = T_j + c_sub × (m_sub · g_local)
```

`m_sub`, `c_sub`(링크 프레임 서브트리 COM)는 `robot_cfg.tactile.fingers[*].subtree_mass_kg / subtree_com_link`. 관성항 `Σ m a` 는
`tactile.inertial_correction`(기본 on) 이면 PhysX 링크 가속도(`get_link_accelerations`, COM 선가속도)로 `m_sub·a_com` 을 빼서 제거한다
(실제 식: `F = F_j + m_sub·(g − a_com)_local`). 끄면 상한 `m_sub·|a|` ≈ 0.018 kg × 10 m/s² = 0.18 N (엄지 0.037 kg → 0.37 N) 의
잔차가 빠른 이동 중 무접촉인데도 남는다(2026-09-17 실측: 엄지 approach 0.22~0.25 N). 무접촉 정지에서 `F_j = −m_sub g_local` 이라
F = 0 이 정확히 나온다(브링업 게이트 G7).

**PhysX net contact force 를 쓰지 않는 이유** (2026-09-15 실측, `tools/contact_api_spike.py`): 텐서 API `get_net_contact_forces` 와
full contact report 의 손가락 값은 **법선 성분만**이고, SDF 패드–물체 쌍의 마찰 앵커 임펄스가 0 으로 보고된다(마찰/법선 1.6e-4).
그 값으로는 파지 중 물체 힘평형이 7~37 N 모자랐고 손목 반력으로 유도한 힘으로는 닫혔다. joint 반력 경로는 법선 + 마찰을 모두 담으며
손목 F/T(`wrist_wrench`)와 같은 검증된 경로다. 그 PhysX 값은 `fingertip_physx_normal_force` 로 계속 남긴다(법선 크기 대조용).

### 5.2 프레임 / 부호

- `fingertip_force`, `fingertip_cop`, `fingertip_wrench` 는 **link2 로컬**, 기준점 link2 원점(= joint2 자식 앵커, `localPos1=0`, `localRot1=identity` 실측).
- 월드 변환: `R = quat_to_mat(fingertip_pose[t, f, 3:])`, `f_world = R @ fingertip_force[t, f]`, `cop_world = R @ cop + fingertip_pose[t, f, :3]`.
- 부호 `finger_on_environment`: 손끝이 물체/테이블을 **미는** 힘. 물체가 받는 힘 = 이 값(월드로 돌린 뒤), 손끝(센서)이 받는 힘 = −값.
- `fingertip_wrench` 는 `wrist_wrench` 와 같은 부모→자식 규약의 원값이라 다른 규약이 필요하면 여기서 다시 계산할 수 있다.

### 5.3 압력중심 (fingertip_cop)

접촉 wrench (F, M) 의 작용선 `p(t) = (F × M)/|F|² + t·F̂` 이 패드(taxel 격자)와 만나는 점. 격자에서 작용선에 가장 가까운 taxel 을 찾아 그
taxel 에서 작용선에 내린 수선의 발이다(taxel 간격 이내 정밀도). 작용선이 모든 taxel 에서 `off_grid_tol`(3 mm) 이상 떨어지면
`tactile_status` 에 off_grid 비트가 선다(돔 끝·손가락 옆면 접촉; 격자 위 접촉의 실측 거리는 p90 1.3 mm). |F| < `f_min`(0.3 N) 이면 NaN.
토크의 F 방향 성분(비틀림 마찰)은 CoP 에 영향을 주지 않는다.

한 링크에 접촉이 둘 이상이면(물체 + 테이블을 동시에 누르는 squeeze, 컵 손잡이를 양면에서 감싼 손가락) 합력의 작용선은 두 접촉 사이를
지나 **단일 압력중심이 존재하지 않는다**. 이때 기하 패치 중심과 CoP 가 `cop_mismatch_tol`(6 mm) 이상 벌어지고 `cop_mismatch` 비트가 선다
(§5.5). 그 프레임의 CoP 는 "합력의 작용점" 이지 패드 압력의 중심이 아니다.

### 5.4 tactile_force 구조와 레이아웃

`tactile_force[t, f, i, :]` = 손가락 `f`(`finger_names` 순서), taxel `i`(0..119) 의 힘을 **taxel 로컬 프레임** [n, t1, t2] 성분으로 쓴 것.
`n` = 패드 바깥 법선(누를 때 양수), `t1` = 손가락 축 방향, `t2 = n × t1` 둘레 방향.

taxel 격자는 실기체 XHand 와 같은 **12(둘레) × 10(축)** 이고 평탄화 `index = circ*10 + axial`. 위치/프레임은 run 의
`assets/tactile/taxels_right.npz` (link2 로컬, m):

| 키 | shape | 설명 |
|---|---|---|
| `pos`, `normal`, `tan1`, `tan2` | (5,12,10,3) | taxel 중심, 바깥 법선, 축 접선, 둘레 접선 (link2 로컬) |
| `area` | (5,12,10) | taxel 면적 m² |
| `finger_order` | (5,) | **파일의** 손가락 순서 = `[index mid ring pinky thumb]` — 데이터셋 순서(thumb 부터)와 다르다. 반드시 이름으로 재정렬 |
| `link_prims` | (5,) | 링크 이름 (`right_hand_*_link2`) |

레이아웃은 손 USD 의 `*_soft` 패드 콜라이더 표면에서 생성됐다(2026-08-17). 손가락 4개는 −z 축(원점 = joint2), 엄지는 +x 축으로 뻗는다.
`isaacexec.tactile_model.TaxelLayout.load(path, finger_names)` 가 재정렬·평탄화를 해 준다. 재정렬한 레이아웃의 sha1 은 `robot_cfg.tactile.layout.sha1`.

### 5.5 분배 모델과 tactile_status

합력 `F`(링크 프레임)를 taxel 로 나눈다. 어느 경로든 **Σ_i f_i = F 가 정확한 항등**이다.

1. **geometry** (기본): 각 taxel 의 월드 위치에서 물체·테이블까지의 부호거리 `d_i` 를 구하고(물체 = 콜라이더 근사에 대응하는 볼록 조각
   합집합, 테이블 = 평면 z = 0.845), 최심 taxel 기준 상대 갭 `g_i = d_i − min d` 로 Winkler 탄성기초를 푼다:
   `k · Σ A_i · max(0, δ − g_i) = |F|` → `w_i = k A_i max(0, δ − g_i)`. 강체 침투 깊이는 기준 자세로 흡수되므로 δ 언더플로가 없다.
   `min d` 가 `on_pad_tol`(4 mm) 보다 크면 기하를 믿지 않고 2 로 간다(4 mm 인 이유: coacd 조각 vs PhysX cook 헐의 오프셋이 ycb_mug
   실측 +1.1~2.9 mm — 상대 갭이 이 상수 오프셋을 흡수한다). δ > `skin_h`(2 mm) 면 bottomed 비트(가중치는 유효).
2. **cop_kernel** (대체): `w_i = A_i · exp(−|p_i − cop|² / 2σ²)`, σ = `kernel_sigma`(3 mm), 3σ 밖은 0(`kernel_cutoff_sigma`).
   물체 기하가 없거나 격자에서 먼 접촉. 커널이 격자를 하나도 못 덮으면 최근접 taxel 하나에 전부 싣는다.

`f_i = (w_i / Σw) · F` 를 taxel 프레임 성분으로 저장한다. 모든 taxel 의 힘 방향은 합력과 같고(크기만 다름), 곡면 패드 가장자리
taxel 은 자기 프레임에서 접선 성분이 커 보일 수 있다. `k`, `h` 는 **가정값**(패치 크기만 정한다), `robot_cfg.tactile.model` 에 기록.

| 비트 | 값 | 의미 |
|---|---|---|
| contact | 1 | \|F\| ≥ `f_min`. 아래 비트는 이 비트가 있을 때만 의미 |
| geometry | 2 | 침투 기하(Winkler) 분배 |
| cop_kernel | 4 | CoP 가우시안 분배 (기하 없음/불신) |
| bottomed | 8 | Winkler δ > `skin_h` — 현재 파지력(엄지 50~60 N)에서는 접촉 프레임의 대부분에 선다(2026-09-17 ycb_mug 61~93 %). 가중치는 그대로 유효하고 "침하 모델의 명목 범위를 넘었다" 는 뜻일 뿐이다 |
| off_grid | 16 | 작용선–격자 거리 > `off_grid_tol` |
| cop_mismatch | 32 | geometry 분배인데 패치 가중 중심과 CoP 거리 > `cop_mismatch_tol` — 한 링크에 접촉이 둘 이상(§5.3). 합력은 맞지만 촉각 크기에 패드 밖 접촉분이 섞인다 |

`tactile_diag[t, f]` = [gap_min (m), 작용선–격자 거리 (m), δ (m)] — 열별로 해당 없으면 NaN(무접촉 / 기하 없음 / geometry 분배 아님).

### 5.6 항등식 검증

```python
lay = np.load('datasets/raw/<run>/assets/tactile/taxels_right.npz')
order = [list(lay['finger_order']).index(f) for f in ep['finger_names']]            # 이름으로 재정렬
n, t1, t2 = (lay[k][order].reshape(5, 120, 3) for k in ('normal', 'tan1', 'tan2'))
tac = ep['tactile_force']                                                             # (T,5,120,3)
F_back = (tac[..., :1] * n + tac[..., 1:2] * t1 + tac[..., 2:3] * t2).sum(axis=2)      # (T,5,3) 링크 프레임
assert np.abs(F_back - ep['fingertip_force']).max() < 1e-2                            # float32 저장 오차 이내
```

`tools/replay_episode.py --check-only` 가 같은 검사를 하고, 접촉 비트와 0/NaN 의 일관성, status 비율, PhysX 법선 채널과의
크기·방향 대조도 리포트한다.

### 5.7 한계 (학습 시 유의)

- 촉각은 **synthetic** 이다. taxel 인덱스와 실기체 10×12 인덱스의 대응은 캘리브레이션되지 않았고, 분배 모델의 `k`, `h` 는 가정값이다.
- 파지력이 실기체 센서 범위(taxel 당 수 N, 손끝 합 ≈ 25 N)를 넘을 수 있다 — 손 관절 토크 상한이 USD `maxForce` 300 N·m 로 사실상
  없기 때문(`ISAAC_PICKPLACE.md` 중력 절). 값의 스케일을 실기체에 맞추는 것은 별도 결정.
- 물체 기하는 PhysX 가 실제로 cook 한 헐이 아니라 그에 대응하는 볼록 합집합(convexHull 물체 → `simplified.obj` 헐 1개, 그 외 →
  `urdf/meshes` coacd 조각)이라 mm 단위 차이가 있다. 상대 갭이 이를 대부분 흡수한다.
- 관성항은 PhysX 링크 가속도로 제거하지만(§5.1) tip/back 링크 질량(≤ 6e-6 kg)은 무시하고, 가속도 값 자체도 서브스텝 순간값이다.
- 손바닥·link1 접촉은 어디에도 기록되지 않는다(손끝 5개만). 물체 힘평형이 손끝 힘만으로 닫히지 않을 수 있다.
- 한 링크에 접촉이 둘 이상인 프레임(`cop_mismatch`)은 CoP 가 압력중심이 아니고 촉각 크기에 패드 밖 접촉분이 섞인다 — 마스킹 권장.
- 값은 제어 스텝 마지막 물리 서브스텝의 순간값이다(20 Hz 계단 목표 때문에 스텝 내 요동이 있다).

## 6. 영상 / depth

- `videos/<cam>.mp4`: RGB, H.264 yuv420p, fps = `control_hz`, 프레임 수 = T, 해상도 = `camera_resolution_<cam>`(기본 640×480).
  압축 손실이 있다. 무손실이 필요하면 `record.rgb_npz: true` 로 `videos/<cam>_rgb.npz` (`rgb` (T,H,W,3) uint8).
- `videos/<cam>_depth.npz`: `depth` (T,H,W) uint16 **mm** (`distance_to_image_plane`), `depth_scale` 0.001 m/unit, `depth_max_m`
  (기본 5.0) 이상과 무효(NaN/inf/0 이하)는 **0**. 핀홀 역투영은 `camera_intrinsics_<cam>` + `camera_pose_<cam>`(ROS 광학축).
- 기본 카메라는 `head` 하나. `wrist_right`/`wrist_left` 는 USD 카메라 방향 문제로 기본 off (`ISAAC_PICKPLACE.md`).

## 7. 메타 파일

### meta.json (데모, driver `dataset_meta`)

| 키 | 의미 |
|---|---|
| `object`, `episode`, `grasp` | 물체 코드, 씬 번호(epNN), 파지 번호(gKK) |
| `language` | `{object_name, task}` 언어 라벨 |
| `num_frames` | T |
| `files` | `{상대경로: 종류}` — `episode`, `rgb:<cam>`, `depth:<cam>`, `rgb_lossless:<cam>` |
| `object_asset` | run 상대경로 `assets/<code>/mesh/simplified.obj` |
| `scale` | 메쉬 스케일 (m 단위 실물 크기 = 정규화 메쉬 × scale) |
| `collision_approximation` | convexHull \| convexDecomposition \| sdf |
| `object_physics` | `{mass, static_friction, dynamic_friction, com_mesh_origin}` |
| `object_pose_world` | 계획·실행 시작 시 물체 pose (7, wxyz) — 재생 reset 기준 |
| `place_xy` | 목표 놓기 위치 |
| `grasp_keyframes` | 플래너 키프레임(pregrasp/grasp/squeeze 의 wrist pose·손 q·팔 q; wrist 는 cuRobo ee_link 프레임 §3.3) |
| `execute` | `{success, lifted, placed, max_z_rise, place_err_xy, steps_executed}` |

spawn/reset/플래너 통계/시작 자세 등 전체 진단 meta 는 작업 폴더 `meta/<obj>/epNN/gKK/meta.json` 에만 있다.

### robot_cfg.json (run)

| 블록 | 내용 |
|---|---|
| `physics` | solver TGS, GPU dynamics off, `physics_dt`, `control_hz`, `frame_skip`, 중력 9.81 −Z |
| `right_arm` | `dof_names_canonical/physx`, `canonical_from_physx_index`, `home_q`, `drive`, `stiffness`, `damping`, `max_effort`, `max_velocity`, `lower`, `upper`, solver 반복수, `body_names`, `T_world_base`, `hand_stiffness_scale`, `self_collision`, `gravity`, `gravity_compensation`, `body_masses_kg`, `body_coms_local`, `hand_mass_kg`, `tcp_mass_kg`, `vel_frame`(속도 기준점·COM), `wrench_frame`(부호·기준점·지탱 질량) |
| `left_arm` | 같은 형식, 홈 유지 |
| `cameras` | 프림, 해상도, K, 초점거리, pose(world/ROS), rgb/depth 여부 |
| `scene` | `scene_usd`, `table_height` |
| `fingers` | `names`, `distal_links` (link2, tip) |
| `tactile` | `enable`, `fingertip_force`(출처·부호·프레임·기준점·관성항·중력 벡터), `fingers[]`(link, row, subtree_links, subtree_mass_kg, subtree_com_link), `layout`(source, sha1, 격자, 평탄화, finger/link 이름, 센싱 면적), `model`(skin_k, skin_h, on_pad_tol, f_min, off_grid_tol, kernel_sigma, sign, status_bits, 수식 설명), `object_geometry_mode`, `table_z` |

### schema.json (run)

`{'episode.npz': SPEC, 'videos/<cam>_depth.npz': DEPTH_SPEC, 'frame_convention', 'vel_reference', 'fingertip_force_source', 'tactile_sign'}`.
SPEC 항목은 `[shape, 단위, 프레임, 설명]`. 규약 키는 run 폴더만 봐도 데이터 세대를 알 수 있게 둔 것이다(구 run 은 해당 키가 없거나 null).

### episodes.csv (run)

열: `episode_id`(`<object>__epNN_gKK`), `path`(run 상대), `object_code`, `object_name`, `task`, `num_frames`, `scale`, `max_z_rise`,
`place_err_xy`, `cameras`(공백 구분). 성공 데모만, 물체마다 갱신.

### config.yaml

실행 당시 `config/pickplace.yaml` 사본. 재생은 이 파일을 읽어 중력·콜라이더·촉각 설정을 기록 당시와 같게 맞춘다.

## 8. 검증 도구

```bash
conda run -n bodex python -m tools.replay_episode datasets/raw/<run> --check-only     # 무결성 + 규약 + tactile 항등 (Isaac 불필요)
conda run -n isaac601 python -m tools.replay_episode datasets/raw/<run>/<obj>/ep00/g00 --video   # Isaac 재생, REPLAY RESULT: PASS k/n
/usr/bin/python3 -m tools.check_ft_physics datasets/raw/<run>                          # 손목/플랜지 wrench 물리 일관성, FT_PHYSICS RESULT
conda run -n isaac601 python -m tools.fingertip_tactile_spike                          # 손끝 힘/촉각 게이트 (기록된 plan 재실행), SPIKE RESULT
conda run -n isaac601 python -m isaacexec.bringup_check                                # G1~G7 (G7 = 손끝 힘 무접촉 0)
```

`--check-only` 는 데이터셋 폴더에 아무것도 쓰지 않는다. 재생 리포트는 작업 폴더 `meta/<obj>/epNN/gKK/replay_report.json`.
재생이 비트 단위로 맞으려면 시작 상태가 "정착 pose 재배치 + 속도 0" 이어야 하며 driver 는 k=0 파지도 그 절차를 거친다
(convexDecomposition 물체는 PhysX 자체 비결정성으로 수 mm 차이가 날 수 있다).

## 9. 변경 이력

| 날짜 | 변경 | 구 run 판별 |
|---|---|---|
| 2026-08-29 | 기록기 도입 (`trace.npz`, 구 형식 — 현재 도구로 못 읽음) | — |
| 2026-09-02 | `episode.npz` + `videos/` 형식, 데이터셋/작업 폴더 분리, 데모 meta 최소화, 오른팔 중력 on + 중력보상(wrist/tcp 자중 포함) | `robot_cfg.right_arm.gravity` |
| 2026-09-03 | `plan.npz` 를 데이터셋에서 제외, `grasp_keyframes` 를 meta 로 | meta `grasp_keyframes` |
| 2026-09-16 | `frame_convention: obs_before_action` (T +1, 종단 관측), `vel_reference: link_origin` | 두 키 없음 = 구 규약 |
| 2026-09-17 | `fingertip_force` 재정의(link2 joint 반력, 로컬, 법선+마찰, 손끝→환경), `fingertip_wrench`/`fingertip_cop`/`fingertip_pose` 추가, `tactile_force`(5,120,3)/`tactile_status`/`tactile_diag` 추가, 구 PhysX 채널은 `fingertip_physx_normal_force` 로 이름 변경, `assets/tactile/` 레이아웃 동봉, `robot_cfg.tactile` 블록 | `fingertip_force_source` 없음 = 구 의미 (월드, 법선만) |

측정치(비용, 활성 taxel 수, 파지력 분포, 수율)는 `ISAAC_PICKPLACE.md` 참조.

# Isaac Sim 6.0.1 + RB5/XHand Pick-and-Place 데이터 생성

브랜치 `feature/isaac601-rb5xhand-pick-place`. SAPIEN 기반 원본 파이프라인(rollout.py)을
Isaac Sim 6.0.1 + 서울대 제공 RB5+XHand 듀얼암 USD로 포팅하고, pick(+lift)을
pick-and-place(8단계)로 확장한 것. 오른팔 단독 사용.

## 아키텍처 (2-프로세스 파일 핸드오프)

```
driver.py (오케스트레이터, 아무 python)
 ├─ isaacexec/worker.py   [conda env: isaac601, Isaac Sim 6.0.1]
 │    씬 로드 → 물체 스폰/정착 → 상태 보고 → 궤적 실행(20 Hz 위치제어, 240 Hz 물리)
 │    → videos/<cam>.mp4 + episode.npz + 성공 판정 → 데이터셋 폴더(datasets/raw/<run>)
 └─ planner/worker.py     [conda env: bodex, py3.10 + BODex + cuRobo]
      BODex fc_right 파지 합성 → IK/충돌 필터 → cuRobo 8-스테이지 계획 → plan NPZ
```

두 conda env는 Python/torch 버전이 달라 한 프로세스에 공존 불가(선행 프로젝트
rb_xhand_data_gen과 동일한 이유). 통신은 `{run_dir}/rpc/`의 JSON 파일 RPC.

## 실행

```bash
cd /home/lee/sangtae/sanjaboo/UltraDexGrasp
python3 driver.py                              # batch1(10개) — 기본값
python3 driver.py --object-set batch2          # batch2(20개)
python3 driver.py --objects core_can_10c9a321485711a88051229d056d81db   # 임의 목록
```

오브젝트 배치는 `config/pickplace.yaml`의 `objects.codes_<이름>` 키로 관리하고
`--object-set <이름>`으로 고른다(기본 `batch1`). BODex 워밍업과 브링업 게이트 G4가 쓰는
대표 오브젝트는 배치와 분리된 `objects.warmup_code` — 배치를 바꿔도 게이트 결과는 불변.

### 씬 1개 = 파지 여러 개

한 에피소드(물체를 한 번 떨어뜨린 씬)에서 플래너는 **서로 다른 파지를 최대
`planner.num_plans`(기본 10)개** 계획하고, 드라이버는 그것을 전부 실행해 각각을 독립
데모로 저장한다. 파지·궤적 다양성이 목적이므로 "첫 성공에서 멈추기"는 하지 않는다.

- 후보 선별: EE와의 SE(3) 거리로 정렬 → **중복 제거**(이미 뽑은 파지와 위치
  `grasp_min_sep_pos`(2 cm) 미만 **그리고** 회전 `grasp_min_sep_rot_deg`(20°) 미만이면
  같은 파지로 보고 버림) → 앞에서부터 최대 `max_candidates_try`(20)개를 계획 시도해
  성공한 것 10개를 채운다. 필터를 끄려면 두 임계를 0으로.
- 모든 파지는 실행 전에 executor `reset`으로 물체를 **계획 당시 자세**로 되돌린다
  (2번째 이후는 직전 실행이 물체를 place 위치로 옮겨놨기 때문, 첫 파지는 replay 비트 재현을
  위해 — 2026-08-29부터). 복구 오차가
  `reset_drift_tol_pos`(5 mm) / `reset_drift_tol_rot_deg`(5°)를 넘으면 계획의 전제가
  깨진 것이므로 그 파지는 실행하지 않고 `reset_drift`로 기록한다.
- `run.successes_per_object`는 **성공 데모(파지) 누적 수**다(기본 10). 한 에피소드에서
  10개를 다 채우면 그 오브젝트는 에피소드 1회로 끝나고, 모자라면 다음 씬에서 더 채운다.

산출물: 데이터셋 `datasets/raw/<run_name>/<object>/epNN/gKK/{meta.json, episode.npz, videos/}` (파지 단위) +
작업 폴더 `outputs/pickplace/<run_name>/{summary.json, meta/<object>/epNN/[gKK/]{meta.json, plan.npz}}`.

**성공 데모만 데이터셋 폴더 `datasets/raw/<run_name>/<object>/epNN/gKK/` 에 남는다.** 실패한 파지는 산출물
전체(영상 포함)가 작업 폴더 `outputs/pickplace/<run_name>/failed/<object>/epNN/gKK/` 로 이동한다 — 디버깅용으로
보존하되 데이터셋에는 섞이지 않게. 따라서 학습 데이터는 `datasets/raw/<run_name>/*/ep*/g*/episode.npz` 글롭이나
`episodes.csv` 로 바로 뽑을 수 있다.
실패 사유는 `summary.json`의 `grasp_results` 와 각 `meta.json`의 `result` 필드
(`plan_failed:<stage>` / `exec_failed` / `reset_drift` / `reset_failed`) 참조.
파지 단위 `meta.json`의 `plan` 에는 그 파지의 랭크·SE(3) 거리·world 파지 포즈가 들어간다.

사전 게이트(선택):
```bash
conda run -n isaac601 python -m isaacexec.bringup_check   # BRINGUP RESULT: ALL PASS 확인
conda run -n bodex python planner/tools/validate_rb5_curobo.py  # VALIDATE_RB5 RESULT: ALL PASS
```

## 스테이지

| id | 이름 | 팔 | 손 (XHAND default 순서) |
|---|---|---|---|
| 0 | approach | 홈 → pregrasp (cuRobo, 테이블+물체 월드) | 홈 → 2/3-open |
| 1 | close | pregrasp → grasp (테이블 월드) | 2/3-open → BODex grasp q |
| 2 | squeeze | 정지 12스텝 | grasp q → squeeze q(외삽) |
| 3 | lift | +15 cm (테이블 월드) | squeeze 유지 |
| 4 | transport | place_xy로 수평 이동 | squeeze 유지 |
| 5 | lower | -13 cm (place_hover 2 cm) | squeeze 유지 |
| 6 | release | 정지 15스텝 | squeeze → 2/3-open |
| 7 | retreat | +12 cm | open 유지 |

approach는 테이블+물체 월드에서 한 번만 계획하고, close와 lift는 테이블 월드에서 1 mm
활성거리로 한 번만 계획한다. squeeze를 포함한 stage 0–3은 실행할 팔6+손12 궤적을 최대 관절
간격 0.02 rad로 조밀화해 테이블/물체 및 자기충돌을 다시 검사한다. lift는 계획과 실행 모두
squeeze q를 사용한다. 빈 월드나 다른 손 자세로 재시도하지 않으며, 충돌 후보는 다음 grasp
후보로 넘어간다.

성공 = lifted(z 상승 >0.08 m) AND placed(최종 xy가 place_xy ±0.10 m, z가 초기 정착
높이 ±0.06 m) AND 파지 전 물체 비이동.

## 에피소드 데이터 기록 (2026-08-29, 형식 개편 2026-09-02)

`isaacexec/episode.py`(기록기 + 실행 루프, Isaac 무관 numpy)와 `PickPlaceEnv.get_state()`가 매 제어
스텝(20 Hz)마다 기록한다. **스키마·파일 배치·규약은 `datasets/README.md` 가 단일 출처**이고 코드 쪽 정의는
`isaacexec/episode.py::SPEC`(→ run 의 `schema.json`).

- 폴더: driver 가 작업 폴더(`run.out_dir`: rpc/·로그·failed/·summary.json·meta/)와 데이터셋 폴더
  (`run.dataset_dir`: 성공 데모 + config/robot_cfg/schema/episodes.csv/assets)를 나눠 쓴다. 데이터셋 폴더엔
  실패도, 학습에 안 쓰는 것(수율 집계·진단 meta·계획 원본·검증 리포트)도 없다.
- 에피소드 디렉터리 = `meta.json` + `episode.npz`(float32 시계열, `action`/`state` 18차원 = 팔6‖손12, 물체·손목·tcp
  pose/속도, 관절 속도·토크, `wrist_wrench`/`tcp_wrench`, `fingertip_force`, `camera_pose_<cam>`, `stage_id`, 이름 목록) +
  `videos/<cam>.mp4` + `videos/<cam>_depth.npz`(uint16 mm). 계획 원본 `plan.npz` 는 명령이 `action` 과 겹쳐
  데이터셋에 안 남기고 작업 폴더 `meta/` 로 옮긴다(2026-09-03).
- 프레임 정렬(2026-09-16 변경): `execute_plan` 은 **캡처 → 스텝** 순서로 돌아, 프레임 `i` 의 state/영상이
  `action[i]` 를 넣기 **직전**의 관측이다(`frame_convention: 'obs_before_action'`, episode.npz·schema.json 에 기록).
  `(state[i], action[i])` 가 곧 BC 페어라 학습 쪽에서 shift 가 필요 없고, 종전에 없던 "첫 명령 직전" 관측이 0 프레임으로
  들어온다. 루프 끝에 종단 관측 1행(stage 8, action 은 직전 명령 반복)을 더 기록하므로 `T` 가 1 늘었다.
  `env.step` 이 스텝 끝에서 렌더하고 reset 직후에도 10회 렌더하므로 **렌더 비용은 그대로**다. 구 데이터는
  키가 없어 `'obs_after_action'` 으로 간주되며, `replay_episode` 가 자동 감지해 한 프레임 밀어 대조한다
  (구 run 의 `schema.json` 에도 마커를 넣어 뒀다). 변환기는 만들지 않고 새 run 부터 적용.
- F/T: `get_measured_joint_forces()` (39 링크 incoming joint 반력, 링크 로컬). `wrist_wrench` =
  `attach_right_hand` 고정조인트 행, `tcp_wrench` = `tcp_joint` 행. **별도 센서 프림 없음.** 두 조인트 모두
  `localPos1=0`/`localRot1=identity` 라 PhysX 값(자식 body 프레임·링크 원점 기준)이 곧 조인트 프레임 wrench —
  앵커 이동/회전이 필요 없다(IsaacLab `joint_wrench/kernels.py` 대조). 오른팔 중력이 켜져 있어 자중이 포함된다
  (정지 시 wrist 10.9339 N = 1.1146 kg·g, tcp 14.3346 N = (1.1146+0.3467) kg·g — `tcp` 는 USD 질량 0 이지만
  콜라이더 `tcp_ft_coupler_remeshed` 부피로 PhysX 가 0.3467 kg 을 파생한다. 실제 F/T 커플러 부품이라 그대로 둔다).
  close 단계는 빈 월드로 계획하므로
  손가락이 테이블을 누르는 데모가 있고, 그때 손목 반력이 100~300 N 으로 0.3 s 정도 지속된다. 실물이면 하드웨어
  컴플라이언스로 훨씬 작게 찍힐 힘이라, 데이터 필터링 지표로 쓸 수 있다(`replay_episode --check-only` 의 `wrist_force_max_N`).
- 손끝(2026-09-17 변경): `fingertip_force` 는 원위지 link2 의 **incoming joint 반력에서 서브트리 자중·관성을 뺀 접촉 합력**
  (법선+마찰, link2 로컬, 손끝→환경 부호) — 아래 "손끝 힘 + 촉각" 절. PhysX `RigidPrim(track_contact_forces=True)` 의
  link2+tip net contact force(월드, 법선만)는 `fingertip_physx_normal_force` 로 이름을 바꿔 계속 남긴다.
  `get_net_contact_forces(dt=physics_dt)` — dt 를 안 넘기면 스텝당 임펄스(N·s)가 나와 240배 작게 읽힌다.
  PhysX 텐서 API 는 센서 패턴이 리스트면 필터도 같은 길이의 리스트-of-리스트여야 한다(`[[]]*n`),
  안 맞추면 `sensor_count` NoneType 에러.
- 카메라: `record.cameras` 로 head / wrist_right(`right_arm/geom/tcp/tool_camera`) / wrist_left 각각 rgb/depth 토글.
  기본은 head 만(2026-09-02 결정). 스모크에서 확인: wrist_left 는 왼팔이 정지라 회색 정지 화면, wrist_right 는 USD
  tool_camera 방향이 손·물체 반대편(왼팔·벽)을 봐서 그대로는 쓸모가 없다 — 쓰려면 USD 의 tool_camera xform 을 손봐야 함.
  depth 는 `distance_to_image_plane` annotator → uint16 mm. K/pose 는 episode.npz 에 동봉(ROS 광학축 pose, 매 프레임).
- `link_wrench (T,39,6)` 은 `record.link_wrenches: true` 일 때만 (기본 off; episode.npz 용량 절반이 이것).
- 판정: `judge()` 는 lifted ∧ placed ∧ ¬moved_early ∧ **z_rise_ok**(`pickplace.max_z_rise_success` 0.5 m). 2026-09-02
  기존 성공 데모 208개 중 3개가 물체가 ~1 m 튀어오른 물리 폭발인데 성공으로 찍혀 있어 추가(정상 데모 최대 0.23 m).
- 파지 키프레임(pregrasp/grasp/squeeze 손목 world pose·손 q·팔 q)은 데이터셋 `g*/meta.json` 의 `grasp_keyframes`
  (2026-09-03 이전엔 `plan.npz` `key_*`). 데이터셋 `g*/meta.json` 은 학습·재생용 최소 키만(driver `dataset_meta`,
  2026-09-02) — spawn/reset/플래너 통계/시작 자세를 담은 전체 meta 는 작업 폴더 `meta/<object>/ep{N}/[g{K}/]meta.json`
  에만 있고, 씬(`ep{N}/`) 단위 meta 는 데이터셋에 안 쓴다.
- 언어 라벨: `objects.labels_by_code` / 코드명 휴리스틱 + `record.task_template` → meta `language`.
- 에피소드 목록 `episodes.csv` 는 driver 가 물체마다 갱신(stdlib csv).

비용(can 1개, 227 프레임, 구 형식 측정): head rgb+depth 78 ms/프레임·데모당 7 MB, head+손목 1개 85 ms/프레임·22 MB.
카메라 3개(rgb+depth, 640×480) 스모크 측정(2026-09-02, can, 227 프레임): 실행+저장 약 105 ms/프레임, 데모당 16 MB
(head_depth 6 MB, wrist_right_depth 8~9 MB, wrist_left_depth 1 MB — 왼손목은 정지 화면이라 압축이 잘 됨, mp4 3개 0.6 MB, episode.npz 0.1 MB).

검증: `tools/replay_episode.py` — `--check-only`(파일 무결성 + 데이터셋 요약, numpy 있는 python) / Isaac 재생(같은
복구 reset → `action` 재실행 → 물체·관절·손목 오차, 성공 판정 대조, `REPLAY RESULT:` 라인). 리포트 `replay_report.json`
(과 `--video` 의 `replay_<cam>.mp4`)은 데이터셋이 아니라 작업 폴더 `meta/<object>/ep{N}/g{K}/` 에 쓴다 —
계획 원본 `plan.npz` 옆이라 "명령 == 계획" 교차검증도 거기서 된다. `--report-dir` 로 바꿀 수 있다.

## 좌표/조인트 규약 (지뢰밭 — 전부 이름 기반)

- 손 조인트 순서: **XHAND default** = [thumb_bend, thumb_rota1, thumb_rota2, index_bend,
  index1, index2, mid1, mid2, ring1, ring2, pinky1, pinky2] (`right_hand_` 접두).
  plan NPZ에 이름 배열 동봉; executor는 `build_canonical_index`로 PhysX BFS 순서에 매핑.
- GraspSynthesizer의 `bodex_2_sim_q_idx`(SAPIEN 순서 퍼뮤테이션)는 identity로 무력화
  → BODex 순서(=XHAND default) 유지.
- BODex 손목 출력 = 구 UR5E+XHand URDF의 손 루트 링크(`base`) world pose.
  SNU URDF의 `right_hand_link`(cuRobo ee_link)로는 상수 변환
  `T_world_rhl = T_world_oldbase @ X` (X는 `asset/curobo_rb5/bodex_wrist_offset.json`,
  두 URDF의 zero-q FK 핑거팁 패리티로 수치 검증).
- cuRobo는 로봇 베이스 프레임(URDF 루트 `base`=페데스탈, 월드 원점 RotZ(-90°))에서 동작.
  가상 조인트 잠금 방식 대신 목표/월드를 `inv(T_world_base)`로 변환(브링업 게이트 G2에서
  T 실측 검증). 테이블 상판 z=0.845 (URDF의 base→link0 오프셋과 일치).
- USD 조인트 수치는 deg, 런타임 rad — `isaacexec/robot_const.py`가 rad 단일 소스.

## 중력 + 중력보상 (2026-09-02)

손목/플랜지 F/T 가 실센서처럼 자중을 읽도록 오른팔 링크 중력을 켰다(`sim.gravity`). 위치 PD 만으로는 팔이
처지므로 PhysX generalized gravity force(`Articulation.get_generalized_gravity_forces`)를 매 물리 서브스텝
`set_joint_efforts` 로 더한다 — actuation force 는 드라이브 힘에 가산되고 `maxForce` 로 잘리지 않으며
`world.stop()` 에서 지워지므로 매 서브스텝 재인가한다(`PickPlaceEnv._apply_gravity_ff` / `_physics_substeps`).

**토크 한계 처리**: cuRobo 는 위치 궤적만 주고(`plan.npz` = `arm_q`/`hand_q`) 토크 한계를 보지 않는다
(`rb5_xhand_right.yml` 은 `max_acceleration`/`max_jerk` 만 씀). 실행은 USD 저작 drive `maxForce` 를 쓴다 —
팔 150·150·100·50·50·50, 손 300 N·m. **URDF 의 `effort` (팔 10 N·m, 손 1.1/0.4 N·m)는 어디서도 쓰이지 않는다.**
팔 10 N·m 는 물리적으로도 불가능한 플레이스홀더다(자중 유지에만 어깨 38.58 N·m 필요).

손 `maxForce` 300 N·m 는 **실제로는 한 번도 안 걸린다** — 20 데모 파지 구간 실측 손 관절 토크 최대는 11.98 N·m.
명령 토크 `kp·(q_cmd−q) − kd·q̇` 에서 kp·오차만 보면 4406 N·m 지만 손가락이 빠르게 움직이는 동안 kd·q̇(kd=1146)가
대부분 상쇄한다. 문제는 상한이 안 걸린다는 것 자체다: 실측 관절 토크가 URDF 모터 한계의 **2~12배**
(thumb_rota_joint1 11.98 vs 1.1 = 10.9배, index_bend 4.89 vs 0.4 = 12.2배). 모멘트암 ~0.04 m 를 곱하면 손끝 힘
40~120 N 이 나오고, 실제 XHand 촉각 센서 범위는 0.1~25 N 이다. 고칠 지점은 강성(kp=22918 N·m/rad = USD 100 N·m/deg
×180/π ×4)이 아니라 **`max_effort` 를 URDF 값(1.1/0.4 N·m)으로 내리는 것** — 그러면 현재 토크가 곧바로 잘린다.
단 무거운 물체를 놓칠 수 있어 수율 A/B 가 필요하고, `hand_stiffness_scale: 4.0` 도 같이 재검토해야 한다(보류 중).
피드포워드 τ_g 는 actuation force 라 `maxForce` 에 **잘리지 않는다**(실측: `maxForce` 를 1 N·m 로 낮춰도 자중
38.58 N·m 를 버티고 EE 이동 0.00 mm). `maxForce` 는 PD 성분만 제한한다.

`conda run -n isaac601 python -m tools.gravity_ft_spike` 실측 (물체 없는 홈 자세, 40 제어스텝 홀드):

| 조건 | EE 처짐 | max\|q-home\| | wrist \|F\| |
|---|---|---|---|
| 중력 off (옛 기본) | (기준) | — | 0.0000 N |
| 중력 on, 보상 없음 | 0.996 mm | 1.716 mrad | 10.934 N |
| 중력 on + feedforward | **0.012 mm** | **0.051 mrad** | 10.9339 N |

정역학은 링크 질량·COM·pose 로 독립 계산한 값과 소수점 이하까지 일치한다(cos = +1.00000, `|dT| < 5e-6` N·m):
wrist 10.9339 N = 손 1.1146 kg × g, tcp 14.3346 N = (손 + tcp 커플러 0.3467 kg) × g. 정지 시 `arm_tau` 는
`arm_tau_ff` 와 정확히 같다. 브링업 게이트 `G6_gravity_statics` 가 이 값을 매번 재확인한다.

수율 A/B (같은 코드·seed 11, 3물체 × 4플랜): 중력 on 9/10, off 8/10 — 저하 없음. `--check-only` 는
정착 구간(stage 8) 중앙값 `wrist_force_rest_N` 을 찍는다: on 은 9/9 전부 10.934 N(= 손 자중), off 는 8/8 전부 0.0 N.
(이동 중엔 관성 때문에 `|f|` 가 자중보다 작아지는 게 정상이라 전체 최소값으로는 판정하지 않는다.)

스모크(`rec_smoke_grav`, core_can): 정착 구간 `|f|` = 10.930 N(= 손 자중), 이송 중 거의 정지한 프레임 11.5 N
(= 손 + 물체), 추종 오차 0.193 rad 로 중력 off 기준선과 동급, replay 비트 일치(0.00 mm). 중력 off 로 기록된
옛 run 은 자기 `config.yaml` 의 `disable_robot_gravity` 로 그대로 재생된다(3/3 비트 일치 확인).

## 손끝 힘 + 120 taxel 촉각 (2026-09-17)

요구 항목 "fingertip force(압력중심 기준 합력, 손가락당 벡터 1개)" 와 "tactile array 120D per finger" 를 채웠다.
구현은 `isaacexec/tactile_model.py`(순수 numpy) + `PickPlaceEnv._fingertip_state`, 스키마 설명은 `datasets/README.md` §5.
**순수 관찰자**다 — 물리 설정·콜라이더·뷰를 추가하지 않고 PhysX 가 이미 계산한 값만 읽는다.

**왜 PhysX 접촉 리포트가 아니라 joint 반력인가.** 2026-09-15 스파이크(`tools/contact_api_spike.py`, run `ft_validate_0915`)에서
텐서 `get_net_contact_forces` 와 full contact report 의 손가락 값은 법선 성분뿐이고, SDF 패드–물체 쌍의 마찰 앵커 임펄스가 0 으로
나왔다(마찰/법선 1.6e-4). 그 값으로는 파지 중 물체 힘평형이 7~37 N 모자랐다. 반면 link2 의 incoming joint 반력(`get_measured_joint_forces`
행 — `wrist_wrench` 와 같은 경로)은 서브트리(link2 + tip + rotaback_link2)에 걸리는 모든 외력의 합이라, 자중과 관성을 빼면 접촉 wrench 가
법선+마찰 포함으로 정확히 나온다: `F = F_j + m_sub (g − a_com)_local`, `M = T_j + c_sub × (m_sub (g − a_com)_local)`.
link2 joint 의 `localPos1=0`/`localRot1=identity` 를 USD 에서 실측했고, 무접촉 홈 자세에서 측정 반력이 서브트리 정역학과 소수점
5자리까지 일치해 잔차가 정확히 0 이다(`fingertip_tactile_spike` T1, 브링업 G7). 관성항은 PhysX `get_link_accelerations`(COM 선가속도)로
뺀다 — 안 빼면 엄지(0.037 kg)가 빠른 접근 중 0.22~0.25 N 을 "접촉" 으로 읽는다.

**채널.** `fingertip_wrench (T,5,6)` 원값, `fingertip_force (T,5,3)` link2 로컬·손끝→환경, `fingertip_cop (T,5,3)` 작용선 ∩ taxel 격자,
`fingertip_pose (T,5,7)`, `tactile_force (T,5,120,3)` taxel 프레임 [n,t1,t2], `tactile_status (T,5)` 비트, `tactile_diag (T,5,3)`.
레이아웃은 2026-08-17 생성분 `asset/tactile/taxels_right.npz`(`*_soft` 패드 표면, 12 둘레 × 10 축, 손가락 순서를 이름으로 재정렬)를
그대로 쓰고 run 의 `assets/tactile/` 로 복사한다. 촉각은 합력 F 를 taxel 침투 기하(Winkler, 최심 taxel 기준 상대 갭)로 나눈 **합성**
신호이며 어느 경로든 Σ_i f_i = F 가 항등이다. 물체 기하는 콜라이더 근사에 대응하는 볼록 합집합(convexHull → simplified 헐 1개,
convexDecomposition → coacd 조각 69개) — PhysX cook 헐과 +1.1~2.9 mm 오프셋이 있어(ycb_mug 실측) `on_pad_tol` 을 4 mm 로 두고
상대 갭이 흡수하게 했다.

**검증 (`conda run -n isaac601 python -m tools.fingertip_tactile_spike`, ft_validate_0915 의 can g00 + mug g00/g02 계획 재실행):**

| 항목 | 결과 |
|---|---|
| 무접촉 홈 잔차 | 5 손가락 모두 0.0000 N (원값 0.18/0.37 N = 서브트리 자중) |
| PhysX 법선 채널 대조 (\|F_physx\| > 2 N 프레임) | cos(F, −F_physx) 중앙값 0.93~0.95, \|F\|/\|F_physx\| 중앙값 1.03~1.06 (마찰만큼 큼), 어긋난 프레임 0 |
| 들어 올린 can 정지 파지 물체 힘평형 | 손끝 5개 합력 + m g 잔차 0.08 N / Σ\|F\| 134 N = 0.06 % (관성 보정 전 0.28 N) |
| approach(무접촉) 최대 \|F\| | 0.000 N (관성 보정 전 엄지 0.25 N) |
| 촉각 Σ 항등 | 상대오차 6e-8 |
| 분배 경로 | geometry 99~100 %, 활성 taxel 중앙값 12~24 개, bottomed(δ > 2 mm) can 20 % / mug 51~86 % (파지력이 커서), off_grid mug g00 30 %(엄지 돔 끝 접촉), cop_mismatch can 1 % / mug 21~55 % |
| 관찰자 불변 | 별도 프로세스 3회(on/off/on) can 계획 재실행: object_pose·state·wrist_wrench **비트 동일** (0.0000 mm). 같은 프로세스 안 반복은 그 자체로 1.5 mm 비결정 |
| 비용 | get_state 0.51 → 0.64 ms (+0.13 ms/스텝) |
| 파지력 | can: 엄지 중앙값 66 N, 나머지 15~22 N. mug: 엄지 51~59 N, 접촉 손가락 8~40 N (실기체 범위 밖 — 기존 결론과 동일) |

`cop_mismatch` 비트: 한 링크에 접촉이 둘이면(squeeze 중 물체+테이블, 컵 손잡이 양면) 합력의 작용선이 두 접촉 사이를 지나 기하 패치
중심과 CoP 가 10~17 mm 벌어진다 — 단일 압력중심이 없는 물리적 상황이라 플래그로 남기고 분배는 기하를 따른다(합력은 유지).
mug g00 의 중지는 lift/transport 내내 이 상태였다(손잡이 안쪽 파지). 학습에서는 마스킹을 권장한다.

한계: taxel 인덱스 ↔ 실기체 대응 미캘리브레이션, `k`/`h` 가정값, 손바닥·link1 접촉 미기록, 파지력 스케일 실기체 초과(별도 A/B 필요).

스모크(`smoke_tactile_mug`, ycb_mug 1씬 2파지, 2026-09-17): 2/2 성공, `--check-only` PASS(Σ 항등·접촉/0 일관성), `check_ft_physics`
PASS 13/13, transport 중 엄지 55 N·나머지 19~23 N, PhysX 법선 대비 cos 0.92~0.94. **convexDecomposition 물체(ycb_mug)의 Isaac 재생은
기록과 비트 일치하지 않는다** — 2026-09-15 에 이미 2.3~3.4 mm 로 확인된 기존 현상이고, 이날 g00 은 첫 접촉(프레임 63) 이후 갈라져
컵이 손안에서 97° 돌아 최대 65 mm 차이(판정은 둘 다 성공). 원인이 새 관찰자가 아님은 (1) 별도 프로세스 재생 2회가 서로 0.000 mm 로
동일하고 (2) can 은 tactile on/off/on 3회가 비트 동일한 것으로 확인. 남는 차이는 기록 프로세스(저작 1회 후 pose-only 재배치)와
재생 프로세스(새로 저작) 사이 PhysX 내부 상태(다중 헐 접촉 처리 순서)로 보이며, convexHull 물체에는 나타나지 않는다.
driver 를 통째로 돌리는 on/off A/B(`smoke_tactile_off`, 같은 seed·씬)는 **플래너가 run 마다 다른 후보/개수(2개 vs 1개)를 내** 궤적을
직접 비교할 수 없었다 — 관찰자 불변의 근거는 위의 별도 프로세스 재생 비교다.

## Isaac 6.0.1 특이사항 (sibling M0-M2에서 이월, 6.0.1 재검증 완료)

- `isaacexec/sim_app.py`: libstdc++ 프리로드 + `-h/--help` argv 실드 + EULA. kit이
  stdout/exit code를 삼키므로 게이트는 `... RESULT: ALL PASS` 라인으로 판정.
- 씬 로드 시 Newton* 스키마 제거(순수 PhysX), 로봇 링크 중력 = `sim.gravity`(오른팔 on + feedforward 보상,
  왼팔 off; 옛 키 `disable_robot_gravity` 하위호환),
  양팔 self-collision **비활성**(v3 에셋의 index 콜라이더 결함 회피; cuRobo가 담당),
  손 드라이브 stiffness ×4 (저작값 부족 실측).
- 갓 저작한 rigid body는 1 물리스텝 커밋 전 pose 쓰기 무시 → 저작 직후 1스텝.
- (물체,스케일)당 1회만 저작, 이후 pose-only 리셋.

## 에셋

- 로봇: `asset/robot_usd/rb_xhand_dual_scene/` ← `rb_xhand_dual_v3(sdf_mesh).zip` 원본
  (수정 없음 — 런타임 세션 레이어에서만 조정). 대형 USD는 gitignore.
- cuRobo: `asset/curobo_rb5/` (SNU `rb_xhand_right_arm.urdf` 사본 + 자동 생성 스피어 +
  robot cfg YAML; 생성기는 `planner/tools/gen_spheres.py`).
- 물체: `asset/object_mesh/BODex/DGN_2k/processed_data` (2397개), 선정 목록은
  `config/pickplace.yaml`의 `objects.codes_batch1`(10개) / `codes_batch2`(20개).
  안정 자세/스케일은 각 오브젝트의 `info/tabletop_{pose,scale}.json` 사용.
  **자기 물체 추가**: `tools/import_object.py`로 같은 레이아웃을 만들어 `asset/object_mesh/custom/`
  (`objects.extra_roots`)에 두고 `objects.scale_by_code` / `collision_by_code` / `codes_<set>`에
  등록 — 절차·파일 의미·예시는 `docs/adding_objects.md`.
  batch2 선정 필터: `scale_preferred`(0.08)가 `tabletop_scale` 범위 안이라 클램핑이
  필요 없고, 선택된 안정 자세로 회전시킨 메시의 파지폭(수평 최소 변)이 3–9 cm,
  높이 ≤ 16 cm — 이 조건을 만족하는 1169개 중 batch1과 겹치지 않는 20개 카테고리에서
  1개씩(실물 스캔 계열 bigbird/kit/mujoco 우선).

## 결과 — batch1 (2026-08-14, run `full_10obj_v2`, seed 7)

**10/10 오브젝트 성공** — bottle, can, mug, bowl, jar, cereal box, sugar box, book,
potted meat can, cracker box 각각 성공 에피소드 1개 이상 확보 (place 오차 0.7–2.8 cm,
에피소드당 11 s / 220스텝 내외). 총 22 에피소드 시도(성공 10, 파지 슬립·조기 접촉 8,
계획 불가 4). 산출물: `outputs/pickplace/full_10obj_v2/` (오브젝트별
`demo_*_True.mp4` + `plan.npz`(20 Hz 관절 궤적, 스테이지 경계) + `trace.npz`(실행 중
qpos/물체 자세) + `meta.json`(파지 랭크·정착 자세·성공 판정)). 실패 12 에피소드는
`full_10obj_v2/failed/` 아래로 분리 보관.

실패 12건의 내역: `plan_failed` 5건은 cuRobo가 후보 83–86개 전부에서 궤적을 못 찾은
경우로 영상이 없다(실행 자체를 안 함). `exec_failed` 7건 중 5건은 stage 0/1에서
`check_object_moved`(1 cm / 10°)에 걸려 49–59스텝 만에 중단된 조기 접촉 — 영상이
2.5–3 s 로 짧고 "잡다 마는" 것처럼 보이는 게 정상이다. 나머지 2건(sem_Book)은
207–208스텝 완주했지만 물체가 0.7 cm 이하로만 떠 파지 슬립으로 판정됐다.

## 결과 — batch2 (2026-08-14, run `batch2_20obj`, seed 11)

**20/20 오브젝트 성공** — batch1과 겹치지 않는 20개 카테고리(`codes_batch2`) 각각
성공 에피소드 1개. place 오차 0.5–8.2 cm(평균 3.0 cm), 에피소드당 11.4 s / 207–209스텝.
총 34 에피소드 시도(성공 20, `exec_failed` 11, `plan_failed` 3). 파이프라인/설정은
batch1과 동일 — 오브젝트 목록만 교체했고 코드 수정 없이 통과했다.

13개 오브젝트는 ep00 한 번에 성공했고, 나머지 7개가 재시도를 썼다(최대는 sem_Candle의
ep04). 성공 파지의 `grasp_rank`는 0–4, 필터 생존 후보는 66–95개. 성공 20건 중
scale 0.06 폴백(ep3+)으로 넘어간 것은 sem_Candle 1건뿐이고 나머지는 0.08이다.

실패 14건은 batch1과 같은 성격이다: `plan_failed` 3건은 cuRobo가 후보 전부에서 궤적을
못 찾은 경우(s0_approach 1, s3_lift 2)로 영상이 없다. `exec_failed` 11건 중 8건은
`moved_early`(파지 전 물체 접촉), 3건은 완주 후 파지 슬립·place 오차 초과다.

## 결과 — batch2 파지 10개/씬 (2026-08-16, run `batch2_top10`, seed 11)

씬당 파지 1개 → **최대 10개**로 바꾼 뒤의 첫 전체 실행. 오브젝트 목록·시드는
`batch2_20obj`와 동일(같은 스폰 자세 재현)하고 코드/설정만 바뀌었다.

**20/20 오브젝트 성공, 성공 데모 297개** (시도 352, 84.4%). 36 에피소드, 약 3.5시간.
오브젝트당 성공 10–19개(중앙값 15) — 기존 실행의 오브젝트당 1개 대비 15배.
place 오차 중앙값 1.8 cm(0.5–7.0), 파지당 사이클 ~29 s, 씬당 계획 ~11 s.

- 계획: 36 에피소드 중 31개가 10개를 다 채웠다(나머지도 8–9개). 후보 81–95개 →
  다양성 선별 20개 → 중앙값 12회 시도로 10개 확보. **`plan_failed` 0건** — 예전엔
  상위 5개 안에서 못 찾으면 에피소드를 통째로 버려 3건이 났는데, 이제 선별 목록을
  끝까지 훑어 성공분만 모으므로 이 실패 모드가 사라졌다.
- 자세 복구: `reset_drift` **0건**, 복구 오차 전 구간 `[0.0, 0.0]`. 이미 정착한 자세로
  다시 스폰하므로 물리가 그대로 재현된다 — 2번째 이후 파지도 계획 전제가 유지된다.
- 다양성: 씬 내 파지 쌍 1114개의 위치 차이 중앙값 8.0 cm(최소 0.62), 회전 중앙값
  37°(최소 3.1°), 필터 위반 쌍 0. 파지 시점 팔 관절은 쌍별 최대관절 차이 중앙값 100°대로
  궤적 자체가 다르다.
- 실패 55건은 전부 `exec_failed`: `moved_early` 33, 파지 슬립 11, place 오차 초과 11.
  다양한 파지를 다 실행하니 아슬아슬한 것도 섞이며, 전부 `failed/` 아래로 분리된다.

## 결과 — accessory 실물 식기 3종 (2026-08-29, run `accessory_20260829`, seed 11)

사용자 메시(`/home/lee/Downloads/rb_xhand/accessory`, YCB bowl/mug/plate 스캔)를
`tools/import_object.py`로 변환해 **실물 크기**(`objects.scale_by_code`)·`convexDecomposition`
콜라이더로 실행한 첫 배치. 절차와 상세 수치는 `docs/adding_objects.md`.

**bowl 10/20, mug 12/20, plate 4/50 성공** (성공 데모 26개, place 오차 중앙값 1.9–3.4 cm).
bowl/mug는 에피소드 2개로 목표 10개를 채웠고, plate(높이 2.8 cm·지름 26 cm — `tabletop_scale`
규약 밖)는 접근 중 림 접촉(`moved_early` 26)과 핀치 슬립(19)으로 낮다. 이 배치를 위해 추가한
것: 플래너 lift 폴백(위 스테이지 절 참고; bowl은 19/20 시도가 폴백으로 계획됨), 복구 reset에
콜라이더 근사 전달(없으면 convexHull로 재저작돼 bowl이 정착 실패 → `reset_drift`).

## 결과 — ycb_mug + 손끝 힘/촉각 (2026-09-17, run `ycb_mug_tactile_20260917`, seed 11)

`/usr/bin/python3 driver.py --config outputs/run_configs/ycb_mug_tactile_20260917.yaml --objects ycb_mug --run-name ycb_mug_tactile_20260917 --seed 11`
(기본 설정 + `episodes_per_object 8`, `successes_per_object 30`; 데이터셋 `datasets/raw/ycb_mug_tactile_20260917`, 작업 폴더 `outputs/pickplace/ycb_mug_tactile_20260917`).

| 항목 | 값 |
|---|---|
| 씬 / 파지 시도 / 성공 데모 | 6 / 41 / **35** (85 %; 실패 6 = 전부 exec_failed, 씬 단위 6/6 성공) |
| 프레임 | 7,983 (데모 중앙값 228 = 계획 207 + 홀드 20 + 종단 1), 6.7 분 @ 20 Hz |
| 용량 | 241 MB (head rgb mp4 + depth npz; episode.npz 중앙값 0.28 MB — 촉각 (T,5,120,3) 포함) |
| `--check-only` | PASS 35/35 (Σ 촉각 항등, 접촉/0/NaN 일관성, 프레임 규약, 속도 기준점 0.05 mm, 손목 정착 10.934 N) |
| transport 중 손끝 \|F\| | 엄지 중앙값 50 N (데모별 12~137 N), 나머지 접촉 손가락 중앙값 20 N; 접촉 손가락 수 2~5 (중앙값 3~4) |
| 촉각 status (접촉 프레임, 데모 중앙값) | geometry 100 %, cop_kernel 0 %, bottomed 65 %, off_grid 8 %, cop_mismatch 17 % |
| approach 최대 \|F\| | 0.000 N (35 데모 전부 — 관성 보정 후 무접촉 잔차 없음) |
| 그림 | `tools/plot_fingertip_tactile.py` → 작업 폴더 `meta/ycb_mug/epNN/gKK/fingertip_tactile.png` 35장 |

수율 비교: accessory_20260829 의 mug 12/20(60 %) → 이번 35/41(85 %). 촉각 관찰자는 물리를 바꾸지 않으므로 차이는 씬 샘플(seed 11 의
다른 자세/위치)과 파지 후보 차이다. 실행 속도는 mug(convexDecomposition 64 헐 + SDF 패드) 가 스텝당 300~400 ms 로 can(80 ms)보다
느리다 — 촉각 계산은 0.14 ms 라 무관.

## 1차 batch1 실행에서 잡은 실패 패턴

1차 실행(성공 2/10)에서 잡은 실패 패턴: ① grasp/lower/retreat 목표에서 잠긴 손가락이
테이블 활성거리(1 cm) 안 → 해당 스테이지 빈 월드(원본 관행), ② 원통 물체 정착 지터
→ 임계 완화, ③ 파지 슬립 → 물체 마찰 1.5/1.3 + 에피소드 5회·ep3+ 스케일 0.06 폴백.

## 알려진 제약

- warp 1.15에는 `wp.torch` 서브모듈이 없어 bodex/curobo `world_mesh.py`의 구 API 호출을
  런타임 심으로 해결(`planner/pickplace_planner.py:_shim_warp_torch`) — third_party 무수정.
- 왼팔은 홈 유지만(계획/충돌 모델 미포함; place 영역 x<0.75로 좌팔과 35 cm 이상 이격).
- v3 에셋 좌손 콜라이더 부재/우손 index 콜라이더 오배치는 SNU 측 수정 대기 —
  본 파이프라인은 우손 sim self-collision off + cuRobo 스피어 모델로 우회.

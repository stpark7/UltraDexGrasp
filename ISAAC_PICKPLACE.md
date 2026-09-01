# Isaac Sim 6.0.1 + RB5/XHand Pick-and-Place 데이터 생성

브랜치 `feature/isaac601-rb5xhand-pick-place`. SAPIEN 기반 원본 파이프라인(rollout.py)을
Isaac Sim 6.0.1 + 서울대 제공 RB5+XHand 듀얼암 USD로 포팅하고, pick(+lift)을
pick-and-place(8단계)로 확장한 것. 오른팔 단독 사용.

## 아키텍처 (2-프로세스 파일 핸드오프)

```
driver.py (오케스트레이터, 아무 python)
 ├─ isaacexec/worker.py   [conda env: isaac601, Isaac Sim 6.0.1]
 │    씬 로드 → 물체 스폰/정착 → 상태 보고 → 궤적 실행(20 Hz 위치제어, 240 Hz 물리)
 │    → head_camera MP4 + trace NPZ + 성공 판정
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

산출물: `outputs/pickplace/<run_name>/<object>/epNN/meta.json` (씬 단위 메타) +
`.../epNN/gKK/{plan.npz, demo_*_True.mp4, trace.npz, meta.json}` (파지 단위) +
`summary.json`.

**성공 데모만 `<object>/epNN/gKK/` 에 남는다.** 실패한 파지는 산출물 전체(영상 포함)가
`<run_name>/failed/<object>/epNN/gKK/` 로 이동한다 — 디버깅용으로 보존하되 데이터 글롭에는
섞이지 않게. 따라서 학습 데이터는 `outputs/pickplace/<run_name>/*/ep*/g*/demo_*.mp4` 로
바로 뽑을 수 있고, `failed/` 는 한 단계 더 깊어 이 글롭에 걸리지 않는다.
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

## 에피소드 데이터 기록 (2026-08-29)

`isaacexec/episode.py`(기록기 + 실행 루프, Isaac 무관 numpy)와 `PickPlaceEnv.get_state()`가 매 제어
스텝(20 Hz)마다 아래를 기록한다. 스키마는 `TRACE_SCHEMA`(→ run 의 `trace_schema.json`), 항목별 대응표는
`docs/how_ultradexgrasp_works.md` §7.

- 관절: 팔6/손12 위치·속도·토크(`get_measured_joint_efforts`) + 명령, 왼팔 18 측정/명령.
- 링크: 물체·`right_hand_link`(손목)·`tcp`(플랜지) pose + 선/각속도.
- F/T: `get_measured_joint_forces()` (39 링크 incoming joint 반력, 링크 로컬). `wrist_wrench` =
  `attach_right_hand` 고정조인트 행, `tcp_wrench` = `tcp_joint` 행. **별도 센서 프림 없음.** 로봇 중력이
  꺼져 있어 자중 성분은 없다(정지 시 정확히 0, lift 중엔 물체 무게+관성만). close 단계는 빈 월드로 계획하므로
  손가락이 테이블을 누르는 데모가 있고, 그때 손목 반력이 100~230 N 으로 0.3 s 정도 지속된다(rec_smoke g00:
  엄지 원위지가 테이블에 1 cm 박히고 thumb_rota_joint2 가 하한 -10° 를 넘어 -27° 까지 밀림; 팔 토크 60 N·m 로
  정역학 일치). 실물이면 하드웨어 컴플라이언스로 훨씬 작게 찍힐 힘이라, 데이터 필터링 지표로 쓸 수 있다
  (`replay_episode --check-only` 의 `wrist_force_max_N`).
- 손끝: `RigidPrim(track_contact_forces=True)` 로 손가락 원위지 link2+tip net contact force(월드).
  `get_net_contact_forces(dt=physics_dt)` — dt 를 안 넘기면 스텝당 임펄스(N·s)가 나와 240배 작게 읽힌다.
  `*_tip` 링크는 콜라이더가 없어 tip 고정조인트 반력은 항상 0 — 기록하지 않는다.
  PhysX 텐서 API 는 센서 패턴이 리스트면 필터도 같은 길이의 리스트-of-리스트여야 한다(`[[]]*n`),
  안 맞추면 `sensor_count` NoneType 에러.
- 카메라: `record.cameras` 로 head / wrist(`tcp/tool_camera`) 각각 rgb/depth 토글. depth 는
  `distance_to_image_plane` annotator → uint16 mm `depth.npz`. K/pose 는 trace 에 동봉(ROS 광학축 pose 포함).
- run 단위: `config.yaml` 사본, `robot_cfg.json`(런타임 PD 게인·한계·물리 파라미터·카메라 K), `assets/<code>/`.
- 파지 키프레임(pregrasp/grasp/squeeze 손목 world pose·손 q·팔 q)은 `plan.npz` `key_*` + meta `plan.keyframes`.
- 언어 라벨: `objects.labels_by_code` / 코드명 휴리스틱 + `record.task_template` → meta `language`.

비용(can 1개, 227 프레임): 기본(head rgb+depth) 78 ms/프레임·데모당 7 MB, head+wrist 동시 85 ms/프레임·22 MB.

검증: `tools/replay_episode.py` — `--check-only`(파일 무결성, 아무 python) / Isaac 재생(같은 복구 reset
→ trace 명령 재실행 → 물체·관절·손목 오차, 성공 판정 대조, `replay_report.json`, `REPLAY RESULT:` 라인).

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

## Isaac 6.0.1 특이사항 (sibling M0-M2에서 이월, 6.0.1 재검증 완료)

- `isaacexec/sim_app.py`: libstdc++ 프리로드 + `-h/--help` argv 실드 + EULA. kit이
  stdout/exit code를 삼키므로 게이트는 `... RESULT: ALL PASS` 라인으로 판정.
- 씬 로드 시 Newton* 스키마 제거(순수 PhysX), 로봇 링크 disableGravity,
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

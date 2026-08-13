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
python3 driver.py                        # config/pickplace.yaml의 10개 오브젝트 전체
python3 driver.py --objects core_can_10c9a321485711a88051229d056d81db   # 일부만
```

산출물: `outputs/pickplace/<run_name>/<object>/epNN/{plan.npz, demo_*_{True|False}.mp4,
trace.npz, meta.json}` + `summary.json`.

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

성공 = lifted(z 상승 >0.08 m) AND placed(최종 xy가 place_xy ±0.10 m, z가 초기 정착
높이 ±0.06 m) AND 파지 전 물체 비이동.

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
- 물체: `asset/object_mesh/BODex/DGN_2k/processed_data` (2397개), 10개 선정은
  `config/pickplace.yaml`의 `objects.codes`. 안정 자세/스케일은 각 오브젝트의
  `info/tabletop_{pose,scale}.json` 사용.

## 결과 (2026-08-14, run `full_10obj_v2`, seed 7)

**10/10 오브젝트 성공** — bottle, can, mug, bowl, jar, cereal box, sugar box, book,
potted meat can, cracker box 각각 성공 에피소드 1개 이상 확보 (place 오차 0.7–2.8 cm,
에피소드당 11 s / 220스텝 내외). 총 22 에피소드 시도(성공 10, 파지 슬립·조기 접촉 8,
계획 불가 4). 산출물: `outputs/pickplace/full_10obj_v2/` (오브젝트별
`demo_*_True.mp4` + `plan.npz`(20 Hz 관절 궤적, 스테이지 경계) + `trace.npz`(실행 중
qpos/물체 자세) + `meta.json`(파지 랭크·정착 자세·성공 판정)).

1차 실행(성공 2/10)에서 잡은 실패 패턴: ① grasp/lower/retreat 목표에서 잠긴 손가락이
테이블 활성거리(1 cm) 안 → 해당 스테이지 빈 월드(원본 관행), ② 원통 물체 정착 지터
→ 임계 완화, ③ 파지 슬립 → 물체 마찰 1.5/1.3 + 에피소드 5회·ep3+ 스케일 0.06 폴백.

## 알려진 제약

- warp 1.15에는 `wp.torch` 서브모듈이 없어 bodex/curobo `world_mesh.py`의 구 API 호출을
  런타임 심으로 해결(`planner/pickplace_planner.py:_shim_warp_torch`) — third_party 무수정.
- 왼팔은 홈 유지만(계획/충돌 모델 미포함; place 영역 x<0.75로 좌팔과 35 cm 이상 이격).
- v3 에셋 좌손 콜라이더 부재/우손 index 콜라이더 오배치는 SNU 측 수정 대기 —
  본 파이프라인은 우손 sim self-collision off + cuRobo 스피어 모델로 우회.

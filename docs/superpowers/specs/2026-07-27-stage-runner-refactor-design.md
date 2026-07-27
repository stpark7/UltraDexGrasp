# 기존 4-Stage Rollout 동작 보존 리팩터 설계

작성일: 2026-07-27
대상 브랜치: `feature/constrained-pick-place`

## 1. 목적

현재 `rollout_for_an_object()`에 섞여 있는 네 개 스테이지
(`approach → reach → squeeze → lift`)의 선언과 실행을 분리한다.

이 리팩터의 목적은 코드를 일반화하는 것이 아니라, 이후
`transfer → lower → release → retract`를 추가할 때 스테이지 번호에 대한
조건문을 여러 위치에 반복해서 넣지 않도록 하는 것이다.

리팩터 전후의 기존 동작은 의미적으로 같아야 한다.

- 같은 네 개 스테이지를 같은 순서로 실행
- 같은 플래너, 충돌 월드 동작, 목표 자세 사용
- 같은 궤적 길이 및 hand target 규칙 사용
- 같은 중도 폐기 조건 사용
- 최종 grasp/lift 성공

## 2. 현재 문제

`rollout_for_an_object()`는 물체 초기화, 파지 생성·필터링, 플래닝,
물리 실행, 실패 처리와 영상 저장을 약 480줄의 한 루프에서 수행한다.

현재 한 스테이지의 동작은 다음 위치들에 흩어져 있다.

- stage 시작 시 world와 robot configuration 갱신
- planner와 pose constraint 선택
- goal pose 선택
- trajectory length 선택
- pause 제거 여부
- hand qpos 생성
- stage 종료와 episode 실패 처리

`stage_idx` 조건이 54번, 동일한 episode 초기화 문장이 16번 등장한다.
새 스테이지 하나를 추가할 때 여러 분기를 함께 수정해야 하므로
불일치가 생기기 쉽다.

## 3. 범위

### 포함

- 의도치 않게 삭제된 기본 `bowl` 자산 복원
- 현재 네 스테이지를 하나의 `StageSpec` 자료형으로 표현
- `StageSpec` 객체 네 개를 순서대로 선언
- 공통 스테이지 실행기를 `episode/runner.py`로 분리
- 반복된 episode 실패 처리를 결과값 반환 방식으로 정리
- CPU fake를 이용한 실행 순서 테스트
- 저장한 파지 하나를 이용한 GPU/Sapien smoke regression

### 제외

- 벽과 기타 제약 씬
- place 관련 신규 스테이지
- BODex 파지 생성·필터·정렬 알고리즘 변경
- stage 1의 빈 collision world 동작 수정
- 물체 collision mesh와 damping 수정
- 최종 데이터셋 writer
- 양손/세 손가락 동작의 기능 변경
- 전체 실행의 bitwise equality
- 대규모 통계 회귀 하네스

## 4. 보존해야 할 불변조건

다음은 코드가 어색하더라도 이번 리팩터에서 바꾸지 않는다.

1. `rollout.py`의 BODex 선행 import와 warm-up 순서
2. `--hand`가 첫 CLI option이어야 하는 현재 제약
3. BODex/Sapien/cuRobo 사이의 hand joint index mapping
4. 로봇 root pose를 여섯 개 lock joint로 cuRobo에 반영하는 순서
5. stage 0에서 motion generator의 hand joint를 다시 lock하는 동작
6. stage 0은 object+table world, stage 1은 world cache clear,
   stage 2는 그 상태 유지
7. stage 3은 world가 없는 `motion_gen_lift` 사용
8. 기존 `MotionGenPlanConfig` 값
9. 기존 trajectory resampling 길이와 trailing pause 제거 규칙
10. 매 control step의 호출 순서:
    `get_obs → frame 저장 → env.step → 폐기 조건 검사`
11. stage 0과 1에서만 `check_object_moved()`를 검사하는 동작
12. 기존 redundant-motion 기준과 lift 성공 기준

stage 1 collision world 문제 등 의도적으로 바꿀 동작은 이 리팩터가
통과한 뒤 별도 커밋에서 수정한다.

## 5. 설계

### 5.1 `episode/stages.py`

스테이지를 표현하는 enum과 immutable dataclass만 둔다. cuRobo, Sapien,
환경 객체에는 의존하지 않는다.

```python
@dataclass(frozen=True)
class StageSpec:
    name: str
    planner: PlannerMode
    world_action: WorldAction
    goal: GoalMode
    key_pose_index: int | None
    hand: HandMode
    key_qpos_index: int
    single_hand_steps: int | None
    bimanual_steps: int | None
    trim_pause: bool
    hold_partial_pose: bool
    configure_locked_hand: bool = False
```

enum은 오타가 가능한 임의 문자열 대신 다음과 같이 제한한다.

- `PlannerMode.COMMON`, `PlannerMode.LIFT`
- `WorldAction.LOAD_FULL`, `WorldAction.CLEAR`, `WorldAction.KEEP`
- `GoalMode.KEY_POSE`, `GoalMode.LIFT_RELATIVE`
- `HandMode.INTERPOLATE`, `HandMode.HOLD`

클래스 상속이나 stage별 클래스는 만들지 않는다. `StageSpec` 클래스
하나와 아래 네 객체만 사용한다.

| name | planner | world action | goal | hand | steps | trim |
|---|---|---|---|---|---:|---|
| approach | common | load full | key pose 0 | key qpos 0으로 보간 | 거리 기반 | yes |
| reach | common | clear | key pose 1 | key qpos 1로 보간 | single 32 / dual 28 | yes |
| squeeze | common | keep | key pose 2 | key qpos 2로 보간 | 12 | no |
| lift | lift | keep | 현재 EE + 15cm | key qpos 2 유지 | 32 | yes |

`WorldAction.KEEP`은 common planner cache에 아무 작업도 하지 않는다는
뜻이다. `lift`는 별도의 world-less planner를 선택하므로 `KEEP`이
collision world를 추가하지 않는다. `CLEAR`는 현재 코드처럼 양쪽 common
planner cache를 모두 비운다.

`approach`만 stage 시작 시 현재 hand qpos로 motion generator
kinematics를 다시 설정한다. `lift`만 partial-pose constraint를 사용한다.

### 5.2 `episode/runner.py`

외부 interface는 하나로 유지한다.

```python
result = run_stages(context, CURRENT_STAGES)
```

`StageContext`는 실행에 필요한 값들을 한 묶음으로 전달한다.

- env와 hand mode
- FK 및 common/lift motion generators
- `key_poses`, `key_qposes`
- object가 있는 planning world
- episode 시작 EE pose
- stage 시작 observation

`run_stages()` 내부의 private 구현이 다음을 담당한다.

1. `StageSpec`에 따라 world action 적용
2. planner와 pose constraint 선택
3. goal pose 계산
4. single-hand 또는 bimanual planning
5. 기존 길이로 trajectory resampling
6. 기존 조건에 따라 trailing pause 제거
7. hand trajectory 생성
8. 기존 순서로 action 실행과 observation 수집
9. object-moved/redundant-motion 검사

`run_stages()`는 `episode_idx`를 직접 수정하지 않는다.

```python
@dataclass
class EpisodeRunResult:
    completed: bool
    reason: FailureReason | None
    final_obs: dict
    frames: list[np.ndarray]
    stage_summaries: tuple[StageSummary, ...]
```

각 `StageSummary`는 stage name, planner mode, world action, 계획 성공 여부,
실행한 control-step 수, 시작·종료 EE/object pose와 실패 이유를 담는다.
별도의 추상 base class는 만들지 않는다. `StageContext`가 받은 실제
env/planner와 테스트 fake가 같은 작은 method 집합을 제공하면 충분하다.

실패 시 마지막 정상 stage와 실패 이유를 반환한다. 바깥 episode loop가
episode index를 한 번만 증가시키므로 반복된 초기화 문장을 제거할 수 있다.

### 5.3 `rollout.py`

다음 책임만 남긴다.

- 기존 startup 및 BODex warm-up
- cuRobo 도구 생성
- object/episode 반복
- env reset과 planning world 생성
- 기존 파지 생성, IK/충돌 필터링, 정렬
- `StageContext` 생성 및 `run_stages()` 호출
- 결과 MP4 저장과 다음 episode 진행

파지 생성 구간은 이번 리팩터에서 구조를 크게 바꾸지 않는다. stage
실행과 무관한 정리까지 함께 하면 회귀 원인을 분리하기 어려워지기 때문이다.

## 6. 최소 회귀 검사

### 6.1 파지 fixture

확률적인 BODex 출력을 exact comparison하지 않는다. 리팩터 전에 성공한
단일손 `best_grasp` 하나를 작은 NPZ fixture로 저장한다.

fixture에는 다음만 포함한다.

- hand mode와 object scale
- 안정화된 object pose
- object pose 기준의 key poses
- hand key qposes

fixture는 기존 코드가 `best_grasp`를 선택하고 현재 single-hand qpos
보정을 끝낸 직후 캡처한다. pose는 scalar-first quaternion
`[x, y, z, qw, qx, qy, qz]` 규약을 사용한다.

각 key pose는 다음 rigid transform으로 object frame에 저장한다.

```text
T_object_key = inverse(T_world_object) @ T_world_key
```

재생할 때 현재 object pose에 상대 key poses를 합성하여 동일한 물리적
파지를 사용한다.

```text
T_world_key = T_world_object_current @ T_object_key
```

`rollout.py`에는 `--save-grasp-fixture`와 `--load-grasp-fixture` 두 개의
선택 option만 추가하고, 기존 요구대로 `--hand`가 첫 option인 규칙은
유지한다. fixture를 로드한 episode에서는 BODex 생성·필터·정렬을
건너뛰지만 프로세스 시작 시 BODex warm-up 순서는 그대로 유지한다.

이 fixture는 최종 데이터셋 형식이 아니라 리팩터 smoke test 입력일
뿐이다.

### 6.2 CPU 테스트

GPU 없이 다음을 검사한다.

- `CURRENT_STAGES`가 네 객체를 올바른 순서로 포함
- 각 스테이지의 planner/world/goal/hand/steps 값
- single-hand reach는 32, bimanual reach는 28 step
- lift만 partial-pose constraint 사용
- fake env/planner를 통해 world action과 stage 호출 순서가 정확함
- 실패 시 남은 stage를 실행하지 않고 이유를 반환
- outer loop에서 episode index가 한 번만 증가할 수 있는 결과 계약

### 6.3 GPU/Sapien smoke regression

기준 조건:

- object: 복원한 `bowl`
- hand: `0`
- scale: `0.08`
- episode: `0`
- input: 저장한 동일 grasp fixture

합격 조건:

1. 네 스테이지가 동일한 순서로 시작하고 완료됨
2. 각 스테이지의 planner와 world action이 설계표와 일치
3. 모든 planner가 성공하고 command에 `NaN`/`inf`가 없음
4. object-moved/redundant-motion 폐기가 새로 발생하지 않음
5. 최종 object 높이가 초기보다 10cm 이상 상승
6. 리팩터 전후 MP4에서 grasp/lift 동작이 육안상 동일

planner와 PhysX의 수치적 비결정성 때문에 전체 trajectory의 원소별
일치는 합격 조건으로 사용하지 않는다. stage 종료 EE/joint/object pose
차이는 보고서에 기록하되, 기존 planner 허용오차 내에서 stage와 lift가
성공하면 통과한다.

## 7. 오류 처리

- 잘못된 enum 조합은 `StageSpec` 생성 시 검증하여 즉시 실패시킨다.
- fixture의 hand/scale이 현재 실행과 다르면 planning 전에 실패시킨다.
- planning, trajectory interpolation, object movement, redundant motion을
  서로 다른 `FailureReason`으로 반환한다.
- bare `except`는 구체적인 예외를 잡고 원인을 결과에 남기도록 변경한다.
- 실패 episode도 stage summary를 보존하지만 MP4 저장 여부는 현재 동작을
  유지한다.

## 8. 구현 순서

1. 기본 `bowl` 자산 복원
2. 최소 grasp fixture 저장·재생 seam 추가
3. 리팩터 전 성공 fixture와 smoke 결과 캡처
4. `episode/stages.py` 및 CPU 테스트 작성
5. fake 기반 `episode/runner.py` 테스트 작성
6. 기존 stage 실행 코드를 `runner.py`로 이동
7. `rollout.py`를 새 runner에 연결
8. CPU 테스트 및 동일 fixture GPU smoke regression
9. 코드 리뷰 후 기존 동작 보존 확인

## 9. 완료 조건

- `StageSpec` 클래스 하나와 현재 stage 객체 네 개가 존재
- stage별 클래스나 상속 구조가 없음
- 기존 stage 관련 반복 분기가 `rollout.py`에서 제거됨
- BODex 생성·필터·정렬 동작이 변경되지 않음
- CPU 테스트가 통과
- 동일 fixture로 기존 네 stage와 lift가 성공
- 관련 없는 기존 작업 트리 변경이 보존됨
- 벽/place 기능 변경이 이 리팩터 커밋에 섞이지 않음

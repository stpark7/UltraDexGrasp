# 확률적 파지 파이프라인 회귀 기준 설계

작성일: 2026-07-27
대상 브랜치: `feature/constrained-pick-place`
대상 마일스톤: `01_data_collection_strategy.md`의 0단계

## 1. 목적

벽·place 기능을 추가하기 전에, 현재 UltraDexGrasp의 4단계 동작
(`approach → reach → squeeze → lift`)을 리팩터링 전후에 비교할 수 있는
회귀 기준을 만든다.

이 기준은 전체 실행 결과가 매번 완전히 같다고 가정하지 않는다. BODex의
파지 후보 생성과 cuRobo/GPU/PhysX 실행에는 확률성과 수치적 비결정성이
있기 때문이다. 대신 파이프라인을 다음 두 구간으로 나누어 검증한다.

1. **파지 생성 구간**: 정확히 같은 파지가 나오는지 비교하지 않고,
   유효한 결과를 계속 생성하는지 관찰한다.
2. **선택된 파지 이후 구간**: 성공한 파지 하나를 fixture로 저장하고
   재생하여, 스테이지 실행 의미가 리팩터링 전후에 보존되는지 비교한다.

한 줄로 요약하면 다음과 같다.

> 파지 생성은 확률적 health check로 보고, 파지 이후는 저장·재생 회귀
> 검사로 보호한다.

## 2. 배경과 문제

현재 `rollout.py`는 다음 작업을 한 함수와 하나의 `while` 루프 안에서
수행한다.

- 물체 초기화
- BODex 파지 후보 생성
- IK 및 충돌 필터링
- 최선 파지 선택
- 네 개 스테이지 플래닝과 실행
- MP4 저장

리팩터링 대상과 확률적 파지 생성이 한 실행 경로에 섞여 있으므로, 전체
출력의 완전 일치를 요구하면 정상적인 난수 차이도 회귀로 오판한다.
반대로 MP4만 눈으로 비교하면 플래너 선택, 충돌 월드, 명령값 같은
중요한 변화가 숨어도 발견하기 어렵다.

또한 현재 `np.random.seed(42)`만 설정되어 있다. BODex 예제는 Python
`random`, NumPy, PyTorch를 모두 seed하며, BODex 내부는 무작위 seed
configuration을 샘플링한다. `seed_num`이라는 설정 이름도 재현성 seed가
아니라 생성할 후보 수를 뜻한다. 따라서 seed 고정은 편차를 줄이는
보조 수단일 뿐, bitwise equality의 근거가 될 수 없다.

## 3. 범위

### 포함

- 의도치 않게 삭제된 기본 `bowl` 자산 복원
- `hand=0`, `object_scale=0.08`, `episode=0` 기준 실행
- 성공 파지 fixture 캡처 및 로드
- 기존 4단계의 계획 입력, 명령, 측정 상태 기록
- 구조적 불변조건과 수치 허용오차 비교
- 파지 생성 구간의 소규모 health check
- 실행 환경과 입력 자산의 provenance 기록

### 제외

- 벽, 선반, 박스 등 제약 씬
- transfer/lower/release/retract 및 place
- 최종 데이터셋 writer
- RGB, depth, point cloud의 회귀 저장
- 양손 파지와 오른손 파지
- BODex를 완전 결정적으로 만드는 작업
- GPU/PhysX 결과의 bitwise equality

## 4. 설계 결정

### 4.1 검증 경계

회귀 fixture의 경계는 `best_grasp`가 결정된 직후로 둔다.

캡처 실행은 기존 코드를 그대로 사용하여 다음 값을 저장한다.

- 안정화가 끝난 물체 pose
- 양팔의 초기 qpos/qvel 및 EE pose
- `best_grasp`
- 여기서 파생된 `key_poses`, `key_qposes`
- 테이블과 물체가 포함된 planning world
- Python/NumPy/PyTorch CPU·CUDA RNG 상태

재생 실행은 episode 내부의 BODex 생성, IK/충돌 필터링, 정렬을 건너뛰고
fixture의 `best_grasp`를 사용한다. 다만 현재의 load-bearing import
순서와 프로세스 시작 시 BODex warm-up은 이 마일스톤에서 변경하지 않는다.

재생 시작 시 hand, scale, 객체 파일 hash, config hash가 fixture와
일치하지 않으면 로봇을 움직이기 전에 실패시킨다. 같은 seed와
`episode=0`으로 초기화한 뒤, 안정화된 물체 pose가 fixture와 허용오차
밖이면 역시 실행하지 않는다. 이 검사는 잘못된 초기 상태를 회귀로
오판하는 것을 막는다.

main repository commit SHA는 비교 대상이므로 달라도 정상이다. SHA와
dirty-state hash는 보고서에 남기되 fixture 거부 조건으로 쓰지 않는다.
반면 fixture schema, vendor, config, asset hash는 같은 실험 조건을
보장하므로 일치해야 한다.

### 4.2 두 종류의 검사

#### A. 저장·재생 회귀 검사

리팩터링 보호용 핵심 검사다. 하나의 성공 `best_grasp`를 입력으로 고정한
뒤 다음을 비교한다.

**정확히 같아야 하는 항목**

- 스테이지 개수와 순서
- 각 스테이지에서 선택한 planner 종류
- 각 스테이지의 goal 종류
- world에 object가 포함되는지 여부
- arm/hand command의 차원과 유한성
- 완료 또는 폐기 결과와 폐기 사유

**허용오차로 비교할 항목**

- planner goal pose
- 스테이지 종료 시 arm/hand qpos
- 스테이지 종료 시 EE pose
- 스테이지 종료 시 object pose
- 궤적 길이, 경로 길이, 끝점 오차

궤적 배열의 길이가 다르면 원소별 완전 일치를 요구하지 않는다. 스테이지
단위로 시작점·끝점·경로 길이와 정규화된 진행률 기준 궤적을 비교한다.

#### B. 확률적 파지 health check

BODex 구간은 exact regression gate로 사용하지 않는다. 첫 마일스톤에서는
서로 다른 다섯 seed(`42`~`46`)를 새 프로세스에서 한 번씩 실행하여 다음
정보를 기준 보고서에 남긴다.

- 생성 후보 수
- pregrasp IK 통과 수
- pregrasp collision 통과 수
- grasp IK 통과 수
- 선택 가능한 파지가 있었는지
- 비유한 값, 예외, 프로세스 실패 여부

이 다섯 번은 수율을 과학적으로 추정하기 위한 표본이 아니라, 파이프라인이
작동한다는 smoke/characterization 자료다. 스테이지 머신 리팩터의 합격
여부는 이 결과의 exact equality로 판단하지 않는다. 향후 벽을 BODex에
연결하여 파지 분포 자체를 변경할 때는 별도의 더 큰 표본으로 수율과 접근
방향 분포를 평가한다.

### 4.3 seed 정책

프로세스 시작 시 하나의 사용자 지정 seed를 다음 난수원에 적용하고
manifest에 기록한다.

- Python `random`
- NumPy
- PyTorch CPU
- 모든 PyTorch CUDA device

현재 `GraspSynthesizer`가 Click option parsing보다 먼저 만들어지므로
`--seed`는 기존 import 순서를 유지한 채 early bootstrap 단계에서 읽고,
`GraspSynthesizer` 생성 및 warm-up보다 먼저 적용한다. 그렇지 않으면
episode 실행 전 소비된 난수를 재현할 수 없다.

강제 deterministic GPU 알고리즘은 기존 계산 동작과 성능을 바꿀 수
있으므로 0단계에서는 켜지 않는다. seed는 문제 재현 가능성을 높이는
장치이며, 동일 출력의 보증으로 해석하지 않는다.

## 5. 구성 요소

### 5.1 수동 계측 hook

`rollout.py`에는 기존 제어 흐름을 바꾸지 않는 선택적 hook만 넣는다.

- `--seed`
- `--max-episodes`
- `--trace-dir`
- `--capture-grasp-fixture`
- `--grasp-fixture`

기존 제약에 따라 `--hand`는 계속 첫 번째 CLI option이어야 한다. 계측이
꺼져 있을 때 기존 실행 경로와 결과에는 변화가 없어야 한다.

### 5.2 `harness/regression_trace.py`

책임:

- manifest, fixture, stage trace의 schema 정의
- 메모리 내 기록
- episode 종료 시 직렬화
- fixture 검증과 로드

시뮬레이션 step마다 디스크에 쓰지 않는다. 디스크 I/O가 물리 실행 timing에
영향을 주지 않도록 모든 수치 데이터를 메모리에 모아 episode가 끝난 뒤
한 번에 기록한다.

### 5.3 `harness/compare_regression.py`

책임:

- 여러 legacy replay 사이의 자연 편차 측정
- 비교 허용오차 산출
- 리팩터링 전후 trace 비교
- 사람이 읽을 수 있는 PASS/FAIL 보고서 출력

### 5.4 저장 위치

작고 재사용 가능한 입력 fixture와 비교 규칙만 Git에 추적한다.

```text
tests/fixtures/regression/bowl_hand0/
├── manifest.json
├── grasp_fixture.npz
├── rng_state.npz
├── world_config.json
└── tolerance.json
```

각 실행에서 생기는 전체 trace와 보고서는 기존에 ignore되는 `data/`
아래에 둔다.

```text
data/regression_runs/{run_id}/
├── manifest.json
├── summary.json
└── trace.npz
```

카메라 영상과 point cloud는 기록하지 않는다. 이 마일스톤의 fixture는
상태와 명령만 포함하여 작게 유지한다.

## 6. 데이터 schema

### `manifest.json`

- `schema_version`
- 실행 명령과 seed
- main repository commit SHA 및 dirty-state hash
- BODex, cuRobo, PyTorch3D commit SHA 및 dirty-state hash
- Python, PyTorch, CUDA, Sapien 버전
- `env.yaml` hash와 실제 사용 설정
- object mesh/info/URDF hash
- hand, scale, episode index

### `grasp_fixture.npz`

- `object_pose`
- `robot_0_qpos`, `robot_1_qpos`
- `robot_0_qvel`, `robot_1_qvel`
- `robot_0_ee_pose`, `robot_1_ee_pose`
- `best_grasp`
- `key_poses`, `key_qposes`

### `rng_state.npz`

- Python `random`과 NumPy state를 canonical JSON UTF-8 bytes로 인코딩한
  `uint8` 배열
- PyTorch CPU RNG state `uint8` 배열
- CUDA device별 RNG state `uint8` 배열

object dtype와 pickle은 사용하지 않는다. fixture는 기본
`numpy.load(..., allow_pickle=False)`로 읽을 수 있어야 한다.

### `world_config.json`

- 캡처 시 사용한 table/object planning world
- cuboid와 mesh의 pose, dimensions, scale, source path
- world에 object가 포함된 버전과 제외된 버전

### `trace.npz`

스테이지별 prefix를 사용하여 다음을 저장한다.

- planner start qpos와 goal pose
- planner 종류와 world mode
- 보간 후 arm trajectory
- hand target trajectory
- 합쳐진 joint command
- 각 control step의 measured qpos/qvel
- 각 control step의 EE pose와 object pose

### `summary.json`

- 필터 단계별 후보 수
- 방문한 스테이지 목록
- 각 스테이지 성공 여부
- episode 완료 여부
- grasp 성공 여부
- 폐기 사유
- 비유한 값 또는 기록 오류

## 7. 허용오차 결정

임의의 단일 숫자를 먼저 정하지 않고, 리팩터링 전 legacy replay 세 번의
편차로 허용오차를 보정한다.

1. 같은 fixture를 서로 다른 새 프로세스에서 세 번 재생한다.
2. 각 수치 metric의 최대 pairwise 차이 `M`을 계산한다.
3. 회귀 허용오차는 `max(수치 floor, 2 × M)`으로 저장한다.
4. 수치 floor는 Cartesian position `1e-4 m`, joint/angle `1e-4 rad`로
   한다.
5. legacy 세 번 자체가 Cartesian endpoint `5 mm` 또는 angular/joint
   endpoint `1 degree`보다 크게 흔들리면 허용오차를 넓히지 않고
   마일스톤을 실패시킨다. 이 경우 seed·초기 상태·planner randomness를
   먼저 조사한다.

구조적 불변조건은 허용오차 없이 exact comparison을 사용한다.

## 8. 데이터 흐름

### 캡처

```text
고정 조건으로 reset
  → BODex 후보 생성
  → 기존 IK/충돌 필터
  → 기존 정렬로 best_grasp 선택
  → fixture 저장
  → 기존 4단계 실행을 메모리에 기록
  → episode 종료 후 trace 저장
```

### 재생

```text
고정 조건으로 reset
  → fixture/환경 hash 검증
  → 초기 물체 pose 허용오차 검증
  → BODex·필터·정렬 대신 best_grasp 로드
  → 기존 4단계 실행을 메모리에 기록
  → legacy trace끼리 편차 보정
  → 이후 리팩터 trace와 PASS/FAIL 비교
```

## 9. 오류 처리

- fixture와 현재 환경이 다르면 로봇 실행 전에 명확한 mismatch 사유로
  종료한다.
- episode가 중간 폐기되어도 `summary.json`에는 마지막 정상 스테이지와
  폐기 사유를 남긴다.
- trace는 임시 디렉토리에 쓴 뒤 모든 파일이 완성되면 최종 run
  디렉토리로 원자적으로 이동한다.
- 기존 run 디렉토리를 덮어쓰지 않는다.
- recorder 내부 오류는 조용히 무시하지 않고 해당 실행을 실패 처리한다.
- trace 값에 `NaN` 또는 `inf`가 발견되면 비교 전에 실패 처리한다.

## 10. 검증

### CPU에서 가능한 자동 검사

- fixture/trace 직렬화 round trip
- manifest mismatch 검출
- 구조적 불변조건 비교
- 허용오차 보정 공식
- `NaN`/`inf` 검출
- 가짜 trace를 이용한 comparator의 PASS/FAIL

### GPU/Sapien 통합 검사

- 기본 bowl 캡처가 한 번 성공
- 같은 fixture의 legacy replay 세 번 완료
- 초기 상태가 fixture와 호환됨
- 네 스테이지 순서와 결과가 세 번 모두 같음
- 자연 편차가 7절의 상한보다 작음
- 다섯 seed health check가 예외와 비유한 값 없이 완료

## 11. 완료 조건

다음이 모두 만족되어야 0단계를 완료한 것으로 본다.

1. 기본 `bowl` 자산이 복원되어 canonical 명령이 다시 실행된다.
2. 성공한 `bowl / hand=0 / scale=0.08 / episode=0` fixture가 존재한다.
3. fixture replay 세 번으로 허용오차가 보정되어 있다.
4. 구조적 불변조건과 수치 metric을 자동 비교할 수 있다.
5. 다섯 seed의 BODex health 보고서가 존재한다.
6. 기존 4단계 로직은 계측이 꺼진 상태에서 변경되지 않았다.
7. 이후 스테이지 머신 리팩터의 trace를 같은 도구로 판정할 수 있다.

0단계가 통과하기 전에는 스테이지 머신 리팩터, 벽, place 구현을 시작하지
않는다.

## 12. 주요 리스크와 대응

- **계측이 실행 timing을 바꿈**: step 중에는 메모리에만 기록하고 종료 후
  디스크에 쓴다.
- **BODex를 건너뛰며 RNG 소비 순서가 달라짐**: fixture 경계의 RNG 상태를
  기록·복원하고, exact trajectory가 아니라 구조와 보정된 수치 metric을
  비교한다.
- **물리 초기 상태가 재생마다 달라짐**: 실행 전에 안정화된 object pose를
  검증하고, 편차 상한을 넘으면 회귀 기준 생성을 중단한다.
- **fixture가 환경 변경 후 잘못 재사용됨**: fixture schema, vendor,
  config, asset hash mismatch를 거부한다. 비교 대상인 main code SHA
  차이는 허용하고 보고서에 명시한다.
- **fixture가 지나치게 커짐**: 영상·depth·point cloud를 제외하고 입력
  fixture와 허용오차만 Git에 추적한다.
- **load-bearing import 순서를 깨뜨림**: 0단계에서는 `rollout.py`의 BODex
  선행 import와 warm-up 순서를 이동하지 않는다.

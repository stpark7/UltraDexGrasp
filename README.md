# UltraDexGrasp · RB5 + XHand

Isaac Sim에서 **RB5와 XHand로 식기를 집어 OSTBIT 트레이에 놓는 시연 데이터**를 생성합니다. 대상은 YCB 머그컵, 그릇, 접시입니다. 오른팔과 오른손만 사용하며 왼팔은 홈 자세를 유지합니다.

성공한 시연마다 **관절 상태와 명령, RGB-D 영상, 힘·토크, 합성 촉각, 작업 지시문, 단계별 구간**을 기록합니다.

| 목적 | 시작점 | 준비물 |
| --- | --- | --- |
| 예제 데이터 생성과 형식 확인 | [CPU에서 시작하기](#cpu에서-시작하기) | Python 3.10 이상 |
| 시뮬레이션에서 데모 생성 | [데모 수집](#데모-수집) | NVIDIA GPU, 두 Conda 환경, 로봇·물체 에셋 |
| 수집 결과와 실패 단계 확인 | [저장 구조](#저장-구조) | 수집 실행 폴더 |
| 기존 20 Hz 데모 내보내기 | [독립 재생 패키지](replay/README.md) | 20 Hz 원본 데이터와 에셋 |

## CPU에서 시작하기

저장소 루트에서 CLI를 설치합니다. 다음 명령은 GPU, Isaac Sim, 외부 에셋 없이 실행할 수 있습니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
udg doctor --cpu
udg assets verify planner
udg example outputs/example
```

`outputs/example/episodes.csv`에서 합성 데모 한 개의 경로를 확인할 수 있습니다. 예제에는 30 Hz 관측과 명령이 들어 있으며 영상과 촉각 데이터는 없습니다. 다시 실행할 때는 새 출력 경로를 지정하세요.

단위 테스트는 아래 명령으로 실행합니다. Coal을 설치하지 않은 환경에서는 실제 충돌 형상을 검사하는 테스트 한 개를 건너뜁니다.

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests
```

## 수집 과정

1. **장면 생성** — 물체의 초기 위치와 회전각을 무작위로 정합니다. 손잡이를 포함한 물체 전체가 트레이 안에 들어오도록 목표 XY를 선택합니다.
2. **파지와 경로 계획** — 정립한 YCB 그릇에는 보정한 파지 자세를 여러 방향에서 적용합니다. 다른 물체에는 BODex를 사용합니다. cuRobo는 역기구학과 충돌 검사를 통과한 후보마다 접근부터 후퇴까지 경로를 계획합니다.
3. **실행과 기록** — 경로마다 물체를 초기 자세로 되돌린 뒤 실행합니다. PhysX는 240 Hz, 제어와 기록은 30 Hz로 동작합니다.
4. **성공 판정** — [기본 설정](config/pickplace.yaml)의 [성공 조건](isaacexec/episode.py)을 모두 충족한 시연만 저장합니다. 실패한 시도는 `summary.json`에 결과만 남깁니다.

```text
approach → close → squeeze → lift → transport → lower → release → retreat → settle
    0        1        2        3        4          5        6         7         8
```

0~7단계는 [플래너](planner/pickplace_planner.py)가 계획한 동작입니다. 8단계에서는 마지막 명령을 1초간 유지합니다.

| 검사 | 통과 조건 |
| --- | --- |
| 접근과 파지 준비 | 0~1단계에서 초기 대비 위치 변화 1 cm 이하, 회전 변화 10° 이하 |
| 들어 올리기 | 초기 높이 대비 최대 상승량 8 cm 초과, 50 cm 이하 |
| 그릇 이송 | 이송 내내 초기 대비 8 cm 초과 상승, 들기 시작부터 놓기 직전까지 손목 기준 물체 위치 변화 3 cm 이하 |
| 배치 위치 | 목표 XY 오차 4 cm 미만, 물체 전체가 트레이 내부에 위치 |
| 정착 자세 | 물체 최하점과 트레이 바닥의 높이 차이 4 mm 이하, 초기 대비 기울기 변화 10° 이하 |
| 정착 속도 | 최종 선속도 0.02 m/s 미만, 각속도 0.2 rad/s 미만 |
| 관측 자세 자기충돌 | 기본 설정에서 기록한 모든 프레임의 오른팔·오른손 관절각이 cuRobo 자기충돌 검사를 통과 |

## 데모 수집

### 실행 환경

[CLI 설치](#cpu에서-시작하기) 후 Linux에서 NVIDIA GPU와 드라이버, Conda, FFmpeg(`ffmpeg`, `ffprobe`)를 준비합니다.

[수집기](ultradexgrasp/pipeline/collector.py)는 두 워커를 각각 별도의 Conda 환경에서 실행합니다.

| Conda 환경 이름 | Python | 용도와 주요 의존성 |
| --- | --- | --- |
| `isaac601` | 3.12 | [시뮬레이션과 센서 기록](isaacexec/worker.py) · Isaac Sim 6.0.1, NumPy, SciPy, trimesh, PyYAML, imageio |
| `bodex` | 3.10 | [파지와 경로 계획](planner/worker.py) · BODex_api, cuRobo 0.7.8, PyTorch, PyTorch3D, Warp, torch_scatter, coal_openmp_wrapper, Coal (`import coal`), usd-core (`pxr`), yourdfpy, NumPy, SciPy, trimesh, PyYAML |

`third_party/`는 저장소에 포함되지 않습니다. 플래너 개발 환경은 PyTorch `2.8.0+cu128`과 Warp `1.15.0`을 사용합니다.

- BODex_api와 cuRobo의 메시 충돌 코드에 `wp.device_from_torch` 적용
- BODex의 Coal 확장을 C++17로 빌드
- BODex 설정 파일 `manip/sim_xhand_sim2real/fc_right.yml` 필요

### 에셋 준비와 점검

저장소의 `asset/`에는 [파일 목록과 체크섬](asset/manifest.json), `curobo_rb5/`의 플래너 설정과 보정 파일만 포함됩니다. 로봇 USD, 물체 메시, 촉각 레이아웃과 트레이는 별도로 준비합니다. 아래는 머그컵 데모에 필요한 에셋을 설치하는 예입니다. `--source`에 원본 `asset/` 경로를 지정합니다.

```bash
udg assets list
udg assets install robot planner tactile tray warmup ycb_mug --source /path/to/asset
udg assets verify robot planner tactile tray warmup ycb_mug
udg doctor --objects ycb_mug
```

`install`은 체크섬을 확인하고 누락된 파일만 복사합니다. `warmup`은 BODex 초기화용 물체입니다. 그릇과 접시는 각각 `ycb_bowl`, `ycb_plate` 그룹을 추가합니다.

첫 수집 전 두 명령의 출력에서 각각 `BRINGUP RESULT: ALL PASS`와 `VALIDATE_RB5 RESULT: ALL PASS`를 확인합니다.

```bash
udg bringup
udg check-planner
```

### 실행

```bash
udg collect --objects ycb_mug --seed 11 --run-name mug_demo
```

여러 물체는 `--objects ycb_mug ycb_bowl ycb_plate`처럼 나열합니다. 실행마다 새 `--run-name`을 사용합니다.

기본 설정에서는 물체당 **최대 5개 장면**에서 **성공 데모 10개**를 목표로 수집합니다. 장면 단위로 성공 수를 집계하므로 최종 개수는 목표보다 많거나 적을 수 있습니다.

### 그릇의 깊은 파지

```bash
udg collect --objects ycb_bowl --seed 11 --run-name bowl_demo
```

기본값 `planner.bowl_grasp: deep`은 배율 0.1183, 기울기 1° 이내인 `ycb_bowl`에만 [보정한 손 자세](planner/bowl.py)를 적용합니다. 엄지는 바깥쪽, 나머지 네 손가락은 안쪽으로 넣어 테두리 아래를 조입니다. 접촉 자세에서 두 키프레임 관절각 차이의 55%를 더 조입니다. 놓을 때는 벽을 벗어나는 자세에서 준비 자세 쪽으로 20% 더 열어 엄지가 트레이 모서리에 걸릴 위험을 줄입니다.

- 오른팔이 그릇 반대편까지 뻗을 때 생기는 관절 추종 오차를 줄이기 위해 월드 Z축 주위 95°~200° 사이에서 최대 15개 방향을 시도합니다. `num_grasp`가 더 작으면 그만큼만 검사합니다. 이 모드의 `grasp_error`는 `null`이고, `archive_bodex_candidates`는 BODex를 실제로 호출한 장면에만 적용됩니다.
- 마지막 접근에서 손목이 시작점과 끝점을 잇는 선분에서 15 mm 넘게 벗어나면 제외합니다. 접근 마지막 구간과 들기·이송·하강 각 구간에서 손목이 구간 시작 방향에서 15° 넘게 돌아가도 제외합니다. 기존 충돌 검사는 유지합니다.
- 들어 올렸지만 이송 기준을 벗어난 시도는 `summary.json`의 `grasp_results`에 `unstable_carry`로 기록합니다. 저장된 데모의 `meta.json`에는 방향 `bowl_yaw_deg`와 `execute.carry` 아래 최대 상대 이동량 `max_drift_m`, 이송 중 최소 상승량 `min_transport_rise_m`가 남습니다. 둘 다 미터 단위입니다.

다른 배율이나 기울기에서는 BODex로 돌아갑니다. 기존 방식과 비교하려면 `planner.bowl_grasp: bodex`로 설정합니다. 그릇의 이송 검사는 독립적이며, 이전 성공 판정까지 재현하려면 `pickplace.max_carry_drift_by_code.ycb_bowl`도 `null`로 설정합니다.

### BODex와 공통 설정

BODex는 장면마다 200개 시드로 생성한 유효 파지를 모두 검사합니다. 각 파지는 목표 힘·토크별 잔차(`grasp_error`)의 최댓값이 작은 순서로 정렬합니다. 역기구학과 충돌 검사를 통과한 파지도 이 순서로 계획하고 실행합니다. 손목 거리는 순위에 영향을 주지 않습니다. 잔차가 작아도 실제 물체를 들어 올리고 배치하는 데 실패할 수 있습니다.

파지 준비 위치는 물체에 접근하는 방향을 따라 파지 위치에서 10 cm 뒤에 둡니다. BODex 모드의 조임은 BODex의 두 키프레임에서 계산한 원래 목표(`s=1`)를 사용합니다. 트레이 중심은 월드 좌표 (0.50, −0.225) m입니다. `grasp_top_n`, `grasp_final_top_n`, `num_plans`는 기본값이 모두 `null`이므로 개수 제한이 없습니다. 궤적 계획 시간 예산은 장면당 900초입니다.

기본값 `planner.squeeze_collision_pose: contact`에서는 물체에 닿은 손 자세와 조임 명령을 구분합니다. BODex의 두 자세를 순서대로 `q0`, `q1`이라고 하면 조임부터 하강까지 경로 계획에는 `q1`을, 제어에는 `q1 + (q1 - q0)`을 사용합니다. 놓을 때는 두 자세에서 각각 손을 엽니다. 물리 실행에 성공하면 저장 전에 관측 관절각을 cuRobo 순서와 축 방향에 맞춰 검사합니다. 검지 벌림 관절은 Isaac과 URDF의 축 방향이 반대여서 관측 자세 검사 시 부호를 바꿉니다. 깊은 그릇 파지에서는 홈 자세와 실행 명령도 각 좌표계에 맞게 변환합니다. 기존 설정에 이 옵션이 없거나 `command`이면 조임 명령으로 계획하고 관측 자세 재검사를 생략합니다.

`planner.fingertip_self_collision: convex_hull`은 오른손의 손끝별 USD 충돌 메시를 하나의 볼록 껍질로 감쌉니다. 기존 검사 대상 중 손끝끼리의 쌍에만 적용하며, 계획 경로와 저장 전 관측 자세를 같은 형상으로 검사합니다. 테이블·트레이 및 나머지 자기충돌 검사는 기존 충돌 구를 사용합니다. 이 항목을 생략하거나 `sphere`로 지정하면 원래의 구 검사를 사용합니다.

트레이에 놓을 때 물체 바닥과 트레이 바닥의 목표 간격은 8 mm입니다. 손을 펴는 단계에서 환경 충돌이 발생하면 남은 계획 시간 안에 같은 후보를 18 mm로 한 번 더 계획합니다. `planner.release_retry_gap`은 미터 단위이며 생략하거나 `null`로 지정하면 재시도하지 않습니다. 성공한 데모의 `meta.json`에는 사용한 목표 간격을 `release_gap`으로 기록합니다.

`summary.json`의 물체별 `planning`에는 장면별 필터 통과 수(`filter_counts`), 계획한 후보 수(`attempts`), 성공 수(`planned`), 놓기 재시도 수(`release_retries`), 재시도 성공 수(`release_recovered`), 최종 실패 원인(`status_counts`)이 기록됩니다. 재시도한 파지도 후보 한 개로 셉니다. 실행 후 관측 자세에서 자기충돌이 검출된 경우 `grasp_results`에 `observed_self_collision`으로 기록되며 데이터셋에서 제외됩니다. 저장된 데모의 검사 결과는 `meta.json`의 `execute.self_collision_audit`에서 확인할 수 있습니다.

한 장면에서 최대 두 경로만 실행하려면 [기본 설정](config/pickplace.yaml)을 상속하는 `config/small.yaml`을 만듭니다.

```yaml
extends: pickplace.yaml
run:
  episodes_per_object: 1
planner:
  num_plans: 2
```

```bash
udg collect --config config/small.yaml --objects ycb_mug --run-name mug_small
```

## 저장 구조

기본 설정에서는 **성공 데모당 파일 3개**를 저장합니다. `episode.npz`에 관측·명령과 깊이 영상, `meta.json`에 장면 정보와 단계 구간, `head.mp4`에 RGB 영상이 들어갑니다.

`epNN`은 장면 번호, `gKK`는 장면 내 파지 시도 번호입니다. `episodes.csv`에는 성공한 파지만 한 행씩 기록되므로 데모 경로는 `path` 열에서 읽습니다.

같은 장면의 파지는 초기 자세와 배치 목표를 공유합니다. 학습·평가 데이터는 **장면(`<run>/<object>/epNN`) 단위로 분리**하세요.

```text
datasets/raw/<run>/
├── episodes.csv                     # 성공 데모 인덱스와 작업 지시문
├── config.yaml                      # 상속을 반영한 실행 설정
├── provenance.json                  # 시드, 입력 해시, 워커 버전, 소스 정보
├── robot_cfg.json                   # 로봇과 물리 파라미터
├── schema.json                      # 배열의 차원, 단위, 좌표계
├── assets/                          # 물체 메시, 트레이, 촉각 레이아웃
└── <object>/epNN/gKK/
    ├── episode.npz
    ├── meta.json
    └── head.mp4                     # RGB, 640 × 480, 30 fps

outputs/pickplace/<run>/
├── summary.json                     # 물체별 집계와 장면·파지 시도별 결과
├── exec_worker.log
└── plan_worker.log
```

워커 통신 파일과 계획 파일은 수집 중에만 사용합니다. 실패한 시도의 영상과 센서 데이터는 저장하지 않습니다.

새 수집분에서는 RGB 영상 경로가 `videos/head.mp4`에서 `head.mp4`로 바뀝니다. 기존 `videos/head_depth.npz`와 `subtasks.json`의 내용은 다음처럼 읽을 수 있습니다.

```python
import csv
import json
from pathlib import Path
import numpy as np

run = Path("datasets/raw/mug_demo")
with (run / "episodes.csv").open() as f:
    demo = run / next(csv.DictReader(f))["path"]  # 첫 성공 데모
meta = json.loads((demo / "meta.json").read_text())
segments = meta["subtasks"]["segments"]  # [start_frame, end_frame)
with np.load(demo / "episode.npz") as episode:
    depth_mm = episode["camera_depth_head"]
```

### 주요 데이터 필드

`T`는 마지막 관측을 포함한 프레임 수입니다. 전체 필드는 `schema.json`과 [기록 코드](isaacexec/episode.py)의 `SPEC`에 정의되어 있습니다.

현재 수집 형식(`frame_convention=obs_before_action`)에서는 `state[i]`가 `action[i]`를 실행하기 직전의 관측입니다. 마지막 행의 명령은 직전 명령을 반복하므로 행동 복제 학습에는 `state[:-1]`과 `action[:-1]`을 짝지어 사용합니다.

| `episode.npz` 키 | 배열 크기 | 의미 |
| --- | --- | --- |
| `timestamp`, `stage_id` | `(T,)` | 시뮬레이션 시각(초), 동작 단계 번호 |
| `state`, `action` | `(T, 18)` | 측정 관절각과 절대 목표 관절각(rad). RB5 6개, XHand 12개 순서 |
| `camera_depth_head` | `(T, 480, 640)` | 기본 카메라의 깊이 영상(uint16, mm). 0은 무효값이며 `depth_scale`을 곱하면 m 단위 |
| `object_pose`, `wrist_pose`, `tcp_pose` | `(T, 7)` | 월드 좌표계 위치(m)와 쿼터니언 `[x, y, z, qw, qx, qy, qz]` |
| `wrist_wrench`, `tcp_wrench` | `(T, 6)` | 각 링크 좌표계의 힘(N)과 토크(N·m) |
| `fingertip_force` | `(T, 5, 3)` | 손끝이 환경에 가하는 힘(N). 관절 반력으로 추정하며 말단 링크 좌표계로 표현 |
| `tactile_force` | `(T, 5, 120, 3)` | 손가락당 120개 촉각 소자별 법선 1축과 접선 2축의 힘(N) |

[촉각 모델](isaacexec/tactile_model.py)은 접촉 형상과 압력 중심에 따라 손끝 합력을 각 소자에 분배해 **촉각 분포를 합성**합니다. 손가락 순서는 `thumb, index, mid, ring, pinky`이며 `tactile_status`의 최하위 비트가 접촉 여부를 나타냅니다.

## 원본 프로젝트

[InternRobotics/UltraDexGrasp](https://github.com/InternRobotics/UltraDexGrasp)를 기반으로 RB5와 XHand의 식기 수집 작업에 맞게 수정했습니다. 원본 [논문](https://arxiv.org/abs/2603.05312)과 [Apache 2.0 라이선스](LICENSE.txt)를 참고하세요.

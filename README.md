# UltraDexGrasp · RB5 + XHand

Isaac Sim에서 RB5 로봇 팔과 XHand로 **식기를 집어 OSTBIT 트레이에 놓는 시연 데이터**를 생성합니다. YCB 머그컵, 그릇, 접시를 한 번에 하나씩 옮깁니다. 오른팔과 오른손이 작업하는 동안 왼팔은 홈 자세를 유지합니다.

한 장면에서 여러 파지 경로를 실행하고 **성공한 파지마다 데모 하나를 저장합니다.** 관절 상태와 명령, RGB-D 영상, 힘·토크, 합성 촉각을 30 Hz로 기록하고 작업 지시문과 동작별 프레임 구간을 함께 제공합니다.

[데이터 생성 과정](#데이터-생성-과정) · [성공 판정](#성공-판정) · [실행 방법](#실행-방법) · [저장 구조](#저장-구조)

## 데이터 생성 과정

`udg collect`를 실행하면 [수집기](ultradexgrasp/pipeline/collector.py)가 [플래너](planner/pickplace_planner.py)와 [Isaac Sim 워커](isaacexec/worker.py)를 시작합니다. 두 워커는 같은 [수집 설정](config/pickplace.yaml)을 사용합니다.

1. **[장면 생성](ultradexgrasp/pipeline/sampling.py)** — 작업 영역을 1 cm 격자로 나누고 무작위 순서로 한 칸씩 선택합니다. 칸 안에서 물체의 위치와 수직축 회전각을 무작위로 정합니다. 물체가 안착하면 손잡이까지 트레이 안에 들어가는 범위에서 목표 XY를 정합니다.
2. **파지 후보 생성** — 머그컵과 접시는 BODex가 200개 시드로 파지를 탐색합니다. 기본 크기로 똑바로 놓인 그릇은 [보정한 손 자세](planner/bowl.py)로 최대 15개 방향에서 테두리를 잡습니다. 크기나 기울기가 보정 범위를 벗어나면 BODex를 사용합니다.
3. **경로 계획** — cuRobo가 파지 준비 자세와 파지 자세에 대해 역기구학을 풀고 준비 자세의 충돌 여부를 확인합니다. 통과한 후보마다 접근부터 후퇴까지의 관절 궤적을 계획하고 단계별로 충돌을 검사합니다.
4. **실행과 기록** — 경로마다 로봇을 홈 자세로, 물체를 계획 당시 자세로 되돌립니다. PhysX는 240 Hz로 동작합니다. 실행 워커는 물리 스텝 8회마다 관측을 기록한 뒤 관절 명령을 적용합니다.
5. **검증과 저장** — 물체가 안정적으로 놓였는지 확인하고 기록한 관절각으로 자기충돌을 다시 검사합니다. 성공한 데모는 `episodes.csv`에, 전체 시도 결과는 `summary.json`에 기록합니다.

```text
approach → close → squeeze → lift → transport → lower → release → retreat → settle
    0        1        2        3        4          5        6         7         8
```

0~7은 플래너가 만든 동작입니다. 8단계에서는 마지막 명령을 1초간 유지하며 물체가 트레이에 안착하는지 확인합니다.

### 수집량은 어떻게 정해지나요?

기본 설정은 **물체당 최대 5개 장면에서 데모 10개**를 목표로 합니다. 한 장면의 경로를 모두 시도한 뒤 누적 성공 수를 확인하므로 10개를 넘길 수 있습니다. 5개 장면을 모두 시도하면 목표에 못 미쳐도 다음 물체로 넘어갑니다.

아래는 실제 그릇 수집 예시입니다. 첫 장면에서 6개, 두 번째 장면에서 9개를 저장하고 수집을 마쳤습니다.

| 장면 | 파지 후보 | 역기구학·충돌 검사 통과 | 경로 계획 성공 | 저장한 데모 | 누적 데모 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ep00` | 15 | 13 | 7 | 6 | 6 |
| `ep01` | 15 | 13 | 9 | 9 | **15** |

<details>
<summary>파지 방식과 경로 계획 세부 설정</summary>

**BODex 후보**는 목표 힘·토크별 잔차의 최댓값(`grasp_error`)이 작은 순서로 정렬합니다. 손목 이동 거리는 순위에 영향을 주지 않습니다. `grasp_top_n`, `grasp_final_top_n`, `num_plans`는 모두 `null`로 개수 제한이 없습니다. 장면당 궤적 계획 시간은 기본 900초입니다.

**그릇 파지**는 `planner.bowl_grasp: deep`일 때 배율 0.1183, 기울기 1° 이내인 `ycb_bowl`에 적용합니다. 엄지는 바깥쪽, 네 손가락은 안쪽에 넣어 테두리 아래를 잡습니다. 월드 Z축 기준 95°~200° 사이에서 최대 15개 방향을 검사하며 `num_grasp`가 더 작으면 그만큼만 시도합니다.

마지막 10 cm 접근 구간에서 손목이 시작점과 끝점을 잇는 선분에서 15 mm 넘게 벗어나면 해당 경로를 제외합니다. 마지막 접근, 들기, 이송, 하강 중 각 구간의 시작 자세에서 손목이 15° 넘게 회전해도 제외합니다.

깊은 파지에서는 `grasp_error`가 `null`입니다. `run.archive_bodex_candidates`는 BODex를 호출한 장면에만 적용합니다. 그릇에도 BODex를 쓰려면 `planner.bowl_grasp: bodex`로 설정합니다. 이송 검사는 `pickplace.max_carry_drift_by_code.ycb_bowl`을 `null`로 지정하면 별도로 끌 수 있습니다.

**손가락 조임**은 `planner.squeeze_collision_pose: contact`로 설정합니다. 손을 연 자세를 `q0`, 접촉 자세를 `q1`이라 하면 조임부터 하강까지 충돌 검사는 `q1`을 기준으로 합니다. 실제 명령은 `q1 + s × (q1 - q0)`이며 BODex는 `s=1`, 그릇의 깊은 파지는 `s=0.55`입니다.

**자기충돌 검사**는 `planner.fingertip_self_collision: convex_hull`일 때 손끝끼리의 충돌에만 USD 메시의 볼록 껍질을 사용합니다. 다른 부위와 환경은 충돌 구로 검사합니다. `sphere`를 지정하면 손끝에도 충돌 구를 사용합니다.

관측 자세를 검사할 때는 Isaac과 URDF에서 축 방향이 반대인 검지 벌림 관절의 부호를 바꿉니다. `squeeze_collision_pose`를 생략하거나 `command`로 지정하면 조임 명령으로 경로를 계획하고 저장 전 관측 자세 검사를 생략합니다.

**놓기 재시도**는 손을 펴는 구간에서 환경 충돌이 검출되고 계획 시간이 남았을 때 한 번만 수행합니다. 물체 바닥과 트레이 바닥의 목표 간격을 8 mm에서 18 mm로 늘립니다. `planner.release_retry_gap`의 단위는 m이며 `null`이면 재시도하지 않습니다.

</details>

## 성공 판정

[실행 워커](isaacexec/worker.py)가 [물체의 움직임과 최종 자세](isaacexec/episode.py)를 판정하고, 플래너가 관측된 관절각을 검사합니다. 기본 설정에서는 아래 조건을 모두 만족해야 합니다.

| 검사 시점 | 통과 조건 |
| --- | --- |
| 실행 직전 | 물체가 안착하고 계획 당시 자세와의 오차가 위치 5 mm 이하, 회전 5° 이하 |
| 접근과 파지 준비 | 0~1단계 동안 초기 대비 물체 위치 변화 1 cm 이하, 회전 변화 10° 이하 |
| 들어 올리기 | 초기 높이 대비 최대 상승량 8 cm 초과, 50 cm 이하 |
| 그릇 이송 | 이송 중 최소 상승량 8 cm 초과. 들기 시작부터 놓기 직전까지 손목 기준 물체 위치 변화 3 cm 이하 |
| 배치 위치 | 목표 XY 오차 4 cm 미만이며 물체 전체가 트레이 안에 위치 |
| 정착 자세 | 물체 최하점과 트레이 바닥의 높이 차이 4 mm 이하, 초기 대비 기울기 변화 10° 이하 |
| 정착 속도 | 최종 선속도 0.02 m/s 미만, 각속도 0.2 rad/s 미만 |
| 저장 직전 | 모든 프레임에서 오른팔과 오른손의 관측 관절각이 cuRobo 자기충돌 검사 통과 |

<details>
<summary>실패한 단계와 원인 확인하기</summary>

`outputs/pickplace/<run>/summary.json`의 `objects.<물체 코드>`에서 확인합니다. 물체 하나의 수집을 마칠 때마다 요약과 데모 목록을 갱신합니다.

| 필드 | 확인할 내용 |
| --- | --- |
| `episodes`, `demos_attempted`, `successes` | 장면 수, 초기화 실패를 포함한 파지 시도 수, 저장된 데모 수 |
| `episode_results` | 장면별 안착 실패, 트레이 공간 부족, 계획 실패, 전체 파지 실패 또는 성공 |
| `planning` | 장면별 필터 통과 수(`filter_counts`), 계획 시도 수(`attempts`), 계획 성공 수(`planned`), 실패 원인(`status_counts`) |
| `grasp_results` | 시도 순서대로 초기화 오차(`reset_drift`), 실행 실패(`exec_failed`), 이송 불안정(`unstable_carry`), 자기충돌(`observed_self_collision`) 또는 성공(`success`) |

`planning`의 `release_retries`와 `release_recovered`는 놓기 재시도 횟수와 그중 계획에 성공한 횟수입니다. 같은 후보를 다시 계획해도 `attempts`에는 한 번만 셉니다.

</details>

## 실행 방법

### 설치

저장소 루트에서 Python 3.10 이상으로 CLI를 설치합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

<details>
<summary>GPU 없이 데이터 형식 확인하기</summary>

```bash
udg doctor --cpu
udg assets verify planner
udg example outputs/example
```

`outputs/example/episodes.csv`에서 합성 데모 한 개의 경로를 확인할 수 있습니다. 실제 기록 코드를 사용해 30 Hz 관측과 명령을 생성합니다. 영상과 촉각은 포함하지 않습니다. 다시 실행할 때는 새 출력 경로를 지정하세요.

단위 테스트는 아래 명령으로 실행합니다. Coal이 없으면 실제 충돌 형상을 검사하는 테스트를 건너뜁니다.

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests
```

</details>

### 시뮬레이션 환경과 에셋

수집에는 Linux, NVIDIA GPU와 드라이버, Conda, FFmpeg(`ffmpeg`, `ffprobe`)가 필요합니다. 수집기가 아래 이름으로 두 Conda 환경을 호출합니다.

| Conda 환경 | Python | 역할 | 주요 의존성 |
| --- | --- | --- | --- |
| `isaac601` | 3.12 | 시뮬레이션과 센서 기록 | Isaac Sim 6.0.1, NumPy, SciPy, trimesh, PyYAML, imageio |
| `bodex` | 3.10 | 파지 생성과 경로 계획 | BODex_api, cuRobo 0.7.8, PyTorch, PyTorch3D, Warp, Coal |

<details>
<summary>플래너 의존성과 빌드 설정</summary>

`third_party/`는 저장소에 포함되지 않습니다. 플래너 개발 환경은 PyTorch `2.8.0+cu128`과 Warp `1.15.0`을 사용합니다.

- 추가 패키지로 torch_scatter, coal_openmp_wrapper, usd-core(`pxr`), yourdfpy, NumPy, SciPy, trimesh, PyYAML을 설치합니다.
- BODex_api와 cuRobo의 메시 충돌 코드에 `wp.device_from_torch`를 적용합니다.
- BODex의 Coal 확장을 C++17로 빌드하고 `import coal`이 되는지 확인합니다.
- BODex 설정 파일 `manip/sim_xhand_sim2real/fc_right.yml`을 준비합니다.

</details>

[연구실 릴리스](https://github.com/gist-ailab/UltraDexGrasp/releases/latest)의 `UltraDexGrasp-ycb.zip`에는 코드와 실행 에셋이 함께 들어 있습니다. Git으로 클론했다면 압축을 푼 폴더의 `asset/` 경로를 지정합니다. [체크섬](asset/manifest.json)을 확인하고 빠진 파일만 복사합니다.

```bash
udg assets list
udg assets install --source /path/to/UltraDexGrasp/asset
```

그릇이나 접시만 수집해도 BODex 초기화와 Isaac Sim 안착 검사에 `ycb_mug`가 필요합니다. 첫 실행 전에 에셋과 두 워커를 점검합니다.

```bash
udg assets verify
udg doctor --objects ycb_mug ycb_bowl ycb_plate
udg bringup
udg check-planner
```

마지막 두 명령의 출력에서 각각 `BRINGUP RESULT: ALL PASS`와 `VALIDATE_RB5 RESULT: ALL PASS`를 확인합니다.

### 데모 수집

```bash
# 머그컵만 수집
udg collect --objects ycb_mug --seed 11 --run-name mug_demo

# 세 종류를 차례로 수집
udg collect --objects ycb_mug ycb_bowl ycb_plate --seed 11 --run-name dishes
```

실행마다 새 `--run-name`을 사용하세요. 이름을 생략하면 실행 시각으로 정합니다. 수집이 끝나면 `datasets/raw/mug_demo/episodes.csv`에서 머그컵 성공 데모를, `outputs/pickplace/mug_demo/summary.json`에서 전체 시도 결과를 확인할 수 있습니다.

<details>
<summary>장면 수와 파지 경로 수 조절하기</summary>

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

작업 영역 전체를 수집하려면 `--cover-pick-grid`를 추가합니다. 이 모드에서는 장면 수와 성공 개수 제한을 무시하고 물체마다 기본 격자 30 × 15칸에서 한 번씩 총 450개 장면을 시도합니다.

</details>

## 저장 구조

`episodes.csv`의 한 행이 성공 데모 하나를 가리킵니다. `epNN`은 장면 번호, `gKK`는 장면 안에서의 파지 시도 번호입니다. 실패한 시도의 영상과 센서 데이터는 남기지 않으므로 번호가 건너뛸 수 있습니다.

```text
datasets/raw/<run>/
├── episodes.csv                 # 성공 데모 경로, 작업 지시문, 프레임 수
├── config.yaml                  # 상속을 반영한 실행 설정
├── provenance.json              # 시드, 입력 해시, 워커 버전, 소스 정보
├── robot_cfg.json               # 로봇과 물리 파라미터
├── schema.json                  # 배열 크기, 단위, 좌표계
├── assets/                      # 물체 메시, 트레이, 촉각 레이아웃
└── <object>/epNN/gKK/
    ├── episode.npz              # 관절 상태와 명령, 깊이 영상, 힘·토크, 촉각
    ├── meta.json                # 초기 자세, 배치 목표, 단계 구간, 성공 판정
    └── head.mp4                 # RGB 영상, 640 × 480, 30 fps

outputs/pickplace/<run>/
├── summary.json                 # 물체별 집계, 장면과 파지 시도별 결과
├── exec_worker.log              # Isaac Sim 로그
└── plan_worker.log              # 플래너 로그
```

**학습용과 평가용 데이터는 장면(`<run>/<object>/epNN`) 단위로 나누세요.** 같은 장면에서 나온 데모는 물체의 초기 자세와 배치 목표를 공유합니다.

<details>
<summary>meta.json에서 파지와 판정 결과 확인하기</summary>

- `object_pose_world`와 `place_xy`는 물체의 초기 자세와 트레이 위 목표 좌표입니다. `release_gap`은 놓을 때 계획한 바닥 간격(m)입니다.
- `execute.tray_placement`에는 최종 자세와 속도에 대한 판정값이, `execute.self_collision_audit`에는 관측 자세의 자기충돌 검사 결과가 들어갑니다.
- 그릇의 깊은 파지 방향은 `bowl_yaw_deg`에 기록합니다. `execute.carry`에서 손목 기준 최대 이동량(`max_drift_m`)과 이송 중 최소 상승량(`min_transport_rise_m`)을 확인할 수 있습니다.

</details>

### 첫 번째 데모 읽기

현재 형식은 `obs_before_action`입니다. `state[i]`와 영상의 i번째 프레임은 `action[i]`를 실행하기 직전의 관측입니다. 마지막 행은 최종 관측을 담기 위해 직전 명령을 반복하므로 행동 복제 학습에서 제외합니다.

```python
import csv
import json
from pathlib import Path

import numpy as np

run = Path("datasets/raw/mug_demo")
with (run / "episodes.csv").open() as f:
    row = next(csv.DictReader(f), None)
if row is None:
    raise ValueError("저장된 데모가 없습니다. summary.json을 확인하세요.")

demo = run / row["path"]
meta = json.loads((demo / "meta.json").read_text())
segments = meta["subtasks"]["segments"]  # [start_frame, end_frame)
with np.load(demo / "episode.npz") as episode:
    state = episode["state"][:-1]
    action = episode["action"][:-1]
    depth_mm = episode["camera_depth_head"][:-1]

print(row["task"], state.shape, action.shape, depth_mm.shape)
```

### 주요 데이터 필드

`T`는 마지막 관측을 포함한 프레임 수입니다. RGB 영상과 깊이 영상도 같은 프레임 번호를 사용합니다. 전체 필드는 `schema.json`과 [기록 코드](isaacexec/episode.py)의 `SPEC`에서 확인할 수 있습니다.

| `episode.npz` 키 | 크기 | 의미 |
| --- | --- | --- |
| `timestamp`, `stage_id` | `(T,)` | 시뮬레이션 시각(초), 동작 단계 번호(0~8) |
| `state`, `action` | `(T, 18)` | 측정 관절각과 절대 목표 관절각(rad). RB5 6개, XHand 12개 순서 |
| `camera_depth_head` | `(T, 480, 640)` | 깊이(`uint16`, mm). 0은 무효값이며 `depth_scale`을 곱하면 m 단위 |
| `object_pose`, `wrist_pose`, `tcp_pose` | `(T, 7)` | 월드 좌표계 위치(m)와 쿼터니언 `[x, y, z, qw, qx, qy, qz]` |
| `wrist_wrench`, `tcp_wrench` | `(T, 6)` | 각 링크 좌표계의 힘(N)과 토크(N·m) |
| `fingertip_force` | `(T, 5, 3)` | 손끝이 환경에 가하는 힘(N). 관절 반력으로 추정하며 손끝 링크 좌표계로 표현 |
| `tactile_force` | `(T, 5, 120, 3)` | 손가락당 촉각 소자 120개의 힘(N), 법선 1축과 접선 2축 |

[촉각 모델](isaacexec/tactile_model.py)은 접촉 형상과 압력 중심에 따라 손끝 합력을 각 소자에 분배해 촉각 분포를 합성합니다. 손가락 순서는 `thumb, index, mid, ring, pinky`이며 `tactile_status`의 최하위 비트가 접촉 여부를 나타냅니다.

[독립 재생 패키지](replay/README.md)는 기존 20 Hz 데모의 내보내기를 지원합니다. 현재 기본 설정으로 수집한 30 Hz 데모는 지원하지 않습니다.

## 원본 프로젝트

[InternRobotics/UltraDexGrasp](https://github.com/InternRobotics/UltraDexGrasp)를 기반으로 RB5와 XHand의 식기 수집 작업에 맞게 수정했습니다. [논문](https://arxiv.org/abs/2603.05312) · [Apache 2.0 라이선스](LICENSE.txt)

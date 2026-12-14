# UltraDexGrasp · RB5 + XHand

Isaac Sim에서 **RB5와 XHand로 식기를 집어 OSTBIT 트레이에 놓는 시연 데이터**를 생성합니다. 대상은 YCB 머그컵, 그릇, 접시입니다. 오른팔과 오른손만 사용하며 왼팔은 홈 자세를 유지합니다.

성공한 시연마다 **관절 상태와 명령, RGB-D 영상, 힘·토크, 합성 촉각, 작업 지시문, 단계별 구간**을 기록합니다.

| 목적 | 시작점 | 준비물 |
| --- | --- | --- |
| 시뮬레이션에서 데모 생성 | [데모 수집](#데모-수집) | NVIDIA GPU, 두 Conda 환경, 로봇·물체 에셋 |
| 수집 결과와 실패 단계 확인 | [저장 구조](#저장-구조) | 수집 실행 폴더 |

## 수집 과정

1. **장면 생성** — 물체의 초기 위치와 회전각을 무작위로 정합니다. 손잡이를 포함한 물체 전체가 트레이 안에 들어오도록 목표 XY를 선택합니다.
2. **파지와 경로 계획** — BODex가 파지 후보를 생성하고 cuRobo가 역기구학과 충돌을 검사해 장면당 최대 30개 경로를 계획합니다.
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
| 배치 위치 | 목표 XY 오차 4 cm 미만, 물체 전체가 트레이 내부에 위치 |
| 정착 자세 | 물체 최하점과 트레이 바닥의 높이 차이 4 mm 이하, 초기 대비 기울기 변화 10° 이하 |
| 정착 속도 | 최종 선속도 0.02 m/s 미만, 각속도 0.2 rad/s 미만 |

## 데모 수집

### 실행 환경

Linux, NVIDIA GPU와 드라이버, Conda, FFmpeg(`ffmpeg`, `ffprobe`)가 필요합니다. 저장소 루트에서 Python 3.10 이상으로 CLI를 설치합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

[수집기](ultradexgrasp/pipeline/collector.py)는 두 워커를 각각 별도의 Conda 환경에서 실행합니다.

| Conda 환경 이름 | Python | 용도와 주요 의존성 |
| --- | --- | --- |
| `isaac601` | 3.12 | [시뮬레이션과 센서 기록](isaacexec/worker.py) · Isaac Sim 6.0.1, NumPy, SciPy, trimesh, PyYAML, imageio |
| `bodex` | 3.10 | [파지와 경로 계획](planner/worker.py) · BODex_api, cuRobo 0.7.8, PyTorch, PyTorch3D, Warp, torch_scatter, coal_openmp_wrapper, yourdfpy, NumPy, SciPy, trimesh, PyYAML |

`third_party/`는 저장소에 포함되지 않습니다. 플래너 개발 환경은 PyTorch `2.8.0+cu128`과 Warp `1.15.0`을 사용합니다.

- BODex_api와 cuRobo의 메시 충돌 코드에 `wp.device_from_torch` 적용
- BODex의 Coal 확장을 C++17로 빌드
- BODex 설정 파일 `manip/sim_xhand_sim2real/fc_right.yml` 필요

### 에셋 준비와 점검

머그컵 데모에 필요한 [에셋](asset/manifest.json)을 설치합니다. `--source`에 원본 `asset/` 경로를 지정합니다.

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

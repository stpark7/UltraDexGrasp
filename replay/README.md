# YCB bowl / mug 독립 재생 패키지

이 내보내기 도구는 **20 Hz `obs_before_action` 기록**을 지원한다. 물리 주파수는 240 Hz이고 명령 한 개당 12번의 물리 스텝을 실행한다.
현재 기본 설정으로 수집한 **30 Hz** 데모는 소스 저장소에서 `python -m tools.replay_episode datasets/raw/<run> --check-only`로 검증하고, Isaac Sim 환경에서 `--check-only`를 빼고 재생한다.

`config.yaml` 하나에서 로봇·물리·물체·초기 씬·센서·저장 관측을 설정하고, 저장된 오른팔 관절 위치 명령을 Isaac Sim 6.0.1에서 다시 실행한다. 원본 UltraDexGrasp 저장소와 BODex/cuRobo 플래너는 실행에 필요하지 않다. Isaac Sim 실행 환경은 별도로 필요하다.

기본 입력은 2026-09-19 bowl 31개와 mug 30개, 총 **61개 데모 / 12개 초기 씬 / 13,852개 명령**이다. `episodes/`에는 `action`과 선택적 `stage_id`만 있으며, 원본 관측·영상·계획은 포함하지 않는다.

```text
replay_data/
  config.yaml                       # 유일한 편집 설정
  replay.py                         # 실행 / check-only
  replay_core.py, replay_runtime.py
  manifest.json                     # 입력·모델·실행 코드 해시, 원본 변환 이력
  episodes/ycb_bowl/ep00/g02/actions.npz
  episodes/ycb_mug/ep00/g01/actions.npz
  usd/recorded_scene.usda            # 기록 당시 로봇으로 연결된 씬
  usd/*_left_recorded.usd            # 기록 당시 왼팔 별도 파일
  objects/<code>/mesh/simplified.obj
  objects/<code>/urdf/meshes/*.obj    # 촉각 관찰용 CoACD 조각
  sensors/taxels_right.npz
  runtime/isaacexec/                 # 필요한 Isaac 실행 모듈만 포함
```

기존 폴더의 왼팔 USD 변형은 그대로 유지된다. `recorded_scene.usda`는 별도 이름의 기록 당시 왼팔 파일을 참조한다. 오른팔과 환경 파일은 원래 파일명을 사용한다.

## 실행

`numpy`와 `PyYAML`이 있는 Python으로 설정·입력·관절 순서·해시를 먼저 확인할 수 있다. 이 명령은 Isaac을 시작하지 않는다.

```bash
cd /path/to/replay_data
/usr/bin/python3 replay.py --check-only
/usr/bin/python3 replay.py --episodes 'ycb_bowl/ep00/g02' --check-only
```

실제 실행은 Isaac Sim 6.0.1 환경에서 한다. 실행 모듈은 `numpy`, `PyYAML`, `scipy`, `trimesh`를 사용하고 RGB MP4 저장에는 FFmpeg가 필요하다. 원본 환경 이름을 사용하는 예:

```bash
conda run -n isaac601 python replay.py --output results/all
conda run -n isaac601 python replay.py \
  --episodes 'ycb_bowl/ep00/g02' 'ycb_mug/ep00/g01' \
  --output results/two
```

데모 선택은 `--episodes`의 패턴이나 `replay.episodes`로 한다. `--max 1`은 선택된 데모 중 첫 번째만 실행한다. `--config /path/to/config.yaml`로 다른 설정을 선택할 수 있다. 출력 폴더는 새 경로여야 하며, 기존 결과를 덮어쓰지 않는다.

설정 파일 안의 상대 경로는 **해당 `config.yaml`이 있는 폴더** 기준이다. 패키지 전체를 옮겨도 원본 저장소의 절대 에셋 경로가 필요하지 않다. CLI의 `--output` 상대 경로는 실행한 현재 폴더 기준이며 설정값을 덮어쓴다. 기본 설정의 출력은 `results/default`이다.

Isaac Kit는 종료 코드를 감출 수 있으므로 마지막 `REPLAY RESULT:` 줄과 결과 보고서를 확인한다. 각 데모에는 `observations.npz`, `metadata.json`, `replay_report.json`과 켜진 카메라의 `videos/`가 저장된다. 출력 루트에는 전체 요약, 실제 선택을 반영한 `config.resolved.yaml`, 입력·모델·실행 코드 해시를 보존한 `manifest.snapshot.json`이 저장된다.

## config.yaml의 역할

| 섹션 | 설정 내용 |
|---|---|
| `robot` | 씬 USD, 두 팔 articulation/base/root 경로, 오른손 기준 링크, 카메라 prim. 팔별 canonical `joint_names`, `home_q`, 최종 PD 게인, 힘·속도·관절 한계, solver 반복 수, 중력. 공통 중력 보상과 자기 충돌 여부. |
| `simulation` | 제어·물리 시간 간격, 명령당 물리 스텝 수, 활성 physics scene과 solver·broadphase·CCD·마찰·안정화, 테이블 높이, 리셋 안착 판정과 카메라 warmup 렌더 수. |
| `objects` | 코드별 메시, 배율, 질량, 정·동 마찰, 반발·감쇠·접촉/휴지 오프셋, sleep threshold, solver 반복 수, 충돌 근사와 convex decomposition 한계. |
| `scenes` | `<object>/epNN`별 물체 초기 월드 자세·선속도·각속도·배치 목표 XY. 같은 초기 씬의 여러 grasp가 이를 공유한다. |
| `sensors` | 촉각 레이아웃·모델 파라미터와 PhysX 법선 접촉력 관찰 여부. |
| `evaluation` | 들어 올림 높이, 배치 XY/Z 오차, 최대 허용 상승 높이. 기본 재생에는 조기 중단이 없다. |
| `replay` | 데모 패턴, 저장할 관측 채널, 카메라별 prim/RGB/depth/해상도, 출력 경로, depth 클리핑, RGB NPZ 추가 저장 여부. |

기본 물리 주기는 `control_dt_s: 0.05`, `physics_dt_s: 1/240`, `substeps_per_action: 12`이다. YAML에서는 `physics_dt_s`를 실수 `0.004166666666666667`로 적는다. `control_dt_s = physics_dt_s × substeps_per_action`이어야 한다. 같은 저장 명령을 다른 제어 주기로 실행하면 물리 궤적이 달라진다.

리셋은 물체 저작의 첫 physics commit 후 초기 pose와 속도를 설정하고 두 팔을 홈으로 되돌린다. 기본값은 20번째 제어 스텝부터 선속도 `< 0.005 m/s`, 각속도 `< 0.05 rad/s`가 연속 10스텝 유지되는지 검사하며, 최대 160스텝 안착을 기다린다. 카메라가 켜져 있으면 추가 warmup 렌더 10회 후 첫 관측을 얻는다.

## 관측·카메라 선택

기본 관측은 `state`, `object_pose`, `tcp_pose`, `tcp_wrench`이고 head 카메라는 RGB+depth, `[320, 240]`이다. 원하는 채널명을 `replay.observations` 목록에 추가한다.

| 종류 | 선택 가능한 이름 |
|---|---|
| 관절 자세 | `state`, `arm_q`, `hand_q`, `left_q` |
| 자세 | `object_pose`, `wrist_pose`, `tcp_pose`, `fingertip_pose` |
| 속도 | `object_vel`, `wrist_vel`, `tcp_vel`, `arm_qd`, `hand_qd`, `left_qd` |
| 관절 토크 | `arm_tau`, `hand_tau`, `arm_tau_ff`, `hand_tau_ff` |
| F/T | `wrist_wrench`, `tcp_wrench`, `fingertip_wrench`, `link_wrench` |
| 손끝·촉각 | `fingertip_force`, `fingertip_cop`, `fingertip_physx_normal_force`, `tactile_force`, `tactile_status`, `tactile_diag` |

예를 들어 힘과 촉각만 저장하고 영상 없이 실행하려면:

```yaml
replay:
  episodes: ['ycb_bowl/*/*', 'ycb_mug/*/*']
  observations: [tcp_wrench, fingertip_force, fingertip_pose, tactile_force, tactile_status]
  cameras: {}
  output: results/forces
  depth_max_m: 5.0
  rgb_npz: false
```

`cameras: {}`이면 카메라 render product를 만들지 않는다. 저장 채널 선택과 관계없이 모든 명령을 실행하고 물체 움직임으로 작업 성공을 판정한다. `timestamp`는 자동 저장하며, 켜진 카메라의 자세·내부 파라미터·해상도는 함께 기록한다. `camera_pose_<cam>`은 ROS optical(+Z 전방, +Y 아래), `camera_pose_world_<cam>`은 Isaac 카메라 월드 축 규약이다.

카메라별 `resolution`은 `[width, height]`이다. RGB MP4를 켜면 인코더 규약상 너비와 높이는 모두 짝수여야 한다. `rgb_npz: true`이면 uint8 RGB NPZ도 추가한다. Depth는 image plane까지 거리인 uint16 mm이고 `0`은 무효 또는 클리핑된 값이다. 선택한 손끝/촉각 관측에 필요한 촉각 관찰자는 `sensors.tactile.enable: false`여도 자동으로 켜진다. `fingertip_physx_normal_force`를 선택하면 `sensors.fingertip_contact_forces: true`가 필요하며, 잘못된 채널명이나 누락된 센서 에셋은 실행 전 검증에서 거절한다.

Isaac의 렌더 파이프라인에서는 한 번 렌더한 뒤에도 이전 RGB/depth가 반환될 수 있다. 카메라 내부 데이터는 매 렌더에서 갱신하고, 저장은 제어 주기에 맞춘다. 재생기는 모든 활성 카메라의 프레임 갱신 시각이 현재 상태의 참조 시각과 일치할 때까지 렌더만 추가 진행한다. 최대 8회 안에 준비되지 않으면 해당 데모를 실패로 보고한다. `metadata.json`의 `runtime.rendering`에는 이 판정에 사용한 SDK 렌더 참조 시각과 실제 갱신 횟수를 기록한다. 이 참조 시각은 저장 관측의 시뮬레이션 `timestamp`와 구분한다.

`replay_report.json`의 `physics_execution`에는 PhysX pre-step 이벤트로 측정한 시간·스텝 수와 실행/물리 Hz를 저장한다. 관찰자 등록 후 누적 카운터의 시작·종료 차이를 사용한다. 실제 물리 스텝 수가 `T × substeps_per_action`, 시간 증가가 `T × control_dt_s`와 다르면 해당 데모를 실패로 보고한다. 센서 수집·카메라 렌더가 물리 시간을 추가 진행하는 오류를 탐지한다. SDK의 전역 post-step 카운터는 빈 참조 scene의 이벤트도 세므로 `global_post_step_clock`에 진단값으로 별도 보존한다.

## 명령·좌표·센서 규약

`action`은 float32 `(T,18)` **절대 관절 위치 목표**이다. 팔 6개 뒤에 XHand 12개를 `robot.right.joint_names`의 canonical 순서로 연결하며 단위는 rad이다. 왼팔에는 매 명령마다 `robot.left.home_q`를 적용한다. 속도/토크 제어나 Cartesian 목표로 해석하지 않는다.

원본 2026-09-19 데이터는 `obs_before_action`이다. 원본의 마지막 행은 마지막 명령을 반복한 종단 관측용 행이다. 변환기는 정확히 `source.action[:-1]`과 선택적 `source.stage_id[:-1]`만 저장하고 기존 settling hold는 모두 보존한다. 추가 hold, 재계획, 조기 성공 종료는 없다. T개 명령이면 **명령 전 관측 T개 + 마지막 실행 후 관측 1개 = T+1개 관측**이다.

물체·손목·TCP 자세는 `[x,y,z,w,x,y,z]`, 월드 좌표, m와 wxyz quaternion이다. `object_pose`는 메시 원점이고 강체 COM 위치와 다를 수 있다. 선속도는 해당 pose 원점 기준이며 PhysX 마지막 서브스텝 순간값이다. 20 Hz pose 차분 속도와 같지는 않다.

`wrist_wrench`와 `tcp_wrench`는 자식 링크 원점·로컬 축에서 부모가 자식에 가하는 `[Fx,Fy,Fz,Tx,Ty,Tz]` 반력이다. 단위는 N/N·m이다. 오른팔 중력과 매 physics substep feedforward 중력 보상을 기본으로 사용한다.

`fingertip_force`는 원위 링크(link2) 조인트 반력에서 자중·설정된 관성항을 보정한 **손끝→환경** 합력이며 link2 로컬 축이다. 월드로 옮기려면 같은 행의 `fingertip_pose` 회전을 사용한다. 별도 `fingertip_physx_normal_force`는 **환경→손끝** 월드 법선 접촉력이다. 두 채널의 부호·축·포함 성분은 서로 다르다.

`tactile_force`의 손가락 순서는 `[thumb,index,mid,ring,pinky]`, 손가락당 120 taxel, taxel 로컬 `[normal,tangent1,tangent2]` 성분이다. 레이아웃 파일의 원래 손가락 순서는 로더에서 재정렬된다. 링크 축으로 변환한 taxel 힘의 합은 손끝 합력을 재현하지만 **분포는 기하·Winkler/CoP 모델로 만든 합성 관측**이다. CoACD 조각은 이 관찰자에 사용하고 PhysX 충돌은 설정된 근사로 별도 cook한다. 무접촉 CoP와 해당 없는 촉각 진단의 NaN은 정상이다. 로컬 힘을 비교할 때에는 링크 축과 조인트 앵커도 같아야 한다.

## 재현성과 원본 비교

기록 당시 `robot_cfg.json`의 물리 설명에는 `ccd: false`, `bounce_threshold: 2.0`이 들어 있었다. 실제 활성 컨텍스트는 `/physicsScene`이며 확인된 설정은 **240 Hz, TGS, MBP, CPU dynamics, CCD=true, bounce=0, stabilization=false**이다. 참조 USD의 `/World/PhysicsScene`은 비활성 씬이다. 패키지는 실제 활성 설정을 `simulation` 기본값으로 사용하고, 옛 선언값은 `manifest.json`의 provenance에 따로 보존한다. 각 실행의 `metadata.json`에는 실행 당시 읽어온 물리·로봇·물체·카메라 설정을 기록한다.

물체 `sleep_threshold` 기본값도 실제 기록 경로에서 읽은 **0**을 사용한다. 원래 물체 저작 함수의 선언은 `0.005`였지만 이후 `SingleRigidPrim`이 `prepare_contact_sensors=True`인 `RigidPrim`을 만들면서 이를 0으로 바꾼다. Manifest에 두 값과 적용 순서를 보존한다. 재생에서는 이 초기화 이후 설정값을 적용하므로 명시적으로 다른 값을 편집하면 해당 값이 반영된다.

원본 데이터가 있으면 별도 경로를 지정해 관절/물체 궤적과 선택된 센서값을 비교할 수 있다. 경로는 두 원본 run 폴더의 부모다.

```bash
conda run -n isaac601 python replay.py \
  --episodes 'ycb_bowl/ep00/g02' \
  --reference-data /path/to/datasets/raw \
  --output results/reference_bowl
```

**작업 성공**(lift/place/과도한 상승 검사)과 **원본 수치 일치**는 별도로 보고한다. 설정·모델·Isaac 버전·리셋 상태가 달라지면 동일 action도 다른 궤적/힘을 만들 수 있다. 비교는 원본 관측을 시뮬레이터에 주입하지 않는다. 입력 해시가 맞는 것만으로 물리 또는 센서값 일치를 뜻하지 않는다.

`manifest.json`은 변환 입력·모델·관찰자·실행 코드의 SHA-256과 각 데모의 원본 NPZ/meta 해시, 원본 전체 action 및 실행 action 바이트 해시를 보존한다. `config.yaml`은 편집용이므로 불변 파일 해시 목록에서 제외하며 각 실행에서 사용한 설정의 해시를 기록한다.

## 소스 저장소에서 다시 내보내기

원본 run에는 `config.yaml`, `robot_cfg.json`, 데모별 `meta.json`과 `episode.npz`, 물체 메시와 촉각 레이아웃이 필요하다. 기록 당시의 로봇 씬과 이 씬이 참조하는 USD 파일도 원본 설정의 경로에 둔다. 촉각 계산에 쓰는 CoACD 조각은 각 run의 `assets/<object>/urdf/meshes/convex_piece_*.obj`에 둔다. 기본 예제에 쓰인 2026-09-19 데이터와 에셋은 저장소에 포함되지 않는다.

```bash
cd /path/to/UltraDexGrasp
/usr/bin/python3 -m replay.export --output /path/to/new_replay_data
cd /path/to/new_replay_data
/usr/bin/python3 replay.py --check-only
```

기본으로 두 2026-09-19 run을 변환한다. `--source-run datasets/raw/<run>`을 여러 번 주면 원본을 명시할 수 있다. 명령 정렬·주기·왼팔 홈·공유 로봇·씬 일관성을 확인한 뒤 새 폴더 또는 빈 폴더에만 내보낸다. 변환 요약에는 데모·씬·명령 수와 action/입력/에셋/실행 코드/전체 바이트 수가 표시된다. 기본 두 run을 내보낸 뒤 검증에 성공하면 `CHECK RESULT: PASS 61 demos, 13852 actions, 13913 observations`가 출력된다.

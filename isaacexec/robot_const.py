"""RB5+XHand 조인트 순서·홈포즈 상수와 이름 기반 dof 리매핑.

이 모듈은 Isaac/pxr을 import하지 않는다(순수 numpy) — Isaac 없이 단위테스트 가능.
canonical 순서 = [팔 6 (base..wrist3), 손 12 (XHAND_*_DEFAULT_JOINT_ORDER)].
USD의 조인트 수치는 전부 deg이므로, 여기의 홈포즈 상수가 라디안 단일 소스다.
"""
import numpy as np

RB5_ARM_JOINT_ORDER = ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']

# rb_xhand_dual_scene.usda 실측 홈포즈(deg) → rad. left 부호 반전은 M1 게이트에서 FK로 검증되는 가설.
RB5_RIGHT_HOME_JOINT = np.deg2rad(np.array([126.75, -14.83, -108.57, -56.52, 126.67, 0.0]))
RB5_LEFT_HOME_JOINT = -RB5_RIGHT_HOME_JOINT

XHAND_LEFT_DEFAULT_JOINT_ORDER = ['left_hand_thumb_bend_joint', 'left_hand_thumb_rota_joint1', 'left_hand_thumb_rota_joint2', 'left_hand_index_bend_joint', 'left_hand_index_joint1', 'left_hand_index_joint2', 'left_hand_mid_joint1', 'left_hand_mid_joint2', 'left_hand_ring_joint1', 'left_hand_ring_joint2', 'left_hand_pinky_joint1', 'left_hand_pinky_joint2']
XHAND_RIGHT_DEFAULT_JOINT_ORDER = ['right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2', 'right_hand_index_bend_joint', 'right_hand_index_joint1', 'right_hand_index_joint2', 'right_hand_mid_joint1', 'right_hand_mid_joint2', 'right_hand_ring_joint1', 'right_hand_ring_joint2', 'right_hand_pinky_joint1', 'right_hand_pinky_joint2']
XHAND_LEFT_HOME_JOINT = np.array([20, 20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 20]) * np.pi / 180
XHAND_RIGHT_HOME_JOINT = np.array([20, 20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 20]) * np.pi / 180

# PhysX BFS 실측 순서(마스터 플랜 §2). 런타임 검증(crosscheck) 전용 — 매핑에 직접 사용 금지.
ISAAC_BFS_HAND_ORDER_RIGHT = ['right_hand_index_bend_joint', 'right_hand_mid_joint1', 'right_hand_pinky_joint1', 'right_hand_ring_joint1', 'right_hand_thumb_bend_joint', 'right_hand_index_joint1', 'right_hand_mid_joint2', 'right_hand_pinky_joint2', 'right_hand_ring_joint2', 'right_hand_thumb_rota_joint1', 'right_hand_index_joint2', 'right_hand_thumb_rota_joint2']


def build_canonical_index(dof_names, hand_joint_order):
    """physx `dof_names` → canonical [팔6, 손12] 인덱스 배열(길이 18).

    사용법:  qpos_canonical = qpos_physx[idx]
            action_physx = np.empty(18); action_physx[idx] = action_canonical
    이름이 하나라도 없으면 ValueError(list.index) — 조용한 뒤섞임 방지.
    """
    names = list(dof_names)
    if len(set(names)) != len(names):
        # 중복 이름이면 names.index가 첫 항만 잡아 한 physx dof가 np.empty 쓰레기로 지령된다.
        raise ValueError(f'duplicate dof names: {names}')
    if len(names) != len(RB5_ARM_JOINT_ORDER) + len(hand_joint_order):
        raise ValueError(f'expected 18 dofs, got {len(names)}: {names}')
    try:
        idx = [names.index(j) for j in list(RB5_ARM_JOINT_ORDER) + list(hand_joint_order)]
    except ValueError as e:
        raise ValueError(f'joint name mismatch against {names}') from e
    return np.array(idx, dtype=np.int64)

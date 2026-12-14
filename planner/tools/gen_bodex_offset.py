"""Derive the constant transform that maps a BODex wrist pose onto the SNU hand root.

The BODex wrist reference in
``asset/curobo_rb5/bodex_xhand_wrist_calibration.urdf`` preserves the joint
frames from the UR5e+XHand calibration. BODex emits the world pose of the
hand-root link named ``base`` in that reference. The RB5 URDF's hand root is
``right_hand_link``.

Both URDFs describe the same physical XHand, but every hand link frame in one is
the corresponding frame in the other re-expressed in a permuted basis:

    p_old = M @ p_snu,     T_oldRHL_L(q) = M4 @ T_snuRHL_L(q) @ inv(M4)

for a single fixed rotation M (M4 = M with a zero translation). M is solved here
from the fingertip positions at zero hand configuration -- it is not assumed --
and then checked against every hand link over random configurations.

Because both frames describe the same rigid body, the pose the SNU model must be
commanded to is

    T_world_right_hand_link = T_world_bodexbase @ X,     X = T_oldbase_oldRHL @ M4

which is what gets written to asset/curobo_rb5/bodex_wrist_offset.json.

A note on the verification, since it differs from what was originally specified:
the identity ``T_oldbase_tip(q) == X @ T_snuRHL_tip(q)`` cannot hold for the
rotation part, because the tip *frames* themselves differ between the two URDFs by
the same M4. What holds exactly is

    T_oldbase_tip(q) == X @ T_snuRHL_tip(q) @ inv(M4)

and, as a corollary that does match the original wording, tip *origins* (the
translation column) agree under the plain form, since inv(M4) has no translation.
Both numbers are computed and both are stored.

Usage:
    conda run -n bodex python planner/tools/gen_bodex_offset.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urdf_fk as fk  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CALIBRATION_URDF = os.path.join(REPO, "asset", "curobo_rb5",
                                "bodex_xhand_wrist_calibration.urdf")
SNU_URDF = os.path.join(REPO, "asset", "curobo_rb5", "rb_xhand_right_arm.urdf")
OUT = os.path.join(REPO, "asset", "curobo_rb5", "bodex_wrist_offset.json")

TIPS = ["right_hand_thumb_rota_tip", "right_hand_index_rota_tip",
        "right_hand_mid_tip", "right_hand_ring_tip", "right_hand_pinky_tip"]

HAND_LINKS = TIPS + [
    "right_hand_thumb_bend_link", "right_hand_thumb_rota_link1",
    "right_hand_thumb_rota_link2", "right_hand_index_bend_link",
    "right_hand_index_rota_link1", "right_hand_index_rota_link2",
    "right_hand_mid_link1", "right_hand_mid_link2",
    "right_hand_ring_link1", "right_hand_ring_link2",
    "right_hand_pinky_link1", "right_hand_pinky_link2",
]

HAND_JOINTS = [
    "right_hand_thumb_bend_joint", "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2", "right_hand_index_bend_joint",
    "right_hand_index_joint1", "right_hand_index_joint2",
    "right_hand_mid_joint1", "right_hand_mid_joint2",
    "right_hand_ring_joint1", "right_hand_ring_joint2",
    "right_hand_pinky_joint1", "right_hand_pinky_joint2",
]


def solve_basis_change(old, snu, zero) -> np.ndarray:
    """Least-squares M with p_old = M p_snu over the fingertip origins, projected to SO(3)."""
    P_old = np.stack([fk.relative_transform(old, "right_hand_link", t, zero)[:3, 3]
                      for t in TIPS], axis=1)
    P_snu = np.stack([fk.relative_transform(snu, "right_hand_link", t, zero)[:3, 3]
                      for t in TIPS], axis=1)
    M_ls = P_old @ np.linalg.pinv(P_snu)
    U, _, Vt = np.linalg.svd(M_ls)
    M = U @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
    # The fingertip origins are close to coplanar, so the fit carries ~1e-5 noise.
    # Snap to the exact signed permutation it lands on -- but only if it really is
    # one, so a genuinely non-axis-aligned answer still surfaces.
    snapped = np.round(M)
    if np.max(np.abs(M - snapped)) < 1e-3 and np.allclose(snapped @ snapped.T, np.eye(3)):
        return snapped
    return M


def main() -> None:
    old = fk.load(CALIBRATION_URDF)
    snu = fk.load(SNU_URDF)
    zero = {n: 0.0 for n in HAND_JOINTS}
    limits = {j.name: (j.limit.lower, j.limit.upper)
              for j in snu.actuated_joints if j.name in HAND_JOINTS}

    M = solve_basis_change(old, snu, zero)
    M4 = np.eye(4)
    M4[:3, :3] = M
    M4_inv = np.linalg.inv(M4)

    X = fk.relative_transform(old, "base", "right_hand_link", zero) @ M4

    rng = np.random.default_rng(0)
    cfgs = [dict(zero)] + [{n: float(rng.uniform(*limits[n])) for n in HAND_JOINTS}
                           for _ in range(49)]

    pos_err = rot_err = 0.0          # T_oldbase_tip == X @ T_snu_tip @ inv(M4)
    pos_err_plain = rot_err_plain = 0.0   # T_oldbase_tip == X @ T_snu_tip
    link_pos = link_rot = 0.0        # basis-change identity over every hand link
    for cfg in cfgs:
        for tip in TIPS:
            A = fk.relative_transform(old, "base", tip, cfg)
            B = X @ fk.relative_transform(snu, "right_hand_link", tip, cfg)
            pos_err = max(pos_err, float(np.linalg.norm(A[:3, 3] - (B @ M4_inv)[:3, 3])))
            rot_err = max(rot_err, fk.rotation_error(A[:3, :3], (B @ M4_inv)[:3, :3]))
            pos_err_plain = max(pos_err_plain, float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
            rot_err_plain = max(rot_err_plain, fk.rotation_error(A[:3, :3], B[:3, :3]))
        for link in HAND_LINKS:
            A = fk.relative_transform(old, "right_hand_link", link, cfg)
            B = M4 @ fk.relative_transform(snu, "right_hand_link", link, cfg) @ M4_inv
            link_pos = max(link_pos, float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
            link_rot = max(link_rot, fk.rotation_error(A[:3, :3], B[:3, :3]))

    quat = fk.matrix_to_quat_wxyz(X)
    calibration_urdf = os.path.basename(CALIBRATION_URDF)
    payload = {
        "description": ("Pose of the SNU rb_xhand_right_arm.urdf 'right_hand_link' frame "
                        "expressed in the BODex wrist frame (the 'base' link of "
                        f"{calibration_urdf}). Apply as "
                        "T_world_right_hand_link = T_world_bodexbase @ matrix."),
        "from_frame": f"{calibration_urdf}:base (BODex wrist output frame)",
        "to_frame": "rb_xhand_right_arm.urdf:right_hand_link",
        "matrix": [[float(v) for v in row] for row in X],
        "position": [float(v) for v in X[:3, 3]],
        "quaternion_wxyz": [float(v) for v in quat],
        "verified_max_pos_err": pos_err,
        "verified_max_rot_err": rot_err,
        "basis_change_M": [[float(v) for v in row] for row in M],
        "hand_joint_values_transfer_unchanged": True,
        "verification": {
            "protocol": ("5 fingertip frames x 50 hand configurations (1 zero + 49 random "
                         "within URDF limits)"),
            "identity_checked": "T_oldbase_tip(q) == X @ T_snuRHL_tip(q) @ inv(M4)",
            "max_pos_err": pos_err,
            "max_rot_err": rot_err,
            "plain_form_max_pos_err": pos_err_plain,
            "plain_form_max_rot_err": rot_err_plain,
            "plain_form_note": ("T_oldbase_tip == X @ T_snuRHL_tip holds for tip origins "
                                "but not orientations: the tip frames of the two URDFs "
                                "differ by the same basis change M4."),
            "basis_change_identity": "T_oldRHL_link(q) == M4 @ T_snuRHL_link(q) @ inv(M4)",
            "basis_change_max_pos_err": link_pos,
            "basis_change_max_rot_err": link_rot,
            "basis_change_links_checked": len(HAND_LINKS),
        },
    }
    with open(OUT, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    np.set_printoptions(precision=8, suppress=True)
    print("M (p_old = M p_snu), solved from fingertip origins:")
    print(M)
    print("\nX (pose of SNU right_hand_link in the BODex 'base' frame):")
    print(X)
    print("position       :", X[:3, 3].tolist())
    print("quaternion wxyz:", quat.tolist())
    print(f"\ntip frames  X @ T_snu @ inv(M4):   max pos {pos_err:.3e} m   max rot {rot_err:.3e} rad")
    print(f"tip frames  X @ T_snu (plain form): max pos {pos_err_plain:.3e} m   "
          f"max rot {rot_err_plain:.3e} rad")
    print(f"basis change over {len(HAND_LINKS)} hand links: max pos {link_pos:.3e} m   "
          f"max rot {link_rot:.3e} rad")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

"""Fit cuRobo collision spheres to the RB5-850E + XHand-right meshes.

The URDF's meshes live outside the repo, so this script is the only thing that
needs them; cuRobo itself never resolves a mesh path (it loads the URDF with
``yourdfpy.filename_handler_null``).

Mesh source: the URDF's ``<collision>`` meshes are 20-vertex convex boxes
(``*_remeshed.obj``), far too coarse to fit spheres to -- a sphere chain fitted to
link2's collision box protrudes ~9 cm. The detailed geometry lives in the visual
meshes (which for the arm are byte-identical to ``rb5_850e/collision/link*.stl``),
so spheres are fitted to the visual meshes instead, in the LINK-LOCAL frame with
the URDF ``<origin>`` baked in.

Fit: k-means over interior (voxel-filled) samples for the initial centers, then a
few rounds of "assign surface samples to the nearest center, replace the center
with the minimum enclosing ball of its points" (Badoiu-Clarkson). Final radii are
the exact max distance to the assigned surface samples, so the sphere union
contains every sampled surface point.

Reported per link:
  residual   max distance from a mesh surface sample to the nearest sphere surface,
             counted only where the point lies outside every sphere. This is the
             "does the sphere set contain the mesh" number the spec budgets at
             1.5 cm (arm) / 8 mm (fingers). It is 0 by construction of the radii.
  protrusion max distance a sphere surface reaches beyond the mesh, measured
             against the filled voxel occupancy (robust to the non-watertight
             visual meshes). Informational: single-sphere-per-cross-section chains
             on a rounded-square arm profile cannot go below ~2 cm, and the UR5E
             reference config in asset/ur5e_with_xhand_urdf_offset_sim2real is in
             the same range.

The fitted spheres are written to asset/curobo_rb5/collision_spheres.gen.yml and,
unless --no-update-yaml is passed, spliced into the ``collision_spheres:`` block of
asset/curobo_rb5/rb5_xhand_right.yml in place.

Usage:
    conda run -n bodex python planner/tools/gen_spheres.py [-o OUT.yml] [--no-update-yaml]
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import trimesh
import yourdfpy
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF_PATH = os.path.join(REPO, "asset", "curobo_rb5", "rb_xhand_right_arm.urdf")
MESH_ROOT = "/home/lee/sangtae/sanjaboo/rb_xhand_data_gen/assets/rb5_xhand_dual/rb_xhand"
DEFAULT_OUT = os.path.join(REPO, "asset", "curobo_rb5", "collision_spheres.gen.yml")
ROBOT_YML = os.path.join(REPO, "asset", "curobo_rb5", "rb5_xhand_right.yml")

# The root link `base` (the pedestal column) and `link0` (the arm's mount seat at
# z = 0.845) are deliberately absent. Both are static links embedded in the
# workbench volume: the planner's world model carries a table cuboid whose top is
# at z = 0.845, so any sphere on them permanently penetrates that cuboid and every
# MotionGen plan starts infeasible. Neither link can move relative to the table, so
# world and self collision for them carry no information here.
LINK_SPEC: List[Tuple[str, int]] = [
    ("link1", 8),
    ("link2", 8),
    ("link3", 8),
    ("link4", 6),
    ("link5", 6),
    ("link6", 4),
    ("tcp", 4),
    ("right_hand_link", 8),
    ("right_hand_thumb_bend_link", 2),
    ("right_hand_thumb_rota_link1", 3),
    ("right_hand_thumb_rota_link2", 3),
    ("right_hand_index_bend_link", 2),
    ("right_hand_index_rota_link1", 3),
    ("right_hand_index_rota_link2", 3),
    ("right_hand_mid_link1", 3),
    ("right_hand_mid_link2", 3),
    ("right_hand_ring_link1", 3),
    ("right_hand_ring_link2", 3),
    ("right_hand_pinky_link1", 3),
    ("right_hand_pinky_link2", 3),
]

FINGER_PREFIXES = ("right_hand_thumb", "right_hand_index", "right_hand_mid",
                   "right_hand_ring", "right_hand_pinky")

# Hand-authored spheres for links with no usable mesh. Empty: the only such link
# was the geometry-less root `base`, and the pedestal it stands for is excluded
# (see LINK_SPEC above).
MANUAL_SPHERES: Dict[str, List[Dict]] = {}


def _kmeans(X: np.ndarray, k: int, iters: int = 200, seed: int = 0) -> np.ndarray:
    """Plain k-means with k-means++ seeding (numpy only; sklearn is not in the env)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    k = min(k, n)
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for i in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers[i] = X[rng.choice(n, p=p)]
        d2 = np.minimum(d2, ((X - centers[i]) ** 2).sum(1))
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        moved = 0.0
        for i in range(k):
            pts = X[lab == i]
            if len(pts) == 0:
                continue
            new = pts.mean(0)
            moved = max(moved, float(np.linalg.norm(new - centers[i])))
            centers[i] = new
        if moved < 1e-6:
            break
    return centers


def _meb_center(P: np.ndarray, iters: int = 300) -> np.ndarray:
    """Badoiu-Clarkson approximate minimum enclosing ball centre."""
    c = P.mean(0)
    for i in range(1, iters + 1):
        far = P[np.argmax(((P - c) ** 2).sum(1))]
        c = c + (far - c) / (i + 1)
    return c


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def _occupancy(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, float]:
    """Filled voxel centres and the pitch used, as a watertight-free solid proxy."""
    pitch = max(float(np.max(mesh.extents)) / 48.0, 2e-4)
    try:
        pts = np.asarray(mesh.voxelized(pitch=pitch).fill().points)
    except Exception:
        pts = np.asarray(mesh.voxelized(pitch=pitch).points)
    if len(pts) == 0:
        pts = np.asarray(mesh.vertices)
    return pts, pitch


def fit_spheres(mesh: trimesh.Trimesh, k: int, seeds: int = 6
                ) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fit `k` spheres, keeping the seed whose spheres bulge least past the mesh."""
    surf, _ = trimesh.sample.sample_surface(mesh, 30000, seed=0)
    surf = np.vstack([surf, mesh.vertices])
    solid, pitch = _occupancy(mesh)
    tree = cKDTree(solid)
    unit = _fibonacci_sphere(256)

    best = None
    for seed in range(seeds):
        centers, radii, residual = _fit_once(surf, solid, k, seed)
        shell = np.concatenate([centers[i] + radii[i] * unit for i in range(len(centers))])
        d, _ = tree.query(shell)
        protrusion = float(np.max(np.maximum(0.0, d - pitch * np.sqrt(3.0) / 2.0)))
        if best is None or protrusion < best[3]:
            best = (centers, radii, residual, protrusion)
    return best


def _fit_once(surf: np.ndarray, solid: np.ndarray, k: int, seed: int
              ) -> Tuple[np.ndarray, np.ndarray, float]:
    centers = _kmeans(solid, k, seed=seed)
    k = len(centers)
    for _ in range(10):
        lab = np.argmin(((surf[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = centers.copy()
        for i in range(k):
            P = surf[lab == i]
            if len(P):
                new[i] = _meb_center(P)
        step = float(np.max(np.linalg.norm(new - centers, axis=1)))
        centers = new
        if step < 1e-5:
            break

    dist = np.linalg.norm(surf[:, None, :] - centers[None], axis=-1)
    lab = np.argmin(dist, axis=1)
    radii = np.zeros(k)
    for i in range(k):
        P = surf[lab == i]
        radii[i] = float(np.max(np.linalg.norm(P - centers[i], axis=1))) if len(P) else 1e-3

    residual = float(np.max(np.maximum(0.0, np.min(dist - radii[None], axis=1))))
    return centers, radii, residual


def link_geometry(urdf: yourdfpy.URDF, link_name: str) -> trimesh.Trimesh:
    """Load a link's detailed visual mesh with its <origin> baked in (link-local)."""
    parts = []
    for g in urdf.link_map[link_name].visuals:
        if g.geometry.mesh is None:
            continue
        m = trimesh.load(os.path.join(MESH_ROOT, g.geometry.mesh.filename), force="mesh")
        if g.geometry.mesh.scale is not None:
            m.apply_scale(g.geometry.mesh.scale)
        m.apply_transform(g.origin if g.origin is not None else np.eye(4))
        parts.append(m)
    if not parts:
        raise ValueError(f"no visual mesh for link {link_name}")
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def splice_into_robot_yaml(sphere_lines: List[str], path: str = ROBOT_YML) -> None:
    """Replace the `collision_spheres:` block of the robot YAML with `sphere_lines`."""
    lines = open(path).read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "collision_spheres:")
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines) and (not lines[end].strip()
                                or len(lines[end]) - len(lines[end].lstrip()) > indent):
        end += 1
    block = [" " * indent + l for l in sphere_lines] + [""]
    open(path, "w").write("\n".join(lines[:start] + block + lines[end:]) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=DEFAULT_OUT)
    ap.add_argument("--no-update-yaml", action="store_true",
                    help=f"only write the fragment; leave {ROBOT_YML} alone")
    args = ap.parse_args()

    urdf = yourdfpy.URDF.load(URDF_PATH, load_meshes=False, build_scene_graph=False,
                              load_collision_meshes=False,
                              filename_handler=yourdfpy.filename_handler_null)

    out: Dict[str, List[Dict]] = {}
    rows = []
    for name, spheres in MANUAL_SPHERES.items():
        out[name] = spheres
        rows.append((name, len(spheres), 0.0, 0.0, "manual (mount_prop box)"))

    for link_name, k in LINK_SPEC:
        mesh = link_geometry(urdf, link_name)
        centers, radii, residual, protrusion = fit_spheres(mesh, k)
        out[link_name] = [
            {"center": [round(float(c), 5) for c in centers[i]],
             "radius": round(float(radii[i]), 5)}
            for i in range(len(centers))
        ]
        budget = 0.008 if link_name.startswith(FINGER_PREFIXES) else 0.015
        rows.append((link_name, len(centers), residual, protrusion,
                     "OK" if residual <= budget else f"RESIDUAL OVER {budget}"))

    lines = ["# Generated by planner/tools/gen_spheres.py -- do not hand-edit.",
             "collision_spheres:"]
    for link_name in list(MANUAL_SPHERES) + [s[0] for s in LINK_SPEC]:
        lines.append(f"  {link_name}:")
        for s in out[link_name]:
            c = s["center"]
            lines.append(f'    - "center": [{c[0]}, {c[1]}, {c[2]}]')
            lines.append(f'      "radius": {s["radius"]}')
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    if not args.no_update_yaml:
        splice_into_robot_yaml(lines[1:])

    total = sum(len(v) for v in out.values())
    print(f"{'link':34s} {'n':>3s} {'residual[m]':>12s} {'protrusion[m]':>14s}  status")
    for name, n, residual, protrusion, status in rows:
        print(f"{name:34s} {n:3d} {residual:12.5f} {protrusion:14.5f}  {status}")
    print(f"\ntotal spheres: {total}")
    print(f"wrote {args.out}")
    if not args.no_update_yaml:
        print(f"spliced collision_spheres into {ROBOT_YML}")


if __name__ == "__main__":
    main()

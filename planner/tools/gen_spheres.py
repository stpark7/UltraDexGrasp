"""Fit cuRobo collision spheres to the RB5-850E + XHand-right meshes.

The URDF referenced here keeps its meshes outside the repo, so this script is the
only place that needs them; cuRobo itself never resolves a mesh path (it loads the
URDF with ``yourdfpy.filename_handler_null``).

Spheres are fitted per link in the LINK-LOCAL frame, i.e. the URDF ``<collision>``
(or ``<visual>``) ``<origin>`` is baked into the mesh before fitting.

Fitting is k-means on interior (voxel) samples for the initial centers, then a few
rounds of "assign surface points to nearest center, replace the center by the
minimum enclosing ball of its points" (Badoiu-Clarkson). Radii are then the exact
max distance to the assigned surface points, so the union of spheres contains every
sampled surface point by construction.

Reported numbers per link:
  gap        max distance from a mesh surface sample to the nearest sphere surface,
             counted only when the point lies outside every sphere (0 by construction)
  protrusion max over spheres of (radius - distance from the center to the mesh),
             i.e. how far a sphere bulges past the closest wall. This is the number
             that has to stay under the 1.5 cm (arm) / 8 mm (finger) budget.

Usage:
    conda run -n bodex python planner/tools/gen_spheres.py [-o OUT.yml]
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import trimesh
import yourdfpy

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF_PATH = os.path.join(REPO, "asset", "curobo_rb5", "rb_xhand_right_arm.urdf")
MESH_ROOT = "/home/lee/sangtae/sanjaboo/rb_xhand_data_gen/assets/rb5_xhand_dual/rb_xhand"
DEFAULT_OUT = os.path.join(REPO, "asset", "curobo_rb5", "collision_spheres.gen.yml")

# link -> (n_spheres, geometry source). "col" falls back to "vis" when the link has
# no <collision> mesh.
LINK_SPEC: List[Tuple[str, int, str]] = [
    ("link0", 3, "col"),
    ("link1", 4, "col"),
    ("link2", 8, "col"),
    ("link3", 8, "col"),
    ("link4", 4, "col"),
    ("link5", 4, "col"),
    ("link6", 3, "col"),
    ("tcp", 3, "col"),
    ("right_hand_link", 8, "col"),
    ("right_hand_thumb_bend_link", 2, "vis"),
    ("right_hand_thumb_rota_link1", 3, "col"),
    ("right_hand_thumb_rota_link2", 3, "col"),
    ("right_hand_index_bend_link", 2, "vis"),
    ("right_hand_index_rota_link1", 3, "col"),
    ("right_hand_index_rota_link2", 3, "col"),
    ("right_hand_mid_link1", 3, "col"),
    ("right_hand_mid_link2", 3, "col"),
    ("right_hand_ring_link1", 3, "col"),
    ("right_hand_ring_link2", 3, "col"),
    ("right_hand_pinky_link1", 3, "col"),
    ("right_hand_pinky_link2", 3, "col"),
]

FINGER_PREFIXES = ("right_hand_thumb", "right_hand_index", "right_hand_mid",
                   "right_hand_ring", "right_hand_pinky")

# The root link `base` carries no geometry in the URDF. The pedestal the arm is
# bolted to is modelled in the scene as mount_prop.urdf, whose main collision
# primitive is a box(0.448, 0.448, 0.845) centred at (0, 0, 0.4225) in this frame.
# These three spheres are the inscribed-cylinder approximation of that box.
MANUAL_SPHERES: Dict[str, List[Dict]] = {
    "base": [
        {"center": [0.0, 0.0, 0.14], "radius": 0.224},
        {"center": [0.0, 0.0, 0.42], "radius": 0.224},
        {"center": [0.0, 0.0, 0.70], "radius": 0.224},
    ],
}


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
            moved = max(moved, np.linalg.norm(new - centers[i]))
            centers[i] = new
        if moved < 1e-6:
            break
    return centers


def _meb_center(P: np.ndarray, iters: int = 400) -> np.ndarray:
    """Badoiu-Clarkson approximate minimum enclosing ball centre."""
    c = P.mean(0)
    for i in range(1, iters + 1):
        far = P[np.argmax(((P - c) ** 2).sum(1))]
        c = c + (far - c) / (i + 1)
    return c


def _sample_mesh(mesh: trimesh.Trimesh, n_surface: int = 20000
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (surface samples, interior samples) in the mesh's own frame."""
    surf, _ = trimesh.sample.sample_surface(mesh, n_surface)
    surf = np.vstack([surf, mesh.vertices])

    extent = float(np.max(mesh.extents))
    pitch = max(extent / 34.0, 1e-4)
    interior = None
    try:
        vox = mesh.voxelized(pitch=pitch).fill()
        pts = np.asarray(vox.points)
        if len(pts) >= 8:
            interior = pts
    except Exception:
        interior = None
    if interior is None:
        # Thin/degenerate links: fall back to the surface samples shrunk toward the
        # centroid, which still seeds k-means along the link's long axis.
        interior = 0.5 * (surf + surf.mean(0))
    return surf, interior


def fit_spheres(mesh: trimesh.Trimesh, k: int, seed: int = 0
                ) -> Tuple[np.ndarray, np.ndarray, float, float]:
    surf, interior = _sample_mesh(mesh)
    centers = _kmeans(interior, k, seed=seed)
    k = len(centers)

    for _ in range(8):
        lab = np.argmin(((surf[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = centers.copy()
        for i in range(k):
            P = surf[lab == i]
            if len(P) >= 1:
                new[i] = _meb_center(P)
        if np.max(np.linalg.norm(new - centers, axis=1)) < 1e-5:
            centers = new
            break
        centers = new

    dist = np.linalg.norm(surf[:, None, :] - centers[None], axis=-1)
    lab = np.argmin(dist, axis=1)
    radii = np.zeros(k)
    for i in range(k):
        P = surf[lab == i]
        radii[i] = np.max(np.linalg.norm(P - centers[i], axis=1)) if len(P) else 1e-3

    gap = float(np.max(np.maximum(0.0, np.min(dist - radii[None], axis=1))))
    _, wall, _ = trimesh.proximity.closest_point(mesh, centers)
    protrusion = float(np.max(radii - wall))
    return centers, radii, gap, protrusion


def link_geometry(urdf: yourdfpy.URDF, link_name: str, source: str) -> trimesh.Trimesh:
    """Load a link's mesh with the URDF <origin> baked in (link-local frame)."""
    link = urdf.link_map[link_name]
    geoms = link.collisions if source == "col" else link.visuals
    if not geoms or all(g.geometry.mesh is None for g in geoms):
        geoms = link.visuals if source == "col" else link.collisions
    parts = []
    for g in geoms:
        if g.geometry.mesh is None:
            continue
        m = trimesh.load(os.path.join(MESH_ROOT, g.geometry.mesh.filename), force="mesh")
        scale = g.geometry.mesh.scale
        if scale is not None:
            m.apply_scale(scale)
        m.apply_transform(g.origin if g.origin is not None else np.eye(4))
        parts.append(m)
    if not parts:
        raise ValueError(f"no mesh geometry for link {link_name}")
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    urdf = yourdfpy.URDF.load(URDF_PATH, load_meshes=False, build_scene_graph=False,
                              load_collision_meshes=False,
                              filename_handler=yourdfpy.filename_handler_null)

    out: Dict[str, List[Dict]] = {}
    rows = []
    for name, spheres in MANUAL_SPHERES.items():
        out[name] = spheres
        rows.append((name, len(spheres), float("nan"), float("nan"), "manual"))

    for link_name, k, source in LINK_SPEC:
        mesh = link_geometry(urdf, link_name, source)
        centers, radii, gap, protrusion = fit_spheres(mesh, k)
        out[link_name] = [
            {"center": [round(float(c), 5) for c in centers[i]],
             "radius": round(float(radii[i]), 5)}
            for i in range(len(centers))
        ]
        budget = 0.008 if link_name.startswith(FINGER_PREFIXES) else 0.015
        rows.append((link_name, len(centers), gap, protrusion,
                     "OK" if protrusion <= budget else f"OVER (budget {budget})"))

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

    total = sum(len(v) for v in out.values())
    print(f"{'link':34s} {'n':>3s} {'gap[m]':>10s} {'protrude[m]':>12s}  status")
    for name, n, gap, protrusion, status in rows:
        print(f"{name:34s} {n:3d} {gap:10.5f} {protrusion:12.5f}  {status}")
    print(f"\ntotal spheres: {total}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

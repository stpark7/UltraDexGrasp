"""Convex fingertip pairs for right XHand, using the scene's collision meshes."""
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _load_hulls(scene_path, hand_prim, links, basis):
    import coal
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(scene_path)
    cache = UsdGeom.XformCache()
    root = hand_prim.rsplit('/', 1)[0]
    hulls = {}
    for name in links:
        link = stage.GetPrimAtPath(f'{root}/{name}')
        collisions = stage.GetPrimAtPath(f'{root}/{name}/collisions')
        if not link or not collisions:
            raise ValueError(f'Missing fingertip collision geometry for {name} in {scene_path}')
        parts = []
        for prim in Usd.PrimRange(collisions):
            if not prim.IsA(UsdGeom.Mesh) or prim.GetAttribute('physics:collisionEnabled').Get() is False:
                continue
            # USD row vectors -> link-local points -> URDF axes. Coal uses mm here.
            transform = np.asarray(cache.ComputeRelativeTransform(prim, link)[0])
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            local = vertices @ transform[:3, :3] + transform[3, :3]
            parts.append(local @ basis.T * 1000)
        if not parts:
            raise ValueError(f'No enabled collision meshes for {name}')
        points = np.vstack(parts)
        boundary = coal.StdVec_Vec3s()
        for point in points[ConvexHull(points).vertices]:
            boundary.append(point)
        hulls[name] = coal.Convex.convexHull(boundary, True, 'Qt')
    return hulls


class FingertipCollision:
    """Replace only previously checked fingertip pairs. World spheres stay intact."""

    def __init__(self, kinematics, scene_path, hand_prim, basis):
        tips = [name for name in kinematics['collision_link_names']
                if name.startswith('right_hand_') and name.endswith('_link2')]
        if len(tips) != 5:
            raise ValueError(f'Expected five right XHand fingertips, got {tips}')
        ignore = kinematics['self_collision_ignore']
        self.pairs = [(a, b) for a, b in combinations(tips, 2)
                      if a not in ignore.get(b, ()) and b not in ignore.get(a, ())]
        self.hulls = _load_hulls(scene_path, hand_prim, tips, basis)

    def configure(self, kinematics, *, audit):
        ignore = kinematics['self_collision_ignore']
        for a, b in self.pairs:
            ignore.setdefault(a, []).append(b)
        if audit:
            # Extra FK outputs would become extra IK goals on a MotionGen model.
            kinematics['link_names'] = [kinematics['ee_link'], *self.hulls]

    def collides(self, state):
        """One flag per cuRobo FK sample, including observed hand configurations."""
        import coal

        positions = state.links_position.detach().cpu().numpy().astype(float) * 1000
        quats = state.links_quaternion.detach().cpu().numpy()
        if not np.isfinite(positions).all() or not np.isfinite(quats).all():
            raise ValueError('Non-finite fingertip pose')
        rotations = Rotation.from_quat(quats.reshape(-1, 4), scalar_first=True).as_matrix()
        rotations = rotations.reshape(*positions.shape[:2], 3, 3)
        indices = {name: state.link_names.index(name) for name in self.hulls}
        request = coal.DistanceRequest()
        hits = np.zeros(len(positions), dtype=bool)
        for i, (rot, pos) in enumerate(zip(rotations, positions)):
            transforms = {name: coal.Transform3s(rot[j], pos[j]) for name, j in indices.items()}
            for a, b in self.pairs:
                gap = coal.distance(self.hulls[a], transforms[a], self.hulls[b], transforms[b],
                                    request, coal.DistanceResult())
                if not np.isfinite(gap):
                    raise ValueError(f'Invalid fingertip distance for {a}, {b}')
                if gap <= 0:
                    hits[i] = True
                    break
        return hits

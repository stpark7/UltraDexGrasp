"""순수 USD 헬퍼. 반드시 launch_app() 이후에만 import할 것(pxr 의존)."""
import numpy as np
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics


def set_articulation_self_collision(stage, root_joint_prim_path, enabled):
    """articulation root(root_joint)의 enabledSelfCollisions 설정.

    v3(sdf_mesh) 에셋은 index 콜라이더가 mid-finger 지오메트리라 self-collision을 켜면
    손가락 사이 상시 오접촉이 발생한다(USD_ANALYSIS.md 결함 #2). 플래너(cuRobo)가
    self-collision 회피를 담당하므로 sim 쪽은 끈다.
    """
    prim = stage.GetPrimAtPath(root_joint_prim_path)
    if not prim.IsValid():
        raise ValueError(f'invalid prim: {root_joint_prim_path}')
    api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
    api.CreateEnabledSelfCollisionsAttr().Set(bool(enabled))


def get_prim_world_transform(stage, prim_path):
    """프림의 world 4×4 (column-vector 규약: p_world = T @ p_local)."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f'invalid prim: {prim_path}')
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    # Gf.Matrix4d는 row-vector 규약(p' = p @ M)이므로 전치
    return np.array(cache.GetLocalToWorldTransform(prim)).T


def remove_newton_schema(stage):
    """PhysicsScene 등에 공존하는 Newton* 스키마 제거(Isaac 5.1 PhysX 단독 구동)."""
    removed = []
    for prim in stage.Traverse():
        for schema in list(prim.GetAppliedSchemas()):
            if 'Newton' in schema:
                prim.RemoveAppliedSchema(schema)
                removed.append((str(prim.GetPath()), schema))
    return removed


def set_links_disable_gravity(stage, root_prim_path, disable=True):
    """서브트리의 모든 RigidBody 링크에 disableGravity를 설정한다."""
    root = stage.GetPrimAtPath(root_prim_path)
    if not root.IsValid():
        raise ValueError(f'invalid prim: {root_prim_path}')
    count = 0
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateDisableGravityAttr().Set(disable)
            count += 1
    return count

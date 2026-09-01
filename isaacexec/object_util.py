"""물체 USD 저작. 반드시 launch_app() 이후에만 import할 것(pxr 의존).

SAPIEN add_convex_collision_from_file 파리티: 기본은 단일 convexHull 근사.
(coacd.urdf 다중 convex 임포트는 접촉 거동이 달라 1차 제외 — M4+ 재검토)
오목한 물체(그릇·컵 등)는 convexHull 이 속을 채워 림 파지가 불가능하므로 approximation 으로
PhysX convexDecomposition(V-HACD) 또는 sdf 를 고를 수 있다 (config sim.object_collision_approximation /
objects.collision_by_code → driver → worker reset cmd).
"""
import trimesh
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade


def author_object_prim(stage, prim_path, mesh_path, scale, mass,
                       static_friction=0.5, dynamic_friction=0.5, restitution=0.0,
                       linear_damping=0.1, angular_damping=0.1,
                       contact_offset=0.02, rest_offset=0.0,
                       solver_position_iterations=25, solver_velocity_iterations=1,
                       approximation='convexHull'):
    """simplified.obj를 스케일 베이크해 rigid body 메시 프림으로 저작. (물체,스케일)당 1회."""
    if approximation not in ('convexHull', 'convexDecomposition', 'sdf'):
        raise ValueError(f'unknown collision approximation {approximation!r}')
    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(prim_path)

    mesh = trimesh.load(mesh_path, force='mesh')
    mesh.apply_scale(scale)

    usd_mesh = UsdGeom.Mesh.Define(stage, prim_path)
    usd_mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices.tolist()])
    usd_mesh.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    usd_mesh.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
    usd_mesh.CreateSubdivisionSchemeAttr('none')

    prim = usd_mesh.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    if approximation == 'convexDecomposition':
        cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        cd.CreateMaxConvexHullsAttr(64)      # PhysX 기본 32 — 그릇 내벽까지 따라가도록 여유
        cd.CreateHullVertexLimitAttr(64)
    elif approximation == 'sdf':
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(256)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))

    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateLinearDampingAttr(linear_damping)
    body.CreateAngularDampingAttr(angular_damping)
    body.CreateSleepThresholdAttr(0.005)
    body.CreateSolverPositionIterationCountAttr(solver_position_iterations)
    body.CreateSolverVelocityIterationCountAttr(solver_velocity_iterations)

    col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    col.CreateContactOffsetAttr(contact_offset)
    col.CreateRestOffsetAttr(rest_offset)

    material = UsdShade.Material.Define(stage, prim_path + '_material')
    mat_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat_api.CreateStaticFrictionAttr(static_friction)
    mat_api.CreateDynamicFrictionAttr(dynamic_friction)
    mat_api.CreateRestitutionAttr(restitution)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    return prim_path

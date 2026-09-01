"""새 물체 메시를 파이프라인이 읽는 오브젝트 디렉터리 레이아웃으로 변환한다.

레이아웃(= BODex DGN_2k `processed_data/<code>/` 와 동일, MeshProcess 규약):
    mesh/simplified.obj      watertight 표면 메시(정점 ~2000). 정규화: bbox 중심=원점,
                             bbox 대각선 절반 = 1  → 파이프라인의 `scale` 은 이 단위의 배율
                             (실물 크기 = 원본 bbox 대각선 절반 [m]).
    mesh/normalized.obj      정규화만 한 원본(참고용, 파이프라인은 읽지 않음)
    urdf/coacd.urdf          CoACD 볼록 조각을 고정 조인트로 묶은 URDF (BODex 접촉 모델)
    urdf/meshes/convex_piece_NNN.obj
    info/simplified.json     gravity_center / obb / scale / density / mass  (BODex)
    info/tabletop_pose.json  안정 자세 목록 [[0,0,z_rest, qw,qx,qy,qz], ...] (scale=1 기준)
    info/tabletop_scale.json 자세별 [scale_min, scale_max]  (DGN 규약: 높이 ≥ 4 cm, 최소 폭 ≤ 15 cm)
    info/import.json         변환 기록: 원본 경로, 실물 크기 scale, 옵션

실행 (bodex env):
    conda run -n bodex python -m tools.import_object <mesh> --code <code> [--out-root asset/object_mesh/custom]
    conda run -n bodex python -m tools.import_object --verify <object_dir>
자세한 사용법은 docs/adding_objects.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

TARGET_VERTS = 2000
DGN_MIN_HEIGHT = 0.04   # m — tabletop_scale 하한 규약 (DGN_2k 통계에서 역산)
DGN_MAX_WIDTH = 0.15    # m — tabletop_scale 상한 규약


def log(msg):
    print(f'[import_object] {msg}', flush=True)


# ---------------------------------------------------------------- mesh steps

def load_raw(path):
    m = trimesh.load(path, force='mesh', process=False)
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    m = trimesh.Trimesh(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces), process=True)
    m.remove_unreferenced_vertices()
    return m


def normalize(mesh):
    """MeshProcess mesh_normalize: bbox 중심 → 원점, bbox 대각선 절반 → 1."""
    v = np.asarray(mesh.vertices)
    lo, hi = v.min(0), v.max(0)
    center = (lo + hi) / 2
    half_diag = np.linalg.norm(hi - lo) / 2
    out = mesh.copy()
    out.vertices = (v - center) / half_diag
    return out, center, half_diag


def make_watertight(mesh, pitch, fill=True, smooth_iters=10):
    """복셀화 → (내부 채움) → marching cubes → Taubin 스무딩. 열린 스캔/조각난 메시도 닫힌 표면이 된다."""
    vg = trimesh.voxel.creation.voxelize(mesh, pitch)
    if fill:
        vg = vg.fill()
    mc = vg.marching_cubes           # 복셀 인덱스 좌표 → 월드(정규화) 좌표로
    mc.apply_transform(vg.transform)
    mc = trimesh.Trimesh(np.asarray(mc.vertices), np.asarray(mc.faces), process=True)
    mc.remove_unreferenced_vertices()
    # 가장 큰 연결 성분만 (복셀 노이즈로 생긴 부스러기 제거)
    parts = mc.split(only_watertight=False)
    if len(parts) > 1:
        parts = sorted(parts, key=lambda p: abs(p.volume) if p.is_volume else len(p.faces), reverse=True)
        log(f'  marching cubes gave {len(parts)} components; keeping the largest')
        mc = parts[0]
    if smooth_iters > 0:
        trimesh.smoothing.filter_taubin(mc, lamb=0.5, nu=0.53, iterations=smooth_iters)
    trimesh.repair.fix_normals(mc)
    return mc


def _to_manifold(mesh):
    import manifold3d as m3
    v = np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float32))
    f = np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.uint32))
    man = m3.Manifold(m3.Mesh(vert_properties=v, tri_verts=f))
    if man.status() != m3.Error.NoError:
        raise RuntimeError(f'manifold3d rejected mesh: {man.status()}')
    return man


def _from_manifold(man):
    m = man.to_mesh()
    v = np.asarray(m.vert_properties)[:, :3].astype(np.float64)
    f = np.asarray(m.tri_verts).astype(np.int64)
    out = trimesh.Trimesh(v, f, process=True)
    out.remove_unreferenced_vertices()
    return out


def decimate(mesh, target_verts, max_tol=0.02):
    """manifold3d simplify(tolerance) 를 여러 허용오차로 돌려, trimesh 로 다시 읽어도(정점 병합 후)
    watertight 인 결과 중 정점 수가 target 이하로 가장 큰 것을 고른다. 정점 수는 tolerance 에
    단조가 아니고, 큰 tolerance 는 형상을 찌그러뜨리므로 max_tol(정규화 단위, 실물 수 mm) 로 제한."""
    try:
        man = _to_manifold(mesh)
    except Exception as e:  # marching cubes 결과가 드물게 non-manifold — 폴백
        log(f'  manifold3d unavailable for decimation ({e}); trying trimesh quadric decimation')
        out = mesh.simplify_quadric_decimation(face_count=target_verts * 2)
        trimesh.repair.fix_normals(out)
        return out
    if man.num_vert() <= target_verts:
        return _from_manifold(man)
    under, over = [], []
    for tol in np.geomspace(2e-4, max_tol, 16):
        cand = _from_manifold(man.simplify(float(tol)))
        if not cand.is_watertight or cand.volume <= 0:
            continue
        n = len(cand.vertices)
        (under if n <= target_verts * 1.1 else over).append((n, tol, cand))
    if under:
        n, tol, best = max(under, key=lambda c: c[0])
    elif over:
        n, tol, best = min(over, key=lambda c: c[0])
        log(f'  decimation could not reach {target_verts} verts within tolerance {max_tol}; keeping {n}')
    else:
        raise RuntimeError('decimation produced no watertight candidate; try a different --pitch')
    log(f'  decimation: tolerance {tol:.4g} → {n} verts')
    return best


def run_coacd(mesh, threshold, seed=0):
    import coacd
    coacd.set_log_level('error')
    cm = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    parts = coacd.run_coacd(cm, threshold=threshold, preprocess_mode='auto', decimate=True,
                            max_ch_vertex=256, seed=seed)
    out = []
    for v, f in parts:
        p = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=True)
        if len(p.faces) >= 4:
            out.append(p.convex_hull)
    return out


def write_urdf(piece_paths, urdf_path):
    """MeshProcess export_urdf 와 같은 형식: 조각마다 link, 고정 조인트로 체인."""
    lines = ['<robot name="root">']
    prev = None
    for p in piece_paths:
        name = os.path.basename(p)
        rel = os.path.relpath(p, os.path.dirname(urdf_path))
        link = f'link_{name}'
        lines += [f'  <link name="{link}">',
                  '    <inertial>', '      <origin xyz="0 0 0" rpy="0 0 0"/>', '    </inertial>',
                  '    <visual>', '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                  '      <geometry>', f'        <mesh filename="{rel}" scale="1.0 1.0 1.0"/>', '      </geometry>',
                  '    </visual>',
                  '    <collision>', '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                  '      <geometry>', f'        <mesh filename="{rel}" scale="1.0 1.0 1.0"/>', '      </geometry>',
                  '    </collision>',
                  '  </link>']
        if prev is not None:
            lines += [f'  <joint name="{link}_joint" type="fixed">',
                      '    <origin xyz="0 0 0" rpy="0 0 0"/>',
                      f'    <parent link="{prev}"/>', f'    <child link="{link}"/>',
                      '  </joint>']
        prev = link
    lines.append('</robot>')
    with open(urdf_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------- info steps

def basic_info(mesh):
    """MeshProcess get_basic_info (simplified.obj 기준, density 1 → mass = 부피)."""
    return {
        'gravity_center': mesh.center_mass.tolist(),
        'obb': mesh.bounding_box_oriented.primitive.extents.tolist(),
        'scale': 1.0,
        'density': float(mesh.density),
        'mass': float(mesh.mass),
    }


def _is_duplicate_pose(q_new, q_list, angle_tol=0.01, axis_tol=0.1):
    """MeshProcess remove_duplicated: 상대 회전이 z축 회전(요)이거나 거의 0이면 중복."""
    rn = R.from_quat(q_new, scalar_first=True)
    for q in q_list:
        rel = rn * R.from_quat(q, scalar_first=True).inv()
        rv = rel.as_rotvec()
        ang = np.linalg.norm(rv)
        if ang < angle_tol:
            return True
        axis = rv / ang
        if np.linalg.norm(axis - [0, 0, 1]) < axis_tol or np.linalg.norm(axis - [0, 0, -1]) < axis_tol:
            return True
    return False


def rest_pose(mesh, rot):
    """회전 rot(scipy) 을 적용했을 때 z=0 평면에 놓이는 자세 [0,0,z_rest, qw,qx,qy,qz] (scale=1)."""
    v = rot.apply(np.asarray(mesh.vertices))
    z_rest = -v[:, 2].min()
    q = rot.as_quat(scalar_first=True)
    return [0.0, 0.0, float(z_rest)] + [float(x) for x in q]


def tabletop_poses(mesh, mode, min_prob, max_poses):
    poses, quats, src = [], [], []
    if mode in ('upright', 'both'):
        p = rest_pose(mesh, R.identity())
        poses.append(p); quats.append(p[3:]); src.append('authored')
    if mode in ('stable', 'both'):
        transforms, probs = trimesh.poses.compute_stable_poses(mesh, n_samples=1)
        order = np.argsort(-probs)
        for i in order:
            if probs[i] < min_prob or len(poses) >= max_poses:
                break
            rot = R.from_matrix(transforms[i][:3, :3])
            q = rot.as_quat(scalar_first=True)
            if _is_duplicate_pose(q, quats):
                continue
            p = rest_pose(mesh, rot)
            poses.append(p); quats.append(p[3:]); src.append(f'stable p={probs[i]:.3f}')
    return poses, src


def min_horizontal_width(points_xy):
    """xy 투영 볼록껍질의 최소 폭 (rotating calipers)."""
    pts = np.asarray(points_xy)
    hull = ConvexHull(pts)
    hp = pts[hull.vertices]
    best = np.inf
    for i in range(len(hp)):
        e = hp[(i + 1) % len(hp)] - hp[i]
        n = np.linalg.norm(e)
        if n < 1e-12:
            continue
        nrm = np.array([-e[1], e[0]]) / n
        proj = hp @ nrm
        best = min(best, proj.max() - proj.min())
    return float(best)


def tabletop_scales(mesh, poses):
    out = []
    for p in poses:
        v = R.from_quat(p[3:], scalar_first=True).apply(np.asarray(mesh.vertices))
        height = v[:, 2].max() - v[:, 2].min()
        width = min_horizontal_width(v[:, :2])
        out.append([DGN_MIN_HEIGHT / height, DGN_MAX_WIDTH / width])
    return out


# ---------------------------------------------------------------- verify

def verify(obj_dir, real_scale=None):
    """파이프라인이 읽는 파일을 같은 방식으로 다시 읽어 확인. 문제 목록을 반환(비면 통과)."""
    problems = []
    need = ['mesh/simplified.obj', 'urdf/coacd.urdf', 'info/simplified.json',
            'info/tabletop_pose.json', 'info/tabletop_scale.json']
    for rel in need:
        if not os.path.exists(os.path.join(obj_dir, rel)):
            problems.append(f'missing {rel}')
    if problems:
        return problems
    m = trimesh.load(os.path.join(obj_dir, 'mesh', 'simplified.obj'), force='mesh')
    if not m.is_watertight:
        problems.append('simplified.obj is not watertight (executor raises, BODex/cuRobo SDF sign unreliable)')
    if m.volume <= 0:
        problems.append(f'simplified.obj volume {m.volume:.3g} <= 0 (face winding inverted?)')
    half_diag = np.linalg.norm(m.bounds[1] - m.bounds[0]) / 2
    if abs(half_diag - 1.0) > 0.08:
        problems.append(f'simplified.obj half-diagonal {half_diag:.3f} != 1 (not DGN-normalized; scale semantics differ)')
    if np.linalg.norm((m.bounds[0] + m.bounds[1]) / 2) > 0.08:
        problems.append('simplified.obj bbox center is far from the origin')
    info = json.load(open(os.path.join(obj_dir, 'info', 'simplified.json')))
    for k in ('gravity_center', 'obb'):
        if k not in info:
            problems.append(f'simplified.json missing {k}')
    poses = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_pose.json')))
    scales = json.load(open(os.path.join(obj_dir, 'info', 'tabletop_scale.json')))
    if len(poses) == 0:
        problems.append('tabletop_pose.json is empty')
    if len(poses) != len(scales):
        problems.append(f'tabletop_pose ({len(poses)}) / tabletop_scale ({len(scales)}) length mismatch')
    for i, p in enumerate(poses):
        if len(p) != 7 or abs(np.linalg.norm(p[3:]) - 1) > 1e-3:
            problems.append(f'tabletop_pose[{i}] is not [x,y,z,qw,qx,qy,qz] with unit quaternion')
    import lxml.etree as et
    root = et.parse(os.path.join(obj_dir, 'urdf', 'coacd.urdf')).getroot()
    n_links = 0
    for link in root.findall('link'):
        n_links += 1
        mesh_el = link.find('collision/geometry/mesh')
        fn = mesh_el.get('filename') if mesh_el is not None else None
        if fn is None or not os.path.exists(os.path.join(obj_dir, 'urdf', fn)):
            problems.append(f'coacd.urdf link {link.get("name")} mesh missing: {fn}')
    if n_links == 0:
        problems.append('coacd.urdf has no links')
    log(f'verify {obj_dir}: V={len(m.vertices)} F={len(m.faces)} watertight={m.is_watertight} '
        f'vol={m.volume:.4f} half_diag={half_diag:.3f} pieces={n_links} poses={len(poses)}')
    if real_scale:
        ext = m.extents * real_scale
        log(f'  at real scale {real_scale:.4f}: extents {np.round(ext, 4).tolist()} m, '
            f'sim mass {min(0.1, m.volume * real_scale ** 3 * 100):.3f} kg')
    return problems


# ---------------------------------------------------------------- main

def import_object(args):
    t0 = time.time()
    code = args.code or os.path.splitext(os.path.basename(args.mesh))[0]
    out_dir = os.path.join(args.out_root, code)
    if os.path.exists(os.path.join(out_dir, 'mesh', 'simplified.obj')) and not args.overwrite:
        log(f'{out_dir} already exists; use --overwrite to redo')
        return 1
    for sub in ('mesh', 'urdf/meshes', 'info'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    raw = load_raw(args.mesh)
    log(f'raw: V={len(raw.vertices)} F={len(raw.faces)} watertight={raw.is_watertight} '
        f'bodies={raw.body_count} extents={np.round(raw.extents, 4).tolist()} (input units)')
    if args.input_scale != 1.0:
        raw.apply_scale(args.input_scale)
    if args.up_axis != 'z':
        rot = {'y': R.from_euler('x', 90, degrees=True), 'x': R.from_euler('y', -90, degrees=True)}[args.up_axis]
        raw.vertices = rot.apply(np.asarray(raw.vertices))

    norm, center, half_diag = normalize(raw)
    norm.visual = trimesh.visual.ColorVisuals()
    norm.export(os.path.join(out_dir, 'mesh', 'normalized.obj'))
    log(f'normalized: center={np.round(center, 4).tolist()} real_scale(half-diag)={half_diag:.4f} m')

    if args.no_remesh:
        if not (norm.is_watertight and norm.volume > 0):
            log('ERROR: --no-remesh given but input is not a closed positive-volume mesh')
            return 1
        log('--no-remesh: using input surface as is')
        wt = norm.copy()
    else:
        wt = make_watertight(norm, args.pitch, fill=not args.no_fill, smooth_iters=args.smooth_iters)
        log(f'remeshed: V={len(wt.vertices)} F={len(wt.faces)} watertight={wt.is_watertight} vol={wt.volume:.4f}')
        if not wt.is_watertight:
            log('ERROR: remesh did not produce a watertight surface; try a different --pitch')
            return 1

    simp = decimate(wt, args.target_verts)
    trimesh.repair.fix_normals(simp)
    simp.visual = trimesh.visual.ColorVisuals()
    log(f'simplified: V={len(simp.vertices)} F={len(simp.faces)} watertight={simp.is_watertight} vol={simp.volume:.4f}')
    if not simp.is_watertight or simp.volume <= 0:
        log('ERROR: simplified mesh is not a closed positive volume')
        return 1
    # remesh 로 표면이 살짝 부풀거나(복셀 반 칸) 줄었을 수 있다 → 최종 메시를 다시 정규화(반대각선=1)하고
    # 그만큼 실물 scale 에 반영: 최종 메시 × real_scale = remesh 된 실물 크기
    simp, _, h = normalize(simp)
    real_scale = float(half_diag * h)
    log(f'renormalized final mesh (factor {h:.4f}) → real_scale={real_scale:.4f} m; '
        f'real extents {np.round(simp.extents * real_scale, 4).tolist()} m (input {np.round(raw.extents, 4).tolist()})')
    simp.export(os.path.join(out_dir, 'mesh', 'simplified.obj'))

    pieces = run_coacd(simp, args.coacd_threshold)
    piece_paths = []
    for old in os.listdir(os.path.join(out_dir, 'urdf', 'meshes')):
        os.remove(os.path.join(out_dir, 'urdf', 'meshes', old))
    for i, p in enumerate(pieces):
        path = os.path.join(out_dir, 'urdf', 'meshes', f'convex_piece_{i:03d}.obj')
        p.visual = trimesh.visual.ColorVisuals()
        p.export(path)
        piece_paths.append(path)
    write_urdf(piece_paths, os.path.join(out_dir, 'urdf', 'coacd.urdf'))
    log(f'coacd: {len(pieces)} convex pieces (threshold {args.coacd_threshold})')

    info = basic_info(simp)
    with open(os.path.join(out_dir, 'info', 'simplified.json'), 'w') as f:
        json.dump(info, f, indent=1)

    poses, src = tabletop_poses(simp, args.poses, args.stable_min_prob, args.max_poses)
    scales = tabletop_scales(simp, poses)
    with open(os.path.join(out_dir, 'info', 'tabletop_pose.json'), 'w') as f:
        json.dump(poses, f, indent=1)
    with open(os.path.join(out_dir, 'info', 'tabletop_scale.json'), 'w') as f:
        json.dump(scales, f, indent=1)
    for p, s, sname in zip(poses, scales, src):
        log(f'  pose ({sname}): z_rest={p[2]:.3f} quat_wxyz={np.round(p[3:], 3).tolist()} '
            f'scale_range=[{s[0]:.3f}, {s[1]:.3f}]')

    record = {
        'source_mesh': os.path.abspath(args.mesh),
        'input_scale': args.input_scale,
        'up_axis': args.up_axis,
        'norm_center_input_units': center.tolist(),
        'real_scale': real_scale,
        'input_half_diag_m': float(half_diag),
        'real_extents_m': (simp.extents * real_scale).tolist(),
        'input_extents_m': raw.extents.tolist(),
        'pitch': args.pitch, 'fill': not args.no_fill, 'smooth_iters': args.smooth_iters,
        'target_verts': args.target_verts, 'coacd_threshold': args.coacd_threshold,
        'poses': src,
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(out_dir, 'info', 'import.json'), 'w') as f:
        json.dump(record, f, indent=1)

    problems = verify(out_dir, real_scale=real_scale)
    for p in problems:
        log(f'PROBLEM: {p}')
    log(f'done in {time.time() - t0:.1f}s → {out_dir}')
    log('config/pickplace.yaml 에 추가:\n'
        f'  objects.extra_roots 에 {args.out_root!r} (없으면)\n'
        f'  objects.scale_by_code:  {code}: {real_scale:.4f}   # 실물 크기\n'
        f'  objects.codes_<set>:    - {code}')
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh', nargs='?', help='입력 메시 (obj/stl/ply/glb …). 단위는 --input-scale 로 m 로 맞춘다')
    ap.add_argument('--code', help='오브젝트 코드(디렉터리 이름). 기본: 입력 파일 이름')
    ap.add_argument('--out-root', default='asset/object_mesh/custom')
    ap.add_argument('--input-scale', type=float, default=1.0, help='입력 단위 → m (mm 면 0.001)')
    ap.add_argument('--up-axis', choices=['z', 'y', 'x'], default='z', help='입력 메시의 위쪽 축 (z 로 회전)')
    ap.add_argument('--pitch', type=float, default=0.02,
                    help='복셀 remesh 간격 (정규화 단위; 실물 = pitch × real_scale). 얇은 벽은 이 두께로 부풀려진다')
    ap.add_argument('--no-fill', action='store_true', help='복셀 내부 채움 생략 (열린 그릇 등 얇은 껍질 유지)')
    ap.add_argument('--smooth-iters', type=int, default=10)
    ap.add_argument('--no-remesh', action='store_true',
                    help='복셀 remesh 생략 (이미 watertight 한 CAD 메시 전용; 스캔 메시는 항상 remesh)')
    ap.add_argument('--target-verts', type=int, default=TARGET_VERTS)
    ap.add_argument('--coacd-threshold', type=float, default=0.05)
    ap.add_argument('--poses', choices=['upright', 'stable', 'both'], default='both',
                    help='tabletop_pose: 저작 자세(upright, 항상 index 0) / trimesh 안정 자세 / 둘 다')
    ap.add_argument('--stable-min-prob', type=float, default=0.02)
    ap.add_argument('--max-poses', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--verify', metavar='OBJECT_DIR', help='기존 오브젝트 디렉터리만 검사')
    args = ap.parse_args()

    if args.verify:
        rs = None
        imp = os.path.join(args.verify, 'info', 'import.json')
        if os.path.exists(imp):
            rs = json.load(open(imp)).get('real_scale')
        problems = verify(args.verify, real_scale=rs)
        for p in problems:
            log(f'PROBLEM: {p}')
        print('IMPORT_OBJECT VERIFY:', 'PASS' if not problems else 'FAIL')
        return 0 if not problems else 1
    if not args.mesh:
        ap.error('mesh path required (or --verify OBJECT_DIR)')
    return import_object(args)


if __name__ == '__main__':
    sys.exit(main())

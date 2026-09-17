"""손끝 접촉 API 스파이크 — 기록된 데모를 tools/replay_episode 와 똑같이 재생하면서 물리 서브스텝마다 접촉 API 를 계측.

  conda run -n isaac601 python -m tools.contact_api_spike [datasets/raw/<run> | <g dir> ...] [--baseline 2]
  판정: 마지막 'SPIKE RESULT: ...' 한 줄 (kit 이 exit code 를 삼킨다).

재생 = tools.replay_episode.replay_episode 그대로 (run config.yaml 해석 + resolve_gravity_cfg 하위호환, 물체 저작 +
meta.object_pose_world 재배치 reset, episode.npz 명령 N 프레임). 계측은 이 파일 안의 훅으로만 넣는다:
  - PickPlaceEnv 서브클래스의 _physics_substeps (원본과 같은 호출 순서 + 매 서브스텝 뒤 probe)
  - isaacexec.episode.execute_plan 래퍼 (재생 구간에서만 probe on, recorder 확보)
  - isaacexec.pickplace_env.author_object_prim 래퍼 (물체에 PhysxContactReportAPI threshold 0 — 물체의 모든 접촉
    (손바닥·link1·테이블)을 full contact report 에 나오게 함)
isaacexec/*, tools/replay_episode.py 는 수정하지 않는다.

질문 (결과는 작업 폴더 {run.out_dir}/{run}/meta/contact_api_spike.json, 서브스텝 원자료는 데모별
meta/<obj>/epNN/gKK/contact_api_spike.npz — 데이터셋 폴더에는 아무것도 쓰지 않는다):
  Q1 손가락별(link2+tip) 접촉력의 상대 분해: 물체 / 테이블 콜라이더 / 바닥 / 기타 — 스테이지·손가락·데모별,
     제어 스텝 내 서브스텝 합(평균력)과 마지막 서브스텝 따로
  Q2 get_net_contact_forces(fingertip_force 원천)가 마찰을 포함하는가: tensor net vs Σ법선 임펄스/dt vs Σ(법선+마찰앵커)/dt,
     필터 뷰 contact_force_matrix vs get_contact_data(법선) vs +get_friction_data, 물체 뉴턴 평형 ΣF + m·g = m·a
  Q3 계측이 물리를 바꾸는가: 재생 배열 vs 기록 episode.npz np.array_equal (계측 없는 기준 재생도 같이)
  Q4 제어 스텝 안 서브스텝 변동(CV) — 손목/tcp |F|, 손가락 |F| 스테이지별
  Q5 리포트 파싱 비용 ms/제어스텝
  Q6 파지 구간 손가락-물체 힘 크기, 물체-테이블 가압(close/squeeze/lower)
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.episode import FINGER_NAMES, STAGE_NAMES  # noqa: E402  (numpy 만)
from tools import replay_episode as RE  # noqa: E402  (numpy 만; Isaac 은 main 에서)

G = 9.81
DEFAULT_PATHS = ['datasets/raw/ft_validate_0915']
Q3_KEYS = ('state', 'object_pose', 'wrist_wrench', 'tcp_wrench', 'fingertip_force')
TABLE_CANDIDATE = '/World/env/geom/env/collisions/mesh_0/box'
OBJECT_PRIM = '/World/object'
GROUND_PRIM = '/World/GroundPlane'
# 손가락 링크(센서)의 상대 분류 / 물체의 상대 분류
LINK_CATS = ['object', 'table', 'ground', 'hand_self', 'robot_other', 'other']
OBJ_CATS = ['distal', 'hand_other', 'arm', 'table', 'ground', 'other']
TIP_MIN_N = 0.5      # Q2/Q4 비교 대상 프레임: |F| 이상
CONTACT_EPS_N = 0.05
LIFT_OFF_M = 0.03
ON_TABLE_M = 0.003


def vnorm(v):
    return np.linalg.norm(v, axis=-1)


def stats(x, nd=6):
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {'n': 0}
    return OrderedDict([('n', int(x.size)), ('median', round(float(np.median(x)), nd)),
                        ('p95', round(float(np.percentile(x, 95)), nd)), ('max', round(float(x.max()), nd)),
                        ('mean', round(float(x.mean()), nd))])


def _np(x):
    if x is None:
        return None
    if hasattr(x, 'numpy'):
        return np.asarray(x.numpy())
    return np.asarray(x)


# ======================================================================================
# probe
# ======================================================================================

class Probe:
    """물리 서브스텝마다: tensor net contact force, 관절 반력(손목/tcp), 물체 속도, full contact report 파싱,
    (선택) 필터 RigidContactView [object, table, ground]."""

    def __init__(self, env, link_paths, table_paths, use_report=True, use_filtered=True, keep_pairs=True):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        self.env = env
        self.dt = float(env.timestep)
        self.S = int(env.frame_skip)
        self.link_paths = list(link_paths)
        self.link_index = {p: i for i, p in enumerate(self.link_paths)}
        self.table_paths = list(table_paths)
        self.oview = None
        self.oview_error = None
        self.table_contact_z = [np.inf, -np.inf]   # 테이블 쌍 접촉점(임펄스>0) z 범위
        self.use_report = use_report
        self.use_filtered = use_filtered
        self.keep_pairs = keep_pairs
        self.iface = get_physx_simulation_interface()
        self.int_to_path = PhysicsSchemaTools.intToSdfPath
        self.cache = {}
        self.paths_seen = {}
        self.active = False
        self.fview = None
        self.fview_error = None
        self.ffric_error = None
        self.fdata_error = None
        self.filter_paths = None
        self.errors = []
        self.pair_detail = False
        self.pair_totals = {}

    # ---------- 분류 ----------
    def _classify_path(self, path):
        """→ (link_idx, is_obj, cat_as_link_partner, cat_as_obj_partner)"""
        if path in self.link_index:
            return self.link_index[path], False, LINK_CATS.index('hand_self'), OBJ_CATS.index('distal')
        if path == OBJECT_PRIM or path.startswith(OBJECT_PRIM + '/'):
            return -1, True, LINK_CATS.index('object'), OBJ_CATS.index('other')
        if path.startswith(GROUND_PRIM):
            return -1, False, LINK_CATS.index('ground'), OBJ_CATS.index('ground')
        if path.startswith('/World/env'):
            return -1, False, LINK_CATS.index('table'), OBJ_CATS.index('table')
        if path.startswith('/World/right_arm/geom/right_hand'):
            return -1, False, LINK_CATS.index('hand_self'), OBJ_CATS.index('hand_other')
        if path.startswith('/World/right_arm') or path.startswith('/World/left_arm'):
            return -1, False, LINK_CATS.index('robot_other'), OBJ_CATS.index('arm')
        return -1, False, LINK_CATS.index('other'), OBJ_CATS.index('other')

    def _cls(self, actor, collider):
        key = (actor, collider)
        c = self.cache.get(key)
        if c is None:
            pa = str(self.int_to_path(actor)) if actor else ''
            pc = str(self.int_to_path(collider)) if collider else ''
            path = pa if pa and pa != '/' else pc
            c = self._classify_path(path) + (path, pc)
            self.cache[key] = c
        return c

    # ---------- 수명 ----------
    def create_filtered_view(self):
        self.fview = None
        if not self.use_filtered:
            return
        try:
            from isaacsim.core.simulation_manager import SimulationManager
            sim_view = SimulationManager.get_physics_sim_view()
            filters = [OBJECT_PRIM] + self.table_paths + [GROUND_PRIM]
            self.filter_paths = filters
            self.fview = sim_view.create_rigid_contact_view(
                self.link_paths, filter_patterns=[list(filters) for _ in self.link_paths], max_contact_data_count=4096)
            info = {'sensor_count': int(self.fview.sensor_count), 'filter_count': int(self.fview.filter_count),
                    'max_contact_data_count': int(self.fview.max_contact_data_count)}
            try:
                info['filter_paths'] = [list(map(str, r)) for r in self.fview.filter_paths]
            except Exception as e:  # noqa: BLE001
                info['filter_paths_error'] = f'{type(e).__name__}: {e}'
            self.fview_info = info
            self.fview_error = None
        except Exception as e:  # noqa: BLE001
            self.fview = None
            self.fview_error = f'{type(e).__name__}: {e}'
            print(f'[probe] filtered RigidContactView failed: {self.fview_error}', flush=True)
        # 물체를 센서로: 물체-테이블 마찰이 크므로 net contact force 가 마찰을 포함하는지 결정적으로 본다
        self.oview = None
        try:
            from isaacsim.core.simulation_manager import SimulationManager
            sim_view = SimulationManager.get_physics_sim_view()
            ofilters = self.table_paths + [GROUND_PRIM] + self.link_paths
            self.ofilter_paths = ofilters
            self.oview = sim_view.create_rigid_contact_view([OBJECT_PRIM], filter_patterns=[list(ofilters)],
                                                            max_contact_data_count=2048)
            self.oview_info = {'sensor_count': int(self.oview.sensor_count), 'filter_count': int(self.oview.filter_count)}
            self.oview_error = None
        except Exception as e:  # noqa: BLE001
            self.oview = None
            self.oview_error = f'{type(e).__name__}: {e}'
            print(f'[probe] object RigidContactView failed: {self.oview_error}', flush=True)

    def begin(self, T):
        self.create_filtered_view()
        self.buf = {k: [] for k in ('tn', 'wj', 'tj', 'ov', 'LN', 'LF', 'ON', 'OF', 'npts', 'nanch', 'ms',
                                    'M', 'MN', 'MF', 'otn', 'OM', 'OMF')}
        self.pairs = []        # 제어 스텝별 {(path0,path1): [N imp(3), F imp(3)]} (서브스텝 합)
        self._pair_step = {}
        self._sub = 0
        self.active = True

    def end(self):
        self.active = False
        n = len(self.buf['tn'])
        if n % self.S:
            self.errors.append(f'substep count {n} not divisible by frame_skip {self.S}')
        T = n // self.S
        out = {}
        for k, v in self.buf.items():
            if not v:
                continue
            if len(v) != n:
                self.errors.append(f'buffer {k}: {len(v)} samples != {n} (reader failed mid-run) - dropped')
                continue
            a = np.asarray(v[:T * self.S])
            out[k] = a.reshape((T, self.S) + a.shape[1:])
        return out

    # ---------- 서브스텝 ----------
    def on_substep(self, env):
        dt = self.dt
        t0 = time.perf_counter()
        tn = np.asarray(env.contact_view.get_net_contact_forces(dt=dt), dtype=np.float64)
        jf = np.asarray(env.robot_right.get_measured_joint_forces(), dtype=np.float64)
        ov = np.asarray(env.object.get_linear_velocity(), dtype=np.float64)
        t1 = time.perf_counter()
        b = self.buf
        b['tn'].append(tn.reshape(-1, 3))
        b['wj'].append(jf[env.wrist_row])
        b['tj'].append(jf[env.tcp_row])
        b['ov'].append(ov)

        LN = np.zeros((len(self.link_paths), len(LINK_CATS), 3))
        LF = np.zeros_like(LN)
        ON = np.zeros((len(OBJ_CATS), 3))
        OF = np.zeros_like(ON)
        npts = nanch = 0
        if self.use_report:
            headers, data, anchors = self.iface.get_full_contact_report()
            for h in headers:
                n = h.num_contact_data
                nf = h.num_friction_anchors_data
                if n == 0 and nf == 0:
                    continue
                c0 = self._cls(h.actor0, h.collider0)
                c1 = self._cls(h.actor1, h.collider1)
                ix = iy = iz = 0.0
                o = h.contact_data_offset
                for k in range(o, o + n):
                    v = data[k].impulse
                    ix += v[0]
                    iy += v[1]
                    iz += v[2]
                fx = fy = fz = 0.0
                o = h.friction_anchors_offset
                for k in range(o, o + nf):
                    v = anchors[k].impulse
                    fx += v[0]
                    fy += v[1]
                    fz += v[2]
                npts += n
                nanch += nf
                if (c0[2] == 1 or c1[2] == 1) and (c0[1] or c1[1] or c0[0] >= 0 or c1[0] >= 0):  # 테이블 쌍
                    o = h.contact_data_offset
                    for k in range(o, o + n):
                        dk = data[k]
                        v = dk.impulse
                        if v[0] or v[1] or v[2]:
                            pz = dk.position[2]
                            if pz < self.table_contact_z[0]:
                                self.table_contact_z[0] = pz
                            if pz > self.table_contact_z[1]:
                                self.table_contact_z[1] = pz
                imp = np.array((ix, iy, iz))
                fim = np.array((fx, fy, fz))
                # 규약 R: actor0 이 +impulse, actor1 이 -impulse 를 받는다 (부호는 분석에서 tensor 와 대조해 확정)
                if c0[0] >= 0:
                    LN[c0[0], c1[2]] += imp
                    LF[c0[0], c1[2]] += fim
                if c1[0] >= 0:
                    LN[c1[0], c0[2]] -= imp
                    LF[c1[0], c0[2]] -= fim
                if c0[1]:
                    ON[c1[3]] += imp
                    OF[c1[3]] += fim
                if c1[1]:
                    ON[c0[3]] -= imp
                    OF[c0[3]] -= fim
                if self.keep_pairs:
                    key = (c0[4], c1[4])
                    acc = self._pair_step.get(key)
                    if acc is None:
                        acc = self._pair_step[key] = [np.zeros(3), np.zeros(3), 0]
                        self.paths_seen.setdefault(c0[4], c0[5])
                        self.paths_seen.setdefault(c1[4], c1[5])
                    acc[0] += imp
                    acc[1] += fim
                    acc[2] += n
                if self.pair_detail:
                    key = (c0[4], c1[4], c0[5], c1[5])     # actor0, actor1, collider0, collider1
                    tot = self.pair_totals.get(key)
                    if tot is None:
                        tot = self.pair_totals[key] = [0, 0, 0, np.inf, 0.0, 0.0, 0]
                    nz = 0
                    msep = tot[3]
                    o = h.contact_data_offset
                    for k in range(o, o + n):
                        dk = data[k]
                        v = dk.impulse
                        if v[0] or v[1] or v[2]:
                            nz += 1
                        sp = dk.separation
                        if sp < msep:
                            msep = sp
                    tot[0] += 1
                    tot[1] += n
                    tot[2] += nz
                    tot[3] = msep
                    tot[4] += float(np.linalg.norm(imp)) / dt
                    tot[5] += float(np.linalg.norm(fim)) / dt
                    tot[6] += nf
        t2 = time.perf_counter()
        b['LN'].append(LN / dt)
        b['LF'].append(LF / dt)
        b['ON'].append(ON / dt)
        b['OF'].append(OF / dt)
        b['npts'].append(npts)
        b['nanch'].append(nanch)

        if self.fview is not None:
            nl, nfl = len(self.link_paths), len(self.filter_paths)
            try:
                M = _np(self.fview.get_contact_force_matrix(dt)).reshape(nl, nfl, 3).astype(np.float64)
            except Exception as e:  # noqa: BLE001
                self.fview_error = f'get_contact_force_matrix: {type(e).__name__}: {e}'
                self.fview = None
                M = np.full((nl, nfl, 3), np.nan)
            MN = np.full((nl, nfl, 3), np.nan)
            MF = np.full((nl, nfl, 3), np.nan)
            if self.fview is not None and self.fdata_error is None:
                try:
                    forces, _pts, normals, _sep, counts, starts = self.fview.get_contact_data(dt)
                    forces, normals = _np(forces).reshape(-1), _np(normals).reshape(-1, 3)
                    counts, starts = _np(counts).reshape(nl, nfl), _np(starts).reshape(nl, nfl)
                    MN[:] = 0.0
                    for i, j in zip(*np.nonzero(counts)):
                        s, c = int(starts[i, j]), int(counts[i, j])
                        MN[i, j] = (forces[s:s + c, None] * normals[s:s + c]).sum(0)
                except Exception as e:  # noqa: BLE001
                    self.fdata_error = f'get_contact_data: {type(e).__name__}: {e}'
            if self.fview is not None and self.ffric_error is None:
                try:
                    fr, _pts, counts, starts = self.fview.get_friction_data(dt)
                    fr = _np(fr).reshape(-1, 3)
                    counts, starts = _np(counts).reshape(nl, nfl), _np(starts).reshape(nl, nfl)
                    MF[:] = 0.0
                    for i, j in zip(*np.nonzero(counts)):
                        s, c = int(starts[i, j]), int(counts[i, j])
                        MF[i, j] = fr[s:s + c].sum(0)
                except Exception as e:  # noqa: BLE001
                    self.ffric_error = f'get_friction_data: {type(e).__name__}: {e}'
            def names3(A):
                return np.stack([A[:, 0], A[:, 1:-1].sum(1), A[:, -1]], axis=1)   # object, table(합), ground
            b['M'].append(names3(M))
            b['MN'].append(names3(MN))
            b['MF'].append(names3(MF))
        if self.oview is not None:
            nt = len(self.table_paths)
            nof = len(self.ofilter_paths)
            try:
                otn = _np(self.oview.get_net_contact_forces(dt)).reshape(3).astype(np.float64)
                OM = _np(self.oview.get_contact_force_matrix(dt)).reshape(nof, 3).astype(np.float64)
                OMF = np.zeros((nof, 3))
                fr, _pts, counts, starts = self.oview.get_friction_data(dt)
                fr = _np(fr).reshape(-1, 3)
                counts, starts = _np(counts).reshape(nof), _np(starts).reshape(nof)
                for j in np.nonzero(counts)[0]:
                    s_, c_ = int(starts[j]), int(counts[j])
                    OMF[j] = fr[s_:s_ + c_].sum(0)
                b['otn'].append(otn)
                b['OM'].append(np.stack([OM[:nt].sum(0), OM[nt], OM[nt + 1:].sum(0)]))      # table, ground, distal
                b['OMF'].append(np.stack([OMF[:nt].sum(0), OMF[nt], OMF[nt + 1:].sum(0)]))
            except Exception as e:  # noqa: BLE001
                self.oview_error = f'object view read: {type(e).__name__}: {e}'
                self.oview = None
        t3 = time.perf_counter()
        b['ms'].append((1000 * (t1 - t0), 1000 * (t2 - t1), 1000 * (t3 - t2)))

        self._sub += 1
        if self._sub % self.S == 0 and self.keep_pairs:
            self.pairs.append({k: (v[0] / (self.S * dt), v[1] / (self.S * dt), v[2]) for k, v in self._pair_step.items()})
            self._pair_step = {}


# ======================================================================================
# stage discovery
# ======================================================================================

def discover_stage(stage, link_paths, table_height):
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                              [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
                              useExtentsHint=False)

    def colliders(root):
        prim = stage.GetPrimAtPath(root)
        out = []
        if not prim.IsValid():
            return out
        for p in Usd.PrimRange(prim):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            rng = cache.ComputeWorldBound(p).ComputeAlignedRange()
            mn, mx = rng.GetMin(), rng.GetMax()
            approx = None
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())
            anc = p
            rb = None
            while anc.IsValid() and str(anc.GetPath()) != '/':
                if anc.HasAPI(UsdPhysics.RigidBodyAPI):
                    rb = str(anc.GetPath())
                    break
                anc = anc.GetParent()
            out.append(OrderedDict([('path', str(p.GetPath())), ('type', p.GetTypeName()), ('approximation', approx),
                                    ('rigid_body_ancestor', rb),
                                    ('bbox_min', [round(float(v), 4) for v in mn]),
                                    ('bbox_max', [round(float(v), 4) for v in mx])]))
        return out

    env_cols = colliders('/World/env')
    ground = colliders(GROUND_PRIM)
    tips = {lp.rsplit('/', 1)[-1]: [c['path'] for c in colliders(lp)] for lp in link_paths}
    # 테이블 = 상판 z 가 table_height 에 가장 가까운 env 콜라이더
    best = None
    for c in env_cols:
        d = abs(c['bbox_max'][2] - table_height)
        if best is None or d < best[0]:
            best = (d, c['path'])
    table = best[1] if best else None

    def attrs(prim, keys=('physx', 'physics')):
        out = OrderedDict()
        for a in prim.GetAttributes():
            n = a.GetName()
            if a.HasAuthoredValue() and any(k in n.lower() for k in keys):
                v = a.Get()
                try:
                    json.dumps(v)
                except TypeError:
                    v = str(v)
                out[n] = v
        return out

    def collider_detail(path):
        from pxr import UsdShade
        prim = stage.GetPrimAtPath(path)
        d = OrderedDict([('schemas', list(prim.GetAppliedSchemas())), ('attrs', attrs(prim))])
        try:
            mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
            if mat and mat.GetPrim().IsValid():
                d['physics_material'] = str(mat.GetPrim().GetPath())
                d['physics_material_attrs'] = attrs(mat.GetPrim())
        except Exception as e:  # noqa: BLE001
            d['material_error'] = str(e)
        return d

    details = OrderedDict()
    for c in env_cols:
        details[c['path']] = collider_detail(c['path'])
    for lname, cols in tips.items():
        for cp in cols:
            details[cp] = collider_detail(cp)
    scene = stage.GetPrimAtPath('/World/PhysicsScene')
    table_paths = [c['path'] for c in env_cols]
    return {'env_colliders': env_cols, 'ground_colliders': ground, 'fingertip_link_colliders': tips,
            'collider_details': details, 'physics_scene_attrs': attrs(scene) if scene.IsValid() else None,
            'table_paths': table_paths,
            'table_collider': table, 'table_top_z_err_m': best[0] if best else None,
            'table_candidate_path': TABLE_CANDIDATE,
            'table_candidate_exists': stage.GetPrimAtPath(TABLE_CANDIDATE).IsValid(),
            'table_candidate_is_table': table == TABLE_CANDIDATE}


# ======================================================================================
# 분석
# ======================================================================================

def compare_arrays(rp, ep):
    out = OrderedDict()
    for k in Q3_KEYS:
        if k not in rp or k not in ep.files:
            out[k] = {'equal': None, 'why': 'missing'}
            continue
        a, b = np.asarray(rp[k]), np.asarray(ep[k])
        if a.shape != b.shape:
            n = min(len(a), len(b))
            out[k] = {'equal': False, 'shape': [list(a.shape), list(b.shape)],
                      'max_abs_diff_common': float(np.abs(a[:n].astype(np.float64) - b[:n]).max()) if n else None}
            continue
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        out[k] = {'equal': bool(np.array_equal(a, b)), 'max_abs_diff': float(d.max()),
                  'first_diff_frame': int(np.argmax(d.reshape(len(d), -1).max(1) > 0)) if d.max() > 0 else None}
    return out


def quat_to_mat(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1).reshape(q.shape[:-1] + (3, 3))


def analyze_demo(D, sid, obj_z, m_obj, dt, S, wrist_pose=None, hand_mass=None, g_on=True):
    """D: probe.end() 배열 (T,S,...) — 부호 규약 R. 반환 (result dict, 집계용 per-frame 배열 dict)."""
    T = len(sid)
    res = OrderedDict()
    agg = {}
    tn = D['tn']                                            # (T,S,10,3)
    LN, LF = D['LN'], D['LF']                               # (T,S,10,C,3)
    ON, OF = D['ON'], D['OF']                               # (T,S,C,3)
    have_report = bool(np.any(D['npts']))

    # ---- 부호 확정: report Σ 와 tensor net 의 내적 ----
    Xn = LN.sum(3)
    dot = float(np.sum(Xn * tn))
    sign = 1.0 if dot >= 0 else -1.0
    res['report_sign'] = {'rule': 'force on actor0 = sign * impulse / dt', 'sign': sign, 'dot_tensor_vs_report': dot,
                          'report_has_contacts': have_report}
    LN, LF, ON, OF = sign * LN, sign * LF, sign * ON, sign * OF
    agg['sign'] = sign

    # ---- Q2: tensor net vs report ----
    Xn = LN.sum(3)
    Xnf = (LN + LF).sum(3)
    Xf = LF.sum(3)
    tnm = vnorm(tn)
    q2 = OrderedDict()
    for label, sl in (('last_substep', np.s_[:, -1]), ('all_substeps', np.s_[:, :])):
        t_, n_, nf_, f_ = tn[sl], Xn[sl], Xnf[sl], Xf[sl]
        m = vnorm(t_) > TIP_MIN_N
        base = vnorm(t_)[m]
        en = vnorm(t_ - n_)[m] / base
        enf = vnorm(t_ - nf_)[m] / base
        q2[label] = OrderedDict([
            ('samples(link x step, |tensor|>0.5N)', int(m.sum())),
            ('rel_err_tensor_vs_normal_only', stats(en)),
            ('rel_err_tensor_vs_normal_plus_friction', stats(enf)),
            ('frac_normal_only_within_1pct', round(float((en < 0.01).mean()), 4) if m.any() else None),
            ('frac_normal_plus_friction_within_1pct', round(float((enf < 0.01).mean()), 4) if m.any() else None),
            ('friction_over_normal_ratio', stats(vnorm(f_)[m] / np.maximum(vnorm(n_)[m], 1e-9))),
        ])
        fm = m & (vnorm(f_) > 0.05 * np.maximum(vnorm(n_), 1e-9))
        q2[label]['subset_reported_friction_gt_5pct_of_normal'] = OrderedDict([
            ('samples', int(fm.sum())),
            ('rel_err_tensor_vs_normal_only', stats(vnorm(t_ - n_)[fm] / vnorm(t_)[fm])),
            ('rel_err_tensor_vs_normal_plus_friction', stats(vnorm(t_ - nf_)[fm] / vnorm(t_)[fm]))])
    res['Q2_tensor_vs_report'] = q2
    agg['q2_last'] = (tn[:, -1], Xn[:, -1], Xnf[:, -1], Xf[:, -1])

    # 필터 뷰
    if 'M' in D and np.isfinite(D['M']).any():
        M, MN, MF = D['M'], D['MN'], D['MF']
        q2f = OrderedDict()
        for j, fname in enumerate(('object', 'table', 'ground')):
            cat = LINK_CATS.index(fname)
            Mj = M[:, -1, :, j]
            m = vnorm(Mj) > TIP_MIN_N
            ent = OrderedDict([('samples', int(m.sum()))])
            if m.any():
                base = vnorm(Mj)[m]
                ent['rel_err_matrix_vs_report_normal'] = stats(vnorm(Mj - LN[:, -1, :, cat])[m] / base)
                ent['rel_err_matrix_vs_report_normal_plus_friction'] = stats(vnorm(Mj - (LN + LF)[:, -1, :, cat])[m] / base)
                if np.isfinite(MN).all():
                    ent['rel_err_matrix_vs_contact_data_normal'] = stats(vnorm(Mj - MN[:, -1, :, j])[m] / base)
                if np.isfinite(MN).all() and np.isfinite(MF).all():
                    ent['rel_err_matrix_vs_contact_data_normal_plus_friction_data'] = stats(
                        vnorm(Mj - MN[:, -1, :, j] - MF[:, -1, :, j])[m] / base)
                    ent['rel_err_friction_data_vs_report_friction'] = stats(
                        vnorm(MF[:, -1, :, j] - LF[:, -1, :, cat])[m] / np.maximum(vnorm(LF[:, -1, :, cat])[m], 1e-9))
            q2f[fname] = ent
        # 행 합 (object+table+ground) vs tensor net
        rows = M[:, -1].sum(2)
        m = vnorm(tn[:, -1]) > TIP_MIN_N
        if m.any():
            q2f['rel_err_tensor_net_vs_sum_matrix_filters'] = stats(vnorm(tn[:, -1] - rows)[m] / vnorm(tn[:, -1])[m])
        res['Q2_filtered_view'] = q2f

    # ---- Q2 결정 시험: 물체를 센서로 한 RigidContactView (물체-테이블 마찰이 큼) ----
    if 'otn' in D and have_report:
        otn = D['otn'].reshape(-1, 3)
        on_all = ON.sum(2).reshape(-1, 3)
        of_all = OF.sum(2).reshape(-1, 3)
        q2o = OrderedDict()
        for label, mask in (('object_contact_substeps(|net|>0.2N)', vnorm(otn) > 0.2),
                            ('subset_reported_object_friction_gt_1N', (vnorm(otn) > 0.2) & (vnorm(of_all) > 1.0))):
            base = np.maximum(vnorm(otn)[mask], 1e-9)
            q2o[label] = OrderedDict([
                ('samples', int(mask.sum())),
                ('reported_friction_N', stats(vnorm(of_all)[mask], 4)),
                ('abs_err_net_vs_report_normal_only_N', stats(vnorm(otn - on_all)[mask], 6)),
                ('abs_err_net_vs_report_normal_plus_friction_N', stats(vnorm(otn - on_all - of_all)[mask], 6)),
                ('rel_err_net_vs_report_normal_only', stats(vnorm(otn - on_all)[mask] / base)),
                ('rel_err_net_vs_report_normal_plus_friction', stats(vnorm(otn - on_all - of_all)[mask] / base))])
        OM, OMF = D['OM'].reshape(-1, 3, 3), D['OMF'].reshape(-1, 3, 3)
        tb = OBJ_CATS.index('table')
        mt = vnorm(OF[:, :, tb].reshape(-1, 3)) > 1.0
        q2o['object_table_pair_when_friction_gt_1N'] = OrderedDict([
            ('samples', int(mt.sum())),
            ('abs_err_matrix_vs_report_normal_N', stats(vnorm(OM[mt, 0] - ON[:, :, tb].reshape(-1, 3)[mt]), 6)),
            ('abs_err_matrix_vs_report_normal_plus_friction_N',
             stats(vnorm(OM[mt, 0] - (ON + OF)[:, :, tb].reshape(-1, 3)[mt]), 6)),
            ('abs_err_friction_data_vs_report_friction_N', stats(vnorm(OMF[mt, 0] - OF[:, :, tb].reshape(-1, 3)[mt]), 6)),
            ('friction_data_N', stats(vnorm(OMF[mt, 0]), 4))])
        res['Q2_object_sensor_view'] = q2o
        agg['q2o'] = (otn, on_all, of_all)

    # ---- Q2c: 손→물체 힘 — 손목 조인트 반력(독립 측정) vs report ----
    if wrist_pose is not None and hand_mass and have_report and m_obj:
        Rw = quat_to_mat(np.asarray(wrist_pose[:, 3:], dtype=np.float64))
        Fw = np.einsum('nij,nj->ni', Rw, D['wj'][:, -1, :3])
        h_w = Fw - (np.array([0.0, 0.0, hand_mass * G]) if g_on else 0.0)     # = 손이 물체(등)에 가하는 힘 (손 준정적 가정)
        hand_c = [OBJ_CATS.index('distal'), OBJ_CATS.index('hand_other'), OBJ_CATS.index('arm')]
        h_n = ON[:, -1][:, hand_c].sum(1)
        h_nf = (ON + OF)[:, -1][:, hand_c].sum(1)
        env_c = [OBJ_CATS.index('table'), OBJ_CATS.index('ground'), OBJ_CATS.index('other')]
        e_nf = (ON + OF)[:, -1][:, env_c].sum(1)
        v = D['ov'][:, :, :].reshape(-1, 3)
        a = np.full((T * S, 3), np.nan)
        a[1:] = (v[1:] - v[:-1]) / dt
        a_last = a.reshape(T, S, 3)[:, -1]
        gvec = np.array([0.0, 0.0, -G])
        dzz = obj_z - obj_z[0]
        held = np.isin(sid, (3, 4, 5)) & (dzz > LIFT_OFF_M) & (vnorm(h_n) > 0.5) & np.isfinite(a_last).all(1)
        mg = m_obj * G
        q2c = OrderedDict([
            ('held_frames', int(held.sum())),
            ('wrist_derived_hand_to_object_N', stats(vnorm(h_w[held]), 4)),
            ('report_hand_to_object_normal_N', stats(vnorm(h_n[held]), 4)),
            ('report_hand_to_object_friction_N', stats(vnorm((h_nf - h_n)[held]), 4)),
            ('missing_in_report_|h_wrist - h_report(n+f)|_N', stats(vnorm(h_w - h_nf)[held], 4)),
            ('object_balance_resid_with_report_hand_force_over_mg',
             stats(vnorm(h_nf + e_nf + m_obj * gvec - m_obj * a_last)[held] / mg)),
            ('object_balance_resid_with_wrist_derived_hand_force_over_mg',
             stats(vnorm(h_w + e_nf + m_obj * gvec - m_obj * a_last)[held] / mg)),
            ('note', 'h_wrist = R_wrist*wrist_wrench_F - m_hand*g*z (hand inertia ignored; free-hand residual ~0.2-1 N)')])
        # 테이블 가압 프레임(물체가 테이블 위, 손 접촉): 물체 평형을 손목 유도 힘 + report 테이블(n+f)로
        press = np.isin(sid, (1, 2, 5, 6)) & (dzz < ON_TABLE_M) & (vnorm(h_n) > 0.5) & np.isfinite(a_last).all(1)
        q2c['on_table_contact_frames'] = int(press.sum())
        q2c['on_table_resid_with_report_hand_force_N'] = stats(vnorm(h_nf + e_nf + m_obj * gvec - m_obj * a_last)[press], 4)
        q2c['on_table_resid_with_wrist_derived_hand_force_N'] = stats(vnorm(h_w + e_nf + m_obj * gvec - m_obj * a_last)[press], 4)
        q2c['on_table_missing_in_report_N'] = stats(vnorm(h_w - h_nf)[press], 4)
        # 누락분이 손가락 접촉 법선에 수직(=마찰)인가: 누락 벡터와 손가락 법선력 합의 코사인
        miss = h_w - h_nf
        both = held | press
        if both.any():
            cosang = []
            for t in np.nonzero(both)[0]:
                Nf = LN[t, -1, :, LINK_CATS.index('object')]          # 링크가 받는 법선력 (10,3)
                w_ = vnorm(Nf)
                if w_.sum() < 1e-6:
                    continue
                nhat = Nf / np.maximum(w_[:, None], 1e-12)
                # 누락 벡터를 링크별 법선 방향 성분으로 투영했을 때 설명되는 비율 (가중 평균)
                proj = np.abs(nhat @ miss[t]) / max(vnorm(miss[t]), 1e-12)
                cosang.append(float((proj * w_).sum() / w_.sum()))
            q2c['missing_vs_finger_normals_|cos|_weighted'] = stats(cosang, 4)
        res['Q2_wrist_derived_hand_force'] = q2c

    # ---- Q2b: 물체 뉴턴 평형 (서브스텝 단위) ----
    if have_report and m_obj:
        ov = D['ov'].reshape(T * S, 3)
        a = np.full_like(ov, np.nan)
        a[1:] = (ov[1:] - ov[:-1]) / dt
        Fn = ON.sum(2).reshape(T * S, 3)
        Fnf = (ON + OF).sum(2).reshape(T * S, 3)
        gvec = np.array([0.0, 0.0, -G])
        rn = vnorm(Fn + m_obj * gvec - m_obj * a)
        rnf = vnorm(Fnf + m_obj * gvec - m_obj * a)
        stage_ss = np.repeat(sid, S)
        dz = np.repeat(obj_z - obj_z[0], S)
        contact = vnorm(Fnf) > 0.01
        held = np.isin(stage_ss, (3, 4, 5)) & (dz > LIFT_OFF_M) & contact
        mg = m_obj * G
        q2b = OrderedDict([('m_obj_kg', m_obj), ('m_obj_g_N', round(mg, 4))])
        for label, mask in (('substeps_with_object_contact', contact & np.isfinite(a).all(1)),
                            ('held_lifted_substeps', held & np.isfinite(a).all(1))):
            q2b[label] = OrderedDict([('n', int(mask.sum())),
                                      ('resid_normal_only_over_mg', stats(rn[mask] / mg)),
                                      ('resid_normal_plus_friction_over_mg', stats(rnf[mask] / mg)),
                                      ('friction_share_of_object_force', stats(vnorm((OF.sum(2)).reshape(-1, 3))[mask]
                                                                               / np.maximum(vnorm(Fnf)[mask], 1e-9)))])
        # 제어 스텝 평균 (들린 준정적)
        Fc = (ON + OF).sum(2).mean(1)
        Fcn = ON.sum(2).mean(1)
        v_last = D['ov'][:, -1]
        ac = np.full((T, 3), np.nan)
        ac[1:] = (v_last[1:] - v_last[:-1]) / (S * dt)
        heldc = np.isin(sid, (3, 4, 5)) & (obj_z - obj_z[0] > LIFT_OFF_M) & (vnorm(Fc) > 0.01) & np.isfinite(ac).all(1)
        q2b['held_control_step_mean'] = OrderedDict([
            ('n', int(heldc.sum())),
            ('resid_normal_only_over_mg', stats(vnorm(Fcn + m_obj * gvec - m_obj * ac)[heldc] / mg)),
            ('resid_normal_plus_friction_over_mg', stats(vnorm(Fc + m_obj * gvec - m_obj * ac)[heldc] / mg))])
        res['Q2_object_balance'] = q2b

    # ---- Q1: 손가락 × 상대 분해 ----
    fin = (LN + LF).reshape(T, S, 5, 2, len(LINK_CATS), 3).sum(3)          # (T,S,5,C,3)
    fin_n = LN.reshape(T, S, 5, 2, len(LINK_CATS), 3).sum(3)
    mag_mean = vnorm(fin.mean(1))        # (T,5,C)  서브스텝 합 / (S dt)
    mag_last = vnorm(fin[:, -1])         # (T,5,C)
    magn_mean = vnorm(fin_n.mean(1))
    agg['mag_mean'], agg['mag_last'], agg['magn_mean'] = mag_mean, mag_last, magn_mean
    q1 = OrderedDict()
    for st in range(len(STAGE_NAMES)):
        m = sid == st
        if not m.any():
            continue
        ent = OrderedDict([('frames', int(m.sum()))])
        for label, mag in (('substep_sum', mag_mean), ('last_substep', mag_last)):
            tot = mag[m].sum(0)                                  # (5,C)
            fsum = tot.sum(1)
            sub = OrderedDict()
            for fi, fname in enumerate(FINGER_NAMES):
                sub[fname] = OrderedDict([('total_N_mean_per_frame', round(float(fsum[fi] / m.sum()), 4))]
                                         + [(c, round(float(tot[fi, ci] / fsum[fi]), 4) if fsum[fi] > 1e-9 else None)
                                            for ci, c in enumerate(LINK_CATS)])
            all_tot = tot.sum(0)
            sub['all_fingers'] = OrderedDict([('total_N_mean_per_frame', round(float(all_tot.sum() / m.sum()), 4))]
                                             + [(c, round(float(all_tot[ci] / all_tot.sum()), 4) if all_tot.sum() > 1e-9 else None)
                                                for ci, c in enumerate(LINK_CATS)])
            ent[label] = sub
        q1[STAGE_NAMES[st]] = ent
    res['Q1_share'] = q1
    # 테이블 접촉 이벤트
    ti = LINK_CATS.index('table')
    ev = []
    for t, fi in zip(*np.nonzero(mag_mean[:, :, ti] > CONTACT_EPS_N)):
        ev.append({'frame': int(t), 'stage': STAGE_NAMES[sid[t]], 'finger': FINGER_NAMES[fi],
                   'table_N_substep_mean': round(float(mag_mean[t, fi, ti]), 4),
                   'table_N_last': round(float(mag_last[t, fi, ti]), 4),
                   'object_N_substep_mean': round(float(mag_mean[t, fi, 0]), 4)})
    res['Q1_table_contact_frames(>0.05N)'] = {'count': len(ev), 'max_N': max([e['table_N_substep_mean'] for e in ev], default=0.0),
                                              'first_20': ev[:20]}

    # ---- Q4: 서브스텝 변동 ----
    def cv_block(x, min_mean):
        mu = x.mean(1)
        sd = x.std(1)
        ok = mu > min_mean
        cv = np.where(ok, sd / np.maximum(mu, 1e-12), np.nan)
        lastdev = np.where(ok, np.abs(x[:, -1] - mu) / np.maximum(mu, 1e-12), np.nan)
        rng = np.where(ok, (x.max(1) - x.min(1)) / np.maximum(mu, 1e-12), np.nan)
        return cv, lastdev, rng
    wF = vnorm(D['wj'][..., :3])
    tF = vnorm(D['tj'][..., :3])
    fF = vnorm(tn.reshape(T, S, 5, 2, 3).sum(3))           # (T,S,5)  = 기록 채널의 서브스텝 버전
    cw = cv_block(wF, 0.1)
    ct = cv_block(tF, 0.1)
    cf = [cv_block(fF[:, :, i], TIP_MIN_N) for i in range(5)]
    agg['q4'] = (cw, ct, cf)
    q4 = OrderedDict()
    for st in range(len(STAGE_NAMES)):
        m = sid == st
        if not m.any():
            continue
        e = OrderedDict([('wrist_cv', stats(cw[0][m])), ('wrist_last_vs_mean_rel', stats(cw[1][m])),
                         ('tcp_cv', stats(ct[0][m])), ('tcp_last_vs_mean_rel', stats(ct[1][m]))])
        for i, fname in enumerate(FINGER_NAMES):
            e[f'{fname}_cv'] = stats(cf[i][0][m])
            e[f'{fname}_last_vs_mean_rel'] = stats(cf[i][1][m])
        q4[STAGE_NAMES[st]] = e
    res['Q4_substep_variability'] = q4

    # ---- Q5 ----
    ms = D['ms'].sum(1)                                     # (T,3) ms / 제어스텝
    res['Q5_cost_ms_per_control_step'] = OrderedDict([
        ('tensor_reads(net,joint_forces,obj_vel)', stats(ms[:, 0], 3)), ('full_report_parse', stats(ms[:, 1], 3)),
        ('filtered_view_reads', stats(ms[:, 2], 3)),
        ('contact_points_per_substep', stats(D['npts'].ravel(), 1)),
        ('friction_anchors_per_substep', stats(D['nanch'].ravel(), 1))])
    agg['ms'] = ms

    # ---- Q6: 파지 ----
    q6 = OrderedDict()
    oi = LINK_CATS.index('object')
    Fo = (ON + OF).mean(1)                                 # (T,C,3) 물체가 받는 힘 (서브스텝 평균)
    dz = obj_z - obj_z[0]
    for st in (1, 2, 3, 4, 5):
        m = sid == st
        if not m.any():
            continue
        e = OrderedDict([('frames', int(m.sum()))])
        e['finger_object_N_substep_mean'] = OrderedDict((f, stats(mag_mean[m, i, oi], 3)) for i, f in enumerate(FINGER_NAMES))
        e['finger_object_N_last'] = OrderedDict((f, stats(mag_last[m, i, oi], 3)) for i, f in enumerate(FINGER_NAMES))
        if have_report and m_obj:
            on_tab = m & (dz < ON_TABLE_M)
            e['object_on_table_frames'] = int(on_tab.sum())
            tz = Fo[:, OBJ_CATS.index('table'), 2]
            e['table_on_object_Fz_minus_mg_N'] = stats((tz - m_obj * G)[on_tab], 3)
            e['distal_on_object_Fz_N'] = stats(Fo[m, OBJ_CATS.index('distal'), 2], 3)
            e['hand_other_on_object_Fz_N'] = stats(Fo[m, OBJ_CATS.index('hand_other'), 2], 3)
            e['distal_on_object_N'] = stats(vnorm(Fo[m, OBJ_CATS.index('distal')]), 3)
            e['hand_other_on_object_N(palm/link1/...)'] = stats(vnorm(Fo[m, OBJ_CATS.index('hand_other')]), 3)
            e['arm_on_object_N'] = stats(vnorm(Fo[m, OBJ_CATS.index('arm')]), 3)
        q6[STAGE_NAMES[st]] = e
    res['Q6_grasp'] = q6
    agg['Fo'] = Fo
    return res, agg


def spike_frames(pairs, rec_arrays, sid, hand_mass, g_on, k=3):
    """손목 힘(자중 제외) 최대 프레임과 전후의 상위 접촉 쌍."""
    if not pairs:
        return None
    wp = rec_arrays['wrist_pose'].astype(np.float64)
    ww = rec_arrays['wrist_wrench'].astype(np.float64)
    q = wp[:, 3:] / np.linalg.norm(wp[:, 3:], axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    Fw = np.einsum('nij,nj->ni', R, ww[:, :3])
    dev = vnorm(Fw - (np.array([0, 0, hand_mass * G]) if g_on else 0.0))
    i = int(np.argmax(dev))
    out = {'frame': i, 'stage': STAGE_NAMES[sid[i]], 'wrist_F_world_minus_weight_N': round(float(dev[i]), 3),
           'wrist_F_world': np.round(Fw[i], 3).tolist(), 'frames': []}
    for t in range(max(0, i - k), min(len(pairs), i + k + 1)):
        items = sorted(pairs[t].items(), key=lambda kv: -float(vnorm(kv[1][0] + kv[1][1])))
        out['frames'].append({'frame': t, 'stage': STAGE_NAMES[sid[t]], 'wrist_dev_N': round(float(dev[t]), 3),
                              'top_pairs(force_on_actor0, sign-raw)': [
                                  {'actor0': a, 'actor1': b, 'normal_N': np.round(v[0], 3).tolist(),
                                   'friction_N': np.round(v[1], 3).tolist(), 'points_sum': int(v[2])}
                                  for (a, b), v in items[:8] if vnorm(v[0] + v[1]) > 0.05]})
    return out


# ======================================================================================
# main
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*', default=DEFAULT_PATHS)
    ap.add_argument('--baseline', type=int, default=2, help='계측 없이 먼저 재생할 데모 수 (Q3 기준선)')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--no-report', action='store_true', help='full contact report 파싱 끄기')
    ap.add_argument('--no-object-api', action='store_true', help='물체 PhysxContactReportAPI 저작 끄기')
    ap.add_argument('--no-filtered-view', action='store_true')
    ap.add_argument('--flag-robot-links', action='store_true',
                    help='오른팔 전 링크에 ContactReportAPI (손바닥-테이블 등 모든 로봇 접촉 보고; 물리 영향 Q3 로 확인)')
    ap.add_argument('--tag', default='', help='리포트 파일명 접미사')
    ap.add_argument('--pair-detail', action='store_true', help='접촉 쌍(콜라이더)별 점 수·임펄스>0 점 수·최소 separation 요약')
    ap.add_argument('--baseline-only', action='store_true', help='계측 없는 재생만 (재생 결정성 기준선)')
    ap.add_argument('--object-api-only', action='store_true',
                    help='계측 패스에서 물체 ContactReportAPI 저작만 하고 probe(서브스텝 읽기·뷰)는 끔 (Q3 원인 분리용)')
    ap.add_argument('--no-npz', action='store_true')
    args, _ = ap.parse_known_args()

    dirs = RE.find_episode_dirs([os.path.join(REPO, p) if not os.path.isabs(p) else p for p in args.paths])
    if args.max:
        dirs = dirs[:args.max]
    if not dirs:
        print('no episodes found')
        print('SPIKE RESULT: FAIL no episodes')
        return
    run_dirs = sorted({RE.find_run_dir(d) for d in dirs})
    if len(run_dirs) != 1 or run_dirs[0] is None:
        print(f'episodes must come from exactly one run (env is built once): {run_dirs}')
        print('SPIKE RESULT: FAIL mixed runs')
        return
    run_dir = run_dirs[0]
    out_dir = RE._run_out_dir(run_dir) or 'outputs/pickplace'
    report_path = os.path.join(REPO, out_dir, os.path.basename(run_dir), 'meta', f'contact_api_spike{args.tag}.json')
    print(f'{len(dirs)} demo(s) from {run_dir}; report -> {report_path}', flush=True)

    from isaacexec.sim_app import launch_app
    launch_app()
    import yaml
    from pxr import PhysxSchema, Usd, UsdPhysics
    import isaacexec.episode as EPI
    import isaacexec.pickplace_env as PPE
    from isaacexec.pickplace_env import FINGER_DISTAL_LINKS, PickPlaceEnv
    from isaacsim.core.utils.stage import get_current_stage

    config = yaml.safe_load(open(os.path.join(run_dir, 'config.yaml')))

    class ProbedEnv(PickPlaceEnv):
        probe = None

        def _set_up_sensors(self):
            super()._set_up_sensors()
            if args.flag_robot_links:
                stage = get_current_stage()
                n = 0
                for p in Usd.PrimRange(stage.GetPrimAtPath(self.sim_config['right_robot_root_prim'])):
                    if p.HasAPI(UsdPhysics.RigidBodyAPI) and not p.HasAPI(PhysxSchema.PhysxContactReportAPI):
                        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0)
                        n += 1
                print(f'[spike] ContactReportAPI applied to {n} extra right-arm links', flush=True)

        def _physics_substeps(self):
            # PickPlaceEnv._physics_substeps 와 같은 호출 순서 + 서브스텝 직후 probe (읽기만)
            for _ in range(self.frame_skip):
                self._apply_gravity_ff()
                self.world.step(render=False)
                p = self.probe
                if p is not None and p.active:
                    p.on_substep(self)

    hook_state = {'object_api': False, 'authored_with_api': None}
    _orig_author = PPE.author_object_prim

    def author_hook(stage, prim_path, *a, **kw):
        r = _orig_author(stage, prim_path, *a, **kw)
        if hook_state['object_api']:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(prim_path)).CreateThresholdAttr().Set(0)
        hook_state['authored_with_api'] = hook_state['object_api']
        return r
    PPE.author_object_prim = author_hook

    capture = {}
    _orig_exec = EPI.execute_plan

    def exec_hook(env_, left_q, arm_q, hand_q, stage_ids, **kw):
        p = env_.probe
        if p is not None:
            p.begin(len(stage_ids))
        t0 = time.perf_counter()
        try:
            rec, info = _orig_exec(env_, left_q, arm_q, hand_q, stage_ids, **kw)
        finally:
            capture['probe_data'] = p.end() if p is not None else None
        capture['wall_s'] = time.perf_counter() - t0
        capture['rec'] = rec
        return rec, info
    EPI.execute_plan = exec_hook

    os.chdir(REPO)
    t_env = time.perf_counter()
    env = ProbedEnv(config)
    print(f'[spike] env ready in {time.perf_counter() - t_env:.1f}s  gravity={env.gravity_cfg}', flush=True)
    stage = get_current_stage()
    link_paths = [env._link_path(l) for f in FINGER_NAMES for l in FINGER_DISTAL_LINKS[f]]
    disc = discover_stage(stage, link_paths, env.table_height)
    print(f"[spike] table paths = {disc['table_paths']}; table collider = {disc['table_collider']} (top z err {disc['table_top_z_err_m']}), "
          f"candidate exists={disc['table_candidate_exists']} is_table={disc['table_candidate_is_table']}", flush=True)
    for c in disc['env_colliders']:
        print(f"   env collider {c['path']} {c['type']} approx={c['approximation']} rb={c['rigid_body_ancestor']} "
              f"min={c['bbox_min']} max={c['bbox_max']}", flush=True)
    print(f"   fingertip colliders: {disc['fingertip_link_colliders']}", flush=True)

    rargs = argparse.Namespace(tol_pos=0.005, tol_rot_deg=5.0, tol_q=0.01, video=False)
    report = OrderedDict([
        ('tool', 'tools/contact_api_spike.py'), ('run_dir', os.path.relpath(run_dir, REPO)),
        ('command', 'conda run -n isaac601 python -m tools.contact_api_spike ' + ' '.join(sys.argv[1:])),
        ('flags', vars(args)), ('gravity_cfg', env.gravity_cfg),
        ('physics', {'dt': env.timestep, 'frame_skip': env.frame_skip, 'control_hz': env.control_hz}),
        ('stage_discovery', disc), ('baseline', []), ('demos', []), ('errors', [])])
    rc = json.load(open(os.path.join(run_dir, 'robot_cfg.json'))) if os.path.exists(os.path.join(run_dir, 'robot_cfg.json')) else {}
    hand_mass = float((rc.get('right_arm') or {}).get('hand_mass_kg') or env.hand_mass)

    def one(d, instrumented):
        rel = os.path.relpath(d, run_dir)
        ep = np.load(os.path.join(d, 'episode.npz'))
        meta = json.load(open(os.path.join(d, 'meta.json')))
        capture.clear()
        t0 = time.perf_counter()
        rep = RE.replay_episode(env, d, config, rargs)
        wall = time.perf_counter() - t0
        rec = capture['rec']
        rp = rec.arrays()
        T = len(rp['stage_id'])
        entry = OrderedDict([('demo', rel), ('instrumented', instrumented),
                             ('object_authored_with_report_api', hook_state['authored_with_api']),
                             ('replay_pass', rep.get('pass')), ('replay_checks', rep.get('checks')),
                             ('object_pos_err_max_m', rep['object_pos_err_m']['max']),
                             ('joint_err_max_rad', rep['joint_err_rad']['max']),
                             ('wall_s_total', round(wall, 2)), ('wall_ms_per_control_step_execute', round(1000 * capture['wall_s'] / T, 2)),
                             ('Q3_array_equal_vs_recorded', compare_arrays(rp, ep))])
        eq = [v.get('equal') for v in entry['Q3_array_equal_vs_recorded'].values()]
        entry['Q3_all_equal'] = all(e is True for e in eq)
        print(f"[{'instr' if instrumented else 'base '}] {rel}: replay_pass={rep.get('pass')} all_equal={entry['Q3_all_equal']} "
              f"obj_err={rep['object_pos_err_m']['max'] * 1000:.3f}mm wall={wall:.1f}s "
              f"({entry['wall_ms_per_control_step_execute']} ms/step)", flush=True)
        if not instrumented or capture.get('probe_data') is None:
            return entry, None
        D = capture['probe_data']
        p = env.probe
        sid = rp['stage_id'].astype(int)
        # 기록 시점 확인: get_state(렌더 후) == 마지막 서브스텝 probe 값
        S = env.frame_skip
        chk = OrderedDict()
        tip_last = D['tn'][:, -1].reshape(T, 5, 2, 3).sum(2).astype(np.float32)
        chk['fingertip_force_equals_last_substep_tensor'] = bool(np.array_equal(tip_last, rp['fingertip_force']))
        chk['fingertip_force_last_substep_max_abs_diff'] = float(np.abs(tip_last - rp['fingertip_force']).max())
        chk['wrist_wrench_equals_last_substep'] = bool(np.array_equal(D['wj'][:, -1].astype(np.float32), rp['wrist_wrench']))
        chk['tcp_wrench_equals_last_substep'] = bool(np.array_equal(D['tj'][:, -1].astype(np.float32), rp['tcp_wrench']))
        entry['sampling_check'] = chk
        m_obj = None
        try:
            m_obj = float(env.object.get_mass())
        except Exception as e:  # noqa: BLE001
            entry['mass_error'] = str(e)
        m_meta = (meta.get('object_physics') or {}).get('mass')
        entry['object_mass'] = {'physx_get_mass': m_obj, 'meta': m_meta}
        m_obj = m_obj or m_meta
        res, agg = analyze_demo(D, sid, rp['object_pose'][:, 2].astype(np.float64), m_obj, env.timestep, S,
                                wrist_pose=rp['wrist_pose'].astype(np.float64), hand_mass=hand_mass,
                                g_on=env.gravity_cfg['right_arm'])
        entry.update(res)
        entry['filtered_view'] = {'error': p.fview_error, 'contact_data_error': p.fdata_error,
                                  'friction_data_error': p.ffric_error, 'info': getattr(p, 'fview_info', None),
                                  'filters': p.filter_paths, 'object_view_error': p.oview_error,
                                  'object_view_info': getattr(p, 'oview_info', None)}
        entry['table_contact_point_z_range_so_far'] = [float(p.table_contact_z[0]), float(p.table_contact_z[1])]
        entry['spike'] = spike_frames(p.pairs, rp, sid, hand_mass, env.gravity_cfg['right_arm'])
        entry['probe_errors'] = list(p.errors)
        if p.pair_detail:
            rows = []
            for (a0, a1, c0_, c1_), t_ in p.pair_totals.items():
                rows.append(OrderedDict([('actor0', a0), ('actor1', a1), ('collider0', c0_), ('collider1', c1_),
                                         ('substeps', t_[0]), ('points', t_[1]), ('points_nonzero_impulse', t_[2]),
                                         ('min_separation_m', round(float(t_[3]), 6)),
                                         ('mean_normal_N_per_substep', round(t_[4] / max(t_[0], 1), 4)),
                                         ('mean_friction_N_per_substep', round(t_[5] / max(t_[0], 1), 4)),
                                         ('friction_anchors', t_[6])]))
            rows.sort(key=lambda r: (r['min_separation_m']))
            entry['pair_detail'] = rows
            p.pair_totals = {}
        agg['sid'] = sid
        agg['m_obj'] = m_obj
        agg['dz'] = rp['object_pose'][:, 2].astype(np.float64) - float(rp['object_pose'][0, 2])
        if not args.no_npz:
            npz = os.path.join(RE.report_dir_for(d), f'contact_api_spike{args.tag}.npz')
            os.makedirs(os.path.dirname(npz), exist_ok=True)
            np.savez_compressed(npz, stage_id=sid, link_paths=np.array(link_paths), link_cats=np.array(LINK_CATS),
                                obj_cats=np.array(OBJ_CATS), report_sign=np.float64(agg['sign']),
                                **{k: v.astype(np.float32) for k, v in D.items()})
            entry['npz'] = os.path.relpath(npz, REPO)
        return entry, agg

    aggs = []
    base_dirs = dirs[:max(0, args.baseline)]
    for d in base_dirs:
        try:
            e, _ = one(d, False)
            report['baseline'].append(e)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            report['errors'].append(f'baseline {d}: {type(ex).__name__}: {ex}')

    # 계측 on: 물체를 ContactReportAPI 와 함께 다시 저작
    hook_state['object_api'] = not args.no_object_api
    env._authored_object_key = None
    env.probe = None if args.object_api_only else Probe(env, link_paths, disc['table_paths'],
                                                        use_report=not args.no_report, use_filtered=not args.no_filtered_view)
    if env.probe is not None:
        env.probe.pair_detail = args.pair_detail
    for d in ([] if args.baseline_only else dirs):
        try:
            e, agg = one(d, True)
            report['demos'].append(e)
            if agg is not None:
                aggs.append((os.path.relpath(d, run_dir), agg))
            write_partial = dict(report)
            RE.write_report(report_path, write_partial)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            report['errors'].append(f'instrumented {d}: {type(ex).__name__}: {ex}')

    report['paths_seen_in_contact_report'] = {k: v for k, v in sorted(env.probe.paths_seen.items())} if env.probe else {}
    summary = summarize(report, aggs)
    report['summary'] = summary
    RE.write_report(report_path, report)
    print(json.dumps(summary, indent=1, default=RE._json_default)[:6000], flush=True)
    n_ok = len(report['baseline']) if args.baseline_only else len(report['demos'])
    n_want = len(base_dirs) if args.baseline_only else len(dirs)
    ok = n_ok == n_want and not report['errors']
    print(f"SPIKE RESULT: {'PASS' if ok else 'FAIL'} demos={n_ok}/{n_want} "
          f"bit_identical instr={summary.get('Q3_instrumented_all_equal')} base={summary.get('Q3_baseline_all_equal')} "
          f"table_share={summary.get('table_share_by_stage_short')} "
          f"net_force_friction={summary.get('Q2_net_contact_force_includes_friction')} report={os.path.relpath(report_path, REPO)}")


def summarize(report, aggs):
    s = OrderedDict()
    b = report['baseline']
    di = report['demos']
    s['Q3_baseline_all_equal'] = f"{sum(e['Q3_all_equal'] for e in b)}/{len(b)}"
    s['Q3_instrumented_all_equal'] = f"{sum(e['Q3_all_equal'] for e in di)}/{len(di)}"
    s['Q3_per_key_equal_instrumented'] = {k: f"{sum(bool(e['Q3_array_equal_vs_recorded'][k].get('equal')) for e in di)}/{len(di)}"
                                          for k in Q3_KEYS}
    s['Q3_per_key_equal_baseline'] = {k: f"{sum(bool(e['Q3_array_equal_vs_recorded'][k].get('equal')) for e in b)}/{len(b)}"
                                      for k in Q3_KEYS}
    s['sampling_check_all'] = {k: f"{sum(bool(e.get('sampling_check', {}).get(k)) for e in di)}/{len(di)}"
                               for k in ('fingertip_force_equals_last_substep_tensor', 'wrist_wrench_equals_last_substep',
                                         'tcp_wrench_equals_last_substep')}
    if not aggs:
        return s
    s['report_sign_per_demo'] = [a['sign'] for _, a in aggs]
    sid = np.concatenate([a['sid'] for _, a in aggs])
    mm = np.concatenate([a['mag_mean'] for _, a in aggs])      # (N,5,C)
    ml = np.concatenate([a['mag_last'] for _, a in aggs])
    ti, oi = LINK_CATS.index('table'), LINK_CATS.index('object')
    share = OrderedDict()
    short = []
    for st, name in enumerate(STAGE_NAMES):
        m = sid == st
        if not m.any():
            continue
        e = OrderedDict()
        for label, mag in (('substep_sum', mm), ('last_substep', ml)):
            tot = mag[m].sum(0)             # (5,C)
            allc = tot.sum(0)
            e[label] = OrderedDict([('all_fingers', OrderedDict((c, round(float(allc[i] / allc.sum()), 5) if allc.sum() > 1e-9 else None)
                                                                for i, c in enumerate(LINK_CATS))),
                                    ('total_N_per_frame_all_fingers', round(float(allc.sum() / m.sum()), 3))])
            e[label]['table_share_per_finger'] = OrderedDict(
                (f, round(float(tot[i, ti] / tot[i].sum()), 5) if tot[i].sum() > 1e-9 else None) for i, f in enumerate(FINGER_NAMES))
            e[label]['table_frames_gt_0.05N_per_finger'] = OrderedDict(
                (f, int((mag[m, i, ti] > CONTACT_EPS_N).sum())) for i, f in enumerate(FINGER_NAMES))
        share[name] = e
        tsh = e['substep_sum']['all_fingers']['table']
        short.append(f"{name}:{'-' if tsh is None else f'{tsh:.3f}'}")
    s['Q1_share_all_demos'] = share
    s['table_share_by_stage_short'] = ','.join(short)

    # Q2 pooled
    tn = np.concatenate([a['q2_last'][0] for _, a in aggs]).reshape(-1, 3)
    xn = np.concatenate([a['q2_last'][1] for _, a in aggs]).reshape(-1, 3)
    xnf = np.concatenate([a['q2_last'][2] for _, a in aggs]).reshape(-1, 3)
    xf = np.concatenate([a['q2_last'][3] for _, a in aggs]).reshape(-1, 3)
    m = vnorm(tn) > TIP_MIN_N
    en = vnorm(tn - xn)[m] / vnorm(tn)[m]
    enf = vnorm(tn - xnf)[m] / vnorm(tn)[m]
    fr = vnorm(xf)[m] / np.maximum(vnorm(xn)[m], 1e-9)
    s['Q2_pooled_last_substep'] = OrderedDict([('samples', int(m.sum())), ('rel_err_normal_only', stats(en)),
                                               ('rel_err_normal_plus_friction', stats(enf)),
                                               ('friction_over_normal', stats(fr))])
    verdict = 'inconclusive'
    q2o = [a['q2o'] for _, a in aggs if 'q2o' in a]
    if q2o:
        otn = np.concatenate([x[0] for x in q2o])
        on_ = np.concatenate([x[1] for x in q2o])
        of_ = np.concatenate([x[2] for x in q2o])
        mk = (vnorm(otn) > 0.2) & (vnorm(of_) > 1.0)
        e_n, e_nf = vnorm(otn - on_)[mk], vnorm(otn - on_ - of_)[mk]
        s['Q2_object_sensor_pooled(reported friction>1N)'] = OrderedDict([
            ('samples', int(mk.sum())), ('reported_friction_N', stats(vnorm(of_)[mk], 4)),
            ('abs_err_net_vs_normal_only_N', stats(e_n, 6)), ('abs_err_net_vs_normal_plus_friction_N', stats(e_nf, 6))])
        if mk.sum() >= 10:
            if np.percentile(e_n, 95) < 1e-2 and np.median(e_nf) > 0.5:
                verdict = 'no'
            elif np.percentile(e_nf, 95) < 1e-2 and np.median(e_n) > 0.5:
                verdict = 'yes'
    s['Q2_net_contact_force_includes_friction'] = verdict
    q2c = [e.get('Q2_wrist_derived_hand_force') for e in report['demos'] if e.get('Q2_wrist_derived_hand_force')]
    if q2c:
        s['Q2_wrist_derived_per_demo'] = [
            {'demo': e['demo'], 'held_frames': e['Q2_wrist_derived_hand_force']['held_frames'],
             'missing_in_report_N_median': e['Q2_wrist_derived_hand_force']['missing_in_report_|h_wrist - h_report(n+f)|_N'].get('median'),
             'report_hand_normal_N_median': e['Q2_wrist_derived_hand_force']['report_hand_to_object_normal_N'].get('median'),
             'report_hand_friction_N_median': e['Q2_wrist_derived_hand_force']['report_hand_to_object_friction_N'].get('median'),
             'balance_resid_report_over_mg_median': e['Q2_wrist_derived_hand_force']['object_balance_resid_with_report_hand_force_over_mg'].get('median'),
             'balance_resid_wrist_over_mg_median': e['Q2_wrist_derived_hand_force']['object_balance_resid_with_wrist_derived_hand_force_over_mg'].get('median'),
             'on_table_resid_report_N_median': e['Q2_wrist_derived_hand_force']['on_table_resid_with_report_hand_force_N'].get('median'),
             'on_table_resid_wrist_N_median': e['Q2_wrist_derived_hand_force']['on_table_resid_with_wrist_derived_hand_force_N'].get('median'),
             'missing_vs_normals_cos_median': (e['Q2_wrist_derived_hand_force'].get('missing_vs_finger_normals_|cos|_weighted') or {}).get('median')}
            for e in report['demos'] if e.get('Q2_wrist_derived_hand_force')]
    bal = [e.get('Q2_object_balance') for e in report['demos'] if e.get('Q2_object_balance')]
    if bal:
        s['Q2_object_balance_held_substeps'] = [
            {'demo': e['demo'], 'n': e['Q2_object_balance']['held_lifted_substeps']['n'],
             'resid_normal_only_over_mg_median': e['Q2_object_balance']['held_lifted_substeps']['resid_normal_only_over_mg'].get('median'),
             'resid_normal_plus_friction_over_mg_median': e['Q2_object_balance']['held_lifted_substeps']['resid_normal_plus_friction_over_mg'].get('median')}
            for e in report['demos'] if e.get('Q2_object_balance')]

    # Q4 pooled
    q4 = OrderedDict()
    cw = [np.concatenate([a['q4'][0][k] for _, a in aggs]) for k in range(3)]
    ct = [np.concatenate([a['q4'][1][k] for _, a in aggs]) for k in range(3)]
    cf = [[np.concatenate([a['q4'][2][i][k] for _, a in aggs]) for k in range(3)] for i in range(5)]
    for st, name in enumerate(STAGE_NAMES):
        m = sid == st
        if not m.any():
            continue
        e = OrderedDict([('wrist_cv', stats(cw[0][m])), ('wrist_last_vs_mean', stats(cw[1][m])),
                         ('tcp_cv', stats(ct[0][m])), ('tcp_last_vs_mean', stats(ct[1][m]))])
        allcv = np.concatenate([cf[i][0][m] for i in range(5)])
        alllast = np.concatenate([cf[i][1][m] for i in range(5)])
        e['fingers_cv(|F|>0.5N)'] = stats(allcv)
        e['fingers_last_vs_mean(|F|>0.5N)'] = stats(alllast)
        e['per_finger_cv_median'] = OrderedDict((f, stats(cf[i][0][m]).get('median')) for i, f in enumerate(FINGER_NAMES))
        q4[name] = e
    s['Q4_pooled'] = q4
    ms = np.concatenate([a['ms'] for _, a in aggs])
    s['Q5_ms_per_control_step'] = OrderedDict([('tensor_reads', stats(ms[:, 0], 3)), ('full_report_parse', stats(ms[:, 1], 3)),
                                               ('filtered_view', stats(ms[:, 2], 3))])
    if report['baseline'] and report['demos']:
        s['Q5_execute_wall_ms_per_step'] = {'baseline': stats([e['wall_ms_per_control_step_execute'] for e in report['baseline']], 2),
                                            'instrumented': stats([e['wall_ms_per_control_step_execute'] for e in report['demos']], 2)}
    # Q6 pooled
    q6 = OrderedDict()
    Fo = np.concatenate([a['Fo'] for _, a in aggs])
    dz = np.concatenate([a['dz'] for _, a in aggs])
    mo = np.concatenate([np.full(len(a['sid']), a['m_obj'] or np.nan) for _, a in aggs])
    for st in (1, 2, 3, 4, 5):
        m = sid == st
        if not m.any():
            continue
        e = OrderedDict((f, stats(mm[m, i, oi], 3)) for i, f in enumerate(FINGER_NAMES))
        on_tab = m & (dz < ON_TABLE_M)
        e['table_on_object_Fz_minus_mg_N(on table)'] = stats((Fo[on_tab, OBJ_CATS.index('table'), 2] - mo[on_tab] * G), 3)
        e['distal_on_object_Fz_N'] = stats(Fo[m, OBJ_CATS.index('distal'), 2], 3)
        e['hand_other_on_object_N'] = stats(vnorm(Fo[m, OBJ_CATS.index('hand_other')]), 3)
        e['distal_on_object_N'] = stats(vnorm(Fo[m, OBJ_CATS.index('distal')]), 3)
        q6[STAGE_NAMES[st]] = e
    s['Q6_pooled_finger_object_N_substep_mean'] = q6
    return s


if __name__ == '__main__':
    main()

"""손끝 힘 + 촉각 채널 한눈에 보기 — 데모 하나당 PNG 한 장 (numpy + matplotlib, Isaac 불필요).

  /usr/bin/python3 -m tools.plot_fingertip_tactile datasets/raw/<run>[/<obj>/epNN/gKK ...] [--out-dir DIR] [--frame N]
  판정 라인: 'PLOT RESULT: PASS k/n'. 출력은 데이터셋이 아니라 작업 폴더 meta/<obj>/epNN/gKK/fingertip_tactile.png
  (replay_episode 와 같은 규칙, --out-dir 로 바꿀 수 있다).

그림: 손가락(행) × [왼쪽: |fingertip_force| 와 link2 로컬 성분 시계열 + 스테이지 밴드 + 선택 프레임 커서,
오른쪽: 선택 프레임의 12×10 taxel 법선력 히트맵(둘레 × 축) + CoP 최근접 taxel 표시]. 선택 프레임 기본 = 손끝 힘 합이 최대인 프레임.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaacexec.episode import STAGE_NAMES  # noqa: E402
from isaacexec.tactile_model import ST_CONTACT, ST_COP_MISMATCH, ST_GEOMETRY, TAXEL_GRID, TaxelLayout  # noqa: E402
from tools.replay_episode import find_episode_dirs, find_run_dir, report_dir_for  # noqa: E402


def plot_demo(gdir, out_path, frame=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ep = np.load(os.path.join(gdir, 'episode.npz'))
    if 'tactile_force' not in ep.files:
        return False, 'no tactile_force'
    names = [str(s) for s in ep['finger_names']]
    F = ep['fingertip_force'].astype(np.float64)
    fn = np.linalg.norm(F, axis=-1)
    tac = ep['tactile_force'].astype(np.float64)
    st = ep['tactile_status'].astype(int)
    cop = ep['fingertip_cop'].astype(np.float64)
    sid = ep['stage_id'].astype(int)
    t = ep['timestamp'].astype(np.float64)
    N, nf = fn.shape
    if frame is None:
        frame = int(fn.sum(axis=1).argmax())
    frame = max(0, min(N - 1, int(frame)))
    layout = None
    run_dir = find_run_dir(gdir)
    if run_dir:
        cands = [os.path.join(run_dir, 'assets', 'tactile', 'taxels_right.npz')]
        for c in cands:
            if os.path.exists(c):
                layout = TaxelLayout.load(c, names)
    meta = json.load(open(os.path.join(gdir, 'meta.json'))) if os.path.exists(os.path.join(gdir, 'meta.json')) else {}

    fig, axes = plt.subplots(nf, 2, figsize=(14, 2.6 * nf), gridspec_kw={'width_ratios': [3, 1.2]})
    bounds = np.flatnonzero(np.diff(sid) != 0) + 1
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    vmax = max(float(tac[frame, :, :, 0].max()), 1e-3)
    for j in range(nf):
        ax = axes[j, 0]
        for s0, s1 in zip(np.r_[0, bounds], np.r_[bounds, N]):
            ax.axvspan(t[s0], t[min(s1, N - 1)], color=colors[sid[s0] % 10], alpha=0.08)
        ax.plot(t, fn[:, j], 'k', lw=1.6, label='|F|')
        for k, lab in enumerate('xyz'):
            ax.plot(t, F[:, j, k], lw=0.8, alpha=0.8, label=f'F{lab} (link2)')
        mism = (st[:, j] & ST_COP_MISMATCH) > 0
        if mism.any():
            ax.plot(t[mism], fn[mism, j], 'r.', ms=3, label='cop_mismatch')
        ax.axvline(t[frame], color='m', lw=1, ls='--')
        ax.set_ylabel(f'{names[j]}\nN')
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(loc='upper left', fontsize=7, ncol=5)
            ax.set_title(f"{os.path.relpath(gdir, REPO)}  |  {meta.get('language', {}).get('task', '')}", fontsize=9)
        if j == nf - 1:
            ax.set_xlabel('t [s]   (bands: ' + ' '.join(f'{i}={n}' for i, n in enumerate(STAGE_NAMES)) + ')')
        # 히트맵
        ax = axes[j, 1]
        grid = tac[frame, j, :, 0].reshape(TAXEL_GRID)        # (circ, axial) 법선력
        im = ax.imshow(grid, cmap='inferno', vmin=0, vmax=vmax, aspect='auto', origin='lower')
        flags = []
        if st[frame, j] & ST_CONTACT:
            flags.append('contact')
        if st[frame, j] & ST_GEOMETRY:
            flags.append('geom')
        if st[frame, j] & ST_COP_MISMATCH:
            flags.append('MISMATCH')
        ax.set_title(f'frame {frame} |F|={fn[frame, j]:.1f} N  {" ".join(flags)}', fontsize=8)
        if layout is not None and np.isfinite(cop[frame, j]).all():
            i = int(np.linalg.norm(layout.pos[j] - cop[frame, j], axis=1).argmin())
            ci, ai = divmod(i, TAXEL_GRID[1])
            ax.plot(ai, ci, 'c+', ms=12, mew=2)
        ax.set_xlabel('axial (tip →)', fontsize=7)
        ax.set_ylabel('circ', fontsize=7)
        ax.tick_params(labelsize=6)
    fig.tight_layout(rect=(0, 0, 0.955, 1))
    cax = fig.add_axes([0.965, 0.25, 0.01, 0.5])
    fig.colorbar(im, cax=cax, label='taxel normal force [N]')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return True, out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out-dir', default=None, help='없으면 작업 폴더 meta/<obj>/epNN/gKK/')
    ap.add_argument('--frame', type=int, default=None)
    args = ap.parse_args()
    dirs = find_episode_dirs(args.paths)
    ok = 0
    for d in dirs:
        out_dir = report_dir_for(d, args.out_dir)
        try:
            good, info = plot_demo(d, os.path.join(out_dir, 'fingertip_tactile.png'), args.frame)
        except Exception as e:  # 한 데모 실패가 전체를 막지 않게
            good, info = False, f'{type(e).__name__}: {e}'
        ok += int(good)
        print(f'[{"ok" if good else "skip"}] {os.path.relpath(d, REPO)} -> {info}')
    print(f'PLOT RESULT: {"PASS" if ok == len(dirs) and dirs else "FAIL"} {ok}/{len(dirs)}')


if __name__ == '__main__':
    main()

"""2분 시연용 탐색 애니메이션 (2026-12-10). 최종 방법 UniPath3D를 A*, 가중 A*와 같은 문제에서 나란히 보여 준다.

방법은 고정 평가(eval_locked_1210.py)와 같다:
  K = K_c · K_s^0.25 (K_c 면 연결 거친 격자, K_s 최종 학생 모델), h = 1.5 · M · K^0.8 (pow0.80_x1.5)
문제: 고정 평가·검증에 쓰지 않은 새 시드(13_100_000+)로 맵을 만들고, 선행 연구 난이도 필터(warframe3d_ref.draw)를
      통과한 문제를 종류마다 CAND개 뽑는다. 그중 UniPath3D 탐색량 비율이 고정 평가 평균에 가장 가까운 문제를 고른다
      (가장 잘된 사례를 고르지 않기 위함).
프레임: 세 패널이 같은 확장 횟수 k를 보여 준다. k는 로그 간격으로 늘려서 일찍 끝나는 UniPath3D도 보이게 한다.

  python 3d_exp/demo_final_1210.py [building maze3d ...]
"""
import argparse
import heapq
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import maps3d_v3 as V3  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from exp_coarse_face_1204 import face_coarse  # noqa: E402
from maps3d import bfs_dist, largest_component  # noqa: E402
from train3d_v3 import astar_h, make_input, manhattan_field  # noqa: E402
from viz_search_gif import wall_surface  # noqa: E402

for f in ('malgun.ttf', 'NanumGothic.ttf'):
    p = os.path.join(os.environ.get('WINDIR', 'C:/Windows'), 'Fonts', f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False
if plt.rcParams['font.family'] == ['sans-serif']:
    installed = set(font_manager.get_font_names())
    for family in ('Noto Sans CJK KR', 'NanumGothic', 'Apple SD Gothic Neo'):
        if family in installed:
            plt.rcParams['font.family'] = family
            break

N = 64
STUDENT = 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth'
RULE = 'pow0.80_x1.5'
SEED0, CAND = 13_100_000, 12
KO = {'building': '다층 건물', 'cave': '지하 동굴', 'maze3d': '3D 미로', 'terrain': '산악 지형'}
KIND_IDX = {'building': 0, 'cave': 1, 'maze3d': 2, 'terrain': 3}
OUT = os.path.join(HERE, 'viz', 'demo')
BLUE, PATH, WALL, DONE = '#2a78d6', '#eb6834', '#9a9890', '#b3471c'
FRAMES, HOLD, FPS = 60, 30, 15


def astar_order(b, start, goal, h):
    """train3d_v3.astar_h와 같은 규칙(같은 동점 처리). 확장 순서, 경로, 비용을 돌려준다."""
    gbest = {start: 0}; parent = {}; heap = [(float(h[start]), 0, start)]; closed = []
    while heap:
        _, neg, c = heapq.heappop(heap); g = -neg
        if g > gbest[c]:
            continue
        closed.append(c)
        if c == goal:
            break
        x, y, z = c
        for j in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            if not (0 <= j[0] < N and 0 <= j[1] < N and 0 <= j[2] < N) or b[j]:
                continue
            gj = g + 1
            if gj < gbest.get(j, 1 << 30):
                gbest[j] = gj; parent[j] = c; heapq.heappush(heap, (gj + float(h[j]), -gj, j))
    path, v = [goal], goal
    while v in parent:
        v = parent[v]; path.append(v)
    return np.array(closed), np.array(path[::-1]), gbest.get(goal, -1)


def student_correction(model, b, go):
    device = next(model.parameters()).device
    with torch.no_grad():
        inputs = torch.from_numpy(make_input(b, go, N))[None].to(device)
        cf = model(inputs).float()[0].cpu().numpy()
    return np.maximum(1.0, 1.0 / np.maximum(cf, 1e-3)).astype(np.float16).astype(np.float32)


def mixed_heuristic(manhattan, coarse, student):
    k = (coarse * np.power(student, np.float32(0.25))).astype(np.float32)
    return apply_rule(RULE, manhattan, k)


def heuristics(model, b, go):
    M = manhattan_field(go, N)
    kc, visited = face_coarse(b, go)
    ks = student_correction(model, b, go)
    return [('A* (맨해튼 거리)', M), ('가중 A* (1.5배)', np.float32(1.5) * M), ('UniPath3D', mixed_heuristic(M, kc, ks))], visited


def pick(model, kind, target):
    """새 시드 맵에서 문제 CAND개를 뽑고 UniPath3D 비율이 target(고정 평가 평균)에 가장 가까운 문제를 고른다."""
    cands, mi = [], 0
    while len(cands) < CAND:
        seed = SEED0 + 100_000 * KIND_IDX[kind] + mi; mi += 1
        b, _ = V3.generate(kind, N, seed=seed, split='test')
        cells = np.argwhere(largest_component(b))
        rng = np.random.default_rng(seed)
        for _ in range(200):
            st, go, opt, man, ok = R.draw(b, cells, rng)
            if ok:
                break
        if not ok:
            continue
        hs, _ = heuristics(model, b, go)
        a = astar_h(b, st, go, hs[0][1])[0]
        u = astar_h(b, st, go, hs[2][1])[0]
        cands.append((abs(u / a - target), seed, b, st, go, u / a))
        print(f'  {kind} seed {seed}: UniPath3D {100 * u / a:.1f}%', flush=True)
    return min(cands, key=lambda c: c[0])


def run(model, kind, target):
    _, seed, b, st, go, _ = pick(model, kind, target)
    hs, visited = heuristics(model, b, go)
    runs = []
    for name, h in hs:
        closed, path, cost = astar_order(b, st, go, h)
        e_ref, c_ref = astar_h(b, st, go, h)
        assert (e_ref, c_ref) == (len(closed), cost), (name, e_ref, len(closed))
        runs.append(dict(name=name, closed=closed, path=path, cost=cost))
    return dict(kind=kind, seed=seed, b=b, st=st, go=go, opt=int(bfs_dist(b, go)[st]), visited=visited, runs=runs)


def draw(axes, Q, k, surf, azim):
    base = len(Q['runs'][0]['closed'])
    for ax, r in zip(axes, Q['runs']):
        ax.cla()
        n = len(r['closed']); m = min(k, n); fin = k >= n
        ax.scatter(surf[:, 0], surf[:, 1], surf[:, 2], s=1.5, c=WALL, alpha=0.2, depthshade=False)
        if m:
            c = r['closed'][:m]
            ax.scatter(c[:, 0], c[:, 1], c[:, 2], s=2, c=BLUE, alpha=0.16 if m < 15000 else 0.06, depthshade=False)
        if fin:
            p = r['path']; ax.plot(p[:, 0], p[:, 1], p[:, 2], color=PATH, lw=3)
        ax.scatter(*Q['st'], s=300, c='#2ca02c', edgecolors='white', linewidths=1.5, depthshade=False)
        ax.scatter(*Q['go'], s=600, c='#d62728', marker='*', edgecolors='white', linewidths=1.5, depthshade=False)
        for setlim, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), *Q['box']):
            setlim(lo, hi)
        ax.set_box_aspect(Q['box'][1] - Q['box'][0])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=24, azim=azim)
        tail = f'도착 · A*의 {100 * n / base:.1f}%\n경로 길이 {r["cost"]} (최단 {Q["opt"]})' if fin else '탐색 중\n '
        ax.set_title(f'{r["name"]}\n확장 노드 {m:,}개\n{tail}', fontsize=15, color=DONE if fin else '#1e2836')


def animate(Q):
    allc = np.concatenate([r['closed'] for r in Q['runs']])
    lo = np.maximum(allc.min(0) - 4, 0); hi = np.minimum(allc.max(0) + 5, N)
    Q['box'] = (lo, hi)
    surf = wall_surface(Q['b'][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
    fig = plt.figure(figsize=(16, 6.2), dpi=80)
    axes = [fig.add_subplot(1, 3, i + 1, projection='3d') for i in range(3)]
    fig.subplots_adjust(left=0, right=1, bottom=-0.05, top=0.74, wspace=0)
    fig.suptitle(f'{KO[Q["kind"]]} · 처음 보는 맵 · 초록 = 출발, 빨간 별 = 목표, 파랑 = 확장 노드, 주황 = 찾은 경로',
                 fontsize=15, y=0.985)
    kmax = max(len(r['closed']) for r in Q['runs'])        # 가장 늦게 끝나는 탐색까지 (가중 A*가 A*보다 많을 수 있음)
    ks = sorted(set(int(v) for v in np.geomspace(30, kmax, FRAMES))) + [kmax] * HOLD
    tag = Q['kind']
    tmp = os.path.join(OUT, f'_{tag}_frames'); os.makedirs(tmp, exist_ok=True)
    frames = []
    for i, k in enumerate(ks):
        draw(axes, Q, k, surf, azim=-60 + 40 * i / len(ks))
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        im.save(os.path.join(tmp, f'{i:04d}.png')); frames.append(im)
    plt.close(fig)
    frames[-1].save(os.path.join(OUT, f'{tag}_last.png'))
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    n_anim = len(ks) - HOLD
    # 첫 프레임 = 최종 결과(PDF로 내보내면 첫 프레임만 보임), 이어서 1.5초 멈춘 뒤 애니메이션
    pal = [pal[-1]] + pal
    pal[0].save(os.path.join(OUT, f'{tag}.gif'), save_all=True, append_images=pal[1:],
                duration=[1500] + [120] * n_anim + [200] * HOLD, loop=0, optimize=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(tmp, '%04d.png'),
                    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p', '-c:v', 'libx264',
                    os.path.join(OUT, f'{tag}.mp4')], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


def main(kinds, device, summary_only):
    import val_eval as VE

    os.makedirs(OUT, exist_ok=True)
    results = os.path.join(HERE, '..', 'results', 'results_locked_1210.json')
    with open(results, encoding='utf-8') as f:
        locked = json.load(f)['main_set']
    model = VE.load(os.path.join(HERE, STUDENT), device)
    out = []
    for kind in kinds:
        Q = run(model, kind, locked[kind]['methods']['face_mix']['exp_mean'])
        a = len(Q['runs'][0]['closed'])
        row = dict(kind=kind, seed=Q['seed'], start=Q['st'], goal=Q['go'], opt=Q['opt'], face_bfs_visited=int(Q['visited']),
                   runs=[dict(name=r['name'], exp=len(r['closed']), ratio=len(r['closed']) / a, cost=int(r['cost']))
                         for r in Q['runs']])
        print(json.dumps(row, ensure_ascii=False), flush=True)
        out.append(row)
        if not summary_only:
            animate(Q)
    with open(os.path.join(OUT, 'demo.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='UniPath3D 탐색 수치 및 시연 영상 재현')
    parser.add_argument('kinds', nargs='*', metavar='MAP')
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--summary-only', action='store_true', help='영상 없이 demo.json만 생성')
    args = parser.parse_args()
    unknown = set(args.kinds) - KIND_IDX.keys()
    if unknown:
        parser.error(f"지원하는 맵 유형은 {', '.join(KIND_IDX)}입니다.")
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('이 PyTorch 환경에서는 CUDA를 사용할 수 없습니다.')
    main(args.kinds or ['building', 'maze3d'], device, args.summary_only)

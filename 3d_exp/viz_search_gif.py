"""10주차 발표용: 학습 모델로 실제 3D 길찾기를 하는 과정을 GIF로 저장한다 (2026-11-06).

모델: ft3d_v4_beta_fig_48k.pth (UPath식 랜덤 맵으로만 학습. 건물·동굴·3D 미로·지형 4종 모두 처음 보는 종류)
비교: A*(맨해튼) / WA*(맨해튼) w=1.5 / 학습 A* x1.5 (h = 1.5 * max(맨해튼, 맨해튼/cf))
      학습 A*에 1.5배를 곱하므로, 같은 배율의 WA*가 공정한 기준선이다.
쿼리: results_v5_beta_fig_48k.json의 평가 쿼리(종류당 100맵 x 5쿼리) 중 난이도(최적 비용/맨해튼) 1.2 이상에서
      학습 A* x1.5의 A* 대비 탐색 비율이 중앙값인 쿼리 (+ 건물은 90번째 백분위 실패 사례).
      번호 i는 맵 i//5의 쿼리 i%5 이다 (train3d_v4.evaluate와 같은 순서).

실행 (3d_exp 폴더, torch가 있는 파이썬):
  c:\\python312\\python.exe viz_search_gif.py            -> viz/week10/*.gif, *.png
  c:\\python312\\python.exe viz_search_gif.py cave       -> 동굴만
"""
import json, os, sys, heapq, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import maps3d_v3 as V3                                          # noqa: E402
from maps3d import bfs_dist, make_queries                      # noqa: E402
from train3d_v3 import manhattan_field, make_input, astar_h    # noqa: E402

for f in ('malgun.ttf', 'NanumGothic.ttf'):
    p = os.path.join(os.environ.get('WINDIR', 'C:/Windows'), 'Fonts', f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False

N = 64
MODEL = os.environ.get('MODEL', 'ft3d_v4_beta_fig_48k.pth')              # 11주차: MODEL=ft3d_v5_beta_layer_cons0.1.pth
RESULTS = os.environ.get('RESULTS', 'results_v5_beta_fig_48k.json')
KIND_ORDER = ['building', 'cave', 'maze3d', 'terrain']          # train3d_v4.STRUCT_KINDS 순서 (평가 시드에 쓰임)
KO = {'building': '다층 건물', 'cave': '지하 동굴', 'maze3d': '3D 미로', 'terrain': '산악 지형'}
OUT = os.path.join(HERE, 'viz', os.environ.get('WEEK', 'week10'))
FRAMES, HOLD = 44, 14
SPIN = os.environ.get('SPIN', '1') != '0'                      # 1 = 프레임마다 시점을 돌림 (10주차 GIF)
W = 1.5                                                         # 가중 A*와 UniPath3D가 함께 쓰는 휴리스틱 가중치
BLUE, PATH, WALL = '#2a78d6', '#eb6834', '#9a9890'


def pick_queries(res):
    """종류별 (이름, 쿼리 번호, 설명). 난이도 1.2 이상 쿼리에서 학습 A* 비율의 중앙값(과 건물 실패 사례)."""
    out = []
    for kind in KIND_ORDER:
        R = res['raw'][kind]
        d = np.array(R['_difficulty']); lr = np.array(R['학습 A* x1.5']['exp'])
        idx = np.where(d >= 1.2)[0]
        pick = lambda p: int(idx[np.argmin(np.abs(lr[idx] - np.percentile(lr[idx], p)))])
        out.append((kind, pick(50), 'median'))
        if kind == 'building':
            out.append((kind, pick(90), 'p90'))
    return out


def astar_order(b, start, goal, h):
    """train3d_v3.astar_h와 같은 규칙. 확장 순서대로 칸 목록과 경로, 비용을 돌려준다."""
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


def load_model():
    import torch
    import train3d_trans as T
    T.TARGET = 'cf'; T.SIZE_FOR_MODEL = N
    m = T.make_model('trans')
    m.load_state_dict(torch.load(os.path.join(HERE, MODEL), map_location='cpu'))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = m.to(dev).eval()
    with torch.no_grad():                                       # 첫 호출(cuDNN 초기화)은 시간에서 뺀다
        m(torch.zeros(1, 3, N, N, N, device=dev))
    return m, dev


def predict_cf(model, dev, blocked, goal):
    """신경망 1회 추론으로 모든 복셀의 cf를 예측한다. 반환: (cf 배열, 추론 시간 s)."""
    import torch
    x = torch.from_numpy(make_input(blocked, goal, N))[None].to(dev)   # 입력 (1, 3, 64, 64, 64)
    if dev == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        cf = model(x)[0].float().cpu().numpy()
    return cf, time.perf_counter() - t


def wall_surface(b, k=5000, seed=0):
    """빈 칸과 맞닿은 벽 칸만 골라 k개 표본. 벽 전체를 그리면 탐색이 가려져서 윤곽만 흐리게 보인다."""
    free = ~b
    nb = np.zeros_like(b)
    for ax in range(3):
        for s in (1, -1):
            nb |= np.roll(free, s, axis=ax)
    surf = np.argwhere(b & nb)
    if len(surf) > k:
        surf = surf[np.random.default_rng(seed).choice(len(surf), k, replace=False)]
    return surf


def run_query(model, dev, kind, qi):
    ki = KIND_ORDER.index(kind); mi, q = divmod(qi, 5)
    blocked, _ = V3.generate(kind, N, seed=990_000 + 10_000 * ki + mi, split='test')
    start, goal = make_queries(blocked, 5, seed=mi)[q]
    start, goal = tuple(int(v) for v in start), tuple(int(v) for v in goal)
    man = manhattan_field(goal, N)                                 # |dx| + |dy| + |dz|
    cf, infer_s = predict_cf(model, dev, blocked, goal)
    h_theta = np.maximum(man, man / np.maximum(cf, 1e-3))          # max(h_man, h_man / cf)
    d = bfs_dist(blocked, goal)
    runs = []
    for name, h in (('A* (맨해튼 거리)', man),
                    ('가중 A* (w = 1.5)', W * man),
                    ('UniPath3D', W * h_theta)):
        t = time.perf_counter()
        closed, path, cost = astar_order(blocked, start, goal, h)  # 같은 A* 함수에 휴리스틱 배열만 바꿔 넣음
        runs.append(dict(name=name, closed=closed, path=path, cost=cost, ms=1000 * (time.perf_counter() - t)))
        e_ref, c_ref = astar_h(blocked, start, goal, h)            # 평가 코드와 같은 수가 나오는지 확인
        assert (e_ref, c_ref) == (len(closed), cost), (name, e_ref, len(closed))
    runs[2]['ms'] += 1000 * infer_s
    return dict(kind=kind, qi=qi, b=blocked, st=start, go=goal, man=man, cf=cf, hl=h_theta, d=d, runs=runs,
                opt=int(d[start]), infer_ms=1000 * infer_s)


def draw_frame(fig, axes, Q, k, surf, azim, done_all, fs=13):
    base = len(Q['runs'][0]['closed'])
    for ax, r in zip(axes, Q['runs']):
        ax.cla()
        n = len(r['closed']); m_ = min(k, n)
        ax.scatter(surf[:, 0], surf[:, 1], surf[:, 2], s=1.5, c=WALL, alpha=0.22, depthshade=False)
        if m_:
            c = r['closed'][:m_]
            ax.scatter(c[:, 0], c[:, 1], c[:, 2], s=2, c=BLUE, alpha=0.18 if base < 15000 else 0.05, depthshade=False)
        finished = k >= n
        if finished:
            p = r['path']
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=PATH, lw=3)
        ax.scatter(*Q['st'], s=320, c='#2ca02c', edgecolors='white', linewidths=1.5, zorder=5, depthshade=False)
        ax.scatter(*Q['go'], s=650, c='#d62728', marker='*', edgecolors='white', linewidths=1.5, zorder=5, depthshade=False)
        for setlim, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), Q['box'][0], Q['box'][1]):
            setlim(lo, hi)
        ax.set_box_aspect(Q['box'][1] - Q['box'][0])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=24, azim=azim)
        state = f'경로 비용 {r["cost"]} (최적 {Q["opt"]})' if finished else '탐색 중'
        pct = f' (A*의 {100 * m_ / base:.0f}%)' if finished else ''      # 비율은 A*의 최종 확장 수 기준이라 끝난 탐색에만
        ax.set_title(f'{r["name"]}\n확장 노드 {m_:,}개{pct}\n{state}', fontsize=fs,
                     color='#1e2836' if not finished else '#b3471c')


def prep_view(Q):
    """세 탐색이 확장한 노드를 모두 담는 상자로 확대하고, 그 안의 벽 표면 표본을 돌려준다."""
    allc = np.concatenate([r['closed'] for r in Q['runs']])
    lo = np.maximum(allc.min(0) - 4, 0); hi = np.minimum(allc.max(0) + 5, N)
    Q['box'] = (lo, hi)
    return wall_surface(Q['b'][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo


def make_strip(Q, tag):
    """PDF용 정지 그림. 위 줄 = 가장 먼저 도착한 탐색이 끝난 확장 횟수에서 세 탐색, 아래 줄 = 모두 도착한 뒤."""
    surf = prep_view(Q)
    k1 = min(len(r['closed']) for r in Q['runs']); kmax = max(len(r['closed']) for r in Q['runs'])
    fig = plt.figure(figsize=(12, 10.4), dpi=110)
    rows = [[fig.add_subplot(2, 3, 3 * i + j + 1, projection='3d') for j in range(3)] for i in range(2)]
    fig.subplots_adjust(left=0.05, right=0.99, bottom=-0.01, top=0.88, wspace=0.08, hspace=0.42)
    draw_frame(fig, rows[0], Q, k1, surf, azim=-50, done_all=False, fs=18)
    draw_frame(fig, rows[1], Q, kmax, surf, azim=-50, done_all=True, fs=18)
    for ax, lab in ((rows[0][0], f'(가) 첫 도착 시점 (확장 {k1:,}회)'), (rows[1][0], '(나) 모두 도착한 뒤')):
        ax.text2D(-0.04, 0.5, lab, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=17)
    path = os.path.join(OUT, f'{tag}_strip.png')
    fig.savefig(path); plt.close(fig)
    return path


def make_gif(Q, tag):
    surf = prep_view(Q)
    fig = plt.figure(figsize=(16, 5.5), dpi=72)
    axes = [fig.add_subplot(1, 3, i + 1, projection='3d') for i in range(3)]
    fig.subplots_adjust(left=0, right=1, bottom=-0.06, top=0.80, wspace=0)
    fig.suptitle(f'{KO[Q["kind"]]} (학습에 없던 종류)   ·   초록 = 출발점, 빨간 별 = 목표점, 파랑 = 확장 노드, 주황 = 찾은 경로',
                 fontsize=14, y=0.98)
    kmax = max(len(r['closed']) for r in Q['runs'])
    ks = [int(np.ceil(kmax * (i / FRAMES) ** 1.0)) for i in range(1, FRAMES + 1)] + [kmax] * HOLD
    frames = []
    for i, k in enumerate(ks):
        azim = -60 + 50 * i / len(ks) if SPIN else -50          # SPIN=0: 카메라 고정 (11주차 발표)
        draw_frame(fig, axes, Q, k, surf, azim=azim, done_all=(k == kmax))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    path = os.path.join(OUT, f'{tag}.gif')
    # 첫 프레임 = 최종 결과: PDF로 내보내거나 슬라이드쇼 밖에서 보면 GIF의 첫 프레임만 보이기 때문
    pal = [pal[-1]] + pal
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=[1500] + [110] * FRAMES + [160] * HOLD,
                loop=0, optimize=True)
    frames[-1].save(os.path.join(OUT, f'{tag}_last.png'))
    return path


def slice_figure(Q, tag):
    """출발점 높이(z)의 수평 단면: 벽, 정답 거리 h*, 모델 h, 차이(모델 - 정답). 학습 A*가 확장한 노드를 점으로 겹친다."""
    z = Q['st'][2]
    b, d, hl = Q['b'][:, :, z], Q['d'][:, :, z].astype(float), Q['hl'][:, :, z]
    free = (~b) & (d >= 0)
    hs = np.where(free, d, np.nan); hm = np.where(free, hl, np.nan)
    diff = hm - hs
    vmax = np.nanpercentile(hs, 99)
    cl = Q['runs'][2]['closed']; cl = cl[cl[:, 2] == z]
    ca = Q['runs'][0]['closed']; ca = ca[ca[:, 2] == z]
    fig, axs = plt.subplots(1, 4, figsize=(18, 5.0), dpi=90)
    lim = np.nanpercentile(np.abs(diff), 98) or 1
    panels = [(np.where(b, 1.0, 0.0), 'gray_r', None, None, '장애물 (검정), 수평 단면 z = %d' % z),
              (hs, 'viridis', 0, vmax, '실제 남은 비용 h*(n) (BFS)'),
              (hm, 'viridis', 0, vmax, '모델 예측값 h_θ(n)'),
              (diff, 'RdBu_r', -lim, lim, '오차 h_θ(n) - h*(n) (빨강 = 과대추정)')]
    for ax, (img, cmap, lo, hi, title) in zip(axs, panels):
        im = ax.imshow(img.T, origin='lower', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_title(title, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
        if '오차' in title:
            ax.imshow(np.where(b, 1.0, np.nan).T, origin='lower', cmap='gray_r', vmin=0, vmax=1.2, interpolation='nearest')
        if lo is not None:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.scatter(Q['st'][0], Q['st'][1], s=60, c='#2ca02c', edgecolors='white')
        if Q['go'][2] == z:
            ax.scatter(Q['go'][0], Q['go'][1], s=120, c='#d62728', marker='*', edgecolors='white')
    axs[3].scatter(ca[:, 0], ca[:, 1], s=3, c='#888888', alpha=0.5, label='A*의 확장 노드')
    axs[3].scatter(cl[:, 0], cl[:, 1], s=3, c='#111111', label='UniPath3D의 확장 노드')
    axs[3].legend(loc='lower right', fontsize=9, markerscale=3)
    fig.tight_layout()
    path = os.path.join(OUT, f'{tag}_slice.png')
    fig.savefig(path); plt.close(fig)
    return path


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    res = json.load(open(os.path.join(HERE, RESULTS), encoding='utf-8'))
    m, dev = load_model()
    summary = []
    for kind, qi, why in pick_queries(res):
        if only and kind not in only:
            continue
        Q = run_query(m, dev, kind, qi)
        tag = f'{kind}_{why}'
        R = res['raw'][kind]
        print(f'{tag}: q{qi} 난이도 {R["_difficulty"][qi]:.2f}, 추론 {Q["infer_ms"]:.1f} ms', flush=True)
        row = dict(tag=tag, kind=kind, qi=qi, difficulty=R['_difficulty'][qi], opt=Q['opt'], infer_ms=Q['infer_ms'], runs=[])
        for r in Q['runs']:
            row['runs'].append(dict(name=r['name'], exp=len(r['closed']), cost=r['cost'], ms=r['ms']))
            print(f'   {r["name"]:24s} 확장 {len(r["closed"]):6d} ({100 * len(r["closed"]) / len(Q["runs"][0]["closed"]):5.1f}%) '
                  f'경로 {r["cost"]} 시간 {r["ms"]:.0f} ms', flush=True)
        summary.append(row)
        print('   ', make_strip(Q, tag), make_gif(Q, tag), slice_figure(Q, tag), flush=True)
    with open(os.path.join(OUT, 'demo_queries.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main(only=sys.argv[1:] or None)

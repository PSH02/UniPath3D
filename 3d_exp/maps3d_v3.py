"""3D 맵 생성기 v3 (2026-10-16). 지형과 동굴만 새로 짰다. 건물·3D 미로·무작위는 v2 그대로.
v2는 v4 결과 재현용으로 그대로 둔다.

v2의 문제 (viz/terrain_steps.png, viz/maps_cave.png)
  지형: 두께 2칸, 길이 32~57칸의 '절벽 벽'이 지면부터 상한까지 곧게 서 있어 울타리 미로처럼 보였다.
        z=42 위는 전부 막혀(맵의 34%) 빈 공간이 얇은 판이었고, 위아래로 빈 층이 2개 이상인 열은 5~10%뿐이었다.
  동굴: 빈칸 60%의 매끄러운 덩어리 잡음이라 동굴이 아니라 열린 공간에 가까웠다. 평가 쿼리의 93%가
        최적 경로 = 맨해튼 거리에 가까운 쉬운 문제였다.

v3 지형 (_terrain_v3): 비행체가 산악 지형을 지나는 상황
  - 여러 크기의 잡음을 합친 높이맵 + 능선. 상한은 맵의 85% 높이(v2는 65%)이고, 면적의 massif 비율은 상한보다 높아 넘을 수 없다.
  - 산맥: 맵을 가로지르는 넘을 수 없는 능선. 고개(안부) 1~2곳, 협곡, 산속 동굴로만 건널 수 있다.
    (자연 지형은 대부분 직선에 가까운 경로가 있어 너무 쉽다. 산맥이 없을 때 쿼리의 88%가 최적 = 맨해튼에 가까웠다.)
  - 계단식 절벽: 높이맵을 몇 단계로 양자화해 섞어 평평한 단과 수직 절벽을 만든다 (울타리 벽 없음).
  - 협곡: 구불구불한 경로를 따라 지면을 깊게 깎아 산을 가로지르는 낮은 길을 만든다.
  - 아치: 골짜기 위를 가로지르는 바위 다리 (아래로도 위로도 지나갈 수 있음).
  - 오버행: 절벽 위 가장자리에서 바깥으로 튀어나온 바위 선반.
  - 산속 동굴: 산 한쪽에서 반대쪽으로 뚫린 구불구불한 굴.
v3 동굴 (_cave_v3): 암석 속 통로·방 연결망
  - 무작위 마디(일부는 큰 방)를 최소 신장 트리 + 일부 추가 간선(고리)으로 잇고, 간선마다 구불구불한 벌레 경로를 그린다.
  - 경로까지의 거리 + 매끄러운 잡음으로 벽을 울퉁불퉁하게 만든 뒤, 빈칸 비율이 정확히 free_frac(25~35%)이 되게 자른다.
  - 맵 바깥 테두리는 암석. 끊긴 작은 공간은 메우고 큰 공간은 잇는다(_connect3d).

인터페이스는 v2와 같다: generate(kind, n, seed, split='train', params=None) -> (blocked, params)
"""
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import minimum_spanning_tree
import maps3d_v2 as V2
from maps3d import _cave, _random, bfs_dist, largest_component, make_queries  # noqa: F401

KINDS = V2.KINDS
LAST_INFO = {}                                   # 마지막 지형의 실제 배치 수 (확인용)

PARAM_SPACE = dict(V2.PARAM_SPACE)
PARAM_SPACE['terrain'] = {                                                     # 개수는 64³ 기준, 크기에 비례
    'sigma':     {'train': [6.0, 8.0],   'test': [11.0]},   # 높이맵의 가장 큰 무늬 크기
    'massif':    {'train': [0.20, 0.30], 'test': [0.40]},   # 상한보다 높아 넘을 수 없는 산의 면적 비율 (산맥 제외)
    'terraces':  {'train': [0.0, 0.5],   'test': [0.85]},   # 계단식 절벽 섞는 정도
    'ranges':    {'train': [1, 2],       'test': [3]},      # 맵을 가로지르는 산맥 수 (고개 1~2곳으로만 넘음)
    'canyons':   {'train': [1, 2],       'test': [4]},      # 협곡 수
    'arches':    {'train': [3, 5],       'test': [8]},      # 바위 다리 수
    'caves':     {'train': [2, 3],       'test': [5]},      # 산속 동굴 수
    'overhangs': {'train': [6, 10],      'test': [16]},     # 바위 선반 수
}
PARAM_SPACE['cave'] = {
    'free_frac': {'train': [0.25, 0.30], 'test': [0.35]},   # 빈칸 비율
    'nodes':     {'train': [80, 120],    'test': [180]},    # 통로 마디 수 (많을수록 가늘고 촘촘한 연결망)
    'chambers':  {'train': [3, 6],       'test': [10]},     # 큰 방 수
    'loops':     {'train': [0.1, 0.3],   'test': [0.6]},    # 트리에 더하는 고리 간선 비율
    'rough':     {'train': [0.8, 1.2],   'test': [2.0]},    # 벽 울퉁불퉁함 (잡음 세기)
}


def sample_params(kind, rng, split='train'):
    """v2와 같은 규칙 ('test'는 최소 하나가 평가 전용 값)."""
    space = PARAM_SPACE[kind]
    keys = list(space)
    if split == 'train':
        return {k: space[k]['train'][rng.integers(len(space[k]['train']))] for k in keys}
    p = {k: (space[k]['train'] + space[k]['test'])[rng.integers(len(space[k]['train']) + len(space[k]['test']))]
         for k in keys}
    if not any(p[k] in space[k]['test'] for k in keys):
        k = keys[rng.integers(len(keys))]
        p[k] = space[k]['test'][rng.integers(len(space[k]['test']))]
    return p


# ------------------------------------------------------------------ 공통 도구
def _smooth_noise(shape, sigma, rng):
    a = ndimage.gaussian_filter(rng.standard_normal(shape), sigma, mode='wrap')
    return (a - a.mean()) / (a.std() + 1e-9)


def _worm(p, q, rng, wiggle=0.6, max_factor=3.0):
    """p에서 q로 가는 구불구불한 경로(실수 좌표 목록). 방향에 매끄러운 무작위 흔들림을 더한다."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    pts, cur = [p.copy()], p.copy()
    drift = np.zeros(3)
    limit = int(max_factor * np.linalg.norm(q - p)) + 10
    for _ in range(limit):
        to = q - cur
        dist = np.linalg.norm(to)
        if dist < 1.0:
            break
        drift = 0.8 * drift + 0.2 * rng.standard_normal(3)
        d = to / dist + wiggle * drift
        cur = cur + d / (np.linalg.norm(d) + 1e-9)
        pts.append(cur.copy())
    pts.append(q)
    return np.array(pts)


def _carve_balls(b, pts, r, zlo=0, zhi=None):
    """경로 점마다 반지름 r 공 모양을 비운다. zhi(상한) 이상은 건드리지 않는다."""
    n = b.shape[0]
    zhi = n if zhi is None else zhi
    ri = int(np.ceil(r))
    off = np.argwhere(np.ones((2 * ri + 1,) * 3, bool)) - ri
    off = off[(off ** 2).sum(1) <= r * r + 1e-9]
    for c in np.unique(np.rint(pts).astype(int), axis=0):
        cells = c + off
        ok = (cells >= 0).all(1) & (cells < n).all(1) & (cells[:, 2] >= zlo) & (cells[:, 2] < zhi)
        cells = cells[ok]
        b[cells[:, 0], cells[:, 1], cells[:, 2]] = False


# ------------------------------------------------------------------ 지형 v3
def _heightmap(n, rng, sigma, massif, terraces, cap):
    """여러 크기의 잡음 + 능선 -> 0~1, 계단식 섞기. 면적의 massif 비율이 상한(cap)보다 높아지게 높이를 맞춘다."""
    h = (_smooth_noise((n, n), sigma, rng) + 0.5 * _smooth_noise((n, n), sigma / 2, rng)
         + 0.25 * _smooth_noise((n, n), sigma / 4, rng))
    ridge = 1.0 - np.abs(_smooth_noise((n, n), sigma * 0.8, rng)) / 2.5      # 0 근처 등고선이 능선이 된다
    h = h + 0.8 * np.clip(ridge, 0, 1) * (h > 0)
    h = (h - h.min()) / (h.max() - h.min() + 1e-9)
    if terraces > 0:
        k = int(rng.integers(4, 7))
        hq = np.floor(h * k) / k
        h = (1 - terraces) * h + terraces * hq
    lo = 0.04 * n
    q = np.quantile(h, 1.0 - massif)
    return lo + (cap - lo) * (h / max(q, 1e-6)) ** 1.5             # 지수 1.5: 골짜기는 넓고 낮게, 봉우리는 뾰족하게


def _cross_path(rng, n, wiggle=0.9):
    """맵의 한 변에서 다른 변으로 가는 구불구불한 2D 경로 (정수 좌표 xs, ys)."""
    side = int(rng.integers(4))
    t0, t1 = rng.uniform(0.15, 0.85, 2) * (n - 1)
    ends = {0: ((0, t0), (n - 1, t1)), 1: ((t0, 0), (t1, n - 1)), 2: ((0, t0), (t1, n - 1)), 3: ((t0, 0), (n - 1, t1))}[side]
    path = _worm((*ends[0], 0), (*ends[1], 0), rng, wiggle=wiggle)[:, :2]
    return np.clip(np.rint(path).astype(int), 0, n - 1).T


def _range(ground, rng, n, cap):
    """맵을 가로지르는 산맥: 능선은 상한보다 높아 넘을 수 없고, 고개(안부) 1~2곳만 상한 아래로 낮다."""
    xs, ys = _cross_path(rng, n, wiggle=0.7)
    mask = np.zeros((n, n), bool); mask[xs, ys] = True
    dist = ndimage.distance_transform_edt(~mask)
    ridge = cap + rng.uniform(3, 10) - np.maximum(0, dist - rng.uniform(1.5, 3.0)) * rng.uniform(2.5, 5.0)
    X, Y = np.mgrid[:n, :n]
    for _ in range(int(rng.integers(1, 3))):
        i = int(rng.integers(len(xs) // 6, max(len(xs) // 6 + 1, 5 * len(xs) // 6)))
        saddle = rng.uniform(0.35, 0.75) * cap
        ridge = np.minimum(ridge, saddle + np.hypot(X - xs[i], Y - ys[i]) * rng.uniform(1.5, 3.0))
    return np.maximum(ground, ridge)


def _canyon(ground, rng, n):
    """맵을 가로지르는 구불구불한 협곡: 경로 근처 지면을 낮게(바닥 높이 고정) 깎고 벽은 가파르게."""
    xs, ys = _cross_path(rng, n)
    floor = max(2.0, float(np.percentile(ground[xs, ys], 15)) - rng.uniform(2, 6))
    half = rng.uniform(1.5, 3.5)
    mask = np.zeros((n, n), bool); mask[xs, ys] = True
    dist = ndimage.distance_transform_edt(~mask)
    wall = floor + np.maximum(0, dist - half) * rng.uniform(3, 6)            # 가파른 협곡 벽
    return np.minimum(ground, np.where(dist <= half, floor, wall))


def _terrain_v3(n, rng, sigma=8.0, massif=0.25, terraces=0.5, ranges=1, canyons=2, arches=4, caves=2, overhangs=8, cap_frac=0.85):
    sc = n / 64
    cap = int(round(cap_frac * n))
    ground = _heightmap(n, rng, sigma, massif, terraces, cap)
    for _ in range(int(round(ranges * sc)) if ranges else 0):       # 산맥 먼저, 협곡이 산맥을 끊으면 또 하나의 고개
        ground = _range(ground, rng, n, cap)
    for _ in range(int(round(canyons * sc)) if canyons else 0):
        ground = _canyon(ground, rng, n)
    z = np.arange(n)[None, None, :]
    blocked = (z < ground[:, :, None]) | (z >= cap)
    gi = np.ceil(ground).astype(int)
    LAST_INFO.clear(); LAST_INFO['ground'] = ground.copy(); LAST_INFO['cap'] = cap

    # 오버행: 절벽 위 가장자리(이웃보다 5칸 이상 높은 칸)에서 낮은 쪽으로 튀어나온 바위 선반
    gpad = np.pad(gi, 1, mode='edge')
    edges = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = gpad[1 + dx:1 + dx + n, 1 + dy:1 + dy + n]
        for x, y in np.argwhere((gi - nb >= 5) & (gi < cap - 2)):
            edges.append((x, y, dx, dy))
    LAST_INFO['overhang_edges'] = len(edges)
    if edges:
        for i in rng.permutation(len(edges))[:int(round(overhangs * sc))]:
            x, y, dx, dy = edges[i]
            top = gi[x, y]
            L, w, th = int(rng.integers(3, 9)), int(rng.integers(3, 7)), int(rng.integers(1, 3))
            for k in range(1, L + 1):
                for j in range(-(w // 2), w - w // 2):
                    cx, cy = x + dx * k + dy * j, y + dy * k + dx * j
                    if 0 <= cx < n and 0 <= cy < n:
                        blocked[cx, cy, max(0, top - th):top] = True

    # 아치: 낮은 곳에서 시작해 한 방향으로 양쪽이 높아질 때까지 가서, 그 사이에 바위 다리를 놓는다
    lowland = np.argwhere(gi < np.percentile(gi, 40))
    made = 0
    for _ in range(int(round(arches * sc)) * 10):
        if made >= int(round(arches * sc)) or len(lowland) == 0:
            break
        x0, y0 = lowland[rng.integers(len(lowland))]
        ang = rng.uniform(0, np.pi)
        d = np.array([np.cos(ang), np.sin(ang)])
        za = int(gi[x0, y0] + rng.integers(5, 13))
        if za + 3 >= cap:
            continue
        ends = []
        for sgn in (1, -1):
            for k in range(1, 26):
                cx, cy = np.rint(np.array([x0, y0]) + sgn * k * d).astype(int)
                if not (0 <= cx < n and 0 <= cy < n):
                    break
                if gi[cx, cy] >= za + 2:
                    ends.append((cx, cy)); break
        if len(ends) < 2:
            continue
        (ax_, ay_), (bx_, by_) = ends
        th, w = int(rng.integers(2, 4)), int(rng.integers(3, 6))
        steps = int(max(abs(ax_ - bx_), abs(ay_ - by_))) + 1
        perp = np.array([-d[1], d[0]])
        for t in np.linspace(0, 1, steps * 2):
            cx, cy = (1 - t) * ax_ + t * bx_, (1 - t) * ay_ + t * by_
            for j in np.linspace(-(w - 1) / 2, (w - 1) / 2, w):
                px, py = np.rint(np.array([cx, cy]) + j * perp).astype(int)
                if 0 <= px < n and 0 <= py < n:
                    blocked[px, py, za:za + th] = True
        made += 1
    LAST_INFO['arches'] = made

    # 산속 동굴: 높은 지대 양옆의 낮은 칸 둘을 골라, 산 밑을 지나는 구불구불한 굴을 뚫는다
    high = gi >= np.percentile(gi, 75)
    for _ in range(int(round(caves * sc))):
        hs = np.argwhere(high)
        if len(hs) == 0:
            break
        hx, hy = hs[rng.integers(len(hs))]
        ang = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(ang), np.sin(ang)])
        pts = []
        for sgn in (1, -1):
            for k in range(1, n):
                cx, cy = np.rint(np.array([hx, hy]) + sgn * k * d).astype(int)
                if not (0 <= cx < n and 0 <= cy < n):
                    break
                if gi[cx, cy] < gi[hx, hy] - 6 and gi[cx, cy] < cap - 4:
                    pts.append((cx, cy, gi[cx, cy] + 1)); break
        if len(pts) < 2:
            continue
        zm = max(2, min(gi[hx, hy], cap) - int(rng.integers(6, 12)))
        mid = (hx, hy, zm)
        r = float(rng.choice([1.0, 1.5, 2.0]))
        path = np.concatenate([_worm(pts[0], mid, rng, wiggle=0.5), _worm(mid, pts[1], rng, wiggle=0.5)])
        _carve_balls(blocked, path, r, zlo=1, zhi=cap)
        LAST_INFO['caves'] = LAST_INFO.get('caves', 0) + 1

    return V2._connect3d(blocked, rng, zmax=cap)


# ------------------------------------------------------------------ 동굴 v3
def _cave_v3(n, rng, free_frac=0.3, nodes=32, chambers=4, loops=0.2, rough=2.0):
    sc = n / 64
    k = max(4, int(round(nodes * sc ** 3)))
    pts = rng.uniform(3, n - 4, size=(k, 3))
    dmat = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    tree = minimum_spanning_tree(dmat).tocoo()
    edges = list(zip(tree.row, tree.col))
    order = np.argsort(dmat, axis=1)[:, 1:4]                                 # 고리 후보: 가까운 이웃 3개
    cand = {tuple(sorted((i, j))) for i in range(k) for j in order[i]} - {tuple(sorted(e)) for e in edges}
    cand = sorted(cand)
    for idx in rng.permutation(len(cand))[:int(round(loops * len(cand)))]:
        edges.append(cand[idx])
    skel = np.zeros((n, n, n), bool)
    for i, j in edges:
        path = np.clip(np.rint(_worm(pts[i], pts[j], rng, wiggle=0.7)).astype(int), 0, n - 1)
        skel[path[:, 0], path[:, 1], path[:, 2]] = True
    for i in rng.permutation(k)[:int(round(chambers * sc))]:                 # 큰 방: 마디 주변 타원체
        c = np.rint(pts[i]).astype(int)
        rad = rng.uniform(3, 6, 3) * sc
        X, Y, Z = np.ogrid[:n, :n, :n]
        skel |= ((X - c[0]) / rad[0]) ** 2 + ((Y - c[1]) / rad[1]) ** 2 + ((Z - c[2]) / rad[2]) ** 2 <= 1
    dist = ndimage.distance_transform_edt(~skel)
    field = -dist + rough * _smooth_noise((n, n, n), 1.5 * sc, rng)
    field[0, :, :] = field[-1, :, :] = field[:, 0, :] = field[:, -1, :] = field[:, :, 0] = field[:, :, -1] = -1e9
    thr = np.quantile(field, 1.0 - free_frac)
    blocked = field <= thr
    return V2._connect3d(blocked, rng, min_keep=32)


def generate(kind, n=64, seed=0, split='train', params=None):
    rng = np.random.default_rng(seed)
    p = params if params is not None else sample_params(kind, rng, split)
    if kind == 'terrain':
        b = _terrain_v3(n, rng, **p)
    elif kind == 'cave':
        b = _cave_v3(n, rng, **p)
    elif kind == 'building':
        b = V2._building_v2(n, rng, **p)
    elif kind == 'maze3d':
        b = V2._maze3d_v2(n, rng, **p)
    elif kind == 'random':
        b = _random(n, rng, p=p['p'])
    else:
        raise ValueError(kind)
    return b, p

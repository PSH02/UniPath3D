"""3D 맵 생성기 v2 (2026-10-02). maps3d.py(v1)의 문제를 고친 버전. v1은 재현용으로 그대로 둔다.

고친 점
1. 건물: 계단실(코어)이 같은 (x, y)에 수직으로 쌓인다(실제 건물처럼). 무작위 계단(v1 방식)은
   'stair_mode'로 섞을 수 있는 변형으로만 남긴다.
2. 건물: 마지막 바닥판 위의 벽 없는 빈 층(v1의 '지붕 빈 층')을 막는다. 꼭대기는 지붕.
3. 난이도를 연속 파라미터로 조절: 층 높이, 계단실 수, 방 최소 크기, 문 폭, 층별 추가 계단,
   3D 미로의 수직 통로 수와 루프 비율(braid). 중간 난이도를 채우기 위함.
4. 파라미터 공간을 '학습용'과 '평가 전용(held-out)'으로 나눠, 평가 맵이 학습과 같은 생성 조건에서
   나오지 않게 할 수 있다 (sample_params(kind, rng, split)).

2차 수정 (2026-10-09). 이전 코드는 maps3d_v2_orig.py에 그대로 둠 (results_v3_*.json 재현용).
5. 3D 미로 braid: 막다른 길 판정이 numpy 불리언 덧셈(= OR) 때문에 '열린 이웃이 하나라도 있는 모든 칸'을
   잡아, 의도보다 벽을 약 10배 허물었다(braid 0.2: 19개 → 188개). 정수 합으로 고침.
6. 건물 계단실: 기둥 전체를 비워서 방 벽과 겹치면 모든 층에 지름길 문이 생겼다(층 42%).
   이제 층마다 계단실을 벽으로 둘러싸고 문(폭 door) 하나만 낸다.
7. 건물 추가 계단: 바닥판 위아래 한 겹의 벽까지 지워 천장 밑 지름길 구멍이 생겼다.
   이제 아래·위 층 모두 벽이 없는 자리에만 바닥판 구멍을 낸다.
8. 고립된 방 잇기(_connect2d): 1칸 구멍만 뚫어 문 폭 파라미터를 무시했다. 이제 벽을 따라 door칸까지 넓힌다.
9. 지형: v1 지형은 빈칸 전부가 위로 하늘까지 뚫린 높이맵(2.5D)이라, 실제 장애물은 천장까지 닿는 절벽 벽뿐인
   사실상 2D 문제였다. 비행 상한(천장)·터널·오버행을 넣어 진짜 3D로 바꾸고(_terrain_v2), 고립된 빈 공간은
   잇거나 메운다(_connect3d, v1은 최대 연결 영역이 최저 70%).

인터페이스: generate(kind, n, seed, split='train', params=None) -> (blocked, params)
  blocked[x, y, z] == True 이면 벽. z가 위쪽. 6방향 이동, 단위 비용(v1과 동일).
  bfs_dist / largest_component / make_queries 는 v1 것을 그대로 쓴다.
"""
import numpy as np
from scipy import ndimage
from maps3d import _partition, _maze2d, _cave, _random, bfs_dist, largest_component, make_queries  # noqa: F401

KINDS = ['building', 'maze3d', 'terrain', 'cave', 'random']

# ------------------------------------------------------------------ 파라미터 공간
# 학습용과 평가 전용을 겹치지 않게 나눈다. (값 하나라도 held-out 쪽이면 그 맵은 평가 전용 조건)
PARAM_SPACE = {
    'building': {
        'floor_h':   {'train': [5, 6, 7],       'test': [4, 8]},          # 층 높이(바닥판 포함)
        'cores':     {'train': [1, 2, 3],       'test': [4]},             # 수직 계단실 수
        'core_w':    {'train': [2],             'test': [3]},             # 계단실 폭
        'min_room':  {'train': [7, 8, 10],      'test': [6, 12]},         # 방 최소 크기
        'door':      {'train': [2],             'test': [1, 3]},          # 문 폭
        'extra_stairs_p': {'train': [0.0, 0.3], 'test': [0.6]},           # 층마다 무작위 추가 계단이 생길 확률
    },
    'maze3d': {
        'floor_h':   {'train': [4, 5],          'test': [6]},
        'shafts':    {'train': [4, 8, 12],      'test': [2, 20]},         # 층 사이 수직 통로 수
        'braid':     {'train': [0.0, 0.1, 0.2], 'test': [0.3]},           # 막다른 길 일부를 뚫어 루프를 만드는 비율
        'aligned':   {'train': [False],         'test': [True]},          # 수직 통로를 같은 위치에 쌓을지
    },
    'terrain': {                                                          # 개수는 64³ 기준, 크기에 비례해 조절
        'sigma':     {'train': [5.0, 6.0],      'test': [8.0]},           # 지면 높이의 매끄러움
        'cliffs':    {'train': [10, 14],        'test': [18]},            # 지면~천장 절벽 벽(틈 하나) 수 (v1은 12)
        'tunnels':   {'train': [3, 5],          'test': [8]},             # 언덕 밑을 지나는 터널 수
        'overhangs': {'train': [6, 10],         'test': [16]},            # 공중에 뜬 바위 선반 수
    },
    'cave':    {'sigma': {'train': [2.5, 3.0], 'test': [4.0]},
                'block_frac': {'train': [0.40], 'test': [0.45]}},
    'random':  {'p': {'train': [0.20, 0.25], 'test': [0.30]}},
}


def sample_params(kind, rng, split='train'):
    """split='train': 학습용 값만. 'test': 각 항목을 학습용·평가 전용에서 고르되 최소 하나는 평가 전용 값."""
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


# ------------------------------------------------------------------ 연결 보정
def _connect2d(walls, rng, door=1, protect=None):
    """2D 벽 마스크에서 빈칸이 여러 덩어리로 갈렸으면, 덩어리 사이 벽을 뚫어 하나로 잇는다.
    (재귀 분할에서 수직 벽이 좁은 문을 막아 방이 고립되는 경우를 고침) 뚫는 폭은 벽을 따라 door칸.
    protect(예: 계단실 둘레 벽)는 다른 길이 없을 때만 뚫는다."""
    w = walls.copy()
    W, H = w.shape
    while True:
        lab, k = ndimage.label(~w)
        if k <= 1:
            return w
        main = 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, k + 1))))
        cand = []
        xs, ys = np.where(w)
        for x, y in zip(xs, ys):
            if x in (0, W - 1) or y in (0, H - 1):
                continue
            nb = {lab[x + 1, y], lab[x - 1, y], lab[x, y + 1], lab[x, y - 1]} - {0}
            if main in nb and len(nb) >= 2:
                cand.append((x, y))
        if protect is not None and any(not protect[c] for c in cand):
            cand = [c for c in cand if not protect[c]]
        if not cand:
            return w
        x, y = cand[rng.integers(len(cand))]
        w[x, y] = False
        if not w[x - 1, y] and not w[x + 1, y]:        # 벽이 y 방향으로 뻗어 있음
            ax = (0, 1)
        elif not w[x, y - 1] and not w[x, y + 1]:      # 벽이 x 방향으로 뻗어 있음
            ax = (1, 0)
        else:                                          # 모서리·교차점: 한 칸만
            continue
        px, py = ax[1], ax[0]
        opened = 1
        for sgn in (1, -1):
            cx, cy = x, y
            while opened < door:
                cx, cy = cx + sgn * ax[0], cy + sgn * ax[1]
                if not (0 < cx < W - 1 and 0 < cy < H - 1) or not w[cx, cy]:
                    break
                if w[cx + px, cy + py] or w[cx - px, cy - py]:   # 다른 벽과 만나는 칸은 건드리지 않음
                    break
                if protect is not None and protect[cx, cy]:
                    break
                w[cx, cy] = False
                opened += 1


def _connect3d(blocked, rng, min_keep=64, width=2, zmax=None):
    """3D 빈칸이 여러 덩어리면: min_keep보다 작은 덩어리는 메우고, 큰 덩어리는 가장 가까운 지점에서
    본 덩어리까지 축을 하나씩 따라가는 통로(폭 width)를 뚫어 잇는다. zmax 이상(천장)은 뚫지 않는다."""
    b = blocked.copy()
    n = b.shape[0]
    zmax = n if zmax is None else zmax
    for _ in range(100):
        lab, k = ndimage.label(~b)
        if k <= 1:
            return b
        sizes = np.bincount(lab.ravel(), minlength=k + 1)[1:]
        main = 1 + int(np.argmax(sizes))
        small = np.flatnonzero(sizes < min_keep) + 1
        small = small[small != main]
        if len(small):
            b[np.isin(lab, small)] = True
        big = [int(i) + 1 for i in np.argsort(-sizes) if sizes[i] >= min_keep and i + 1 != main]
        if not big:
            return b
        comp = lab == big[0]
        dist, ind = ndimage.distance_transform_edt(lab != main, return_indices=True)
        cells = np.argwhere(comp)
        cur = cells[int(np.argmin(dist[comp]))].copy()
        tgt = ind[:, cur[0], cur[1], cur[2]]
        for ax in rng.permutation(3):
            step = 1 if tgt[ax] > cur[ax] else -1
            while True:
                b[cur[0]:cur[0] + width, cur[1]:cur[1] + width, cur[2]:min(cur[2] + width, zmax)] = False
                if cur[ax] == tgt[ax]:
                    break
                cur[ax] += step
    return b


# ------------------------------------------------------------------ 생성기
_SIDES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _core_door(x, y, cw, side, dw, off):
    """계단실 (x, y, 폭 cw)의 둘레 벽 한 변에 낸 문 칸들과, 그 바로 바깥 칸들."""
    dx, dy = side
    js = range(off, off + dw)
    if dx:
        rx = x - 1 if dx < 0 else x + cw
        return [(rx, y + j) for j in js], [(rx + dx, y + j) for j in js]
    ry = y - 1 if dy < 0 else y + cw
    return [(x + j, ry) for j in js], [(x + j, ry + dy) for j in js]


def _building_v2(n, rng, floor_h=6, cores=2, core_w=2, min_room=8, door=2, extra_stairs_p=0.0):
    blocked = np.zeros((n, n, n), bool)
    blocked[0, :, :] = blocked[-1, :, :] = True
    blocked[:, 0, :] = blocked[:, -1, :] = True
    floors, roof = [], n
    for zs in range(0, n, floor_h):                    # 바닥판 높이
        blocked[:, :, zs] = True
        z0, z1 = zs + 1, min(zs + floor_h, n)
        if z1 - z0 < floor_h - 1:                      # 층 높이가 안 되는 꼭대기 자투리 -> 지붕으로 막음
            blocked[:, :, zs:] = True
            roof = zs
            break
        floors.append((z0, z1))
    slabs = [z0 - 1 for z0, _ in floors] + [roof]      # 각 층의 바닥판 + 지붕(또는 맵 끝)
    # 수직 계단실: 모든 층에서 같은 (x, y). 층마다 둘레를 벽으로 막고 문(폭 door) 하나만 낸다.
    # (예전: 기둥 전체를 비워 방 벽과 겹치면 모든 층에 지름길 문이 생김)
    dw = min(door, core_w)
    core = []
    for _ in range(cores):
        x, y = (int(v) for v in rng.integers(2, n - 2 - core_w, 2))
        sides = [_SIDES[i] for i in rng.permutation(4)]
        core.append((x, y, sides, int(rng.integers(0, core_w - dw + 1))))
    plans = []
    for z0, z1 in floors:
        walls = np.zeros((n, n), bool)
        _partition(walls, 1, 1, n - 1, n - 1, rng, min_room=min_room, door=door)
        walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
        for x, y, _, _ in core:
            walls[x - 1:x + core_w + 1, y - 1:y + core_w + 1] = True
        for x, y, _, _ in core:
            walls[x:x + core_w, y:y + core_w] = False
        ring = walls.copy() if core else None          # 둘레 벽은 _connect2d가 되도록 안 뚫게 보호
        if ring is not None:
            ring[:] = False
            for x, y, _, _ in core:
                ring[x - 1:x + core_w + 1, y - 1:y + core_w + 1] = True
                ring[x:x + core_w, y:y + core_w] = False
        for x, y, sides, off in core:
            for side in sides:                         # 바깥이 벽에 막히지 않은 변에 문을 낸다
                d, o = _core_door(x, y, core_w, side, dw, off)
                if not any(walls[c] for c in o):
                    break
            else:
                d, o = _core_door(x, y, core_w, sides[0], dw, off)
            for c in d:
                walls[c] = False
        walls = _connect2d(walls, rng, door, protect=ring)
        plans.append(walls)
        blocked[:, :, z0:z1] |= walls[:, :, None]
    for zs in slabs[1:-1]:                             # 계단실 안쪽만 층 사이 바닥판을 뚫는다. 지붕은 안 뚫음.
        for x, y, _, _ in core:
            blocked[x:x + core_w, y:y + core_w, zs] = False
    # 층별 추가 계단(v1식 무작위 구멍): 일부 층에만, 아래·위 층 모두 벽이 없는 자리의 바닥판에만 구멍
    for k in range(1, len(floors)):
        if rng.random() < extra_stairs_p:
            ok = ~(plans[k - 1] | plans[k])
            for _ in range(100):
                x, y = (int(v) for v in rng.integers(2, n - 4, 2))
                if ok[x:x + 2, y:y + 2].all():
                    blocked[x:x + 2, y:y + 2, slabs[k]] = False
                    break
    return blocked


def _braid(free, rng, frac):
    """2D 미로(True=통로)의 막다른 길 일부에서 벽 하나를 허물어 루프를 만든다."""
    if frac <= 0:
        return free
    n = free.shape[0]
    f = free.copy()
    dead = []
    for x in range(1, n - 1, 2):
        for y in range(1, n - 1, 2):
            # int로 더해야 개수가 된다 (numpy 불리언끼리 더하면 OR)
            if f[x, y] and int(f[x + 1, y]) + int(f[x - 1, y]) + int(f[x, y + 1]) + int(f[x, y - 1]) == 1:
                dead.append((x, y))
    rng.shuffle(dead)
    for x, y in dead[:int(len(dead) * frac)]:
        opts = [(dx, dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 1 <= x + 2 * dx < n - 1 and 1 <= y + 2 * dy < n - 1 and not f[x + dx, y + dy]]
        if opts:
            dx, dy = opts[rng.integers(len(opts))]
            f[x + dx, y + dy] = True
    return f


def _maze3d_v2(n, rng, floor_h=4, shafts=8, braid=0.0, aligned=False):
    blocked = np.ones((n, n, n), bool)
    n_floors = (n - 1) // floor_h
    floors = []
    for k in range(n_floors):
        f = _braid(_maze2d(n, rng), rng, braid)
        floors.append(f)
        z0 = k * floor_h + 1
        blocked[:, :, z0:min(n, z0 + floor_h - 1)] = ~f[:, :, None]
    cells = np.array([(x, y) for x in range(1, n - 1, 2) for y in range(1, n - 1, 2)])
    fixed = cells[rng.choice(len(cells), size=shafts, replace=False)] if aligned else None
    for k in range(n_floors - 1):
        pts = fixed if aligned else cells[rng.choice(len(cells), size=shafts, replace=False)]
        for x, y in pts:                                      # 미로의 홀수 칸은 항상 통로 -> 두 층 다 통로
            blocked[x, y, (k + 1) * floor_h] = False
    return blocked


def _carve_line(b, p, q, r, zmax):
    """p에서 q까지 직선을 따라 반지름 r 상자를 비운다(6방향으로 이어짐). zmax(천장) 아래로만."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    steps = int(np.abs(q - p).max()) + 1
    for t in np.linspace(0.0, 1.0, steps + 1):
        c = np.rint(p + t * (q - p)).astype(int)
        c[2] = min(c[2], zmax - 1 - r)
        lo = np.maximum(c - r, 0)
        hi = np.minimum(c + r + 1, b.shape[0])
        b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = False


def _terrain_v2(n, rng, sigma=6.0, cliffs=12, tunnels=4, overhangs=8, cap_frac=0.65):
    """복셀 지형 (진짜 3D). v1은 빈칸 전부가 위로 하늘까지 뚫려 있어 사실상 2D였다.
    - 비행 상한(천장) cap: 이보다 높은 산은 넘지 못하고 돌아가거나 터널로 지나야 한다. 낮은 언덕은 위로 넘는다.
    - 절벽 벽: v1과 같은 모양(지면~천장, 틈 하나).
    - 터널: 언덕 밑을 지나는 굴 -> 위에 바위, 그 위에 다시 빈칸이 있는 여러 층 구조.
    - 오버행: 공중에 뜬 바위 선반 -> 아래로도 위로도 지나갈 수 있다.
    - 끝으로 _connect3d로 고립된 빈 공간을 잇거나 메운다."""
    sc = n / 64
    h = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma, mode='wrap')
    h = (h - h.min()) / (h.max() - h.min() + 1e-9)
    ground = (0.10 + 0.70 * h) * n                     # 지면 높이 약 6 ~ 51 (64³)
    cap = int(round(cap_frac * n))                     # 비행 상한 (0.65 -> 64³에서 42)
    z = np.arange(n)[None, None, :]
    blocked = (z < ground[:, :, None]) | (z >= cap)
    for _ in range(int(round(cliffs * sc))):           # 절벽 벽 (v1 _terrain과 같은 방식)
        length = int(rng.integers(n // 2, int(n * 0.9) + 1))
        gap = int(rng.integers(2, 5))
        gap_at = int(rng.integers(2, length - gap - 1))
        seg = np.ones(length, bool); seg[gap_at:gap_at + gap] = False
        if rng.random() < 0.5:
            x0 = int(rng.integers(2, n - 4)); y0 = int(rng.integers(0, n - length))
            blocked[x0:x0 + 2, y0:y0 + length, :] |= seg[None, :, None]
        else:
            y0 = int(rng.integers(2, n - 4)); x0 = int(rng.integers(0, n - length))
            blocked[x0:x0 + length, y0:y0 + 2, :] |= seg[:, None, None]
    for _ in range(int(round(overhangs * sc))):        # 오버행(바위 선반)
        w, l = (int(v) for v in rng.integers(4, 11, 2))
        x, y = int(rng.integers(0, n - w)), int(rng.integers(0, n - l))
        base = int(np.ceil(ground[x:x + w, y:y + l].max()))
        if base + 3 >= cap - 1:
            continue
        zt = int(rng.integers(base + 3, cap - 1))
        blocked[x:x + w, y:y + l, zt:min(zt + int(rng.integers(1, 3)), cap)] = True
    low = np.argwhere(ground < cap - 4)                # 터널 입구는 천장보다 충분히 낮은 지면에
    for _ in range(int(round(tunnels * sc))):          # 터널: 입구 -> 중간(언덕 밑) -> 출구
        if len(low) < 2:
            break
        a, c = low[rng.integers(len(low), size=2)]
        xs = np.linspace(a[0], c[0], 16).round().astype(int)
        ys = np.linspace(a[1], c[1], 16).round().astype(int)
        i = int(np.argmax(ground[xs, ys]))             # 두 입구 사이에서 가장 높은 곳 밑으로 지나간다
        mid = (xs[i], ys[i], max(2, int(min(ground[xs[i], ys[i]], cap)) - 6))
        pa = (a[0], a[1], int(ground[a[0], a[1]]) + 1)
        pc = (c[0], c[1], int(ground[c[0], c[1]]) + 1)
        _carve_line(blocked, pa, mid, 1, cap)
        _carve_line(blocked, mid, pc, 1, cap)
    return _connect3d(blocked, rng, zmax=cap)


def generate(kind, n=64, seed=0, split='train', params=None):
    rng = np.random.default_rng(seed)
    p = params if params is not None else sample_params(kind, rng, split)
    if kind == 'building':
        b = _building_v2(n, rng, **p)
    elif kind == 'maze3d':
        b = _maze3d_v2(n, rng, **p)
    elif kind == 'terrain':
        b = _terrain_v2(n, rng, **p)
    elif kind == 'cave':
        b = _cave(n, rng, sigma=p['sigma'], block_frac=p['block_frac'])
    elif kind == 'random':
        b = _random(n, rng, p=p['p'])
    else:
        raise ValueError(kind)
    return b, p

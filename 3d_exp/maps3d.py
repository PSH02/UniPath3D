"""3D 맵 생성기 + 정답 거리(BFS) + A* 탐색량 측정.

blocked[x, y, z] == True 이면 벽. 6방향 이동, 단위 비용.
종류: random(무작위), building(층·방·문·계단 구멍), cave(매끄러운 동굴),
      maze3d(층별 미로 + 수직 통로), terrain(복셀 지형)
"""
import heapq
import numpy as np
from scipy import ndimage

KINDS = ['random', 'building', 'cave', 'maze3d', 'terrain']
N_DEFAULT = 64


# ---------------------------------------------------------------- 생성기
def _random(n, rng, p=0.25):
    return rng.random((n, n, n)) < p


def _cave(n, rng, sigma=3.0, block_frac=0.40):
    noise = ndimage.gaussian_filter(rng.standard_normal((n, n, n)), sigma, mode='wrap')
    thr = np.quantile(noise, block_frac)
    return noise < thr


def _terrain(n, rng, sigma=6.0):
    h = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma, mode='wrap')
    h = (h - h.min()) / (h.max() - h.min() + 1e-9)
    height = (0.15 + 0.55 * h) * n                      # 지면 높이 약 10 ~ 45
    z = np.arange(n)[None, None, :]
    blocked = z < height[:, :, None]
    # 작은 기둥/절벽(복셀 느낌): 무작위 사각 기둥 몇 개
    for _ in range(int(n * 0.4)):
        x, y = rng.integers(2, n - 6, 2)
        w = rng.integers(2, 5)
        top = int(min(n - 4, height[x, y] + rng.integers(4, 14)))
        blocked[x:x + w, y:y + w, :top] = True
    # 절벽 벽: 지면부터 천장까지 닿는 긴 벽에 문 하나 -> 우회가 필요해져 A*가 헤맨다
    for _ in range(max(4, n // 5)):
        length = int(rng.integers(n // 2, int(n * 0.9) + 1))
        gap = int(rng.integers(2, 5))
        gap_at = int(rng.integers(2, length - gap - 1))
        if rng.random() < 0.5:
            x0 = int(rng.integers(2, n - 4)); y0 = int(rng.integers(0, n - length))
            seg = np.ones(length, bool); seg[gap_at:gap_at + gap] = False
            blocked[x0:x0 + 2, y0:y0 + length, :] |= seg[None, :, None]
        else:
            y0 = int(rng.integers(2, n - 4)); x0 = int(rng.integers(0, n - length))
            seg = np.ones(length, bool); seg[gap_at:gap_at + gap] = False
            blocked[x0:x0 + length, y0:y0 + 2, :] |= seg[:, None, None]
    return blocked


def _partition(mask2d, x0, y0, x1, y1, rng, min_room=8, door=2):
    """2D 영역을 재귀 분할해 벽을 만든다. 벽마다 문 하나."""
    w, h = x1 - x0, y1 - y0
    if w < 2 * min_room and h < 2 * min_room:
        return
    vertical = w >= h if rng.random() < 0.7 else w < h
    if vertical and w >= 2 * min_room:
        cut = rng.integers(x0 + min_room, x1 - min_room + 1)
        mask2d[cut, y0:y1] = True
        d = rng.integers(y0 + 1, max(y0 + 2, y1 - door))
        mask2d[cut, d:d + door] = False
        _partition(mask2d, x0, y0, cut, y1, rng, min_room, door)
        _partition(mask2d, cut + 1, y0, x1, y1, rng, min_room, door)
    elif h >= 2 * min_room:
        cut = rng.integers(y0 + min_room, y1 - min_room + 1)
        mask2d[x0:x1, cut] = True
        d = rng.integers(x0 + 1, max(x0 + 2, x1 - door))
        mask2d[d:d + door, cut] = False
        _partition(mask2d, x0, y0, x1, cut, rng, min_room, door)
        _partition(mask2d, x0, cut + 1, x1, y1, rng, min_room, door)


def _building(n, rng, floor_h=6, stairs_per_floor=(2, 3)):
    blocked = np.zeros((n, n, n), bool)
    blocked[0, :, :] = blocked[-1, :, :] = True
    blocked[:, 0, :] = blocked[:, -1, :] = True
    n_floors = (n - 1) // floor_h
    for k in range(n_floors + 1):
        zs = k * floor_h
        if zs < n:
            blocked[:, :, zs] = True                       # 바닥판 / 천장판
    for k in range(n_floors):
        z0 = k * floor_h + 1
        walls = np.zeros((n, n), bool)
        _partition(walls, 1, 1, n - 1, n - 1, rng)
        for z in range(z0, min(n, z0 + floor_h - 1)):
            blocked[:, :, z] |= walls                     # 문은 2D 마스크에서 이미 뚫려 있음(전 높이)
    # 계단 구멍(층 사이 2x2)
    for k in range(1, n_floors + 1):
        zs = k * floor_h
        if zs >= n:
            continue
        for _ in range(rng.integers(stairs_per_floor[0], stairs_per_floor[1] + 1)):
            x, y = rng.integers(2, n - 4, 2)
            blocked[x:x + 2, y:y + 2, zs] = False
            # 구멍 위아래는 벽에 막히지 않게 정리
            for dz in (-1, 1):
                z = zs + dz
                if 0 <= z < n:
                    blocked[x:x + 2, y:y + 2, z] = False
    return blocked


def _maze2d(n, rng):
    """n x n 불리언 마스크(True = 통로). 홀수 칸 격자 DFS."""
    free = np.zeros((n, n), bool)
    cells = [(x, y) for x in range(1, n - 1, 2) for y in range(1, n - 1, 2)]
    start = cells[rng.integers(len(cells))]
    stack = [start]
    free[start] = True
    while stack:
        x, y = stack[-1]
        nbrs = [(x + dx, y + dy, dx, dy) for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2))
                if 1 <= x + dx < n - 1 and 1 <= y + dy < n - 1 and not free[x + dx, y + dy]]
        if not nbrs:
            stack.pop()
            continue
        nx, ny, dx, dy = nbrs[rng.integers(len(nbrs))]
        free[x + dx // 2, y + dy // 2] = True
        free[nx, ny] = True
        stack.append((nx, ny))
    return free


def _maze3d(n, rng, floor_h=4, shafts=3):
    blocked = np.ones((n, n, n), bool)
    n_floors = (n - 1) // floor_h
    floors = []
    for k in range(n_floors):
        f = _maze2d(n, rng)
        floors.append(f)
        z0 = k * floor_h + 1
        for z in range(z0, min(n, z0 + floor_h - 1)):
            blocked[:, :, z] = ~f
    for k in range(n_floors - 1):
        both = np.argwhere(floors[k] & floors[k + 1])
        both = both[(both[:, 0] % 2 == 1) & (both[:, 1] % 2 == 1)]
        if len(both) == 0:
            continue
        for i in rng.choice(len(both), size=min(shafts, len(both)), replace=False):
            x, y = both[i]
            blocked[x, y, (k + 1) * floor_h] = False       # 두 층 사이 슬래브에 구멍
    return blocked


_GEN = {'random': _random, 'building': _building, 'cave': _cave,
        'maze3d': _maze3d, 'terrain': _terrain}


def generate(kind, n=N_DEFAULT, seed=0):
    rng = np.random.default_rng(seed)
    return _GEN[kind](n, rng)


# ---------------------------------------------------------------- 정답 거리 / 탐색
def largest_component(blocked):
    lab, k = ndimage.label(~blocked)                       # 기본 구조 = 6방향
    if k == 0:
        return np.zeros_like(blocked)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, k + 1))
    return lab == (1 + int(np.argmax(sizes)))


def bfs_dist(blocked, goal):
    """goal에서의 정확한 최단 거리 장(int32, 도달 불가 = -1)."""
    n = blocked.shape
    dist = np.full(n, -1, np.int32)
    free = ~blocked
    frontier = np.zeros(n, bool)
    frontier[goal] = True
    dist[goal] = 0
    d = 0
    while frontier.any():
        d += 1
        nxt = np.zeros(n, bool)
        nxt[1:] |= frontier[:-1]; nxt[:-1] |= frontier[1:]
        nxt[:, 1:] |= frontier[:, :-1]; nxt[:, :-1] |= frontier[:, 1:]
        nxt[:, :, 1:] |= frontier[:, :, :-1]; nxt[:, :, :-1] |= frontier[:, :, 1:]
        nxt &= free & (dist < 0)
        dist[nxt] = d
        frontier = nxt
    return dist


def astar(blocked, start, goal, h_field=None):
    """6방향 단위 비용 A*. h_field가 없으면 맨해튼. 확장한 노드 수와 경로 비용을 반환.
    휴리스틱이 일관적(consistent)이면 최적. (h_field는 정확한 거리장일 때 오라클)
    h_field는 실수 그대로 쓰고(예전: int32로 잘림), 더 짧은 경로가 나오면 닫힌 노드도 다시 연다(재오픈).
    일관적인 휴리스틱(맨해튼, 정확한 거리장)에서는 예전과 확장 순서·결과가 같다."""
    n = blocked.shape[0]
    m = n + 2
    pad = np.ones((m, m, m), bool)
    pad[1:-1, 1:-1, 1:-1] = blocked
    flat = pad.ravel()
    s = (start[0] + 1) * m * m + (start[1] + 1) * m + (start[2] + 1)
    g = (goal[0] + 1) * m * m + (goal[1] + 1) * m + (goal[2] + 1)
    gx, gy, gz = goal[0] + 1, goal[1] + 1, goal[2] + 1
    if h_field is not None:
        hp = np.zeros((m, m, m), np.float64)
        hp[1:-1, 1:-1, 1:-1] = np.maximum(h_field, 0)
        hflat = hp.ravel()

    def h(i):
        if h_field is not None:
            return float(hflat[i])
        x, rem = divmod(i, m * m)
        y, z = divmod(rem, m)
        return abs(x - gx) + abs(y - gy) + abs(z - gz)

    offs = (1, -1, m, -m, m * m, -m * m)
    gbest = {s: 0}
    heap = [(h(s), h(s), s, 0)]
    expanded = 0
    while heap:
        f, hh, i, gi0 = heapq.heappop(heap)
        if gi0 > gbest[i]:                                 # 더 짧은 경로로 다시 들어간 낡은 항목
            continue
        expanded += 1
        if i == g:
            return expanded, gbest[i]
        gi = gi0 + 1
        for o in offs:
            j = i + o
            if flat[j]:
                continue
            if gi < gbest.get(j, 1 << 30):                 # 닫힌 노드도 더 짧으면 다시 연다
                gbest[j] = gi
                hj = h(j)
                heapq.heappush(heap, (gi + hj, hj, j, gi))
    return expanded, -1


def make_queries(blocked, n_queries, seed=0, min_manhattan=20):
    rng = np.random.default_rng(seed)
    comp = largest_component(blocked)
    cells = np.argwhere(comp)
    if len(cells) < 100:
        return []
    out = []
    tries = 0
    while len(out) < n_queries and tries < 2000:
        tries += 1
        a, b = cells[rng.integers(len(cells), size=2)]
        if np.abs(a - b).sum() < min_manhattan:
            continue
        out.append((tuple(a), tuple(b)))
    return out

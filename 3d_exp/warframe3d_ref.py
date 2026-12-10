"""Warframe 64^3 조각에서 선행 연구(TransPath, UPath)와 같은 방식으로 어려운 문제만 뽑는다 (12-03 밤).

선행 연구의 문제 선택 (papers/번역/TransPath_요약.md 6.1절, papers/설명/03_UPath_설명.md)
- 목표는 무작위로 고른다. 시작점은 목표에서 도달 가능한 칸 가운데 거리가 가장 먼 상위 1/3에서 균등하게 고른다(TransPath).
- 최적 비용 < 1.05 x 휴리스틱(시작점)인 문제, 곧 거의 직선인 쉬운 문제는 버린다(TransPath, UPath).
  UPath는 8-이웃 2D라 옥타일 거리를 쓰고, 여기서는 6-이웃이라 맨해튼 거리를 쓴다.
- UPath의 도달 가능 영역 하한(64x64에서 553칸)은 가장 큰 빈 연결 성분에서 목표를 뽑고 성분이 100칸 이상인 조각만 쓰는 것으로 대신한다.

뽑는 절차 (맵마다 독립, 시드로 재현)
- 조각 위치는 warframe3d와 같다(막힌 칸 하나를 기준점으로 64^3 자르기).
- 한 번 뽑기 = 목표 1개를 가장 큰 빈 성분에서 균등하게 뽑고, BFS 거리 상위 1/3에서 시작점 1개를 균등하게 뽑는다.
  필터를 통과하면 남기고, 못 하면 버린다(같은 목표로 다시 뽑지 않는다).
- 조각 하나에서 최대 cap_per_crop개, 뽑기 최대 draws_per_crop번.
- 맵마다 멈추는 조건: 모은 문제가 quota(None이면 제한 없음)에 닿거나, 뽑기가 draws_per_map번에 닿거나, 조각을 max_crops개 쓴 때.
  고정 평가는 quota 없이 맵마다 같은 횟수를 뽑고 통과한 것만 남긴다. TransPath가 맵마다 같은 수의 문제를 만들고
  쉬운 문제를 뺀 것과 같아서, 맵마다 남는 문제 수는 그 맵에 어려운 문제가 얼마나 있는지에 따라 달라진다.
"""
import numpy as np

import warframe3d as W
from maps3d import bfs_dist, largest_component

DIFF_MIN = 1.05


def draw(b, cells, rng):
    """(start, goal, opt, man, 통과 여부)."""
    go = tuple(int(v) for v in cells[rng.integers(len(cells))])
    d = bfs_dist(b, go)
    idx = np.flatnonzero(d.ravel() > 0)                       # 목표에서 도달 가능한 칸(목표 제외)
    far = idx[np.argsort(-d.ravel()[idx], kind='stable')][:max(1, len(idx) // 3)]
    st = tuple(int(v) for v in np.unravel_index(far[rng.integers(len(far))], b.shape))
    opt = int(d[st])
    man = int(sum(abs(s - g) for s, g in zip(st, go)))
    return st, go, opt, man, opt >= DIFF_MIN * man


def instances_for_map(args):
    """한 맵의 [(맵 이름, 모서리, blocked, [(start, goal), ...])]와 뽑기 기록."""
    mi, name, quota, cap, draws, draws_per_map, max_crops, crop_seed0 = args
    quota = float('inf') if quota is None else quota
    dims, coords = W.load(name)
    out, got, n_draws, n_crops = [], 0, 0, 0
    for ci in range(max_crops):
        if got >= quota or n_draws >= draws_per_map:
            break
        rng = np.random.default_rng(crop_seed0 + mi * max_crops + ci)
        corner = W.anchored_corner(dims, coords, rng)
        b = W.crop(dims, coords, corner)
        n_crops += 1
        cells = np.argwhere(largest_component(b))
        if len(cells) < 100:
            continue
        qs = []
        for _ in range(min(draws, draws_per_map - n_draws)):
            st, go, opt, man, ok = draw(b, cells, rng)
            n_draws += 1
            if ok:
                qs.append((st, go))
                if len(qs) >= cap or got + len(qs) >= quota:
                    break
        if qs:
            out.append((name, tuple(int(v) for v in corner), b, qs))
            got += len(qs)
    return out, dict(map=name, instances=got, draws=n_draws, crops=n_crops)


def make_ref_instances(quota, cap, draws, draws_per_map, max_crops, crop_seed0, pool=None):
    """조각 시드 = crop_seed0 + 맵 순번 * max_crops + 조각 순번."""
    jobs = [(mi, name, quota, cap, draws, draws_per_map, max_crops, crop_seed0) for mi, name in enumerate(W.map_names())]
    res = pool.map(instances_for_map, jobs, chunksize=1) if pool is not None else [instances_for_map(j) for j in jobs]
    crops = [c for r, _ in res for c in r]
    log = [s for _, s in res]
    return crops, log

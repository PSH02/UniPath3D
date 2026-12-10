"""새 평가 종류: 3D 보로노이 방 (12-10). 학습 맵(7종)과 평가 4종 어디에도 쓰지 않은 생성 규칙이다.

규칙 (결과를 보기 전에 정하고 PROTOCOL_voronoi_1210.md에 고정)
1. 방 씨앗점 K개를 64^3 안에 균등하게 뽑는다. K는 16~48에서 균등.
2. 모든 칸을 가장 가까운 씨앗점(유클리드)의 방으로 나눈다.
3. +x, +y, +z 이웃이 다른 방인 칸을 막는다. 그러면 방 사이 경계가 1칸 두께 벽이 되고, 6-이웃 이동으로는 벽을 넘지 못한다.
   벽은 축에 비스듬히 놓인다(평가 4종과 학습 맵의 벽은 축에 나란하다).
4. 벽을 사이에 둔 방 쌍마다 문 후보가 된다. 무작위 가중치 최소 신장 트리로 모든 방을 잇고, 나머지 쌍은 확률 0.25로 더 연다.
   문은 그 쌍의 경계 칸 하나를 균등하게 골라 중심으로 3x3x3 칸을 비운다.
5. 배열 바깥은 벽으로 본다(따로 외벽을 두지 않는다).
"""
import numpy as np

K_RANGE = (16, 48)
EXTRA_P = 0.25
DOOR_R = 1


def generate(n=64, seed=0):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(K_RANGE[0], K_RANGE[1] + 1))
    pts = rng.uniform(0, n, size=(k, 3))
    g = np.stack(np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing='ij'), -1).reshape(-1, 3)
    lab = np.argmin(((g[:, None, :] - pts[None]) ** 2).sum(-1), 1).reshape(n, n, n)
    b = np.zeros((n, n, n), bool)
    pairs = {}
    for ax in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax] = slice(0, n - 1)
        hi[ax] = slice(1, n)
        diff = lab[tuple(lo)] != lab[tuple(hi)]
        b[tuple(lo)] |= diff
        idx = np.argwhere(diff)
        a, c = lab[tuple(lo)][diff], lab[tuple(hi)][diff]
        for v, i, j in zip(idx, a, c):
            pairs.setdefault((min(i, j), max(i, j)), []).append(v)
    keys = sorted(pairs)
    order = rng.permutation(len(keys))
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    doors = []
    for oi in order:
        i, j = keys[oi]
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            doors.append(keys[oi])
    tree = set(doors)
    doors += [p for p in keys if p not in tree and rng.random() < EXTRA_P]
    for p in doors:
        vs = pairs[p]
        v = vs[rng.integers(len(vs))]
        sl = tuple(slice(max(0, c - DOOR_R), c + DOOR_R + 1) for c in v)
        b[sl] = False
    return b, dict(k=k, doors=len(doors), pairs=len(keys))

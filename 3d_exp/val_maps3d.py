"""검증 전용 맵 종류 (2026-11-19). 설정을 고를 때만 쓰고, 테스트 4종(건물·동굴·3D 미로·지형)은 고르는 데 쓰지 않는다.

Codex 검토(codex_review_1119.md 2번)의 제안: 지금 검증 후보(v2 동굴·지형, 무작위)는 모두 열린 공간이라
건물·미로가 요구하는 능력을 대신할 맵이 없다. 그래서 두 능력을 따로 시험하는 종류를 만든다.
설계 규칙: 테스트 맵의 통계(우회 크기, 층 높이 등)를 보고 맞추지 않는다. 능력의 정의만으로 정하고, 매개변수는
이 파일을 처음 쓸 때 정한 값에서 바꾸지 않는다 (바꾸면 그 자체가 테스트를 보고 고른 것이 된다).

  val_shafts : 층 사이 연결부 찾기. 두께가 2~4칸으로 고르지 않은 수평 슬래브를 불규칙한 간격(4~12칸)으로 쌓고,
               슬래브마다 폭 1~2칸의 좁은 수직 통로를 1~2개만 뚫는다. 이웃 슬래브의 통로는 맵 반대쪽으로 엇갈리게 둔다.
               층 안에는 칸막이 대신 굵기·높이가 제각각인 기둥을 흩어 둔다.
               학습 맵(beta_layer)과 다른 점: 방향이 늘 수평이고 두께가 고르지 않으며, 구멍이 정사각형이 아니라 좁은 통로이고,
               판 사이 칸막이와 잡음 대신 기둥이다. 테스트 건물과 다른 점: 방·벽·문이 없고, 계단 코어가 위아래로 정렬되어 있지 않다.
  val_tunnels: 긴 우회와 막다른 길. 암석 속에 축 방향 마디(길이 4~15칸)를 이어 붙인 폭 1~2칸의 긴 주 통로를 파고,
               주 통로에서 갈라지는 가지를 여럿 판다. 가지와 주 통로가 다시 만나 고리가 생길 수 있어서,
               '막다른 길만 있는 미로'가 아니라 '막다른 가지가 많은 긴 통로망'이다 (Codex 코드 검토로 확인).
               테스트 3D 미로와 다른 점: 층마다 격자 미로를 쌓은 구조가 아니라, 격자에 묶이지 않은 자유 곡선 통로이고 대부분이 암석이다.

인터페이스: generate(kind, n=64, seed=0) -> 막힌 칸 bool 배열 (가장 큰 연결 영역만 남김)
"""
import numpy as np
from maps3d import largest_component

KINDS = ('val_shafts', 'val_tunnels')


def _shafts(n, rng):
    b = np.zeros((n, n, n), bool)
    b[0, :, :] = b[-1, :, :] = b[:, 0, :] = b[:, -1, :] = True
    b[:, :, 0] = b[:, :, -1] = True
    z = int(rng.integers(4, 9))
    side = int(rng.integers(2))                             # 이 슬래브의 통로를 맵의 어느 쪽 절반에 둘지 (번갈아 바뀜)
    ax = int(rng.integers(2))                               # 엇갈림 방향 (x 또는 y)
    level_lo = 1
    while z + 4 < n - 2:
        t = int(rng.integers(2, 5))
        b[:, :, z:z + t] = True
        for _ in range(int(rng.integers(1, 3))):
            w = int(rng.integers(1, 3))
            half = (int(rng.integers(3, n // 2 - 4)) if side == 0 else int(rng.integers(n // 2 + 2, n - 4 - w)))
            other = int(rng.integers(3, n - 4 - w))
            x, y = (half, other) if ax == 0 else (other, half)
            b[x:x + w, y:y + w, z:z + t] = False             # 좁은 수직 통로
        _pillars(b, rng, level_lo, z)
        side = 1 - side
        level_lo = z + t
        z = level_lo + int(rng.integers(4, 13))
    _pillars(b, rng, level_lo, n - 1)
    return b


def _pillars(b, rng, z0, z1):
    """층 [z0, z1) 안에 굵기 1~3칸, 높이가 제각각인 기둥."""
    n = b.shape[0]
    if z1 - z0 < 2:
        return
    for _ in range(int(rng.integers(8, 25))):
        w = int(rng.integers(1, 4))
        x, y = (int(v) for v in rng.integers(1, n - 1 - w, size=2))
        h = int(rng.integers(1, z1 - z0 + 1))
        b[x:x + w, y:y + w, z0:z0 + h] = True


AXES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _walk(free, rng, p, n_seg, seg=(4, 16), p_vert=0.2, w=(1, 3)):
    """p에서 축 방향 마디를 n_seg개 이어 판다. 판 칸 목록을 돌려준다. 같은 방향으로 되돌아가지 않는다."""
    n = free.shape[0]
    cells, last = [], None
    for _ in range(n_seg):
        for _try in range(10):
            d = AXES[int(rng.integers(4, 6))] if rng.random() < p_vert else AXES[int(rng.integers(0, 4))]
            if last is not None and tuple(-v for v in last) == d:
                continue
            break
        L = int(rng.integers(*seg)); ww = int(rng.integers(*w))
        for _ in range(L):
            q = tuple(int(np.clip(p[i] + d[i], 2, n - 3 - ww)) for i in range(3))
            if q == p:
                break
            p = q
            free[p[0]:p[0] + ww, p[1]:p[1] + ww, p[2]:p[2] + ww] = True
            cells.append(p)
        last = d
    return cells


def _tunnels(n, rng):
    free = np.zeros((n, n, n), bool)
    start = tuple(int(v) for v in rng.integers(3, n - 6, size=3))
    main = _walk(free, rng, start, n_seg=int(rng.integers(70, 110)))
    for _ in range(int(rng.integers(12, 25))):               # 막다른 가지
        if not main:
            break
        p = main[int(rng.integers(len(main)))]
        _walk(free, rng, p, n_seg=int(rng.integers(3, 8)), seg=(3, 10))
    return ~free


def generate(kind, n=64, seed=0):
    rng = np.random.default_rng([31337, KINDS.index(kind), seed])
    for _ in range(20):
        b = _shafts(n, rng) if kind == 'val_shafts' else _tunnels(n, rng)
        comp = largest_component(b)
        if comp.sum() >= 2000:
            return ~comp                                     # 가장 큰 연결 영역만 남긴다
    return ~comp

"""학습 맵 beta_struct (2026-11-13): UPath식 beta_fig 맵에 큰 우회를 만드는 일반 구조 요소를 더한다.

배경: beta_fig 48k 모델은 다층 건물·3D 미로에서 예측값이 맨해튼 거리와 거의 같았다 (10주차).
Beta 잡음과 작은 도형에는 '공간을 가르는 막과 그 막의 좁은 구멍', '긴 통로'처럼 멀리 돌아가게 만드는 구조가 없다.

추가 요소 (테스트 생성기 maps3d_v2/_v3의 코드와 파라미터는 쓰지 않는다)
  판(plate)   : 맵 전체를 가로지르는 두께 1~2칸 판. 방향은 x/y/z 중 무작위. 판마다 작은 구멍 1~3개.
  판 묶음      : 같은 축으로 간격 3~9칸마다 나란히 쌓은 두께 1칸 판. 묶음마다 공통 구멍 자리 1~2곳을 정해
                판마다 0.8 확률로 그 자리에 구멍을 내고, 따로 뽑은 구멍도 0~1개 더한다 (줄맞춤이 완전하지 않음).
  두꺼운 벽    : 맵 전체를 가로지르는 두께 6~16칸 벽. 벽을 건너는 길은 그 안을 지나는 폭 1~2칸의
                꺾인 통로(들어감 -> 옆으로 5~25칸 -> 나감) 1~3개뿐이다.
잡음 밀도는 Beta(2,2) x noise_scale로 낮춘다 (밀도 0.5 근처면 판이 만드는 우회가 잡음에 묻힌다).
구멍은 판을 다 놓은 뒤 판 두께와 양쪽 한 칸까지 비운다 (clear_holes). 그러지 않으면 먼저 깔린 잡음·도형이
구멍을 막아, 구멍의 57%가 막히고 판의 45%가 공간을 완전히 가른다 (check_struct_holes.py, 결함 버전 = beta_struct_v1).

학습 종류 (VARIANTS, train3d_v4.py --train 에서 사용)
  beta_struct_v1 : 결함 버전 (구멍을 안 비움). results_v5_beta_struct*.json, beta_mix 결과가 이 버전이다.
  beta_struct2   : 구멍을 비운 버전.
  beta_stack     : beta_struct2 + 판 묶음 (맵마다 0.7 확률).
  beta_layer     : 판 묶음 + 판 사이 칸막이만 쓰고 잡음을 줄인 버전. 학습 맵의 난이도(우회 크기) 분포를
                   테스트 건물에 맞췄다. 계단실 위치를 짚는 능력보다 먼 칸의 우회 크기 보정이 건물 성능을
                   좌우한다는 진단(V5_RESULTS.md 5-2)에 따른 것이다.
  beta_layer_zig : beta_layer 묶음과 지그재그 묶음(구멍 자리가 판마다 어긋남)을 맵마다 반씩 섞는다.
                   먼 칸의 우회가 포화하는 모양만 배워 미로가 무너진 문제(5-4)를 고치려는 것이다.
요소별 난이도(최적 비용 / 맨해튼)는 viz_struct_maps.py, 구멍 통과 여부는 check_struct_holes.py로 확인한다.
"""
import numpy as np

from maps3d import largest_component
from train3d_v3 import _figures3d


def _count(lo, hi, n, rng):
    """64³ 기준 개수 lo~hi를 맵 크기에 맞춰 줄인다 (--quick의 32³ 대응)."""
    return max(1, int(round(int(rng.integers(lo, hi + 1)) * n / 64)))


def _span(ax, lo, hi, n):
    """ax축만 [lo, hi), 나머지 두 축은 맵 전체인 슬라이스."""
    sl = [slice(0, n)] * 3
    sl[ax] = slice(lo, hi)
    return sl


def _hole(rng, n, ax, p, t, s, uv=None):
    """판 (축 ax, 위치 p, 두께 t)의 s x s 구멍 슬라이스. uv를 안 주면 위치를 뽑는다."""
    h = _span(ax, p, p + t, n)
    for i, a in enumerate(a for a in range(3) if a != ax):
        c = uv[i] if uv is not None else int(rng.integers(1, n - 1 - s))
        h[a] = slice(c, c + s)
    return tuple(h)


def _plates(n, rng, hole=(2, 5)):
    """판 여러 장. 반환: (벽 마스크, [(축, 위치, 두께, [구멍])])."""
    f = np.zeros((n, n, n), bool)
    plates = []
    for _ in range(_count(3, 8, n, rng)):
        ax = int(rng.integers(3))
        t = int(rng.integers(1, 3))
        p = int(rng.integers(3, n - 3 - t))
        f[tuple(_span(ax, p, p + t, n))] = True
        holes = [_hole(rng, n, ax, p, t, int(rng.integers(hole[0], hole[1] + 1))) for _ in range(int(rng.integers(1, 4)))]
        for h in holes:
            f[h] = False
        plates.append((ax, p, t, holes))
    return f, plates


def _stack(n, rng, hole=(2, 5), shared_n=(1, 2), extra=(0, 1), parts=(0, 0), extent=None):
    """판 묶음. 반환: (벽 마스크, 판 목록(_plates와 같은 형식), 칸막이 문 슬라이스 목록).
    shared_n: 공통 구멍 자리 수, extra: 판마다 따로 뽑는 구멍 수, parts: 판 사이 층마다 칸막이 수 (각 범위 양끝 포함).
    extent: (lo, hi)면 묶음이 묶음 축으로 맵의 lo~hi 비율 구간에만 놓이고 나머지는 열린 공간이다 (None = 맵 전체, 예전과 같은 난수 순서)."""
    f = np.zeros((n, n, n), bool)
    ax = int(rng.integers(3))
    gap = int(rng.integers(3, 10))
    lo, hi = 0, n
    if extent is not None:
        L = int(round(n * rng.uniform(*extent)))
        lo = int(rng.integers(0, n - L + 1)); hi = lo + L
    shared = []                                                    # 공통 구멍 자리: (크기, 위치)
    for _ in range(int(rng.integers(shared_n[0], shared_n[1] + 1))):
        s = int(rng.integers(hole[0], hole[1] + 1))
        shared.append((s, [int(c) for c in rng.integers(1, n - 1 - s, 2)]))
    plates = []
    for p in range(lo + int(rng.integers(2, 2 + gap)), min(n - 2, hi), gap):
        f[tuple(_span(ax, p, p + 1, n))] = True
        holes = [_hole(rng, n, ax, p, 1, s, uv) for s, uv in shared if rng.random() < 0.8]
        holes += [_hole(rng, n, ax, p, 1, int(rng.integers(hole[0], hole[1] + 1))) for _ in range(int(rng.integers(extra[0], extra[1] + 1)))]
        if not holes:                                              # 판마다 구멍은 최소 하나
            if shared:
                s, uv = shared[0]
                holes.append(_hole(rng, n, ax, p, 1, s, uv))
            else:                                                  # 공통 자리가 없으면 (지그재그) 따로 뽑는다
                holes.append(_hole(rng, n, ax, p, 1, int(rng.integers(hole[0], hole[1] + 1))))
        for h in holes:
            f[h] = False
        plates.append((ax, p, 1, holes))
    doors = []
    if parts[1] > 0:                                              # 판 사이 층마다 칸막이: 층을 가로지르는 벽 + 문 1~2개
        for (_, p0, _, _), (_, p1, _, _) in zip(plates, plates[1:]):
            for _ in range(int(rng.integers(parts[0], parts[1] + 1))):
                l, o = (int(a) for a in rng.permutation([a for a in range(3) if a != ax]))
                q = int(rng.integers(2, n - 2))
                w = _span(ax, p0 + 1, p1, n)
                w[l] = slice(q, q + 1)
                f[tuple(w)] = True
                for _ in range(int(rng.integers(1, 3))):
                    dw = int(rng.integers(1, 4))
                    c = int(rng.integers(1, n - 1 - dw))
                    d = list(w)
                    d[o] = slice(c, c + dw)
                    f[tuple(d)] = False
                    doors.append(tuple(d))
    return f, plates, doors


def _open_holes(b, plates, n):
    """구멍 자리를 판 두께와 양쪽 한 칸까지 비운다 (잡음·도형·다른 판에 막히지 않게)."""
    for ax, p, t, holes in plates:
        for h in holes:
            hh = list(h)
            hh[ax] = slice(max(0, p - 1), min(n, p + t + 1))
            b[tuple(hh)] = False


def _carve_seg(b, p, q, w):
    """축 하나만 다른 두 점 p, q 사이를 폭 w로 판다."""
    sl = tuple(slice(min(a, c), max(a, c) + w) for a, c in zip(p, q))
    b[sl] = False


def _thick_walls(b, n, rng):
    """b에 두꺼운 벽과 그 안의 꺾인 통로를 더한다 (제자리 수정)."""
    for _ in range(_count(1, 2, n, rng)):
        ax = int(rng.integers(3))
        T = int(rng.integers(max(3, 6 * n // 64), max(4, 16 * n // 64) + 1))
        p = int(rng.integers(2, n - 2 - T))
        b[tuple(_span(ax, p, p + T, n))] = True
        lat = [a for a in range(3) if a != ax]
        for _ in range(int(rng.integers(1, 4))):
            w = int(rng.integers(1, 3))
            a = [int(rng.integers(1, n - 1 - w)) for _ in range(3)]
            a[ax] = p - 1                                           # 벽 바로 바깥에서 시작
            k = p + int(rng.integers(1, max(2, T - w)))              # 벽 안에서 옆으로 꺾는 깊이
            m = [*a]; m[ax] = k
            l = lat[int(rng.integers(2))]
            r = [*m]; r[l] = int(np.clip(m[l] + rng.choice([-1, 1]) * rng.integers(5, 26), 1, n - 1 - w))
            e = [*r]; e[ax] = p + T                                  # 벽 바로 바깥에서 끝
            for s, t in ((a, m), (m, r), (r, e)):
                _carve_seg(b, s, t, w)
    return b


def struct_map(n, rng, noise_scale=0.35, p_plates=0.9, p_walls=0.6, hole=(2, 5), p_stack=0.0, stack=None,
               clear_holes=True, info=None):
    """학습 맵. 최대 연결 영역이 5% 미만이면 다시 뽑는다 (_upath_map과 같은 규칙).
    stack: _stack 인자 dict, 또는 dict 목록 (맵마다 하나를 무작위로 고름).
    info(list)를 주면 판마다 (축, 위치, 두께, [구멍])를 기록한다 (분석용, 맵은 같음)."""
    for _ in range(20):
        plates, doors = [], []
        b = rng.random((n, n, n)) < noise_scale * rng.beta(2, 2)
        b |= _figures3d(n, rng)
        if rng.random() < p_walls:
            _thick_walls(b, n, rng)
        if rng.random() < p_plates:
            f, ps = _plates(n, rng, hole)
            b |= f; plates += ps
        if p_stack and rng.random() < p_stack:
            kw = stack or {}
            if isinstance(kw, list):                                 # 여러 묶음 설정 중 맵마다 하나를 고른다
                kw = kw[int(rng.integers(len(kw)))]
            f, ps, ds = _stack(n, rng, hole, **kw)
            b |= f; plates += ps; doors += ds
        if clear_holes:
            _open_holes(b, plates, n)
            for d in doors:
                b[d] = False
        if largest_component(b).sum() >= 0.05 * n ** 3:
            break
    if info is not None:
        info[:] = plates
    return b


VARIANTS = {'beta_struct_v1': {'clear_holes': False},      # 학습 종류 이름 -> struct_map 인자
            'beta_struct2': {},
            'beta_stack': {'p_stack': 0.7},
            # 판 묶음 + 판 사이 층 칸막이(문 1~2개) + 작은 구멍. 두꺼운 벽·따로 놓는 판은 뺀다.
            # 난이도 분포가 테스트 건물에 맞춰져 있다 (평균 2.31 / 중앙 1.97 / 2 이상 49%, 건물 2.39 / 1.84 / 47%).
            'beta_layer': {'noise_scale': 0.1, 'p_walls': 0.0, 'p_plates': 0.0, 'p_stack': 1.0, 'hole': (2, 3),
                           'stack': {'parts': (3, 6)}},
            # beta_layer의 묶음과 지그재그 묶음(공통 구멍 자리 없이 판마다 구멍 1~2개를 따로 뚫음)을 맵마다 반씩.
            # beta_layer만으로는 먼 칸의 우회가 건물처럼 포화해(맨해튼 45칸 이상에서 약 +64칸), 모델이 미로에서
            # 멀수록 우회를 줄여 탐색이 무너졌다 (V5_RESULTS.md 5-4). 지그재그는 판을 건널 때마다 옆으로 새로 돌아가야 해서
            # 우회가 거리와 함께 계속 커진다 (80칸 이상에서 +157칸).
            # beta_layer의 묶음이 묶음 축으로 맵의 25~100% 구간에만 놓이고 나머지는 열린 공간 (2026-11-20).
            # beta_layer 모델은 장애물이 없는 빈 상자에서도 우회를 15~27칸 예측했다 (probe_open.py, LOG_1120.md).
            # 학습 맵 어디에나 판이 있어 '우회는 늘 크다'를 배웠다고 보고, 구조가 있는 곳에서만 우회가 생기는 맵을 준다.
            'beta_layer_open': {'noise_scale': 0.1, 'p_walls': 0.0, 'p_plates': 0.0, 'p_stack': 1.0, 'hole': (2, 3),
                                'stack': {'parts': (3, 6), 'extent': (0.25, 1.0)}},
            # beta_layer_open + 잡음 밀도를 0.6 x Beta(2,2)(평균 0.3)로 높인 것 (2026-11-20).
            # beta_layer_open 모델은 빈 공간은 고쳤지만 30% 무작위 장애물 맵(검증 random)에서 1079%였다.
            # beta_fig를 섞지 않고, 판이 있는 같은 맵 안에서 '잡음은 큰 우회가 아니다'를 배우게 한다.
            'beta_layer_open_noisy': {'noise_scale': 0.6, 'p_walls': 0.0, 'p_plates': 0.0, 'p_stack': 1.0, 'hole': (2, 3),
                                      'stack': {'parts': (3, 6), 'extent': (0.25, 1.0)}},
            'beta_layer_zig': {'noise_scale': 0.1, 'p_walls': 0.0, 'p_plates': 0.0, 'p_stack': 1.0, 'hole': (2, 3),
                               'stack': [{'parts': (3, 6)}, {'shared_n': (0, 0), 'extra': (1, 2), 'parts': (3, 6)}]}}

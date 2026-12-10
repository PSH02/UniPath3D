"""맥락과 기하를 분리한 학습 맵 생성기 geo_ctx (12-03 밤).

왜 새로 짰나 (LOG_1201.md 9-7, 9-8)
- 기존 학습 생성기는 장애물의 모양과 맥락이 묶여 있었다. 떠 있는 도형은 언제나 평균 50% 잡음 속에만 있었고,
  잡음이 옅은 맵에서는 맵을 가로지르는 판만 우회를 만들었다. 그래서 모델이 기하 대신 "주변 잡음 밀도", "맵을 가로지르는가"
  같은 생성기별 단서를 배웠다. 빈 공간에 떠 있는 구·판을 통째로 무시하는 것이 그 결과다.
- 원칙: 배경과 장애물을 서로 독립으로 뽑는다. 같은 모양·크기의 장애물이 빈 공간, 옅은 잡음, 빽빽한 잡음 속에 모두 나오고,
  떠 있거나, 맵 가장자리에 붙거나, 맵을 가로지르는 경우가 모두 나온다. 그러면 우회를 맞히는 단서는 장애물의 기하뿐이다.
- 특정 평가 맵(Warframe 등)의 통계에 맞추지 않는다. 모양은 일반 기본 도형(상자, 타원체, 판, 막대, 울퉁불퉁한 덩어리,
  한쪽이 열린 오목한 껍데기)이고, 크기와 개수는 넓은 범위에서 고르게 뽑는다.

한 맵을 만드는 절차
1. 배경: 없음(35%), 옅은 잡음(밀도 0.5~8%, 35%), 빽빽한 잡음(밀도 0.6 x Beta(2,2), 30%) 중 하나.
2. 장애물 1~16개. 각 장애물마다 독립으로
   - 모양: 상자, 타원체, 판(두께 1~3), 막대, 덩어리(표면을 부드러운 잡음으로 흔든 공), 오목 껍데기(속이 빈 상자·공에서 한 면을 연 것)
   - 크기: 반지름 2~24칸을 로그 균등으로
   - 놓는 방식: 떠 있음(50%), 맵 가장자리 한 면에 붙음(30%), 맵을 가로지름(20%, 판·막대만. 판에는 구멍 0~3개)
3. 가장 큰 빈 연결 영역이 맵의 5%보다 작으면 다시 뽑는다(_upath_map과 같은 규칙).
"""
import numpy as np
from scipy import ndimage

from maps3d import largest_component

SHAPES = ('box', 'ellipsoid', 'plate', 'rod', 'blob', 'cup')


def _sl(n, c, half):
    """중심 c, 반폭 half를 덮는 맵 안쪽 슬라이스. 그 밖의 칸은 장애물 식을 만족하지 않는다."""
    return tuple(slice(max(0, int(np.floor(ci - hi))), min(n, int(np.ceil(ci + hi)) + 1)) for ci, hi in zip(c, half))


def _G(sl):
    """슬라이스 안의 절대 좌표 격자 (np.ogrid)."""
    return np.ogrid[sl[0], sl[1], sl[2]]


def _center(n, r, mode, rng):
    """떠 있음: 맵 안쪽에 완전히 들어가게. 붙음: 한 면에 닿게."""
    r = np.asarray(r)
    c = np.array([rng.uniform(min(ri, n / 2), max(n - 1 - ri, n / 2)) for ri in r])
    if mode == 'attached':
        ax = int(rng.integers(3))
        side = int(rng.integers(2))
        c[ax] = rng.uniform(-0.5, 0.5) * r[ax] + (0 if side == 0 else n - 1)
    return c


def _ellipsoid(G, c, r):
    return sum(((G[i] - c[i]) / max(r[i], 0.5)) ** 2 for i in range(3)) <= 1.0


def _box(G, c, r):
    return np.abs(G[0] - c[0]) <= r[0], np.abs(G[1] - c[1]) <= r[1], np.abs(G[2] - c[2]) <= r[2]


def _and3(t):
    return t[0] & t[1] & t[2]


def _noise_field(n, rng):
    """덩어리 표면용 부드러운 잡음(평균 0, 표준편차 1). 16^3에서 만들어 키운다."""
    z = ndimage.gaussian_filter(rng.standard_normal((16, 16, 16)), 1.5, mode='wrap')
    z = ndimage.zoom(z, n / 16, order=1)
    return (z - z.mean()) / (z.std() + 1e-6)


def _object(n, rng, noise, r_min=2.0, r_max=24.0):
    """장애물 하나. (슬라이스, 그 안의 막힌 칸 마스크)를 돌려준다. 난수를 뽑는 순서는 12-03 첫 판과 같다."""
    shape = SHAPES[int(rng.integers(len(SHAPES)))]
    R = float(np.exp(rng.uniform(np.log(r_min), np.log(r_max))))
    mode = 'floating' if rng.random() < 0.5 else ('attached' if rng.random() < 0.6 else 'spanning')
    if mode == 'spanning' and shape not in ('plate', 'rod'):
        mode = 'attached'
    if shape == 'plate':
        ax = int(rng.integers(3))
        r = [R * rng.uniform(0.6, 1.4) for _ in range(3)]
        r[ax] = rng.uniform(0.0, 1.0)                        # 두께 1~3칸
        if mode == 'spanning':
            r = [n if i != ax else r[ax] for i in range(3)]
        c = _center(n, r, 'floating' if mode == 'spanning' else mode, rng)
        sl = _sl(n, c, r)
        G = _G(sl)
        f = _and3(_box(G, c, r))
        if mode == 'spanning':                               # 가로지르는 판에는 구멍 0~3개
            for _ in range(int(rng.integers(0, 4))):
                hr = [rng.uniform(1.0, 4.0) for _ in range(3)]
                hr[ax] = 4.0
                hc = [rng.uniform(0, n - 1) for _ in range(3)]
                hc[ax] = c[ax]
                f &= ~_and3(_box(G, hc, hr))
        return sl, f
    if shape == 'rod':
        ax = int(rng.integers(3))
        t = rng.uniform(0.5, 2.0)
        r = [t, t, t]
        r[ax] = n if mode == 'spanning' else R * rng.uniform(1.0, 2.0)
        c = _center(n, r, 'floating' if mode == 'spanning' else mode, rng)
        sl = _sl(n, c, r)
        return sl, _and3(_box(_G(sl), c, r))
    r = [R * rng.uniform(0.6, 1.4) for _ in range(3)]
    c = _center(n, r, mode, rng)
    if shape == 'box':
        sl = _sl(n, c, r)
        return sl, _and3(_box(_G(sl), c, r))
    if shape == 'ellipsoid':
        sl = _sl(n, c, [max(x, 0.5) for x in r])
        return sl, _ellipsoid(_G(sl), c, r)
    if shape == 'blob':
        sl = _sl(n, c, [x * (1.0 + 0.35 * max(float(noise.max()), 0.0)) for x in r])
        G = _G(sl)
        d = np.sqrt(sum(((G[i] - c[i]) / r[i]) ** 2 for i in range(3)))
        return sl, d <= 1.0 + 0.35 * noise[sl]
    # cup: 속이 빈 상자 또는 공에서 한 면 방향을 연다
    t = rng.uniform(1.0, 3.0)
    ri = [max(0.5, x - t) for x in r]
    sl = _sl(n, c, [max(x, 0.5) for x in r])
    G = _G(sl)
    if rng.random() < 0.5:
        shell = _and3(_box(G, c, r)) & ~_and3(_box(G, c, ri))
    else:
        shell = _ellipsoid(G, c, r) & ~_ellipsoid(G, c, ri)
    ax, sgn = int(rng.integers(3)), (1 if rng.random() < 0.5 else -1)
    opening = (sgn * (G[ax] - c[ax]) > ri[ax] * 0.3)
    others = [i for i in range(3) if i != ax]
    opening = opening & (np.abs(G[others[0]] - c[others[0]]) <= ri[others[0]]) & (np.abs(G[others[1]] - c[others[1]]) <= ri[others[1]])
    return sl, shell & ~opening


def geo_map(n, rng, info=None):
    for _ in range(20):
        u = rng.random()
        if u < 0.35:
            dens, bg = 0.0, 'none'
        elif u < 0.70:
            dens, bg = rng.uniform(0.005, 0.08), 'sparse'
        else:
            dens, bg = 0.6 * rng.beta(2, 2), 'dense'
        b = rng.random((n, n, n)) < dens
        noise = _noise_field(n, rng)
        k = int(rng.integers(1, 17))
        for _ in range(k):
            sl, m = _object(n, rng, noise)
            b[sl] |= m
        if largest_component(b).sum() >= 0.05 * n ** 3:
            break
    if info is not None:
        info.update(background=bg, density=float(dens), objects=k)
    return b


def geo_map2(n, rng, info=None, cover=(0.15, 0.45), r_min=4.0, p_bg=(0.30, 0.35, 0.35), max_objects=80):
    """12-03 둘째 판 geo_ctx2 (LOG_1201.md 9-11).

    첫 판(geo_map)은 보정이 필요한 칸(cf* < 0.9)이 12.9%뿐이었다(지금까지 쓰던 생성기 41~57%). 대부분의 정답이 1이라
    sigmoid 출력이 1로 포화되어 학습이 상수 출력으로 굳었다(9-9). 배경과 장애물을 독립으로 뽑는 원칙은 그대로 두고,
    장애물이 맵을 덮는 비율 cover를 먼저 뽑아 그만큼 채운다. 장애물 크기 분포와 덮는 양이 서로 독립이 된다.
    """
    for _ in range(20):
        u = rng.random()
        if u < p_bg[0]:
            dens, bg = 0.0, 'none'
        elif u < p_bg[0] + p_bg[1]:
            dens, bg = rng.uniform(0.005, 0.08), 'sparse'
        else:
            dens, bg = 0.6 * rng.beta(2, 2), 'dense'
        b = rng.random((n, n, n)) < dens
        noise = _noise_field(n, rng)
        target = rng.uniform(*cover)
        obj = np.zeros((n, n, n), bool)
        k = 0
        while k < max_objects and obj.mean() < target:
            sl, m = _object(n, rng, noise, r_min=r_min)
            obj[sl] |= m
            k += 1
        b |= obj
        if largest_component(b).sum() >= 0.05 * n ** 3:
            break
    if info is not None:
        info.update(background=bg, density=float(dens), objects=k, cover=float(obj.mean()))
    return b


def _extent(m):
    """마스크의 축별 폭(막힌 칸이 걸친 칸 수)."""
    out = []
    for i in range(3):
        idx = np.flatnonzero(m.any(axis=tuple(j for j in range(3) if j != i)))
        out.append(int(idx[-1] - idx[0] + 1) if idx.size else 0)
    return out


def geo_map3(n, rng, info=None, cover=(0.05, 0.30), r_min=2.0, r_max=10.0, p_bg=(0.30, 0.35, 0.35),
             max_objects=250, tries=8, max_span=38, max_fail=160):
    """12-04 새벽 셋째 판 (PROTOCOL_generator_1204.md, LOG_1201.md 9-13). 코드 이름 geo_ctx3.

    둘째 판(geo_map2)은 반지름 24칸까지의 장애물이 겹쳐 맵을 덮는 덩어리 하나가 되는 경우가 많았고, 그 맵을 섞은 모델은
    정답 cf*가 1인 최단 경로 위에서도 돌아가야 한다고 예측해 탐색량이 튀었다(9-12). 고친 점
    - 반지름 상한 10칸. 두께가 4칸보다 두꺼운 장애물은 가장 긴 폭이 max_span(맵의 60%)을 넘으면 다시 뽑는다.
    - 장애물끼리 겹치거나 맞닿지 않게 한다(6방향으로 1칸 이상 떨어짐). 맞닿으면 tries번까지 다시 뽑고, 그래도 안 되면 건너뛴다.
      장애물 사이로 빠져나갈 길이 있으므로, 장애물 바로 옆이라도 돌아갈 필요가 없는 칸이 많이 생긴다.
    - 덮는 비율은 5~30%에서 뽑는다. 배경(없음·옅은 잡음·빽빽한 잡음)은 장애물과 독립으로 뽑는다(첫 판과 같은 원칙).
    """
    for _ in range(20):
        u = rng.random()
        if u < p_bg[0]:
            dens, bg = 0.0, 'none'
        elif u < p_bg[0] + p_bg[1]:
            dens, bg = rng.uniform(0.005, 0.08), 'sparse'
        else:
            dens, bg = 0.6 * rng.beta(2, 2), 'dense'
        b = rng.random((n, n, n)) < dens
        noise = np.clip(_noise_field(n, rng), -1.5, 1.5)
        target = rng.uniform(*cover)
        obj = np.zeros((n, n, n), bool)
        near = np.zeros((n, n, n), bool)          # 놓인 장애물과 그 6방향 이웃
        k = fails = 0
        while k < max_objects and fails < max_fail and obj.mean() < target:
            for _ in range(tries):
                sl, m = _object(n, rng, noise, r_min=r_min, r_max=r_max)
                if not m.any():
                    continue
                ext = _extent(m)
                if min(ext) > 4 and max(ext) > max_span:
                    continue
                if (near[sl] & m).any():
                    continue
                obj[sl] |= m
                sl2 = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s in sl)
                tmp = np.zeros(tuple(s.stop - s.start for s in sl2), bool)
                tmp[tuple(slice(s.start - t.start, s.stop - t.start) for s, t in zip(sl, sl2))] = m
                near[sl2] |= ndimage.binary_dilation(tmp)
                k += 1
                break
            else:
                fails += tries
        b |= obj
        if largest_component(b).sum() >= 0.05 * n ** 3:
            break
    if info is not None:
        info.update(background=bg, density=float(dens), objects=k, cover=float(obj.mean()), obj=obj)
    return b

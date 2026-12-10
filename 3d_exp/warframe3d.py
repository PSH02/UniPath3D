"""MovingAI Warframe 3D 복셀 벤치마크 맵을 64^3 조각으로 잘라 6-이웃 평가 문제를 만든다 (12-03 밤).

출처: Brewer & Sturtevant, "Benchmarks for Pathfinding in 3D Voxel Space", SoCS 2018.
      https://movingai.com/benchmarks/voxels.html , 맵 44개(warframe.zip), Open Data Commons Attribution License.
파일 형식: 첫 줄 'voxel X Y Z', 이후 막힌 칸 좌표 'x y z'가 한 줄에 하나.

쓰는 것과 바꾸는 것
- 지형(막힌 칸)만 쓴다. 벤치마크의 문제 파일(.3dscen)은 26-이웃(대각 이동) 전제라 쓰지 않는다.
  문제는 기존 평가와 같은 make_queries(6-이웃, 가장 큰 빈 연결 성분, 맨해튼 20 이상)로 조각 안에서 뽑는다.
  그래서 다른 논문의 Warframe 수치와 직접 비교할 수 없다.
- 맵이 한 변 105~1108칸이라 모델 입력 크기(64^3)로 자른다. 파일 좌표 (x, y, z)를 배열 축 (0, 1, 2)에 그대로 놓는다.
  Warframe의 위쪽 축은 확인하지 않았다(우주 비행 맵이라 중력 방향이 없다). 축을 돌려 보는 변형은 하지 않는다.
- 자르는 규칙(모델 없이 정함, LOCK_warframe_1203.json에 고정):
  맵마다 같은 수의 조각을 만든다. 조각마다 막힌 칸 하나를 균등하게 뽑고, 그 칸이 조각 안의 균등한 위치에 오도록
  모서리를 정한 뒤 맵 범위 안으로 자른다. make_queries가 문제를 정한 수만큼 못 만들면 다시 뽑는다.
  막힌 칸 비율 같은 난이도 조건은 걸지 않는다(벤치마크 그대로의 분포).
  막힌 칸이 맵 부피의 0.1% 안팎이라 균등한 위치에서 자르면 대부분 텅 빈 조각이 된다. 그래서 막힌 칸을 기준점으로 잡는다.
"""
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, 'ext_warframe', 'raw')
CACHE_DIR = os.path.join(HERE, 'ext_warframe', 'cache')
ZIP_SHA256 = 'f3059ab31472bcb2e34020602fb2d3df4b8552904b1dbadf18e819919aef19e7'
SIZE = 64


def map_names():
    return sorted(f[:-len('.3dmap')] for f in os.listdir(RAW_DIR) if f.endswith('.3dmap'))


def load(name, factor=1):
    """(dims (X, Y, Z), 막힌 칸 좌표 int16 [N, 3]). 처음 한 번 텍스트를 읽어 npz로 저장해 둔다.
    factor > 1이면 factor^3 칸 묶음 안에 막힌 칸이 하나라도 있으면 막힌 것으로 보는 거친 격자로 바꾼다."""
    if factor > 1:
        dims, coords = load(name)
        cdims = tuple(-(-d // factor) for d in dims)
        return cdims, np.unique(coords // factor, axis=0).astype(np.int16)
    cache = os.path.join(CACHE_DIR, f'{name}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return tuple(int(v) for v in z['dims']), z['coords']
    with open(os.path.join(RAW_DIR, f'{name}.3dmap'), encoding='ascii') as f:
        head = f.readline().split()
        body = f.read()
    if head[0] != 'voxel' or len(head) != 4:
        raise ValueError(f'{name}: 알 수 없는 머리말 {head}')
    dims = tuple(int(v) for v in head[1:])
    coords = np.fromstring(body, dtype=np.int32, sep=' ').reshape(-1, 3)  # 줄바꿈도 공백으로 읽는다
    if coords.min() < 0 or (coords >= np.array(dims)).any():
        raise ValueError(f'{name}: 맵 범위를 벗어난 좌표')
    coords = coords.astype(np.int16)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache, dims=np.array(dims), coords=coords)
    return dims, coords


def crop(dims, coords, corner, n=SIZE):
    """맵이 n보다 작은 축은 맵 밖 칸을 막힌 칸으로 채운다(배열 경계와 같은 취급)."""
    c = np.asarray(corner)
    inside = np.all((coords >= c) & (coords < c + n), axis=1)
    b = np.zeros((n, n, n), bool)
    for ax in range(3):
        k = dims[ax] - c[ax]
        if k < n:
            sl = [slice(None)] * 3
            sl[ax] = slice(k, None)
            b[tuple(sl)] = True
    p = coords[inside].astype(np.int64) - c
    b[p[:, 0], p[:, 1], p[:, 2]] = True
    return b


def anchored_corner(dims, coords, rng, n=SIZE):
    v = coords[rng.integers(len(coords))].astype(np.int64)
    corner = v - rng.integers(0, n, size=3)
    return np.clip(corner, 0, np.maximum(0, np.array(dims) - n))


def uniform_corner(dims, rng, n=SIZE):
    return np.array([rng.integers(0, max(0, d - n) + 1) for d in dims])


def make_crops(crops_per_map, queries_per_crop, crop_seed0, query_seed0, make_queries, max_tries=1000, factor=1):
    """[(맵 이름, 모서리, blocked, [(start, goal), ...])]. 조각 번호 i = 맵 순번 * crops_per_map + j.
    조각 i의 위치는 crop_seed0 + i, 문제는 query_seed0 + i 시드로 정해진다."""
    out = []
    for mi, name in enumerate(map_names()):
        dims, coords = load(name, factor)
        for j in range(crops_per_map):
            i = mi * crops_per_map + j
            rng = np.random.default_rng(crop_seed0 + i)
            for _ in range(max_tries):
                corner = anchored_corner(dims, coords, rng)
                b = crop(dims, coords, corner)
                qs = make_queries(b, queries_per_crop, seed=query_seed0 + i)
                if len(qs) == queries_per_crop:
                    break
            else:
                raise RuntimeError(f'{name}: {max_tries}번 안에 쓸 수 있는 조각을 못 찾음')
            out.append((name, tuple(int(v) for v in corner), b,
                        [(tuple(int(v) for v in s), tuple(int(v) for v in g)) for s, g in qs]))
    return out


def zip_sha256():
    h = hashlib.sha256()
    with open(os.path.join(RAW_DIR, 'warframe.zip'), 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

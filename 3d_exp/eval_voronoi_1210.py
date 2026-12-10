"""고정 평가: 새 생성 규칙(3D 보로노이 방)에서 UniPath3D (PROTOCOL_voronoi_1210.md, LOCK_voronoi_1210.json). 한 번만 돌린다.
- 맵 시드 13_000_000+, 맵마다 선행 연구 난이도 필터(warframe3d_ref.draw)로 1문제, 1,000문제.
- 문제별 계산(job), 요약(summarize), 학생 추론(student_K)은 eval_locked_1210과 같은 함수를 쓴다.
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import eval_locked_1210 as L  # noqa: E402
import voronoi3d_1210 as VO  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from maps3d import largest_component  # noqa: E402

LOCK_PATH = os.path.join(HERE, 'LOCK_voronoi_1210.json')
OUT = os.path.join(HERE, 'results_voronoi_1210.json')
SEED0, N_MAIN, DRAWS = 13_000_000, 1000, 200


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def main_map(mi, seed0=SEED0):
    seed = seed0 + mi
    b, _ = VO.generate(64, seed)
    cells = np.argwhere(largest_component(b))
    if len(cells) < 100:
        return None
    rng = np.random.default_rng(seed)
    for _ in range(DRAWS):
        st, go, opt, man, ok = R.draw(b, cells, rng)
        if ok:
            return (mi, b, st, go)
    return None


def verdict(s):
    m = s['methods']
    d = s['diff_face_mix_minus_face']
    dw = s['diff_face_mix_minus_wa']
    return dict(goal=bool(m['face_mix']['exp_mean'] <= 0.50 and m['face_mix']['cost_mean'] <= 1.05),
                beats_wa=bool(dw['ci95'][1] < 0),
                learning='정보를 더함' if d['ci95'][1] < 0 else ('해침' if d['ci95'][0] > 0 else '차이 없음'),
                learning_rel_reduction=float(-d['mean'] / m['face']['exp_mean']))


def main(out=OUT, seed0=SEED0, n=N_MAIN, check=True):
    import val_eval as VE
    if os.path.exists(out):
        raise SystemExit(f'{out}가 이미 있다. 고정 평가는 한 번만 돌린다.')
    if check:
        lock = json.load(open(LOCK_PATH, encoding='utf-8'))
        for f, h in lock['files'].items():
            got = sha256(os.path.join(HERE, f))
            if got != h:
                raise SystemExit(f'해시 불일치: {f} {got} != {h}')
        print('해시 확인 통과', flush=True)
    pool = mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2))
    got, mi = [], 0
    while len(got) < n:
        batch = list(range(mi, mi + n - len(got) + 16))
        mi += len(batch)
        got += [r for r in pool.starmap(main_map, [(i, seed0) for i in batch], chunksize=4) if r is not None]
    got = sorted(got, key=lambda r: r[0])[:n]
    qs = [(b, st, go) for _, b, st, go in got]
    print(f'문제 {len(qs)}개, 맵 {got[-1][0] + 1}개 사용', flush=True)
    m = VE.load(os.path.join(HERE, L.STUDENT), 'cuda')
    ks = L.student_K(m, qs)
    res = pool.map(L.job, [(*q, k) for q, k in zip(qs, ks)], chunksize=4)
    pool.close()
    s = L.summarize(res)
    rng = np.random.default_rng(1)
    a = np.array([r['a'][0] for r in res], float)
    dw = np.array([r['face_mix'][0] for r in res], float) / a - np.array([r['wa'][0] for r in res], float) / a
    s['diff_face_mix_minus_wa'] = dict(mean=float(dw.mean()), ci95=L.boot_ci(dw, rng))
    v = verdict(s)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(dict(summary=s, maps_used=int(got[-1][0]) + 1, verdict=v), f, indent=1, ensure_ascii=False)
    for k, x in s['methods'].items():
        print(f'{k}: {100 * x["exp_mean"]:.1f}% {x["exp_mean_ci95"]} cost {100 * (x["cost_mean"] - 1):+.2f}% worse {x["worse_than_astar"]:.3f}')
    print('A*', s['astar_exp_mean'], '이론 하한', s['oracle_bound_mean'], 'BFS', s['face_bfs_visited_mean'])
    print(json.dumps({k: s[k] for k in s if k.startswith('diff')}, ensure_ascii=False))
    print(json.dumps(v, ensure_ascii=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(out=os.path.join(HERE, 'ext_descent', 'smoke_voronoi.json'), seed0=9_200_000, n=20, check=False)
    else:
        main()

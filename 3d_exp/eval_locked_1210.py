"""고정 평가: 면 연결 거친 격자 × 최종 학생 섞기 (PROTOCOL_locked_face_mix_1210.md, LOCK_1210.json). 한 번만 돌린다.

- 실행 전 LOCK_1210.json의 파일 해시를 확인한다. results_locked_1210.json이 있으면 실행하지 않는다.
- 주 문제 묶음: 선행 연구 난이도 필터(warframe3d_ref.draw), 종류마다 1,000문제(맵마다 1문제). 판정에 쓴다.
- 참고 문제 묶음: LOCK_1201 방식(make_queries, 맵 200개 × 5문제). 판정에 쓰지 않는다.
- 지표는 확장 마디 수와 경로 비용뿐이다(시간은 적지 않는다).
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

import maps3d_v3 as V3  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from exp_coarse_face_1204 import face_coarse  # noqa: E402
from maps3d import bfs_dist, largest_component, make_queries  # noqa: E402
from train3d_v3 import astar_h, make_input, manhattan_field  # noqa: E402

LOCK = json.load(open(os.path.join(HERE, 'LOCK_1210.json'), encoding='utf-8'))
OUT = os.path.join(HERE, 'results_locked_1210.json')
STUDENT = 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth'
RULE = LOCK['rule']
KINDS = LOCK['maps']['kinds']
SEED0 = LOCK['maps']['map_seed0']
N_MAIN, DRAWS = 1000, 200
REF_MAPS, REF_Q = 200, 5
METHODS = ('face_mix', 'face', 'student', 'wa')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def main_map(args):
    """주 묶음 맵 하나: 필터를 통과한 문제 1개 또는 None."""
    ki, mi = args
    seed = SEED0 + 100_000 * ki + mi
    b, _ = V3.generate(KINDS[ki], 64, seed=seed, split='test')
    cells = np.argwhere(largest_component(b))
    if len(cells) < 100:
        return None
    rng = np.random.default_rng(seed)
    for _ in range(DRAWS):
        st, go, opt, man, ok = R.draw(b, cells, rng)
        if ok:
            return (mi, b, st, go)
    return None


def ref_map(args):
    ki, mi = args
    seed = SEED0 + 500_000 + 100_000 * ki + mi
    b, _ = V3.generate(KINDS[ki], 64, seed=seed, split='test')
    return [(b, tuple(int(v) for v in st), tuple(int(v) for v in go)) for st, go in make_queries(b, REF_Q, seed=seed)]


def job(args):
    b, st, go, ks16 = args
    d = bfs_dist(b, go)
    M = manhattan_field(go, 64)
    kc, visited = face_coarse(b, go)
    ks = ks16.astype(np.float32)
    hs = {'face_mix': kc * np.power(ks, np.float32(0.25)), 'face': kc, 'student': ks}
    out = {n: astar_h(b, st, go, apply_rule(RULE, M, k.astype(np.float32))) for n, k in hs.items()}
    out['a'] = astar_h(b, st, go, M)
    out['wa'] = astar_h(b, st, go, np.float32(1.5) * M)
    out['opt'] = int(d[st])
    out['visited'] = visited
    return out


def student_K(m, qs):
    import torch
    out = []
    with torch.no_grad():
        for b, st, go in qs:
            cf = m(torch.from_numpy(make_input(b, go, 64))[None].cuda()).float()[0].cpu().numpy()
            out.append(np.maximum(1.0, 1.0 / np.maximum(cf, 1e-3)).astype(np.float16))
    return out


def boot_ci(x, rng, n=2000):
    idx = rng.integers(len(x), size=(n, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def summarize(res):
    rng = np.random.default_rng(0)
    a = np.array([r['a'][0] for r in res], float)
    opt = np.array([r['opt'] for r in res], float)
    er = {n: np.array([r[n][0] for r in res], float) / a for n in METHODS}
    out = dict(n=len(res), astar_exp_mean=float(a.mean()), oracle_bound_mean=float(((opt + 1) / a).mean()),
               face_bfs_visited_mean=float(np.mean([r['visited'] for r in res])), methods={})
    for n in METHODS:
        c = np.array([r[n][1] for r in res], float) / opt
        out['methods'][n] = dict(exp_mean=float(er[n].mean()), exp_mean_ci95=boot_ci(er[n], rng),
                                 exp_median=float(np.median(er[n])),
                                 exp_sum=float(np.array([r[n][0] for r in res], float).sum() / a.sum()),
                                 cost_mean=float(c.mean()), cost_max=float(c.max()), optimal=float((c == 1).mean()),
                                 worse_than_astar=float((er[n] > 1).mean()))
    for other in ('face', 'student'):
        dlt = er['face_mix'] - er[other]
        out[f'diff_face_mix_minus_{other}'] = dict(mean=float(dlt.mean()), ci95=boot_ci(dlt, rng))
    return out


def run_set(pool, m, qs_by_kind):
    out = {}
    for kind, qs in qs_by_kind.items():
        ks = student_K(m, qs)
        res = pool.map(job, [(*q, k) for q, k in zip(qs, ks)], chunksize=4)
        del ks
        out[kind] = summarize(res)
        s = out[kind]['methods']
        print(f'  {kind}: n={len(res)} face_mix {100*s["face_mix"]["exp_mean"]:.1f}% ({100*(s["face_mix"]["cost_mean"]-1):+.2f}%) '
              f'face {100*s["face"]["exp_mean"]:.1f}% student {100*s["student"]["exp_mean"]:.1f}% WA* {100*s["wa"]["exp_mean"]:.1f}%', flush=True)
    return out


def verdict(main):
    goal = {k: bool(v['methods']['face_mix']['exp_mean'] <= 0.50 and v['methods']['face_mix']['cost_mean'] <= 1.05) for k, v in main.items()}
    ci = {k: v['diff_face_mix_minus_face']['ci95'] for k, v in main.items()}
    better = [k for k, c in ci.items() if c[1] < 0]
    worse = [k for k, c in ci.items() if c[0] > 0]
    return dict(goal_by_kind=goal, goal_all=all(goal.values()), learning_better_kinds=better, learning_worse_kinds=worse,
                learning_contributes=bool(len(better) >= 3 and not worse))


def main():
    import torch
    import val_eval as VE
    if os.path.exists(OUT):
        raise SystemExit(f'{OUT}가 이미 있다. 고정 평가는 한 번만 돌린다.')
    for f, h in LOCK['files'].items():
        got = sha256(os.path.join(HERE, f))
        if got != h:
            raise SystemExit(f'해시 불일치: {f} {got} != {h}')
    print('해시 확인 통과', flush=True)
    pool = mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2))
    main_q, draws = {}, {}
    for ki, kind in enumerate(KINDS):
        got, mi = [], 0
        while len(got) < N_MAIN:
            batch = [(ki, mi + j) for j in range(N_MAIN - len(got) + 64)]
            mi += len(batch)
            got += [r for r in pool.map(main_map, batch, chunksize=4) if r is not None]
        got = sorted(got, key=lambda r: r[0])[:N_MAIN]
        draws[kind] = dict(maps_used=int(got[-1][0]) + 1)
        main_q[kind] = [(b, st, go) for _, b, st, go in got]
        print(f'주 묶음 {kind}: 문제 {len(main_q[kind])}개, 맵 {draws[kind]["maps_used"]}개 사용', flush=True)
    ref_q = {}
    for ki, kind in enumerate(KINDS):
        ref_q[kind] = [q for qs in pool.map(ref_map, [(ki, mi) for mi in range(REF_MAPS)], chunksize=4) for q in qs]
    m = VE.load(os.path.join(HERE, STUDENT), 'cuda')
    print('주 묶음 평가', flush=True)
    main_res = run_set(pool, m, main_q)
    print('참고 묶음 평가', flush=True)
    ref_res = run_set(pool, m, ref_q)
    pool.close()
    v = verdict(main_res)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(dict(lock=LOCK, main_set=main_res, main_draws=draws, ref_set=ref_res, verdict=v), f, indent=1, ensure_ascii=False)
    print(json.dumps(v, ensure_ascii=False, indent=1))
    for kind, s in main_res.items():
        print(kind, 'face_mix - face', s['diff_face_mix_minus_face'], '| face_mix - student', s['diff_face_mix_minus_student'],
              '| 이론 하한', round(s['oracle_bound_mean'], 3))


if __name__ == '__main__':
    main()

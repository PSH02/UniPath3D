"""거친 격자 거리로 전역 정보를 더하는 실험 (12-04 아침, LOG_1201.md 9-15, 개발용). Warframe은 쓰지 않는다.

가설: 학습 모델이 맞혀야 하는 cf* = M/D는 목표까지의 장애물 배치 전체에 달린 전역 값이다. 모델은 이것을 국소 모양에서 추정하므로,
학습 맵에서 우회와 함께 나오던 국소 단서(잡음 밀도, 판 묶음 등)를 배우고, 그런 단서가 없는 큰 장애물(빈 공간에 놓인 것)은 놓친다.
생성기를 바꾸면 배우는 단서만 바뀐다(9-9~9-14). 전역 정보를 계산해서 주면 이 문제를 피할 수 있다.
- 거친 격자: 맵을 f^3 칸 묶음으로 줄이고, 묶음 안이 모두 막혔을 때만 막힌 것으로 본다(좁은 틈은 열린 것으로 남아 낙관적).
  목표 묶음에서 BFS를 돌린 거친 거리 dc와 거친 맨해튼 mc로 K_c = max(1, (dc + 1) / (mc + 1)).
- 비교: A*, WA*1.5, 최종 학생(규칙 pow0.80_x1.5), 거친 격자만(같은 규칙에 K_c), 둘을 합침(K = max(K_학생, K_c)),
  거친 격자 우선(K_c > 1인 칸은 K_c, 나머지는 K_학생. 첫 결과를 본 뒤 더한 변형).
벤치: 검증 3종 각 250(고르는 데 씀), 개발 4종 각 30(참고), 빈 공간 장애물 맵(geo_ctx3 배경 없음, 60문제, 선행 연구 필터, 참고).
출력: ext_warframe/exp_coarse_1204.json
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import eval_geoctx_pilot_1203 as E  # noqa: E402
import eval_ratio_stage2_1204 as S2  # noqa: E402
import geo_maps3d as GM  # noqa: E402
import val_eval as VE  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from maps3d import bfs_dist, largest_component  # noqa: E402
from train3d_v3 import astar_h, make_input, manhattan_field  # noqa: E402

STUDENT = 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth'
RULE = 'pow0.80_x1.5'
FS = (2, 4)


def coarse_K(b, go, f):
    n = b.shape[0]
    c = n // f
    cb = b.reshape(c, f, c, f, c, f).all(axis=(1, 3, 5))
    cg = tuple(int(v) // f for v in go)
    cb[cg] = False
    dc = bfs_dist(cb, cg).astype(np.float32)
    mc = manhattan_field(cg, c)
    kc = np.where(dc >= 0, np.maximum(1.0, (dc + 1.0) / (mc + 1.0)), 1.0).astype(np.float32)
    return np.repeat(np.repeat(np.repeat(kc, f, 0), f, 1), f, 2)


def sparse_set():
    qs = []
    s = 0
    while len(qs) < 60:
        info = {}
        b = GM.geo_map3(64, np.random.default_rng(9_960_000 + s), info)
        s += 1
        if info['background'] != 'none':
            continue
        cells = np.argwhere(largest_component(b))
        rng = np.random.default_rng(9_960_000 + s)
        for _ in range(50):
            st, go, opt, man, ok = R.draw(b, cells, rng)
            if ok:
                qs.append((b, st, go))
                break
    return qs


def job(args):
    b, st, go, ks16 = args
    M = manhattan_field(go, 64)
    Ks = ks16.astype(np.float32)
    out = {}
    for f in FS:
        t = time.perf_counter()
        Kc = coarse_K(b, go, f)
        ms = 1000 * (time.perf_counter() - t)
        out[f'거친 격자 f={f}만'] = astar_h(b, st, go, apply_rule(RULE, M, Kc)) + (ms,)
        out[f'학생 + 거친 격자 f={f}'] = astar_h(b, st, go, apply_rule(RULE, M, np.maximum(Ks, Kc))) + (ms,)
        out[f'거친 격자 우선 f={f}'] = astar_h(b, st, go, apply_rule(RULE, M, np.where(Kc > 1.0, Kc, Ks))) + (ms,)
    out['최종 학생'] = astar_h(b, st, go, apply_rule(RULE, M, Ks)) + (0.0,)
    return out


def main():
    import torch
    sets = S2.build_sets()
    sets['빈 공간 장애물 (geo_ctx3 배경 없음)'] = sparse_set()
    flat = [(name, q) for name, qs in sets.items() for q in qs]
    names = np.array([n for n, _ in flat])
    print({k: len(v) for k, v in sets.items()}, flush=True)
    m = VE.load(os.path.join(HERE, STUDENT), 'cuda')
    jobs = []
    with torch.no_grad():
        for _, (b, st, go) in flat:
            cf = m(torch.from_numpy(make_input(b, go, 64))[None].cuda()).float()[0].cpu().numpy()
            K = np.maximum(1.0, 1.0 / np.maximum(cf, 1e-3)).astype(np.float16)
            jobs.append((b, st, go, K))
    del m
    torch.cuda.empty_cache()
    with mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        base = pool.map(E.base_job, [q for _, q in flat], chunksize=2)
        res = pool.map(job, jobs, chunksize=2)
    a = np.array([r['a'] for r in base], float)
    opt = np.array([r['opt'] for r in base], float)
    labels = ['WA*1.5'] + list(res[0])
    E_ = {'WA*1.5': np.array([r['wa'] for r in base], float) / a}
    C_ = {'WA*1.5': np.array([r['wc'] for r in base], float) / opt}
    for l in res[0]:
        E_[l] = np.array([r[l][0] for r in res], float) / a
        C_[l] = np.array([r[l][1] for r in res], float) / opt
    out = dict(sets={}, coarse_ms={f: float(np.mean([r[f'거친 격자 f={f}만'][2] for r in res])) for f in FS})
    for sname in sets:
        i = names == sname
        out['sets'][sname] = {l: dict(exp=float(E_[l][i].mean()), cost=float(C_[l][i].mean()), n_over_2=int((E_[l][i] > 2).sum())) for l in labels}
    vm = {l: float(np.mean([out['sets'][k][l]['exp'] for k in S2.VAL])) for l in labels}
    out['val_mean'] = vm
    with open(os.path.join(HERE, 'ext_warframe', 'exp_coarse_1204.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('거친 격자 BFS 시간(ms):', {f: round(v, 2) for f, v in out['coarse_ms'].items()})
    print('묶음'.ljust(34) + ' | '.join(labels))
    for sname, row in out['sets'].items():
        print(f'{sname:34s}' + ' | '.join(f'{100*row[l]["exp"]:5.1f}% ({100*(row[l]["cost"]-1):+.1f}%, {row[l]["n_over_2"]})' for l in labels))
    print('검증 3종 평균'.ljust(34) + ' | '.join(f'{100*vm[l]:5.1f}%' for l in labels))


if __name__ == '__main__':
    main()

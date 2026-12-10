"""면 연결 거친 격자 휴리스틱 (PROTOCOL_coarse_face_1204.md, 학습 없음). Warframe은 쓰지 않는다.
2칸 묶음을 마디로, 맞닿은 면에 둘 다 빈 원래 칸 쌍이 있을 때만 이웃 묶음을 잇는다. 목표 묶음에서 BFS.
K_c = max(1, (dc + 1) / (mc + 1)), 닿지 않는 묶음은 K_c = 1. 규칙은 pow0.80_x1.5.
비교 값(이전 거친 격자, 최종 학생)은 exp_coarse_1204.json에서 같은 문제로 읽는다. 학습 맵 문제는 diag_indist_1204.train_set()과 같다.
출력: ext_warframe/exp_coarse_face_1204.json
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import diag_indist_1204 as D  # noqa: E402
import eval_geoctx_pilot_1203 as E  # noqa: E402
import eval_ratio_stage2_1204 as S2  # noqa: E402
import exp_coarse_1204 as X  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from train3d_v3 import astar_h, manhattan_field  # noqa: E402

RULE = 'pow0.80_x1.5'
SPARSE = '빈 공간 장애물 (geo_ctx3 배경 없음)'


def face_coarse(b, go, f=2):
    """(K_c 원래 해상도, 방문한 거친 마디 수)."""
    free = ~b
    n = b.shape[0]
    c = n // f
    node = free.reshape(c, f, c, f, c, f).any(axis=(1, 3, 5))
    # 축마다 묶음 i와 i+1 사이 면: 원래 칸 (f*i+f-1, f*i+f) 쌍 중 둘 다 빈 칸이 있으면 열림
    ox = (free[f - 1:n - 1:f] & free[f::f]).reshape(c - 1, c, f, c, f).any(axis=(2, 4))
    oy = (free[:, f - 1:n - 1:f] & free[:, f::f]).reshape(c, f, c - 1, c, f).any(axis=(1, 4))
    oz = (free[:, :, f - 1:n - 1:f] & free[:, :, f::f]).reshape(c, f, c, f, c - 1).any(axis=(1, 3))
    cg = tuple(int(v) // f for v in go)
    dist = np.full((c, c, c), -1, np.int32)
    dist[cg] = 0
    front = np.zeros((c, c, c), bool)
    front[cg] = True
    d = 0
    while front.any():
        d += 1
        nxt = np.zeros_like(front)
        nxt[1:] |= front[:-1] & ox
        nxt[:-1] |= front[1:] & ox
        nxt[:, 1:] |= front[:, :-1] & oy
        nxt[:, :-1] |= front[:, 1:] & oy
        nxt[:, :, 1:] |= front[:, :, :-1] & oz
        nxt[:, :, :-1] |= front[:, :, 1:] & oz
        nxt &= node & (dist < 0)
        dist[nxt] = d
        front = nxt
    mc = manhattan_field(cg, c)
    kc = np.where(dist >= 0, np.maximum(1.0, (dist + 1.0) / (mc + 1.0)), 1.0).astype(np.float32)
    return np.repeat(np.repeat(np.repeat(kc, f, 0), f, 1), f, 2), int((dist >= 0).sum())


def job(args):
    b, st, go = args
    M = manhattan_field(go, 64)
    K, visited = face_coarse(b, go)
    e, c = astar_h(b, st, go, apply_rule(RULE, M, K))
    return e, c, visited


def main():
    sets = S2.build_sets()
    sets[SPARSE] = X.sparse_set()
    sets.update(D.train_set())
    flat = [(name, q) for name, qs in sets.items() for q in qs]
    names = np.array([n for n, _ in flat])
    with mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        base = pool.map(E.base_job, [q for _, q in flat], chunksize=2)
        res = pool.map(job, [q for _, q in flat], chunksize=2)
    a = np.array([r['a'] for r in base], float)
    opt = np.array([r['opt'] for r in base], float)
    e = np.array([r[0] for r in res], float) / a
    c = np.array([r[1] for r in res], float) / opt
    vis = np.array([r[2] for r in res], float)
    with open(os.path.join(HERE, 'ext_warframe', 'exp_coarse_1204.json'), encoding='utf-8') as f:
        ref = json.load(f)['sets']
    with open(os.path.join(HERE, 'ext_warframe', 'diag_indist_1204.json'), encoding='utf-8') as f:
        tref = json.load(f)
    table = {}
    for sname in sets:
        i = names == sname
        row = dict(face=dict(exp=float(e[i].mean()), cost=float(c[i].mean()), n_over_2=int((e[i] > 2).sum()),
                             visited_mean=float(vis[i].mean()), astar_exp_mean=float(a[i].mean())))
        if sname in ref:
            row['old'] = ref[sname]['거친 격자 f=2만']
            row['student'] = ref[sname]['최종 학생']
        else:
            row['old'] = tref[sname]['거친 격자만']
            row['student'] = tref[sname]['최종 학생']
        table[sname] = row
    VAL = S2.VAL
    vm = float(np.mean([table[k]['face']['exp'] for k in VAL]))
    om = float(np.mean([table[k]['old']['exp'] for k in VAL]))
    f1 = vm <= om + 0.01
    f2 = all(table[k]['face']['exp'] - table[k]['old']['exp'] <= 0.05 for k in VAL)
    f3 = all(table[k]['face']['cost'] - table[k]['old']['cost'] <= 0.01 for k in VAL)
    o2 = sum(table[k]['face']['n_over_2'] for k in VAL)
    f4 = o2 <= sum(table[k]['old']['n_over_2'] for k in VAL)
    verdict = dict(val_mean=vm, old_val_mean=om, over2=o2, F1=bool(f1), F2=bool(f2), F3=bool(f3), F4=bool(f4), adopted=bool(f1 and f2 and f3 and f4))
    with open(os.path.join(HERE, 'ext_warframe', 'exp_coarse_face_1204.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(table=table, verdict=verdict), f, indent=1, ensure_ascii=False)
    print(f'검증 평균: 이전 거친 격자 {100*om:.1f}% | 면 연결 {100*vm:.1f}% (2배 넘게 튄 문제 {o2}) | '
          f'F1 {f1} F2 {f2} F3 {f3} F4 {f4} -> {"채택" if verdict["adopted"] else "기각"}')
    print('묶음'.ljust(34) + '면 연결'.ljust(24) + '이전 거친 격자'.ljust(24) + '최종 학생'.ljust(16) + '거친 마디 방문 / A* 확장')
    for k, row in table.items():
        cell = lambda r: (f'{100*r["exp"]:6.1f}% ({100*(r["cost"]-1):+.1f}%)' if 'cost' in r else f'{100*r["exp"]:6.1f}%')
        print(f'{k:34s}' + cell(row['face']).ljust(24) + cell(row['old']).ljust(24) + cell(row['student']).ljust(16)
              + f'{row["face"]["visited_mean"]:7.0f} / {row["face"]["astar_exp_mean"]:7.0f}')


if __name__ == '__main__':
    main()

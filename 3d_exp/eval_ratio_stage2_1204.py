"""2단계 섞는 비율 검증 평가 (PROTOCOL_generator_1204.md). Warframe은 쓰지 않는다.
벤치: 검증 3종 각 250문제(고르는 데 씀), 개발 4종 각 30문제와 인공 맵 probe(참고). 규칙 pow0.80_x1.5, 후처리 없음.
모델: 지금 쓰는 학습 맵만(기준선) 시드 1, 2 / 고친 새 학습 맵(geo_ctx3) 10%, 25%, 50%, 100%(새 학습 맵만, 12-04 00:16 사용자 요청으로 추가) 각 시드 1, 2. 모두 정답 학습 8k.
판정 P1~P4는 프로토콜 그대로 계산한다(두 시드 평균).
출력: ext_warframe/eval_ratio_stage2_1204.json
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import eval_geoctx_pilot_1203 as E  # noqa: E402
import val_eval as VE  # noqa: E402
import maps3d_v3 as V3  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from maps3d import bfs_dist, largest_component  # noqa: E402
from train3d_v3 import make_input, manhattan_field  # noqa: E402
from probe_blob_1203 import shapes, N  # noqa: E402

CONFIGS = {'0%': 'gt_old7_lite_8k', '10%': 'gt_old7_geoctx3_10_lite_8k', '25%': 'gt_old7_geoctx3_25_lite_8k', '50%': 'gt_old7_geoctx3_50_lite_8k',
           '100% (새 학습 맵만)': 'gt_geoctx3_lite_8k'}
SEEDS = (1, 2)
VAL = ['val:val_shafts', 'val:val_tunnels', 'val:random']


def build_sets():
    sets = {('val:' + k): VE.queries(k) for k in VE.VAL_KINDS}
    for ki, kind in enumerate(E.DEV_KINDS):
        qs = []
        for mi in range(30):
            b, _ = V3.generate(kind, 64, seed=9_000_000 + 1000 * ki + mi, split='test')
            cells = np.argwhere(largest_component(b))
            rng = np.random.default_rng(9_000_000 + 1000 * ki + mi)
            for _ in range(200):
                st, go, opt, man, ok = R.draw(b, cells, rng)
                if ok:
                    qs.append((b, st, go))
                    break
        sets['dev:' + kind] = qs
    return sets


def main():
    import torch
    sets = build_sets()
    flat = [(name, q) for name, qs in sets.items() for q in qs]
    names = np.array([n for n, _ in flat])
    print({k: len(v) for k, v in sets.items()}, flush=True)
    out = dict(models={}, probe={}, verdict={})
    with mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        base = pool.map(E.base_job, [q for _, q in flat], chunksize=2)
        opt = np.array([r['opt'] for r in base], float)
        a = np.array([r['a'] for r in base], float)
        wa = np.array([r['wa'] for r in base], float) / a
        per = {}
        for cname, stem in CONFIGS.items():
            for s in SEEDS:
                label = f'{cname} s{s}'
                m = VE.load(os.path.join(HERE, f'ft3d_v5_{stem}_s{s}.pth'), 'cuda')
                jobs = []
                with torch.no_grad():
                    for _, (b, st, go) in flat:
                        cf = m(torch.from_numpy(make_input(b, go, 64))[None].cuda()).float()[0].cpu().numpy()
                        jobs.append((b, st, go, cf.astype(np.float16)))
                    pr = {}
                    goal = (32, 32, 6)
                    for sname, sb in shapes().items():
                        sb = sb.copy(); sb[goal] = False
                        d = bfs_dist(sb, goal); M = manhattan_field(goal, N)
                        valid = (d > 0) & (M > 0)
                        cft = np.where(valid, M / np.maximum(d, 1), 1.0)
                        sh = valid & (cft < 0.9)
                        cf = m(torch.from_numpy(make_input(sb, goal, N))[None].cuda()).float()[0].cpu().numpy()
                        pr[sname] = float((1 - cf[sh]).mean() / (1 - cft[sh]).mean())
                    out['probe'][label] = pr
                del m
                torch.cuda.empty_cache()
                res = pool.map(E.model_job, jobs, chunksize=2)
                e = np.array([r[0] for r in res], float)
                c = np.array([r[1] for r in res], float)
                per[label] = (e / a, c / opt)
                print(f'[{label}] 끝', flush=True)

    table = {}
    for sname in sets:
        i = names == sname
        row = {'WA*1.5': float(wa[i].mean())}
        for label, (r, c) in per.items():
            row[label] = dict(exp=float(r[i].mean()), cost=float(c[i].mean()), n_over_2=int((r[i] > 2).sum()))
        table[sname] = row
    out['table'] = table

    def seedmean(cname, key, sname):
        return float(np.mean([table[sname][f'{cname} s{s}'][key] for s in SEEDS]))

    base_val = {s: np.mean([table[k][f'0% s{s}']['exp'] for k in VAL]) for s in SEEDS}
    base_mean = float(np.mean(list(base_val.values())))
    seed_gap = float(abs(base_val[1] - base_val[2]))
    base_over2 = float(np.mean([sum(table[k][f'0% s{s}']['n_over_2'] for k in VAL) for s in SEEDS]))
    out['baseline'] = dict(val_mean=base_mean, seed_gap=seed_gap, over2=base_over2)
    print(f'기준선(지금 쓰는 학습 맵만) 검증 3종 평균 {100*base_mean:.1f}% | 두 시드 차이 {100*seed_gap:.1f}%p | 2배 넘게 튄 검증 문제 {base_over2:.1f}개', flush=True)
    for cname in CONFIGS:
        if cname == '0%':
            continue
        vm = float(np.mean([seedmean(cname, 'exp', k) for k in VAL]))
        p1 = vm < base_mean and (base_mean - vm) > seed_gap
        p2 = all(seedmean(cname, 'exp', k) - seedmean('0%', 'exp', k) <= 0.05 for k in VAL)
        p3 = all(seedmean(cname, 'cost', k) <= 1.05 for k in VAL)
        over2 = float(np.mean([sum(table[k][f'{cname} s{s}']['n_over_2'] for k in VAL) for s in SEEDS]))
        p4 = over2 <= base_over2
        out['verdict'][cname] = dict(val_mean=vm, P1=bool(p1), P2=bool(p2), P3=bool(p3), P4=bool(p4), over2=over2, passed=bool(p1 and p2 and p3 and p4))
        print(f'{cname}: 검증 3종 평균 {100*vm:.1f}% | P1 {p1} P2 {p2} P3 {p3} P4 {p4} (2배 넘게 튄 문제 {over2:.1f}개) -> {"통과" if p1 and p2 and p3 and p4 else "탈락"}', flush=True)
    passed = {k: v['val_mean'] for k, v in out['verdict'].items() if v['passed']}
    out['pick'] = min(passed, key=passed.get) if passed else None
    print('고른 비율:', out['pick'] or '없음 (새 학습 맵을 쓰지 않는다)', flush=True)

    print('\n묶음별 A* 대비 탐색량 (두 시드 평균, 괄호는 비용 초과)')
    print('묶음'.ljust(18) + 'WA*1.5'.ljust(10) + ''.join(c.ljust(18) for c in CONFIGS))
    for sname in sets:
        print(f'{sname:18s}{100*table[sname]["WA*1.5"]:6.1f}%   ' + ''.join(
            f'{100*seedmean(c, "exp", sname):6.1f}% ({100*(seedmean(c, "cost", sname)-1):+.1f}%)  ' for c in CONFIGS))
    print('\nprobe (보정 회복률, 두 시드 평균)')
    for c in CONFIGS:
        keys = list(out['probe'][f'{c} s1'])
        print(c.ljust(6) + ' | '.join(f'{k.split(" (")[0]} {100*np.mean([out["probe"][f"{c} s{s}"][k] for s in SEEDS]):.0f}%' for k in keys))
    with open(os.path.join(HERE, 'ext_warframe', 'eval_ratio_stage2_1204.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()

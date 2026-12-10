"""geo_ctx 8k 파일럿 비교 (12-03 밤, 개발용 평가. 잠근 평가가 아니다).

모델: A 지금까지 쓰던 학습 생성기 7종(UPath식 2종 + 자체 5종, gt_old7), B geo_ctx만(gt_geoctx), C 7종 + geo_ctx(gt_old7_geoctx), 참고로 최종 학생(증류 48k).
규칙은 모두 최종 학생과 같은 pow0.80_x1.5(h = 1.5·M·K^0.8)로 맞춘다. 후처리 없음.
평가 묶음
- probe: probe_blob_1203.shapes의 인공 맵에서 그림자 칸 보정 회복률
- val: 검증 종류 3종(val_eval.queries와 같은 맵·문제, 앞 20맵 x 5문제)
- dev: 개발 종류 4종(maps3d_v3 test, 시드 9_000_000+, 선행 연구 필터로 맵당 1문제, 종류당 30문제. diag_warframe_1203과 같음)
Warframe은 개발에 쓰지 않는다(12-03 사용자 지시, LOG_1201.md 9-10). 처음 한 번 돌린 판에는 warframe_dev 328문제가 들어 있었고
그 값은 결정에 쓰지 않는다.
출력: ext_warframe/eval_geoctx_pilot_1203.json
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import warframe3d_ref as R  # noqa: E402
import maps3d_v3 as V3  # noqa: E402
import val_eval as VE  # noqa: E402
from maps3d import bfs_dist, largest_component  # noqa: E402
from train3d_v3 import make_input, manhattan_field, astar_h  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from probe_blob_1203 import shapes, N  # noqa: E402

RULE = 'pow0.80_x1.5'
MODELS = {
    'A 지금까지 쓰던 7종(UPath식 2 + 자체 5)': 'ft3d_v5_gt_old7_lite_8k_s1.pth',
    'B geo_ctx만': 'ft3d_v5_gt_geoctx_lite_8k_s1.pth',
    'C 7종 + geo_ctx': 'ft3d_v5_gt_old7_geoctx_lite_8k_s1.pth',
    '최종 학생 (증류 48k, 참고)': 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth',
}
DEV_KINDS = ['building', 'cave', 'maze3d', 'terrain']


def base_job(args):
    b, st, go = args
    d = bfs_dist(b, go)
    M = manhattan_field(go, 64)
    ae, _ = astar_h(b, st, go, M)
    we, wc = astar_h(b, st, go, np.float32(1.5) * M)
    return dict(opt=int(d[st]), a=ae, wa=we, wc=wc)


def model_job(args):
    b, st, go, cf16 = args
    M = manhattan_field(go, 64)
    cf = cf16.astype(np.float32)
    K = np.maximum(np.float32(1.0), np.float32(1.0) / np.maximum(cf, np.float32(1e-3)))
    return astar_h(b, st, go, apply_rule(RULE, M, K))


def build_sets(pool):
    sets = {}
    for kind in VE.VAL_KINDS:
        qs = [q for q in VE.queries(kind)][:100]
        sets['val:' + kind] = qs
    for ki, kind in enumerate(DEV_KINDS):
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


def main(models=None, out_name='eval_geoctx_pilot_1203.json'):
    models = models or MODELS
    import torch

    procs = max(1, (os.cpu_count() or 2) - 2)
    out = dict(rule=RULE, sets={}, probe={})
    with mp.get_context('spawn').Pool(procs) as pool:
        sets = build_sets(pool)
        print({k: len(v) for k, v in sets.items()}, flush=True)
        flat = [(name, q) for name, qs in sets.items() for q in qs]
        base = pool.map(base_job, [q for _, q in flat], chunksize=1)
        names = np.array([n for n, _ in flat])
        opt = np.array([r['opt'] for r in base], float)
        a = np.array([r['a'] for r in base], float)
        res = {'WA*1.5': (np.array([r['wa'] for r in base], float), np.array([r['wc'] for r in base], float))}
        for label, fn in models.items():
            m = VE.load(os.path.join(HERE, fn), 'cuda')
            jobs = []
            with torch.no_grad():
                for _, (b, st, go) in flat:
                    cf = m(torch.from_numpy(make_input(b, go, 64))[None].cuda()).float()[0].cpu().numpy()
                    jobs.append((b, st, go, cf.astype(np.float16)))
                # probe: 떠 있는 장애물 인공 맵
                goal = (32, 32, 6)
                pr = {}
                for sname, sb in shapes().items():
                    sb = sb.copy()
                    sb[goal] = False
                    d = bfs_dist(sb, goal)
                    M = manhattan_field(goal, N)
                    valid = (d > 0) & (M > 0)
                    cft = np.where(valid, M / np.maximum(d, 1), 1.0)
                    sh = valid & (cft < 0.9)
                    cf = m(torch.from_numpy(make_input(sb, goal, N))[None].cuda()).float()[0].cpu().numpy()
                    pr[sname] = float((1 - cf[sh]).mean() / (1 - cft[sh]).mean())
                out['probe'][label] = pr
            del m
            torch.cuda.empty_cache()
            mres = pool.map(model_job, jobs, chunksize=1)
            res[label] = (np.array([r[0] for r in mres], float), np.array([r[1] for r in mres], float))
            print(f'[{label}] 탐색 끝', flush=True)

    for sname in sets:
        i = names == sname
        row = dict(n=int(i.sum()), astar_exp_mean=float(a[i].mean()), oracle_bound=float(((opt[i] + 1) / a[i]).mean()))
        for label, (e, c) in res.items():
            row[label] = dict(exp=float((e[i] / a[i]).mean()), cost=float((c[i] / opt[i]).mean()))
        out['sets'][sname] = row
    with open(os.path.join(HERE, 'ext_warframe', out_name), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    labels = list(res)
    print('묶음'.ljust(20) + ' | '.join(labels))
    for sname, row in out['sets'].items():
        print(f'{sname:20s}' + ' | '.join(f'{100*row[l]["exp"]:5.1f}% ({100*(row[l]["cost"]-1):+.1f}%)' for l in labels))
    print('probe (보정 회복률)')
    for label, pr in out['probe'].items():
        print(f'{label:24s}' + ' | '.join(f'{k.split(" (")[0]} {100*v:.0f}%' for k, v in pr.items()))


if __name__ == '__main__':
    main()

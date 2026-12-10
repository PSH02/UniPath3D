"""Track A-1: 전체 val_3(250q x 3) 추론 캘리브레이션 디커플링 스윕 및 개발 4종(500q x 4) 평가.

- 리키지 방지: 하이퍼파라미터(감쇠/가산 규칙) 선발은 오직 val_3 결과로만 수행한다.
- 추론은 쿼리당 1회만 수행하고, 동일 cf에 대해 여러 캘리브레이션 규칙을 멀티프로세싱으로 평가한다.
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

import maps3d_v3 as V3  # noqa: E402
from maps3d import bfs_dist, make_queries  # noqa: E402
from train3d_v3 import make_input, manhattan_field, astar_h  # noqa: E402
import train3d_v4 as V4  # noqa: E402
import val_eval as VE  # noqa: E402
from fast_geo_open import apply_geo_open_gpu_fused  # noqa: E402

RULES = [
    'orig_x1.5',
    'pow0.90_x1.5',
    'pow0.85_x1.5',
    'pow0.80_x1.5',
    'pow0.75_x1.35',
    'add_b0.5',
    'add_b0.4',
]


def apply_rule(rule, man, K):
    if rule == 'orig_x1.5':
        return np.float32(1.5) * man * K
    if rule == 'pow0.90_x1.5':
        return np.float32(1.5) * man * np.power(K, np.float32(0.90))
    if rule == 'pow0.85_x1.5':
        return np.float32(1.5) * man * np.power(K, np.float32(0.85))
    if rule == 'pow0.80_x1.5':
        return np.float32(1.5) * man * np.power(K, np.float32(0.80))
    if rule == 'pow0.75_x1.35':
        return np.float32(1.35) * man * np.power(K, np.float32(0.75))
    if rule == 'add_b0.5':
        return man * (K + np.float32(0.5))
    if rule == 'add_b0.4':
        return man * (K + np.float32(0.4))
    raise ValueError(f'Unknown rule: {rule}')


def _timed(fn, *args, **kw):
    t = time.perf_counter()
    r = fn(*args, **kw)
    return r, time.perf_counter() - t


def eval_query_rules(args):
    b, st, go, cf, infer_s, rules = args
    size = b.shape[0]
    d = bfs_dist(b, go)
    opt = int(d[st])
    reach = int((d >= 0).sum())
    out = {}
    man, t_h = _timed(manhattan_field, go, size)
    (e, c), t = _timed(astar_h, b, st, go, man)
    out['A*(맨해튼)'] = (e, c, t + t_h)
    (e, c), t = _timed(astar_h, b, st, go, 1.5 * man)
    out['WA*(맨해튼) w=1.5'] = (e, c, t + t_h)

    K, t_k = _timed(lambda: np.maximum(np.float32(1.0), np.float32(1.0) / np.maximum(cf, np.float32(1e-3))))
    for rule in rules:
        h, t_l = _timed(apply_rule, rule, man, K)
        (e, c), t = _timed(astar_h, b, st, go, h)
        out[rule] = (e, c, t + infer_s + t_h + t_k + t_l)
    out['_difficulty'] = opt / max(1.0, float(man[st]))
    return out, opt, reach


def run_infer_and_eval(pool, model_fn, queries_list, rules, label):
    t0 = time.time()
    jobs = []
    for b, st, go in queries_list:
        cf, inf_s = model_fn(b, go)
        jobs.append((b, st, go, cf, inf_s, rules))
    res = pool.map(eval_query_rules, jobs, chunksize=1)
    summ, raw = V4.summarize(res)
    summ['infer_ms'] = float(1000.0 * np.mean([j[4] for j in jobs]))
    dt = time.time() - t0
    print(f'  [{label}] {len(res)}q ({dt:.1f}s, infer={summ["infer_ms"]:.2f}ms)', flush=True)
    for r in rules:
        v = summ[r]
        print(
            f'    {r:14s}: exp {100*v["exp_mean"]:6.1f}% [{100*v["exp_mean_ci95"][0]:.1f}~{100*v["exp_mean_ci95"][1]:.1f}] '
            f'sum {100*v["exp_sum"]:5.1f}% med {100*v["exp_median"]:5.1f}% >1x {100*v["worse_than_astar"]:4.1f}% | '
            f'cost {100*(v["cost_mean"]-1):+5.2f}% (max {v["cost_max"]:.3f}) | time {100*v["time_mean"]:6.1f}%',
            flush=True,
        )
    return summ, raw


def select_rule(val_res, rules):
    feasible = []
    for r in rules:
        costs = [val_res[k][r]['cost_mean'] for k in VE.VAL_KINDS]
        if all(c <= 1.05 for c in costs):
            exps = [val_res[k][r]['exp_mean'] for k in VE.VAL_KINDS]
            feasible.append((max(exps), val_res['val_tunnels'][r]['exp_mean'], r))
    if feasible:
        feasible.sort()
        return feasible[0][2]
    # fallback: minimize worst cost_mean
    return min(rules, key=lambda r: max(val_res[k][r]['cost_mean'] for k in VE.VAL_KINDS))


def main():
    import torch

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    procs = max(1, (os.cpu_count() or 2) - 2)

    student_path = os.path.join(HERE, 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth')
    teacher_paths = [
        os.path.join(HERE, 'ft3d_v5_best_trans_xl_96k_s1.pth'),
        os.path.join(HERE, 'ft3d_v5_best_trans_xl_96k_s2.pth'),
        os.path.join(HERE, 'ft3d_v5_best_trans_xl_96k_s3.pth'),
    ]

    student = VE.load(student_path, dev)
    teachers = [VE.load(p, dev) for p in teacher_paths]

    with torch.no_grad():
        dummy = torch.zeros(1, 3, VE.N, VE.N, VE.N, device=dev)
        student(dummy)
        for tm in teachers:
            tm(dummy)
        if dev == 'cuda':
            apply_geo_open_gpu_fused(torch.ones(1, VE.N, VE.N, VE.N, device=dev), dummy)
            torch.cuda.synchronize()

    def infer_student(b, go):
        x = torch.from_numpy(make_input(b, go, VE.N))[None].to(dev)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            cf = student(x)[0].float().cpu().numpy()
        return cf, time.perf_counter() - t

    def infer_teacher(b, go):
        x = torch.from_numpy(make_input(b, go, VE.N))[None].to(dev)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            ys = torch.stack([tm(x).float() for tm in teachers])
            cf_t = ys.mean(0)
            cf_g, _ = apply_geo_open_gpu_fused(cf_t, x)
            cf = cf_g[0].float().cpu().numpy()
        return cf, time.perf_counter() - t

    val_queries = {k: VE.queries(k) for k in VE.VAL_KINDS}
    dev_queries = {}
    for ki, kind in enumerate(V4.STRUCT_KINDS):
        qs = []
        for mi in range(100):
            b, _ = V3.generate(kind, VE.N, seed=990_000 + 10_000 * ki + mi, split='test')
            for st, go in make_queries(b, 5, seed=mi):
                qs.append((b, tuple(int(v) for v in st), tuple(int(v) for v in go)))
        dev_queries[kind] = qs

    out = {'rules': RULES, 'models': {}}
    with mp.get_context('spawn').Pool(procs) as pool:
        for name, fn in [('student_kd_lite_broad_48k', infer_student), ('teacher_xl_96kx3_geopen', infer_teacher)]:
            print(f'\n=== [{name}] 1) 전체 val_3 (250q x 3) 캘리브레이션 스윕 ===', flush=True)
            val_res, val_raw = {}, {}
            for kind in VE.VAL_KINDS:
                val_res[kind], val_raw[kind] = run_infer_and_eval(pool, fn, val_queries[kind], RULES, kind)

            best_rule = select_rule(val_res, RULES)
            print(f'  >>> [{name}] val_3 기준 자동 선발 규칙: {best_rule}', flush=True)

            dev_rules = ['orig_x1.5'] if best_rule == 'orig_x1.5' else ['orig_x1.5', best_rule]
            print(f'\n=== [{name}] 2) 개발 4종 (500q x 4) 평가 ({dev_rules}) ===', flush=True)
            dev_res, dev_raw = {}, {}
            for kind in V4.STRUCT_KINDS:
                dev_res[kind], dev_raw[kind] = run_infer_and_eval(pool, fn, dev_queries[kind], dev_rules, kind)

            out['models'][name] = {
                'selected_rule': best_rule,
                'val_results': val_res,
                'val_raw': val_raw,
                'dev_results': dev_res,
                'dev_raw': dev_raw,
            }

    out_path = os.path.join(HERE, 'results_calib_1201.json')
    with open(out_path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    os.replace(out_path + '.tmp', out_path)
    print(f'\n[완료] 저장됨: {out_path}', flush=True)


if __name__ == '__main__':
    main()

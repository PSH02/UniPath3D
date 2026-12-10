"""검증 맵 평가 (2026-11-19). 설정을 고를 때 쓰는 세트. 테스트 4종과 겹치지 않는다.

검증 종류: val_shafts, val_tunnels (val_maps3d.py), random (무작위 장애물, 열린 공간에서의 과대추정 확인용).
평가 방식은 train3d_v4.evaluate와 같다 (같은 eval_query, summarize, 가중 1.5 등). 종류마다 50맵 x 5쿼리.

  python val_eval.py stats                     -> 검증·학습·테스트 맵의 기술 통계 (맵을 고치는 데 쓰지 않는다)
  python val_eval.py <모델.pth> [<출력.json>]   -> 검증 평가 결과 json (기본: val_<모델 이름>.json)
"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import maps3d_v3 as V3                                    # noqa: E402
import val_maps3d as VM                                   # noqa: E402
from maps3d import bfs_dist, make_queries                 # noqa: E402
from train3d_v3 import make_input, manhattan_field        # noqa: E402
import train3d_v4 as V4                                   # noqa: E402

N, N_MAPS, N_Q = 64, 50, 5
VAL_KINDS = ('val_shafts', 'val_tunnels', 'random')


def val_map(kind, mi):
    if kind in VM.KINDS:
        return VM.generate(kind, N, seed=mi)
    b, _ = V3.generate(kind, N, seed=880_000 + mi, split='test')    # 테스트 평가 시드(990_000+)와 다른 맵
    return b


def queries(kind):
    out = []
    for mi in range(N_MAPS):
        b = val_map(kind, mi)
        for st, go in make_queries(b, N_Q, seed=mi):
            out.append((b, tuple(int(v) for v in st), tuple(int(v) for v in go)))
    return out


def load(path, dev, head='cf'):
    import torch
    import train3d_trans as T
    T.TARGET = 'log' if head in ('resid', 'add') else 'cf'
    T.SIZE_FOR_MODEL = N
    sd = torch.load(path, map_location='cpu', weights_only=True)
    arch = T.infer_arch_from_state(sd)
    m = T.make_model(arch)
    m.load_state_dict(sd)
    return m.to(dev).eval()


def evaluate(path, out_path, procs, head=None):
    import torch
    if head is None:
        bn = os.path.basename(path)
        head = 'add' if '_add_' in bn else ('resid' if '_resid_' in bn else 'cf')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = load(path, dev, head=head)
    with torch.no_grad():
        m(torch.zeros(1, 3, N, N, N, device=dev))
    res_all, raw_all = {}, {}
    with mp.get_context('spawn').Pool(procs) as pool:     # CUDA를 쓴 부모를 fork하지 않는다 (Codex 코드 검토)
        for kind in VAL_KINDS:
            t0 = time.time()
            jobs = []
            qs = queries(kind)
            if len(qs) != N_MAPS * N_Q:                          # 맵 생성이 작게 끝나 쿼리가 모자라면 결과가 다른 설정과 비교되지 않는다
                raise SystemExit(f'{kind}: 쿼리 {len(qs)}개 (기대 {N_MAPS * N_Q})')
            for b, st, go in qs:
                x = torch.from_numpy(make_input(b, go, N))[None].to(dev)
                if dev == 'cuda': torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.no_grad():
                    cf = m(x)[0].float().cpu().numpy()             # VB.predict, train3d_v4.evaluate와 같은 모양 (N, N, N)
                jobs.append((b, st, go, cf, time.perf_counter() - t, head))
            res = pool.map(V4.eval_query, jobs, chunksize=1)
            summ, raw = V4.summarize(res)
            res_all[kind], raw_all[kind] = summ, raw
            k = '학습 A* x1.5'
            print(f'{kind:12s} {len(res)}쿼리 ({time.time() - t0:.0f}s): 학습 x1.5 평균 {100 * summ[k]["exp_mean"]:.0f}% '
                  f'합계 {100 * summ[k]["exp_sum"]:.0f}% 비용 {100 * (summ[k]["cost_mean"] - 1):+.1f}% | '
                  f'WA* 1.5 평균 {100 * summ["WA*(맨해튼) w=1.5"]["exp_mean"]:.0f}%', flush=True)
    tmp = out_path + '.tmp'                                    # 쓰는 도중 가져가지 않도록 임시 파일에 쓰고 바꾼다
    json.dump(dict(model=os.path.basename(path), kinds=VAL_KINDS, n_maps=N_MAPS, n_queries=N_Q, results=res_all, raw=raw_all),
              open(tmp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(tmp, out_path)
    print('saved', out_path, flush=True)


def _stat(args):
    b, st, go = args
    d = bfs_dist(b, go)
    man = abs(st[0] - go[0]) + abs(st[1] - go[1]) + abs(st[2] - go[2])
    return float(d[st]) / max(1, man), float((~b).mean())


def stats(procs):
    """기술 통계: 빈칸 비율, 난이도(최적 비용 / 맨해튼) 분포. 검증 맵이 학습·테스트 맵과 다른지 보는 용도이며, 이 숫자로 검증 맵을 고치지 않는다."""
    sets = {k: queries(k) for k in VAL_KINDS}
    for tr in ('beta_layer', 'beta_fig'):                  # 학습 맵 (make_sample과 같은 생성)
        q = []
        for i in range(N_MAPS):
            b, go, _ = V4.make_sample(((777, i), N, ((tr, 1.0),), 'v3'))
            b = b.astype(bool)
            for st, g in make_queries(b, N_Q, seed=i):
                q.append((b, tuple(int(v) for v in st), tuple(int(v) for v in g)))
        sets['(학습) ' + tr] = q
    for ki, kind in enumerate(V4.STRUCT_KINDS):              # 테스트 (평가와 같은 시드, 앞 50맵)
        q = []
        for mi in range(N_MAPS):
            b, _ = V3.generate(kind, N, seed=990_000 + 10_000 * ki + mi, split='test')
            for st, g in make_queries(b, N_Q, seed=mi):
                q.append((b, tuple(int(v) for v in st), tuple(int(v) for v in g)))
        sets['(테스트) ' + kind] = q
    print(f'{"":22s} {"쿼리":>5s} {"빈칸":>6s} {"난이도 평균":>9s} {"중앙":>6s} {"1.2 이상":>8s} {"2 이상":>7s}')
    with mp.get_context('spawn').Pool(procs) as pool:
        for name, q in sets.items():
            r = np.array(pool.map(_stat, q, chunksize=4))
            d = r[:, 0]
            print(f'{name:22s} {len(q):5d} {100 * r[:, 1].mean():5.1f}% {d.mean():9.2f} {np.median(d):6.2f} '
                  f'{100 * (d >= 1.2).mean():7.0f}% {100 * (d >= 2).mean():6.0f}%', flush=True)


if __name__ == '__main__':
    procs = max(1, (os.cpu_count() or 2) - 1)
    if sys.argv[1] == 'stats':
        stats(procs)
    else:
        p = sys.argv[1]
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(p)),
                                                                'val_' + os.path.basename(p).replace('.pth', '.json'))
        evaluate(p, out, procs)

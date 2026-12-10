"""시드 앙상블 평가 (2026-11-20, 재학습 없음).

관찰: 같은 설정이라도 시드마다 어느 종류에서 과대추정하는지가 달라진다(LOG_1120.md 6, 8).
과대추정이 시드마다 다른 곳에 생긴다면, 여러 시드의 예측을 합치면 줄어든다.
  max  : cf의 최댓값 = h의 최솟값. 모든 시드가 우회를 예측한 곳에서만 우회가 남는다.
  mean : cf의 평균.
평가는 train3d_v4.evaluate(테스트 4종, 같은 맵·쿼리)와 val_eval(검증 3종)를 그대로 쓴다.
추론 시간은 모델 수만큼 늘어난다(확장 노드 수 비교가 주 목적).

  python ens_eval.py <이름> <max|mean> <모델.pth> [<모델.pth> ...] [--geo_open]
  -> results_v5_ens_<이름>.json, val_results/val_ft3d_v5_ens_<이름>.json
"""
import json, os, sys, time
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train3d_v4 as V4                                      # noqa: E402
import val_eval as VE                                        # noqa: E402
from train3d_v3 import make_input                            # noqa: E402


def apply_geo_open_cf(cf, b, go):
    """6-이웃이 모두 빈칸인 개방 공간 내부 칸에만 2회 측지 평활화(벽 미통과)를 적용해 보정계수 cf로 되돌린다."""
    K = (1.0 / np.maximum(cf, 1e-3)).astype(np.float32)
    free = ~b
    valid = free.copy()
    valid[go] = False
    def _pass(arr):
        v = valid.astype(np.float32); kv = arr * v; s = kv.copy(); c = v.copy()
        for ax in (0, 1, 2):
            sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
            s[tuple(sl0)] += kv[tuple(sl1)]; c[tuple(sl0)] += v[tuple(sl1)]
            s[tuple(sl1)] += kv[tuple(sl0)]; c[tuple(sl1)] += v[tuple(sl0)]
        return np.where(valid, s / np.maximum(c, 1.0), arr).astype(np.float32)
    g2 = _pass(_pass(K))
    interior = free.copy()
    for ax in (0, 1, 2):
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        interior[tuple(sl0)] &= free[tuple(sl1)]
        interior[tuple(sl1)] &= free[tuple(sl0)]
    K_out = np.where(interior & valid, g2, K)
    return (1.0 / np.maximum(K_out, 1.0)).astype(np.float32)


def make_ens(paths, mode, dev):
    import torch

    class Ens(torch.nn.Module):
        def __init__(self, ms):
            super().__init__()
            self.ms = torch.nn.ModuleList(ms)

        def forward(self, x):
            ys = torch.stack([m(x).float() for m in self.ms])
            return ys.max(0).values if mode == 'max' else ys.mean(0)

    return Ens([VE.load(p, dev) for p in paths]).to(dev).eval()


def save(path, d):
    json.dump(d, open(path + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(path + '.tmp', path)


def main():
    import torch
    argv = [x for x in sys.argv[1:] if x != '--geo_open']
    geo_open = '--geo_open' in sys.argv[1:]
    name, mode, paths = argv[0], argv[1], argv[2:]
    assert mode in ('max', 'mean') and paths
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = make_ens(paths, mode, dev)
    a = SimpleNamespace(size=VE.N, gen='v3', eval_maps=100, eval_queries=5, eval_split='test', h_snap=None, head='cf')
    procs = max(1, (os.cpu_count() or 2) - 2)
    info = dict(models=[os.path.basename(p) for p in paths], mode=mode, geo_open=geo_open)
    with Pool(procs) as pool:
        t0 = time.time()
        if not geo_open:
            res, raw = V4.evaluate(m, a, None, dev, pool)
        else:
            # geo_open 후처리 포함 개발 테스트 4종 평가
            import maps3d_v3 as V3
            from maps3d import make_queries
            with torch.no_grad():
                m(torch.zeros(1, 3, a.size, a.size, a.size, device=dev))
            res, raw = {}, {}
            for ki, kind in enumerate(V4.STRUCT_KINDS):
                jobs = []
                for mi in range(a.eval_maps):
                    b, _ = V3.generate(kind, a.size, seed=990_000 + 10_000 * ki + mi, split=a.eval_split)
                    for st, go in make_queries(b, a.eval_queries, seed=mi):
                        st, go = tuple(int(v) for v in st), tuple(int(v) for v in go)
                        x = torch.from_numpy(make_input(b, go, a.size))[None].to(dev)
                        if dev == 'cuda': torch.cuda.synchronize()
                        t_inf = time.perf_counter()
                        with torch.no_grad():
                            cf = m(x)[0].float().cpu().numpy()
                        cf = apply_geo_open_cf(cf, b, go)
                        jobs.append((b, st, go, cf, time.perf_counter() - t_inf, 'cf'))
                res[kind], raw[kind] = V4.summarize(pool.map(V4.eval_query, jobs, chunksize=1))
        save(os.path.join(HERE, f'results_v5_ens_{name}.json'), dict(ensemble=info, results=res, raw=raw))
        print(f'test {time.time() - t0:.0f}s', flush=True)
        vr, vraw = {}, {}
        for kind in VE.VAL_KINDS:
            jobs = []
            for b, st, go in VE.queries(kind):
                x = torch.from_numpy(make_input(b, go, VE.N))[None].to(dev)
                if dev == 'cuda': torch.cuda.synchronize()
                t_inf = time.perf_counter()
                with torch.no_grad():
                    cf = m(x)[0].float().cpu().numpy()
                if geo_open:
                    cf = apply_geo_open_cf(cf, b, go)
                inf_s = time.perf_counter() - t_inf
                jobs.append((b, st, go, cf, inf_s, 'cf'))
            vr[kind], vraw[kind] = V4.summarize(pool.map(V4.eval_query, jobs, chunksize=1))
        save(os.path.join(VE.HERE, 'val_results', f'val_ft3d_v5_ens_{name}.json'),
             dict(ensemble=info, kinds=VE.VAL_KINDS, results=vr, raw=vraw))
    import summarize_1119 as S
    r = S.load(f'ens_{name}')
    print(f'ens_{name} ({mode}, {len(paths)}개): ' + '  '.join(
        f'{k} {100 * r[k]["mean"]:.0f}/{100 * r[k]["pooled"]:.0f} +{100 * r[k]["cost"]:.1f}%' for k in S.VAL + S.TEST if k in r))


if __name__ == '__main__':
    main()

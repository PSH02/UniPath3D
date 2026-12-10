"""run_1119 결과 요약: 설정마다 시드별 값과 시드 평균(최소~최대)을 낸다.

지표 (모두 학습 A* x1.5 기준, A* 대비)
  평균: 쿼리별 확장 비율의 평균 (계획서 지표)
  합계: 확장 노드 합 / A* 확장 노드 합
  기하: 쿼리별 비율의 기하평균
  비용: 경로 비용 평균 (+%)
검증 3종(val_shafts, val_tunnels, random)으로 설정을 고르고, 테스트 4종은 참고로만 본다.

  python summarize_1119.py [설정이름 ...]     (기본: 결과가 있는 모든 설정)
"""
import glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = '학습 A* x1.5'
VAL = ('val_shafts', 'val_tunnels', 'random')
TEST = ('building', 'cave', 'maze3d', 'terrain')


def metrics(res, raw):
    s = res[M]
    e = np.asarray(raw[M]['exp'], float)
    return dict(mean=s['exp_mean'], pooled=s['exp_sum'], geo=float(np.exp(np.log(np.maximum(e, 1e-6)).mean())),
                cost=s['cost_mean'] - 1)


def load(name):
    """name: run 이름(예: beta_layer_cons0.1_s1) -> {kind: metrics}"""
    out = {}
    t = os.path.join(HERE, f'results_v5_{name}.json')
    v = os.path.join(HERE, 'val_results', f'val_ft3d_v5_{name}.json')
    for path in (t, v):
        if os.path.exists(path):
            d = json.load(open(path, encoding='utf-8'))
            for k in d['results']:
                out[k] = metrics(d['results'][k], d['raw'][k])
    return out


def configs():
    cfg = {}
    for p in glob.glob(os.path.join(HERE, 'results_v5_*_s[0-9]*.json')):
        name = os.path.basename(p)[len('results_v5_'):-len('.json')]
        base, seed = re.match(r'(.*)_s(\d+)$', name).groups()
        cfg.setdefault(base, []).append(int(seed))
    return {k: sorted(v) for k, v in sorted(cfg.items())}


def fmt(vals, pct=True):
    a = np.asarray(vals, float) * 100
    if len(a) == 1:
        return f'{a[0]:6.0f}'
    return f'{a.mean():5.0f}({a.min():.0f}~{a.max():.0f})'


def main():
    want = sys.argv[1:]
    for base, seeds in configs().items():
        if want and base not in want:
            continue
        runs = {s: load(f'{base}_s{s}') for s in seeds}
        print(f'\n## {base}  시드 {seeds}')
        print(f'{"종류":12s} {"n":>2s} {"평균%":>16s} {"합계%":>16s} {"기하%":>16s} {"비용+%":>14s}')
        for k in VAL + TEST:
            rs = [r[k] for r in runs.values() if k in r]
            if not rs:
                continue
            tag = '' if k in VAL else ' (테스트)'
            print(f'{k + tag:12s} {len(rs):2d} {fmt([r["mean"] for r in rs]):>16s} {fmt([r["pooled"] for r in rs]):>16s} '
                  f'{fmt([r["geo"] for r in rs]):>16s} {fmt([r["cost"] for r in rs]):>14s}')
        print('시드별 평균%: ' + '  '.join(
            f's{s}[' + ' '.join(f'{k[:4]}{100 * r[k]["mean"]:.0f}' for k in VAL + TEST if k in r) + ']' for s, r in runs.items()))


if __name__ == '__main__':
    main()

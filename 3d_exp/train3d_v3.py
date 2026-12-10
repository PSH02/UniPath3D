"""HANDOFF6 (1시간 실험): 생성기 v2 + 데이터 양 비교 — 고정 1,600개 vs 매 스텝 새로 만드는 데이터(스트리밍).

질문
  1) 데이터를 많이(새 맵을 계속) 보여주면, 학습에 없던 조건(건물 평가 전용 파라미터)과
     학습에 없던 종류(3D 미로)에서 탐색량이 줄어드는가?
  2) v2 생성기(수직 계단실)에서 학습 휴리스틱의 이득은 얼마인가?

학습: 기본 trans = 작은 UNet + 최하단 8³ 토큰 트랜스포머 3층 (TransPath/UPath식 인코더-트랜스포머-디코더, 긴 스킵 연결,
      학습 위치 임베딩, 벽·목표 칸을 뺀 L2 손실). --arch small 이면 트랜스포머 없는 UNet. CF를 MSE로, 8,000스텝, 배치 8 (오전 실험과 같은 설정).
학습 데이터 (v2, split='train'): 건물 60%, 지형 15%, 동굴 15%, 무작위 10%.  ※ 3D 미로는 학습에서 뺀다(처음 보는 종류).
조건:  fixed  = 시작 전에 1,600개를 만들어 반복 사용 (오전 실험과 같은 양)
       stream = CPU 프로세스들이 계속 새 샘플을 만들고, 학습은 매 스텝 새 샘플을 우선 사용
                (생성이 학습보다 느리면 최근 샘플 2,000개 버퍼에서 재사용, 그 비율을 기록)
평가 (최단 경로를 고집하지 않는 설정, subopt.py와 같은 방식):
  building_test  : 건물, 평가 전용 파라미터 (학습에 없는 층 높이·계단실 수 등)
  building_train : 건물, 학습용 파라미터의 새 맵 (분포 안 기준)
  maze3d         : 3D 미로 (종류 자체가 처음)
  각 20맵 × 5쿼리 = 100쿼리. 방법: A*(맨해튼) 기준, 학습 A* ×1.0/×1.2/×1.5, 학습 GBFS. 지표: A* 대비 탐색량, 경로 비용 비율.

사용 (데스크톱, 폴더 3d_exp에서):
  python train3d_v3.py --cond fixed           # -> results_v3_trans_fixed.json
  python train3d_v3.py --cond stream          # -> results_v3_trans_stream.json
  python train3d_v3.py --cond stream --arch small   # (시간 남으면) 트랜스포머 없는 비교
  python train3d_v3.py --cond fixed --quick   # 동작 확인용(몇 분 이내)

추가 (2026-10-09, UPath 논문 반영): --mix
  default  = 위 학습 데이터 (기존 실험과 같음, 결과 파일 이름도 그대로)
  beta     = UPath의 Beta 맵: 지도마다 장애물 밀도 ρ ~ Beta(2,2)를 뽑아 칸마다 확률 ρ로 막음
  beta_fig = UPath의 Beta-Figures 맵: Beta 노이즈 + 무작위 도형(상자·구·십자). UPath에서 처음 보는 지도에 가장 잘 일반화됨.
             (논문 식은 '∧'로 적혀 있지만 Figure 2를 보면 장애물 = 도형 OR 노이즈라서 그쪽을 따름)
  beta/beta_fig는 학습에 건물·미로·지형·동굴을 전혀 쓰지 않으므로, 세 평가 세트가 모두 '처음 보는 종류'가 된다.
  결과: results_v3_{arch}_{cond}_{mix}.json
  python train3d_v3.py --cond stream --mix beta_fig
"""
import argparse, heapq, json, os, sys, time
from collections import deque
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import maps3d_v2 as V2                                   # noqa: E402
from maps3d import bfs_dist, largest_component, make_queries   # noqa: E402

MIXES = {
    'default': [('building', 0.60), ('terrain', 0.15), ('cave', 0.15), ('random', 0.10)],
    'beta': [('beta', 1.0)],
    'beta_fig': [('beta_fig', 1.0)],
}
LOG = os.path.join(HERE, 'log_v3.txt')


def mix_tag(a):
    """기본 데이터면 빈 문자열 (기존 결과·체크포인트 이름 유지), 아니면 '_beta' 같은 접미사."""
    return '' if a.mix == 'default' else f'_{a.mix}'


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(s + '\n')


# ------------------------------------------------------------------ 데이터
def _figures3d(n, rng):
    """무작위 위치·크기의 상자, 구, 십자(세 축 막대) 4~14개 (64³ 기준, 크기에 따라 개수 조절)."""
    f = np.zeros((n, n, n), bool)
    X, Y, Z = np.ogrid[:n, :n, :n]
    for _ in range(max(2, int(round(int(rng.integers(4, 15)) * (n / 64) ** 2)))):
        shape = int(rng.integers(3))
        r = int(rng.integers(3, max(4, n // 7) + 1))
        c = rng.integers(0, n, 3)
        lo, hi = np.maximum(c - r, 0), np.minimum(c + r + 1, n)
        if shape == 0:                                   # 상자
            f[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        elif shape == 1:                                 # 구
            f |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= r * r
        else:                                            # 십자: 세 축 방향 막대
            t = max(1, r // 3)
            tl, th = np.maximum(c - t, 0), np.minimum(c + t + 1, n)
            f[lo[0]:hi[0], tl[1]:th[1], tl[2]:th[2]] = True
            f[tl[0]:th[0], lo[1]:hi[1], tl[2]:th[2]] = True
            f[tl[0]:th[0], tl[1]:th[1], lo[2]:hi[2]] = True
    return f


def _upath_map(kind, n, rng):
    """UPath식 학습 맵 (3D). 밀도가 높아 빈칸이 거의 다 끊긴 맵(최대 연결 영역 < 5%)은 다시 뽑는다."""
    for _ in range(20):
        b = rng.random((n, n, n)) < rng.beta(2, 2)
        if kind == 'beta_fig':
            b |= _figures3d(n, rng)
        if largest_component(b).sum() >= 0.05 * n ** 3:
            break
    return b


def make_sample(args):
    """(seed, size, mix) -> (벽 uint8, 목표, 거리 int16). 학습용 파라미터만 사용.
    mix는 인자로 넘긴다 (Windows의 multiprocessing은 자식 프로세스에서 전역 변수 변경을 보지 못함)."""
    seed, size, mix = args
    rng = np.random.default_rng(seed)
    kinds, w = zip(*MIXES[mix])
    kind = kinds[rng.choice(len(kinds), p=np.array(w) / sum(w))]
    if kind in ('beta', 'beta_fig'):
        b = _upath_map(kind, size, rng)
    else:
        b, _ = V2.generate(kind, size, seed=int(rng.integers(1 << 31)), split='train')
    cells = np.argwhere(largest_component(b))
    goal = tuple(int(v) for v in cells[rng.integers(len(cells))])
    d = bfs_dist(b, goal).astype(np.int16)
    return b.astype(np.uint8), goal, d


def manhattan_field(goal, size):
    ax = [np.abs(np.arange(size) - goal[i]) for i in range(3)]
    return (ax[0][:, None, None] + ax[1][None, :, None] + ax[2][None, None, :]).astype(np.float32)


def make_input(blocked, goal, size):
    g = np.zeros(blocked.shape, np.float32); g[goal] = 1.0
    return np.stack([blocked.astype(np.float32), g, manhattan_field(goal, size) / (3.0 * size)])


def to_batch(samples, size, dev):
    import torch
    X = np.stack([make_input(b, g, size) for b, g, _ in samples])
    M = np.stack([manhattan_field(g, size) for _, g, _ in samples])
    D = np.stack([d for _, _, d in samples]).astype(np.float32)
    valid = (D > 0) & (M > 0)
    cf = np.where(valid, M / np.maximum(D, 1), 1.0).astype(np.float32)
    return (torch.from_numpy(X).to(dev), torch.from_numpy(cf).to(dev), torch.from_numpy(valid).to(dev))


# ------------------------------------------------------------------ 학습
def train(a, dev, pool):
    import torch
    import train3d_trans as T                          # small / trans 둘 다 정의됨 (trans = UNet + 8³ 토큰 트랜스포머 3층)
    T.TARGET = 'cf'; T.SIZE_FOR_MODEL = a.size
    m = T.make_model(a.arch).to(dev)
    log(f'  model {a.arch}: {sum(p.numel() for p in m.parameters()):,} params')
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    if a.cond == 'fixed':
        data = pool.map(make_sample, [(s, a.size, a.mix) for s in range(a.n_fixed)], chunksize=4)
        log(f'fixed dataset: {len(data)} samples ({time.time() - t0:.0f}s)')
    else:
        pending, ring, next_seed = deque(), deque(maxlen=2000), 10_000_000
        for _ in range(a.prefetch):
            pending.append(pool.apply_async(make_sample, ((next_seed, a.size, a.mix),))); next_seed += 1
        fresh_used = reused = 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        if a.cond == 'fixed':
            batch = [data[i] for i in rng.choice(len(data), size=a.bs, replace=False)]
        else:
            batch = []
            while pending and pending[0].ready() and len(batch) < a.bs:
                s = pending.popleft().get(); ring.append(s); batch.append(s); fresh_used += 1
                pending.append(pool.apply_async(make_sample, ((next_seed, a.size, a.mix),))); next_seed += 1
            if len(ring) < a.bs:                      # 시작 직후: 버퍼가 찰 때까지 기다림
                while len(batch) < a.bs:
                    s = pending.popleft().get(); ring.append(s); batch.append(s); fresh_used += 1
                    pending.append(pool.apply_async(make_sample, ((next_seed, a.size, a.mix),))); next_seed += 1
            while len(batch) < a.bs:
                batch.append(ring[rng.integers(len(ring))]); reused += 1
        x, y, mask = to_batch(batch, a.size, dev)
        pred = m(x)
        loss = ((y - pred)[mask] ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0 or step == a.steps:
            el = time.time() - t0
            extra = '' if a.cond == 'fixed' else f' | 새 샘플 {fresh_used}개, 재사용 {reused}개 ({100 * fresh_used / max(1, fresh_used + reused):.0f}% 새것)'
            log(f'  {a.cond} step {step}/{a.steps} loss {loss.item():.5f} ({el:.0f}s, {1000 * el / step:.0f} ms/step){extra}')
    info = dict(train_s=time.time() - t0)
    if a.cond == 'stream':
        info.update(fresh=fresh_used, reused=reused, unique_samples=fresh_used)
        for p in pending:                              # 남은 작업 정리
            try: p.get(timeout=60)
            except Exception: pass
    else:
        info.update(unique_samples=len(data))
    torch.save(m.state_dict(), os.path.join(HERE, f'ft3d_v3_{a.arch}_{a.cond}{mix_tag(a)}{"_quick" if a.quick else ""}.pth'))  # --quick이 본 모델을 덮어쓰지 않게
    return m, info


# ------------------------------------------------------------------ 평가
def astar_h(blocked, start, goal, h, greedy=False):
    """6방향 단위비용. greedy=False: f=g+h, 재오픈 허용 / True: GBFS(f=h, 재방문 없음). (확장 수, 경로 비용)"""
    n = blocked.shape[0]
    gbest = {start: 0}; heap = [(float(h[start]), 0, start)]; exp = 0
    while heap:
        _, neg, c = heapq.heappop(heap); g = -neg
        if not greedy and g > gbest[c]:
            continue
        exp += 1
        if c == goal:
            return exp, g
        x, y, z = c
        for nx, ny, nz in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            if not (0 <= nx < n and 0 <= ny < n and 0 <= nz < n) or blocked[nx, ny, nz]:
                continue
            j = (nx, ny, nz); gj = g + 1
            if greedy:
                if j in gbest: continue
                gbest[j] = gj; heapq.heappush(heap, (float(h[j]), -gj, j))
            elif gj < gbest.get(j, 1 << 30):
                gbest[j] = gj; heapq.heappush(heap, (gj + float(h[j]), -gj, j))
    return exp, -1


SCALES = [1.0, 1.2, 1.5]


def eval_query(args):
    b, st, go, opt, cf = args
    size = b.shape[0]
    man = manhattan_field(go, size)
    be, _ = astar_h(b, st, go, man)
    hl = np.maximum(man, man / np.maximum(cf, 1e-3))
    r = {'A*(맨해튼)': (1.0, 1.0)}
    for s in SCALES:
        e, c = astar_h(b, st, go, s * hl); r[f'학습 A* x{s}'] = (e / be, c / opt)
    e, c = astar_h(b, st, go, hl, greedy=True); r['학습 GBFS'] = (e / be, c / opt)
    return be, r


EVAL_SETS = [('building_test', 'building', 'test'), ('building_train', 'building', 'train'), ('maze3d', 'maze3d', 'train')]


def evaluate(m, a, dev, pool):
    import torch
    m.eval()
    out = {}
    for name, kind, split in EVAL_SETS:
        jobs, inf_t = [], 0.0
        for mi in range(a.eval_maps):
            b, _ = V2.generate(kind, a.size, seed=777_000 + 31 * mi + len(name), split=split)
            for st, go in make_queries(b, a.eval_queries, seed=mi):
                opt = int(bfs_dist(b, go)[st])
                x = torch.from_numpy(make_input(b, go, a.size))[None].to(dev)
                if dev == 'cuda': torch.cuda.synchronize()
                t = time.time()
                with torch.no_grad():
                    cf = m(x)[0].float().cpu().numpy()
                inf_t += time.time() - t
                jobs.append((b, st, go, opt, cf))
        res = pool.map(eval_query, jobs, chunksize=1)
        keys = list(res[0][1].keys())
        summ = {'queries': len(res), 'astar_expansions_mean': float(np.mean([be for be, _ in res])),
                'infer_ms': 1000 * inf_t / max(1, len(jobs))}
        for k in keys:
            e = np.array([r[k][0] for _, r in res]); c = np.array([r[k][1] for _, r in res])
            summ[k] = dict(exp_mean=float(e.mean()), exp_median=float(np.median(e)),
                           cost_mean=float(c.mean()), cost_max=float(c.max()))
        out[name] = summ
        log(f'  eval {name}: {len(res)} queries, A* 평균 {summ["astar_expansions_mean"]:.0f} 노드, 추론 {summ["infer_ms"]:.1f} ms')
        for k in keys[1:]:
            v = summ[k]
            log(f'    {k:12s} 탐색 평균 {100 * v["exp_mean"]:6.1f}% 중앙 {100 * v["exp_median"]:6.1f}% | 비용 평균 {v["cost_mean"]:.3f} 최악 {v["cost_max"]:.3f}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=['fixed', 'stream'], required=True)
    ap.add_argument('--arch', choices=['trans', 'small'], default='trans')
    ap.add_argument('--mix', choices=list(MIXES), default='default', help='학습 데이터 종류 (위 설명 참고)')
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--n_fixed', type=int, default=1600)
    ap.add_argument('--prefetch', type=int, default=256)
    ap.add_argument('--eval_maps', type=int, default=20)
    ap.add_argument('--eval_queries', type=int, default=5)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.quick:
        a.size, a.steps, a.n_fixed, a.prefetch, a.eval_maps, a.eval_queries = 32, 40, 32, 16, 2, 2
    a.out = a.out or f'results_v3_{a.arch}_{a.cond}{mix_tag(a)}{"_quick" if a.quick else ""}.json'
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log('=== v3 run', vars(a), dev)
    with Pool(a.procs) as pool:
        m, info = train(a, dev, pool)
        log('  train done', info)
        res = evaluate(m, a, dev, pool)
    json.dump(dict(args=vars(a), train=info, results=res), open(os.path.join(HERE, a.out), 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)
    log('=== ALL DONE', a.out)


if __name__ == '__main__':
    main()

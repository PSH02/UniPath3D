"""앙상블 교사 -> 단일 경량 학생 모델 지식 증류 (KD v1 / KD v2) 학습 및 평가기.

KD v2 고도화 항목
  1. 순수 교사 추종(Function Matching): alpha=0.95 (gt 0.05)로 정답-교사 간 충돌 최소화
  2. log(1/cf) 공간 Huber(Smooth L1) 증류 (--w_log, --log_beta): cf가 작은 긴 우회 구간 상대 오차 보존
  3. 교사 기반 거리 가중 공간 기울기 증류 (--k_grad_kd): M_mid * |Δ(1/cf_S) - Δ(1/cf_T)|
  4. 중간 표현 관계 증류 (--w_rel): 최하단 8^3(512토큰) Pairwise Cosine Similarity (512x512) 행렬 MSE
  5. 일관성 벌점 (--cons 0.1) + grad_clip (1.0) + 교사 GPU geo_open (--teacher_geo_open)

사용 예 (3d_exp 폴더에서)
  python distill3d.py --arch trans --steps 48000 --name kd_v2_trans_48k ^
      --teachers ft3d_v5_best_trans_xl_96k_s1.pth ft3d_v5_best_trans_xl_96k_s2.pth ft3d_v5_best_trans_xl_96k_s3.pth ^
      --teacher_geo_open --alpha 0.95 --w_log 0.5 --k_grad_kd 0.008 --w_rel 0.5 --cons 0.1
"""
import argparse, copy, json, os, sys, time
from collections import deque
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train3d_v4 as V4                                        # noqa: E402
import train3d_trans as T                                      # noqa: E402
import val_eval as VE                                          # noqa: E402


def apply_geo_open_gpu(cf, x):
    """배치 단위 GPU 개방 공간 측지 평활화 (ens_eval.apply_geo_open_cf의 정확한 PyTorch 배치 버전)."""
    import torch
    import torch.nn.functional as F
    K = 1.0 / cf.clamp(min=1e-3)
    free = (x[:, 0] < 0.5)
    valid = free & (x[:, 1] < 0.5)
    k7 = cf.new_zeros((1, 1, 3, 3, 3))
    k7[0, 0, 1, 1, 1] = 1.0
    k7[0, 0, 0, 1, 1] = k7[0, 0, 2, 1, 1] = 1.0
    k7[0, 0, 1, 0, 1] = k7[0, 0, 1, 2, 1] = 1.0
    k7[0, 0, 1, 1, 0] = k7[0, 0, 1, 1, 2] = 1.0
    vf = valid.float().unsqueeze(1)
    c_valid = F.conv3d(vf, k7, padding=1).clamp(min=1.0)
    def _pass(arr):
        kv = (arr * valid.float()).unsqueeze(1)
        s = F.conv3d(kv, k7, padding=1)
        out = (s / c_valid).squeeze(1)
        return torch.where(valid, out, arr)
    g2 = _pass(_pass(K))
    ff = F.pad(free.float().unsqueeze(1), (1, 1, 1, 1, 1, 1), mode='constant', value=1.0)
    n_free = F.conv3d(ff, k7, padding=0).squeeze(1)
    interior = (n_free > 6.5) & valid
    K_out = torch.where(interior, g2, K)
    return 1.0 / K_out.clamp(min=1.0)


def aug_axes(sample, rng):
    """6-이웃 격자의 대칭(축 순서 바꾸기 + 축 뒤집기)을 (벽, 목표, 거리[, 탐색 영역])에 똑같이 적용한다. 최단 거리는 그대로 정답이다."""
    b, goal, *fields = sample
    n = b.shape[0]
    perm = rng.permutation(3)
    flip = rng.random(3) < 0.5
    b, fields = b.transpose(perm), [f.transpose(perm) for f in fields]
    g = [goal[p] for p in perm]
    for ax in range(3):
        if flip[ax]:
            b, fields = np.flip(b, ax), [np.flip(f, ax) for f in fields]
            g[ax] = n - 1 - g[ax]
    return (np.ascontiguousarray(b), tuple(int(v) for v in g), *[np.ascontiguousarray(f) for f in fields])


def make_sample_search(args):
    """V4.make_sample + 맨해튼 A*가 반드시 확장하는 칸 표시(uint8).
    시작점 n_starts개(연결 성분 안, 목표와 맨해튼 20 이상, maps3d.make_queries와 같은 조건)마다
    ds(n) + M(n, goal) <= d(start, goal)인 칸(맨해튼 A*의 f <= C* 영역)을 합친다. 이 밖의 칸은 A*가 건드리지 않는다."""
    from maps3d import bfs_dist
    sargs, n_starts = args
    b, goal, d = V4.make_sample(sargs)
    rng = np.random.default_rng((*sargs[0], 7))
    cells = np.argwhere(d > 0)
    n = b.shape[0]
    ar = np.arange(n)
    M = (np.abs(ar[:, None, None] - goal[0]) + np.abs(ar[None, :, None] - goal[1]) + np.abs(ar[None, None, :] - goal[2]))
    E = np.zeros(b.shape, bool)
    for _ in range(n_starts):
        for _ in range(200):
            s = tuple(int(v) for v in cells[rng.integers(len(cells))])
            if sum(abs(s[i] - goal[i]) for i in range(3)) >= 20:
                break
        ds = bfs_dist(b.astype(bool), s)
        E |= (ds >= 0) & (ds + M <= int(d[s]))
    return b, goal, d, E.astype(np.uint8)


def token_cos_sim(tok):
    """(B, N, D) -> (B, N, N) pairwise cosine similarity matrix (float32)."""
    import torch
    import torch.nn.functional as F
    tn = F.normalize(tok.float(), dim=-1, eps=1e-6)
    return torch.bmm(tn, tn.transpose(1, 2))


def _consistency_penalty_with_goal(cf, man, mask, goal_mask):
    """목표 칸(h=0)을 경계 앵커로 포함한 일관성 벌점."""
    import torch
    h = torch.maximum(man, man / cf.clamp(min=0.01))
    h = torch.where(goal_mask, h.new_zeros(()), h)
    valid = mask | goal_mask
    tot, cnt = h.new_zeros(()), 0
    for ax in (1, 2, 3):
        n = h.shape[ax]
        a0, a1 = h.narrow(ax, 0, n - 1), h.narrow(ax, 1, n - 1)
        both = valid.narrow(ax, 0, n - 1) & valid.narrow(ax, 1, n - 1)
        v = ((a1 - a0).abs() - 1.0).clamp(min=0)[both]
        tot = tot + v.sum()
        cnt += v.numel()
    return tot / max(cnt, 1)


def load_teachers(paths, dev):
    ms = []
    for p in paths:
        full = p if os.path.isabs(p) else os.path.join(HERE, p)
        m = VE.load(full, dev, head='cf')
        for param in m.parameters():
            param.requires_grad_(False)
        ms.append(m.eval())
    return ms


def train_distill(a, mix, teachers, dev, pool):
    import torch
    import torch.nn.functional as F
    T.TARGET = 'cf'
    T.SIZE_FOR_MODEL = a.size
    if a.seed is not None:
        torch.manual_seed(a.seed)
    m = T.make_model(a.arch).to(dev)
    ema_m = None
    if a.ema > 0:
        ema_m = copy.deepcopy(m).eval()
        for p in ema_m.parameters():
            p.requires_grad_(False)
    use_rel = (a.w_rel > 0) and hasattr(m, 'forward_with_tokens') and all(hasattr(tm, 'forward_with_tokens') for tm in teachers)
    V4.log(f'  [DISTILL] student {a.arch}: {sum(p.numel() for p in m.parameters()):,} params | '
           f'teachers={len(teachers)} geo_open={a.teacher_geo_open} alpha={a.alpha} '
           f'w_log={a.w_log}(b={a.log_beta},w_over={a.w_over}) k_grad_kd={a.k_grad_kd} w_rel={a.w_rel if use_rel else 0.0} '
           f'cons={a.cons}(goal={a.cons_goal}) ema={a.ema}')
    opt = V4.make_optimizer(a.opt, m.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    sseed = (lambda i: (20261127, 888 if a.seed is None else a.seed, i))
    pending, next_seed = deque(), 30_000_000

    def submit(i):
        sargs = (sseed(i), a.size, mix, a.gen)
        if a.w_search > 0:
            return pool.apply_async(make_sample_search, ((sargs, a.search_starts),))
        return pool.apply_async(V4.make_sample, (sargs,))
    for _ in range(a.prefetch):
        pending.append(submit(next_seed))
        next_seed += 1
    aug_rng = np.random.default_rng((20261128, 1 if a.seed is None else a.seed))
    rec = {k: deque(maxlen=200) for k in ('tot', 'gt', 'cf', 'log', 'grad', 'rel', 'cons', 'efrac')}
    t0 = time.time()
    save_steps = set(int(x) for x in a.save_steps.split(',') if x.strip()) if a.save_steps else set()
    for step in range(1, a.steps + 1):
        batch = []
        while len(batch) < a.bs:
            batch.append(pending.popleft().get())
            pending.append(submit(next_seed))
            next_seed += 1
        if a.aug_axes:
            batch = [aug_axes(s, aug_rng) for s in batch]
        x, y_gt, mask = V4.to_batch_gpu([smp[:3] for smp in batch], a.size, dev, 'cf')
        if a.w_search > 0:   # 맨해튼 A* 확장 영역 칸에 (1 + w_search)배 가중, 가중 평균
            E = torch.from_numpy(np.stack([smp[3] for smp in batch])).to(dev).float()
            wv = (1.0 + a.w_search * E)[mask]
            rec['efrac'].append((E[mask].mean()).item())
            wmean = lambda e: (wv * e).sum() / wv.sum()
        else:
            wmean = lambda e: e.mean()
        man = x[:, 2] * (3.0 * a.size)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.amp and dev == 'cuda'):
            if use_rel:
                ys_list, rel_sum = [], None
                for tm in teachers:
                    yo, to = tm.forward_with_tokens(x)
                    ys_list.append(yo.float())
                    rt = token_cos_sim(to)
                    rel_sum = rt if rel_sum is None else (rel_sum + rt)
                y_t = torch.stack(ys_list).mean(0)
                rel_t = rel_sum / float(len(teachers))
            else:
                ys = torch.stack([tm(x).float() for tm in teachers])
                y_t = ys.mean(0)
                rel_t = None
        if a.teacher_geo_open:
            y_t = apply_geo_open_gpu(y_t, x)

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.amp and dev == 'cuda'):
            if use_rel:
                pred, tok_s = m.forward_with_tokens(x)
            else:
                pred, tok_s = m(x), None
        pf = pred.float()
        loss_gt = wmean((y_gt - pf)[mask] ** 2)
        loss_cf = wmean((y_t - pf)[mask] ** 2)
        loss_kd = loss_cf
        if a.w_log > 0:
            lk_s = -torch.log(pf.clamp(min=0.05))
            lk_t = -torch.log(y_t.clamp(min=0.05))
            if a.w_over != 1.0:
                el_log = F.smooth_l1_loss(lk_s[mask], lk_t[mask], beta=a.log_beta, reduction='none')
                wt_over = torch.where((lk_s[mask] - lk_t[mask]) > 0.0, a.w_over, 1.0)
                loss_log = (el_log * wt_over).mean()
            else:
                loss_log = F.smooth_l1_loss(lk_s[mask], lk_t[mask], beta=a.log_beta)
            loss_kd = loss_kd + a.w_log * loss_log
            rec['log'].append(loss_log.item())
        loss = (1.0 - a.alpha) * loss_gt + a.alpha * loss_kd
        if a.k_grad_kd > 0:
            gk = V4.k_ripple_penalty(pf, y_t, man, mask)
            rec['grad'].append(gk.item())
            loss = loss + a.k_grad_kd * gk
        if use_rel and tok_s is not None and rel_t is not None and tok_s.shape[1] == rel_t.shape[1]:
            rel_s = token_cos_sim(tok_s)
            l_rel = ((rel_s - rel_t) ** 2).mean()
            rec['rel'].append(l_rel.item())
            loss = loss + a.w_rel * l_rel
        if a.cons > 0:
            if a.cons_goal:
                c = _consistency_penalty_with_goal(pf, man, mask, x[:, 1] > 0.5)
            else:
                c = V4.consistency_penalty(pf, man, mask, head='cf', size=a.size)
            rec['cons'].append(c.item())
            loss = loss + a.cons * c
        if not torch.isfinite(loss):
            raise RuntimeError(f'distill loss NaN/inf at step {step}')
        opt.zero_grad()
        loss.backward()
        if a.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), a.grad_clip)
        opt.step()
        sched.step()
        if ema_m is not None:
            decay = min(a.ema, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_m.parameters(), m.parameters()):
                    pe.lerp_(pm, 1.0 - decay)
        rec['tot'].append(loss.item())
        rec['gt'].append(loss_gt.item())
        rec['cf'].append(loss_cf.item())
        if save_steps and step in save_steps and step < a.steps:
            ck = os.path.join(HERE, f'ft3d_v5_{a.name}_st{step // 1000}k.pth')
            torch.save((ema_m if ema_m is not None else m).state_dict(), ck)
            V4.log(f'  saved distill checkpoint: {os.path.basename(ck)}')
        if step % a.log_every == 0 or step == a.steps:
            el = time.time() - t0
            parts = [f'gt {np.mean(rec["gt"]):.5f}', f'cf {np.mean(rec["cf"]):.5f}']
            if rec['log']: parts.append(f'log {np.mean(rec["log"]):.5f}')
            if rec['grad']: parts.append(f'gkd {np.mean(rec["grad"]):.4f}')
            if rec['rel']: parts.append(f'rel {np.mean(rec["rel"]):.5f}')
            if rec['cons']: parts.append(f'cons {np.mean(rec["cons"]):.4f}')
            if rec['efrac']: parts.append(f'탐색영역 {100 * np.mean(rec["efrac"]):.1f}%')
            V4.log(f'  [DISTILL] step {step}/{a.steps} loss {np.mean(rec["tot"]):.5f} (' + ', '.join(parts) + ') '
                   f'({el:.0f}s, {1000 * el / step:.0f} ms/st, 남은 {el / step * (a.steps - step) / 60:.0f}분)')
    for p in pending:
        try:
            p.get(timeout=60)
        except Exception:
            pass
    out_m = ema_m if ema_m is not None else m
    pth = os.path.join(HERE, f'ft3d_v5_{a.name}.pth')
    torch.save(out_m.state_dict(), pth)
    info = dict(
        mode='distill_v2', arch=a.arch, params=sum(p.numel() for p in out_m.parameters()),
        teachers=[os.path.basename(t) for t in a.teachers], teacher_geo_open=a.teacher_geo_open,
        alpha=a.alpha, w_log=a.w_log, log_beta=a.log_beta, k_grad_kd=a.k_grad_kd,
        w_rel=a.w_rel if use_rel else 0.0, cons=a.cons, ema=a.ema, steps=a.steps, lr=a.lr, seed=a.seed,
        train_s=time.time() - t0, final_loss=float(np.mean(rec['tot'])),
        final_gt=float(np.mean(rec['gt'])), final_cf=float(np.mean(rec['cf'])),
        final_log=float(np.mean(rec['log'])) if rec['log'] else None,
        final_grad=float(np.mean(rec['grad'])) if rec['grad'] else None,
        final_rel=float(np.mean(rec['rel'])) if rec['rel'] else None,
        final_cons=float(np.mean(rec['cons'])) if rec['cons'] else None,
    )
    return out_m, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', choices=['trans', 'trans_lite', 'trans_lite_9ch_log', 'trans_lite_l4', 'trans_lite_l6', 'ds_lite', 'ds_tiny', 'small'], required=True)
    ap.add_argument('--teachers', nargs='+', required=True, help='교사 모델 .pth 경로(들)')
    ap.add_argument('--aug_axes', action='store_true', help='학습 샘플에 축 순서 바꾸기 + 뒤집기 증강 (LOG_1128.md)')
    ap.add_argument('--teacher_geo_open', action='store_true', help='교사 출력에 GPU geo_open 적용')
    ap.add_argument('--train', default='beta_fig:0.5,beta_layer:0.5')
    ap.add_argument('--name', required=True)
    ap.add_argument('--gen', default='v3')
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--steps', type=int, default=48000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--opt', default='adamw')
    ap.add_argument('--alpha', type=float, default=0.95, help='교사 추종 가중치 (0~1, 기본 0.95)')
    ap.add_argument('--w_log', type=float, default=0.5, help='log(1/cf) Huber 증류 가중치')
    ap.add_argument('--log_beta', type=float, default=0.1, help='log(1/cf) Smooth L1 beta')
    ap.add_argument('--w_over', type=float, default=1.0, help='log(1/cf) 과대추정(u_S > u_T) 비대칭 가중치 (1.0=대칭)')
    ap.add_argument('--k_grad_kd', type=float, default=0.008, help='교사 기반 거리 가중 공간 기울기 증류 가중치')
    ap.add_argument('--w_rel', type=float, default=0.5, help='8^3(512토큰) Pairwise Cosine Similarity 관계 증류 가중치')
    ap.add_argument('--w_search', type=float, default=0.0, help='맨해튼 A* 확장 영역 칸의 추가 손실 가중치 (0=끔)')
    ap.add_argument('--search_starts', type=int, default=2, help='샘플당 확장 영역을 잡을 시작점 수')
    ap.add_argument('--cons', type=float, default=0.1)
    ap.add_argument('--cons_goal', action='store_true', help='일관성 벌점에 목표 칸(h=0) 경계 앵커 포함')
    ap.add_argument('--ema', type=float, default=0.0)
    ap.add_argument('--grad_clip', type=float, default=1.0)
    ap.add_argument('--no_amp', dest='amp', action='store_false')
    ap.add_argument('--prefetch', type=int, default=256)
    ap.add_argument('--log_every', type=int, default=400)
    ap.add_argument('--save_steps', default='')
    ap.add_argument('--eval_maps', type=int, default=100)
    ap.add_argument('--eval_queries', type=int, default=5)
    ap.add_argument('--eval_split', default='test')
    ap.add_argument('--h_snap', type=float, default=None)
    ap.add_argument('--head', default='cf')
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()

    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mix = V4.parse_train(a.train)
    V4.log('=== DISTILL v2 run', vars(a), dev)
    teachers = load_teachers(a.teachers, dev)
    with Pool(a.procs) as pool:
        m, info = train_distill(a, mix, teachers, dev, pool)
        V4.log('  distill train done:', info)
        res, raws = V4.evaluate(m, a, mix, dev, pool)
    out = os.path.join(HERE, f'results_v5_{a.name}.json')
    json.dump(dict(args=vars(a), train_mix=mix, train=info, results=res, raw=raws),
              open(out + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(out + '.tmp', out)
    V4.log('=== DISTILL v2 ALL DONE', os.path.basename(out))


if __name__ == '__main__':
    main()

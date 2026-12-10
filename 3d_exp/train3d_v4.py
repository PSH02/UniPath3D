"""v4 (2026-10-16): 계획서의 평가 설계에 맞춘 실험. 학습은 v3와 같고, 학습 데이터 선택과 평가를 바꿨다.

계획서 대응
  - "학습에 없던 3D 구조 종류에서 평가, 4종 이상" -> 평가 세트 = 건물·동굴·3D 미로·지형 4종 전부
    (모두 평가 전용 파라미터 split='test'). 결과에 그 종류가 학습에 있었는지(seen_in_training)를 같이 적는다.
  - "일반 A*, 가중 A*, 한 종류로만 학습한 모델과 비교" -> 기준선: A*(맨해튼), WA*(맨해튼) w=1.2/1.5/2, GBFS(맨해튼).
    한 종류 모델은 --train building 으로 따로 학습해 같은 평가 세트에서 비교한다. BFS(도달 가능 칸 수)는 참고용.
  - "종류별 테스트 쿼리 500개 이상" -> 기본 100맵 x 5쿼리.
  - "신경망 추론을 포함한 실제 시간" -> 쿼리마다 A* 시간과 (추론 + 휴리스틱 계산 + 탐색) 시간을 잰다.
  - 목표는 '평균 탐색량' 기준이므로 평균을 주 지표로 두고, 중앙값·합계 비율·A*보다 나빠진 쿼리 비율·
    부트스트랩 95% 구간을 함께 기록한다.

학습 데이터 (--train)
  beta_fig / beta              : UPath식 일반 맵 (train3d_v3와 같은 생성기). 4종 모두 처음 보는 종류가 된다.
  beta_struct(_big)            : beta_fig + 구멍 뚫린 판, 두꺼운 벽 속 통로 (struct_maps3d.py, _big = 판 구멍 4~12칸). 'beta_fig:0.5,beta_struct:0.5'처럼 섞어도 된다.
  building,cave,terrain,random : 종류 목록 (같은 비율). 'building:0.6,cave:0.2' 처럼 비율 지정 가능.
  loo_<종류>                   : 그 종류만 빼고 건물·동굴·3D 미로·지형 중 나머지 3종(각 0.3) + 무작위 0.1.

사용 (폴더 3d_exp에서)
  python train3d_v4.py --train beta_fig              # -> results_v4_beta_fig.json, ft3d_v4_beta_fig.pth
  python train3d_v4.py --train loo_maze3d            # -> results_v4_loo_maze3d.json
  python train3d_v4.py --train building              # 한 종류로만 학습한 비교 모델
  python train3d_v4.py --train beta_fig --quick      # 동작 확인 (몇 분)
  python train3d_v4.py --train beta_fig --eval_only ft3d_v4_beta_fig.pth   # 다시 학습하지 않고 평가만
  python train3d_v4.py --gen v3 --train loo_cave      # 새 지형·동굴 생성기(maps3d_v3) -> results_v5_loo_cave.json, ft3d_v5_loo_cave.pth
"""
import argparse, json, os, sys, time
from collections import deque
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import maps3d_v2 as V2                                                      # noqa: E402
import maps3d_v3 as V3                                                      # noqa: E402
GENS = {'v2': V2, 'v3': V3}            # --gen: 맵 생성기. v3 = 지형·동굴을 다시 짠 것 (2026-10-16)
TAG = {'v2': 'v4', 'v3': 'v5'}         # 결과·모델 파일 접두어: v2 생성기 -> *_v4_*, v3 생성기 -> *_v5_* (섞이지 않게)
from maps3d import bfs_dist, largest_component, make_queries               # noqa: E402
from train3d_v3 import _upath_map, manhattan_field, make_input, to_batch, astar_h   # noqa: E402
from struct_maps3d import VARIANTS as STRUCT_VARIANTS, struct_map         # noqa: E402
from geo_maps3d import geo_map, geo_map2, geo_map3                                             # noqa: E402

BETA_KINDS = ('beta', 'beta_fig', *STRUCT_VARIANTS, 'geo_ctx', 'geo_ctx2', 'geo_ctx3')   # 테스트 4종과 무관한 일반 학습 맵 (geo_ctx: 맥락과 기하를 분리, 12-03, geo_ctx2: 덮는 비율을 먼저 뽑는 둘째 판)
STRUCT_KINDS = ['building', 'cave', 'maze3d', 'terrain']                  # 계획서의 3D 구조 4종 = 평가 세트
LOG = os.path.join(HERE, 'log_v4.txt')
WA_WEIGHTS = [1.2, 1.5, 2.0]
SCALES = [1.0, 1.2, 1.5]


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(s + '\n')


def atomic_torch_save(obj, path, keep_prev=False):
    """임시 파일(.tmp)에 먼저 완전히 기록한 뒤 원자적으로 교체한다.
    keep_prev=True이면 교체 직전 기존 파일을 .prev로 복사해 두어 저장 중 강제 종료에도 복구본을 보장한다."""
    import shutil
    import torch
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    if keep_prev and os.path.exists(path):
        prev_tmp = path + '.prev.tmp'
        shutil.copy2(path, prev_tmp)
        os.replace(prev_tmp, path + '.prev')
    os.replace(tmp, path)


def _load_resume_ckpt(ckpt_path):
    """최신 복구 체크포인트(.pt)를 읽고, 손상 시 직전 백업(.prev)으로 자동 폴백한다."""
    import torch
    for cand in (ckpt_path, ckpt_path + '.prev'):
        if os.path.exists(cand):
            try:
                ck = torch.load(cand, map_location='cpu', weights_only=False)
                if isinstance(ck, dict) and 'step' in ck and 'model' in ck:
                    return ck, cand
            except Exception as e:
                log(f'  [WARN] 체크포인트 로드 실패 ({os.path.basename(cand)}): {e}')
    return None, None


def parse_train(spec):
    """--train 문자열 -> ((종류, 비율), ...)."""
    if spec in BETA_KINDS:
        return ((spec, 1.0),)
    if spec.startswith('loo_'):
        out = spec[4:]
        if out not in STRUCT_KINDS:
            raise SystemExit(f'loo_ 뒤에는 {STRUCT_KINDS} 중 하나: {spec}')
        return tuple((k, 0.3) for k in STRUCT_KINDS if k != out) + (('random', 0.1),)
    mix = []
    for part in spec.split(','):
        k, _, w = part.partition(':')
        if k not in V2.KINDS and k not in BETA_KINDS:
            raise SystemExit(f'알 수 없는 종류 {k} (가능: {V2.KINDS}, {BETA_KINDS}, loo_<종류>)')
        mix.append((k, float(w) if w else 1.0))
    return tuple(mix)


def train_kinds(mix):
    return sorted({k for k, _ in mix})


# ------------------------------------------------------------------ 데이터
def make_sample(args):
    """(seed, size, mix) -> (벽 uint8, 목표, 거리 int16). 학습용 파라미터만 사용 (split='train')."""
    seed, size, mix = args[:3]
    gen = GENS[args[3] if len(args) > 3 else 'v2']
    rng = np.random.default_rng(seed)
    kinds, w = zip(*mix)
    kind = kinds[rng.choice(len(kinds), p=np.array(w) / sum(w))]
    if kind in STRUCT_VARIANTS:
        b = struct_map(size, rng, **STRUCT_VARIANTS[kind])
    elif kind in ('beta', 'beta_fig'):
        b = _upath_map(kind, size, rng)
    elif kind == 'geo_ctx':
        b = geo_map(size, rng)
    elif kind == 'geo_ctx2':
        b = geo_map2(size, rng)
    elif kind == 'geo_ctx3':
        b = geo_map3(size, rng)
    else:
        b, _ = gen.generate(kind, size, seed=int(rng.integers(1 << 31)), split='train')
    cells = np.argwhere(largest_component(b))
    goal = tuple(int(v) for v in cells[rng.integers(len(cells))])
    d = bfs_dist(b, goal)
    return b.astype(np.uint8), goal, d.astype(np.int16 if d.max() < 32000 else np.int32)


def to_batch_gpu(samples, size, dev, head='cf'):
    """train3d_v3.to_batch와 같은 값을 GPU에서 만든다. CPU에서는 맵 생성 프로세스들과 경쟁해 스텝당 수십 ms가
    들었다(학습 116 ms/step 중 대부분). 벽(uint8)·거리(int16)·목표 좌표만 GPU로 보내고 나머지는 GPU에서 계산."""
    import torch
    B = torch.from_numpy(np.stack([b for b, _, _ in samples])).to(dev, non_blocking=True)
    D = torch.from_numpy(np.stack([d for _, _, d in samples])).to(dev, non_blocking=True).float()
    g = torch.tensor([gl for _, gl, _ in samples], device=dev)                          # (bs, 3)
    ar = torch.arange(size, device=dev)
    M = ((ar[None, :, None, None] - g[:, 0, None, None, None]).abs()
         + (ar[None, None, :, None] - g[:, 1, None, None, None]).abs()
         + (ar[None, None, None, :] - g[:, 2, None, None, None]).abs()).float()
    G = torch.zeros_like(M)
    G[torch.arange(len(samples), device=dev), g[:, 0], g[:, 1], g[:, 2]] = 1.0
    X = torch.stack([B.float(), G, M / (3.0 * size)], 1)
    valid = (D > 0) & (M > 0)
    if head == 'resid':                                    # 우회 거리 log1p(실제 - 맨해튼): 개방 공간에서 정확히 0, 미로의 긴 우회(1000칸+)는 눌러서
        return X, torch.where(valid, torch.log1p((D - M).clamp(min=0)), torch.zeros_like(M)), valid
    if head == 'add':                                      # 선형 덧셈 우회 (실제 - 맨해튼) / size: 곱셈(M/cf)·지수(expm1) 증폭 모두 없음
        return X, torch.where(valid, (D - M).clamp(min=0) / float(size), torch.zeros_like(M)), valid
    cf = torch.where(valid, M / D.clamp(min=1), torch.ones_like(M))
    return X, cf, valid


def heur_from_pred(pred, man, head, size):
    """모델 출력 -> 학습 휴리스틱. cf: max(맨해튼, 맨해튼/cf).
    resid: 맨해튼 + round(expm1(ReLU(출력))). add: 맨해튼 + size * ReLU(출력) (곱셈·지수 증폭 없음)."""
    if head == 'resid':
        return man + np.rint(np.expm1(np.maximum(pred, 0.0)))
    if head == 'add':
        return man + float(size) * np.maximum(pred, 0.0)
    return np.maximum(man, man / np.maximum(pred, 1e-3))


def consistency_penalty(pred, man, valid, head='cf', size=64):
    """일관성 벌점: 이웃한 두 유효 칸의 휴리스틱 h 차이가 1을 넘는 만큼의 평균 (칸 단위, L1).
    정답 h*는 |h*(n) - h*(n')| <= 1을 늘 만족하므로 정답에서는 0이다."""
    import torch
    if head == 'add':
        h = man + float(size) * pred.clamp(min=0.0)
    else:
        h = torch.maximum(man, man / pred.clamp(min=0.01))
    tot, cnt = h.new_zeros(()), 0
    for ax in (1, 2, 3):
        n = h.shape[ax]
        a0, a1 = h.narrow(ax, 0, n - 1), h.narrow(ax, 1, n - 1)
        both = valid.narrow(ax, 0, n - 1) & valid.narrow(ax, 1, n - 1)
        v = ((a1 - a0).abs() - 1.0).clamp(min=0)[both]
        tot = tot + v.sum(); cnt += v.numel()
    return tot / max(cnt, 1)


def k_ripple_penalty(cf, cf_gt, man, valid):
    """거리 가중 1/cf 국소 잔물결 벌점: M_mid * |(K(n)-K(n')) - (K*(n)-K*(n'))| (L1 평균).
    개방 공간(ΔK*=0)에서는 M*|Δ(1/cf)|를 직접 눌러 잔물결 증폭을 억제하고,
    문·계단 등 실제 우회 경계(ΔK*!=0)에서는 정답 기울기를 보존한다."""
    import torch
    K = cf.clamp(min=0.05).reciprocal()
    Kgt = cf_gt.clamp(min=0.05).reciprocal()
    tot, cnt = K.new_zeros(()), 0
    for ax in (1, 2, 3):
        n = K.shape[ax]
        both = valid.narrow(ax, 0, n - 1) & valid.narrow(ax, 1, n - 1)
        dk = K.narrow(ax, 1, n - 1) - K.narrow(ax, 0, n - 1)
        dk_gt = Kgt.narrow(ax, 1, n - 1) - Kgt.narrow(ax, 0, n - 1)
        m_mid = 0.5 * (man.narrow(ax, 0, n - 1) + man.narrow(ax, 1, n - 1))
        v = (m_mid * (dk - dk_gt).abs())[both]
        tot = tot + v.sum(); cnt += v.numel()
    return tot / max(cnt, 1)


OPTIMIZERS = ('adamw', 'adam', 'radam', 'sgd')


def make_optimizer(name, params, lr):
    """옵티마이저 비교용 (10주차 다음 할 일). weight decay는 AdamW와 같은 1e-4.
    adam: decay를 기울기에 더함 (L2), adamw: 분리된 decay, radam: 초반 분산 보정, sgd: 모멘텀 0.9 + Nesterov."""
    import torch
    if name == 'adamw':
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    if name == 'adam':
        return torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    if name == 'radam':
        return torch.optim.RAdam(params, lr=lr, weight_decay=1e-4, decoupled_weight_decay=True)
    return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)


# ------------------------------------------------------------------ 학습 (v3와 같음, 배치 생성만 GPU로)
def train(a, mix, dev, pool):
    import torch
    import train3d_trans as T
    T.TARGET = 'log' if a.head in ('resid', 'add') else 'cf'; T.SIZE_FOR_MODEL = a.size    # 'log' = 출력에 sigmoid 없음
    if a.seed is not None:                                         # --seed: 초기 가중치를 시드로 고정 (cuDNN 비결정성은 남음)
        torch.manual_seed(a.seed)
    m = T.make_model(a.arch).to(dev)
    ema_m = None
    if a.ema > 0:
        import copy
        ema_m = copy.deepcopy(m).eval()
        for p in ema_m.parameters():
            p.requires_grad_(False)
    log(f'  head {a.head}, loss {a.loss}' + (f' (pin_q {a.pin_q})' if a.loss == 'pin' else '')
        + (f', ema {a.ema}' if a.ema > 0 else '') + (f', grad_clip {a.grad_clip}' if a.grad_clip > 0 else ''))
    log(f'  model {a.arch}: {sum(p.numel() for p in m.parameters()):,} params, train mix {mix}')
    opt = make_optimizer(a.opt, m.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    rng = np.random.default_rng(0 if a.seed is None else a.seed)
    save_epochs = set(int(x) for x in a.save_epochs.split(',') if x.strip()) if a.save_epochs else set()
    save_steps = set(int(x) for x in a.save_steps.split(',') if x.strip()) if a.save_steps else set()
    ckpt_every = getattr(a, 'ckpt_every', 0) or 0
    ckpt_path = os.path.join(HERE, f'ckpt_{TAG[a.gen]}_{a.name}_latest.pt')
    final_pth = os.path.join(HERE, f'ft3d_{TAG[a.gen]}_{a.name}.pth')

    ckpt, loaded_from = _load_resume_ckpt(ckpt_path) if getattr(a, 'resume', False) else (None, None)
    start_step = 0
    elapsed_prev = 0.0
    if ckpt is not None:
        meta_now = (a.arch, a.steps, a.seed, a.cond, a.gen)
        meta_ck = (ckpt.get('arch'), ckpt.get('steps'), ckpt.get('seed'), ckpt.get('cond'), ckpt.get('gen'))
        if meta_now != meta_ck:
            raise RuntimeError(f'체크포인트 설정 불일치: 현재={meta_now} vs 저장본={meta_ck} ({ckpt_path})')
        start_step = int(ckpt['step'])
        m.load_state_dict(ckpt['model'])
        if ema_m is not None and ckpt.get('ema_model') is not None:
            ema_m.load_state_dict(ckpt['ema_model'])
        opt.load_state_dict(ckpt['optimizer'])
        sched.load_state_dict(ckpt['scheduler'])
        if ckpt.get('np_rng_state') is not None:
            rng.bit_generator.state = ckpt['np_rng_state']
        if ckpt.get('torch_rng_state') is not None:
            torch.set_rng_state(ckpt['torch_rng_state'].cpu().to(torch.uint8))
        if dev == 'cuda' and ckpt.get('cuda_rng_state') is not None:
            try:
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ckpt['cuda_rng_state']])
            except Exception as e:
                log(f'  [WARN] CUDA RNG 상태 복원 생략: {e}')
        elapsed_prev = float(ckpt.get('elapsed_s', 0.0))
        if start_step >= a.steps:
            out_m = ema_m if ema_m is not None else m
            if not os.path.exists(final_pth):
                atomic_torch_save(out_m.state_dict(), final_pth)
            log(f'  [RESUME] 학습 완료 체크포인트 복원 ({os.path.basename(loaded_from)}, step {start_step}/{a.steps}, '
                f'누적 {elapsed_prev / 60:.1f}분) -> 평가 단계로 직행')
            return out_m, ckpt.get('info', dict(train_s=elapsed_prev, steps=a.steps, seed=a.seed, resumed=True))

    t0 = time.time()
    sseed = (lambda i: i) if a.seed is None else (lambda i: (20261119, a.seed, i))
    if a.cond == 'fixed':
        data = pool.map(make_sample, [(sseed(10_000_000 + s), a.size, mix, a.gen) for s in range(a.n_fixed)], chunksize=4)
        log(f'fixed dataset: {len(data)} samples ({time.time() - t0:.0f}s)')
        steps_per_epoch = max(1, len(data) // a.bs)
        ep_perm = ckpt['ep_perm'] if (ckpt is not None and ckpt.get('ep_perm') is not None) else rng.permutation(len(data))
        ep_pos = int(ckpt['ep_pos']) if (ckpt is not None and ckpt.get('ep_pos') is not None) else 0
        fresh_used = reused = 0
    elif a.cond == 'replay':
        steps_per_epoch = max(1, a.n_fixed // a.bs)
        pending = deque()
        ep_perm = ckpt['ep_perm'] if (ckpt is not None and ckpt.get('ep_perm') is not None) else rng.permutation(a.n_fixed)
        ep_pos = int(ckpt['ep_pos']) if (ckpt is not None and ckpt.get('ep_pos') is not None) else 0
        def _next_replay_idx():
            nonlocal ep_perm, ep_pos
            if ep_pos >= a.n_fixed:
                ep_perm = rng.permutation(a.n_fixed)
                ep_pos = 0
            idx = int(ep_perm[ep_pos]); ep_pos += 1
            return idx
        for _ in range(a.prefetch):
            pending.append(pool.apply_async(make_sample, ((sseed(10_000_000 + _next_replay_idx()), a.size, mix, a.gen),)))
        log(f'replay dataset: {a.n_fixed} deterministic seeds, {steps_per_epoch} steps/epoch')
        fresh_used = reused = 0
    else:
        fresh_used = int(ckpt.get('fresh_used', start_step * a.bs)) if ckpt is not None else 0
        reused = int(ckpt.get('reused', 0)) if ckpt is not None else 0
        pending, ring, next_seed = deque(), deque(maxlen=1000), 10_000_000 + fresh_used
        # --seed: 학습 맵 i번의 난수를 (고정 상수, 시드, i)로 만든다. 시드끼리 맵이 겹치지 않고, 평가 시드(990_000+...)와도 다른 공간이다.
        for _ in range(a.prefetch):
            pending.append(pool.apply_async(make_sample, ((sseed(next_seed), a.size, mix, a.gen),))); next_seed += 1
        steps_per_epoch = None
        ep_perm = ep_pos = None

    if ckpt is not None:
        log(f'  [RESUME] {os.path.basename(loaded_from)} 복원 완료: step {start_step}/{a.steps} '
            f'(이전 누적 {elapsed_prev / 60:.1f}분'
            + (f', fresh={fresh_used}, next_sample_seed={10_000_000 + fresh_used}' if a.cond == 'stream' else '') + ')')

    t0 = time.time()
    recent = deque(ckpt.get('recent', []) if ckpt is not None else [], maxlen=200)     # 배치 8의 손실은 흔들리므로 최근 200스텝 평균을 기록
    recent_c = deque(ckpt.get('recent_c', []) if ckpt is not None else [], maxlen=200) # 일관성 벌점 (--cons, 가중치 곱하기 전)
    committed_step = start_step
    committed_fresh = fresh_used
    committed_reused = reused

    def _save_resume_state(done_step, extra_info=None):
        payload = dict(
            step=done_step, steps=a.steps, arch=a.arch, gen=a.gen, train_spec=a.train, seed=a.seed, cond=a.cond,
            model=m.state_dict(), ema_model=ema_m.state_dict() if ema_m is not None else None,
            optimizer=opt.state_dict(), scheduler=sched.state_dict(),
            fresh_used=committed_fresh if a.cond == 'stream' else None,
            reused=committed_reused if a.cond == 'stream' else None,
            ep_pos=ep_pos if a.cond in ('fixed', 'replay') else None,
            ep_perm=ep_perm if a.cond == 'fixed' else None,
            np_rng_state=rng.bit_generator.state,
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state_all() if dev == 'cuda' else None,
            recent=list(recent), recent_c=list(recent_c),
            elapsed_s=elapsed_prev + (time.time() - t0),
            info=extra_info,
        )
        atomic_torch_save(payload, ckpt_path, keep_prev=True)

    try:
        for step in range(start_step + 1, a.steps + 1):
            if a.cond == 'fixed':
                if ep_pos + a.bs > len(data):
                    ep_perm = rng.permutation(len(data))
                    ep_pos = 0
                batch = [data[int(i)] for i in ep_perm[ep_pos:ep_pos + a.bs]]
                ep_pos += a.bs
            elif a.cond == 'replay':
                batch = []
                while len(batch) < a.bs:
                    batch.append(pending.popleft().get())
                    pending.append(pool.apply_async(make_sample, ((sseed(10_000_000 + _next_replay_idx()), a.size, mix, a.gen),)))
            else:
                batch = []
                if a.seed is not None:                                 # 재현용: 생성 순서대로 기다리고 재사용하지 않는다
                    while len(batch) < a.bs:
                        s = pending.popleft().get(); ring.append(s); batch.append(s); fresh_used += 1
                        pending.append(pool.apply_async(make_sample, ((sseed(next_seed), a.size, mix, a.gen),))); next_seed += 1
                while pending and pending[0].ready() and len(batch) < a.bs:
                    s = pending.popleft().get(); ring.append(s); batch.append(s); fresh_used += 1
                    pending.append(pool.apply_async(make_sample, ((sseed(next_seed), a.size, mix, a.gen),))); next_seed += 1
                if len(ring) < a.bs:
                    while len(batch) < a.bs:
                        s = pending.popleft().get(); ring.append(s); batch.append(s); fresh_used += 1
                        pending.append(pool.apply_async(make_sample, ((sseed(next_seed), a.size, mix, a.gen),))); next_seed += 1
                while len(batch) < a.bs:
                    batch.append(ring[rng.integers(len(ring))]); reused += 1
            x, y, mask = to_batch_gpu(batch, a.size, dev, a.head)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.amp and dev == 'cuda'):
                pred = m(x)
            e = (y - pred.float())[mask]                              # 손실은 float32로
            if a.loss == 'mse':
                el = e ** 2
            else:                                                     # 과대추정 벌점: h의 pin_q 분위수를 예측 (resid는 낮은 분위수, cf는 높은 분위수)
                tau = a.pin_q if a.head == 'resid' else 1.0 - a.pin_q
                el = torch.maximum(tau * e, (tau - 1.0) * e)
            if a.hard_gamma > 0:                                      # 어려운 칸 가중치: (실제 남은 비용 / 맨해튼)^γ = (1/cf)^γ, 10에서 자름
                wt = y[mask].clamp(min=0.1).reciprocal() ** a.hard_gamma
                loss = (wt * el).sum() / wt.sum()
            else:
                loss = el.mean()
            if a.cons > 0:                                            # 일관성 손실: 이웃한 두 유효 칸의 h 차이가 1(한 걸음)을 넘는 만큼 벌점
                c = consistency_penalty(pred.float(), x[:, 2] * (3.0 * a.size), mask, head=a.head, size=a.size)
                recent_c.append(c.item())
                loss = loss + a.cons * c
            if a.k_smooth > 0:                                        # 거리 가중 1/cf 국소 잔물결 벌점
                ks = k_ripple_penalty(pred.float(), y, x[:, 2] * (3.0 * a.size), mask)
                loss = loss + a.k_smooth * ks
            if not torch.isfinite(loss):
                raise RuntimeError(f'loss NaN/inf at step {step}: --lr 를 낮춰 다시 실행')
            opt.zero_grad(); loss.backward()
            if a.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), a.grad_clip)
            opt.step(); sched.step()
            if ema_m is not None:
                decay = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_m.parameters(), m.parameters()):
                        pe.lerp_(pm, 1.0 - decay)
            recent.append(loss.item())
            committed_step = step
            committed_fresh = fresh_used
            committed_reused = reused

            if save_steps and step in save_steps and step < a.steps:
                ck_step = os.path.join(HERE, f'ft3d_{TAG[a.gen]}_{a.name}_st{step // 1000}k.pth')
                atomic_torch_save((ema_m if ema_m is not None else m).state_dict(), ck_step)
                log(f'  saved step checkpoint: {os.path.basename(ck_step)}')
            if steps_per_epoch and save_epochs and step % steps_per_epoch == 0:
                ep_done = step // steps_per_epoch
                if ep_done in save_epochs and step < a.steps:
                    ck_ep = os.path.join(HERE, f'ft3d_{TAG[a.gen]}_{a.name}_ep{ep_done}.pth')
                    atomic_torch_save((ema_m if ema_m is not None else m).state_dict(), ck_ep)
                    log(f'  saved epoch checkpoint: {os.path.basename(ck_ep)}')
            if ckpt_every > 0 and step % ckpt_every == 0 and step < a.steps:
                _save_resume_state(step)
                log(f'  saved resume state: {os.path.basename(ckpt_path)} (step {step}/{a.steps})')
            if step % a.log_every == 0 or step == a.steps or (ckpt_every > 0 and a.steps >= 1000 and step == start_step + 10):
                run_el = time.time() - t0
                tot_el = elapsed_prev + run_el
                done_now = max(1, step - start_step)
                if a.cond == 'stream':
                    extra = f' | 새 샘플 {fresh_used}개, 재사용 {reused}개 ({100 * fresh_used / max(1, fresh_used + reused):.0f}% 새것)'
                else:
                    extra = f' | ep {step / steps_per_epoch:.2f} (고유 {a.n_fixed}개)'
                cons = f' (일관성 벌점 {np.mean(recent_c):.4f})' if recent_c else ''
                log(f'  step {step}/{a.steps} loss(최근 {len(recent)}스텝 평균) {np.mean(recent):.5f}{cons} '
                    f'({tot_el:.0f}s, {1000 * run_el / done_now:.0f} ms/step'
                    + ('' if a.no_eta else f', 남은 {run_el / done_now * (a.steps - step) / 60:.0f}분') + f'){extra}')
    except KeyboardInterrupt:
        if ckpt_every > 0 and committed_step > start_step:
            _save_resume_state(committed_step)
            log(f'  [INTERRUPT] 중단 직전 학습 상태 긴급 저장 완료: {os.path.basename(ckpt_path)} (step {committed_step}/{a.steps})')
        raise

    tot_train_s = elapsed_prev + (time.time() - t0)
    info = dict(train_s=tot_train_s, steps=a.steps, seed=a.seed, amp=a.amp, final_loss_mean200=float(np.mean(recent)),
                head=a.head, loss=a.loss, pin_q=a.pin_q, hard_gamma=a.hard_gamma, cons=a.cons, opt=a.opt, lr=a.lr,
                cond=a.cond, final_cons_mean200=float(np.mean(recent_c)) if recent_c else None,
                resumed_from_step=start_step if start_step > 0 else None)
    if a.cond == 'stream':
        info.update(fresh=fresh_used, reused=reused, unique_samples=fresh_used, epochs=1.0)
        for p in pending:
            try: p.get(timeout=60)
            except Exception: pass
    elif a.cond == 'replay':
        info.update(unique_samples=a.n_fixed, epochs=a.steps / steps_per_epoch)
        for p in pending:
            try: p.get(timeout=60)
            except Exception: pass
    else:
        info.update(unique_samples=len(data), epochs=a.steps / steps_per_epoch)
    out_m = ema_m if ema_m is not None else m
    atomic_torch_save(out_m.state_dict(), final_pth)
    if ckpt_every > 0 or getattr(a, 'resume', False):
        _save_resume_state(a.steps, extra_info=info)
        log(f'  saved final weights & resume state: {os.path.basename(final_pth)}')
    return out_m, info


def load_model(a, path):
    import torch
    import train3d_trans as T
    T.TARGET = 'log' if a.head in ('resid', 'add') else 'cf'; T.SIZE_FOR_MODEL = a.size
    sd = torch.load(path if os.path.isabs(path) else os.path.join(HERE, path), map_location='cpu', weights_only=True)
    arch = T.infer_arch_from_state(sd)
    m = T.make_model(arch)
    m.load_state_dict(sd)
    return m


# ------------------------------------------------------------------ 평가
def _timed(fn, *args, **kw):
    t = time.perf_counter(); r = fn(*args, **kw); return r, time.perf_counter() - t


def eval_query(args):
    """한 쿼리: 정답 거리, 기준선, 학습 휴리스틱. 반환 {방법: (탐색 수, 경로 비용, 시간 s)}, 최적 비용, BFS 칸 수."""
    b, st, go, cf, infer_s = args[:5]
    head = args[5] if len(args) > 5 else 'cf'
    size = b.shape[0]
    d = bfs_dist(b, go)
    opt = int(d[st]); reach = int((d >= 0).sum())
    out = {}
    (man, ), t_h = _timed(lambda: (manhattan_field(go, size),))
    (e, c), t = _timed(astar_h, b, st, go, man); out['A*(맨해튼)'] = (e, c, t + t_h)
    for w in WA_WEIGHTS:
        (e, c), t = _timed(astar_h, b, st, go, w * man); out[f'WA*(맨해튼) w={w}'] = (e, c, t + t_h)
    (e, c), t = _timed(astar_h, b, st, go, man, greedy=True); out['GBFS(맨해튼)'] = (e, c, t + t_h)
    if cf is not None:
        hl, t_l = _timed(heur_from_pred, cf, man, head, size)
        pre = infer_s + t_h + t_l                                   # 추론 + 휴리스틱 계산
        for s in SCALES:
            (e, c), t = _timed(astar_h, b, st, go, s * hl); out[f'학습 A* x{s}'] = (e, c, t + pre)
        (e, c), t = _timed(astar_h, b, st, go, hl, greedy=True); out['학습 GBFS'] = (e, c, t + pre)
    out['_difficulty'] = opt / max(1.0, float(man[st]))       # 휴리스틱 오차 (Nobes et al. 2023): 최적 비용 / 시작점 맨해튼
    return out, opt, reach


def _boot(x, rng, n=1000):
    idx = rng.integers(len(x), size=(n, len(x)))
    s = x[idx]
    return ([float(v) for v in np.percentile(s.mean(1), [2.5, 97.5])],
            [float(v) for v in np.percentile(np.median(s, 1), [2.5, 97.5])])


def summarize(res):
    """쿼리별 결과 -> 방법별 요약. 탐색·시간은 같은 쿼리의 A*(맨해튼) 대비 비율, 비용은 최적 대비."""
    base = 'A*(맨해튼)'
    be = np.array([r[base][0] for r, _, _ in res], float)
    bt = np.array([r[base][2] for r, _, _ in res], float)
    opt = np.array([o for _, o, _ in res], float)
    rng = np.random.default_rng(0)
    summ = {'queries': len(res), 'astar_expansions_mean': float(be.mean()),
            'astar_ms_mean': float(1000 * bt.mean()), 'bfs_nodes_mean': float(np.mean([q for _, _, q in res]))}
    raw = {'_difficulty': [round(r['_difficulty'], 4) for r, _, _ in res],
           '_astar_exp': [int(v) for v in be]}
    for k in res[0][0]:
        if k.startswith('_'):
            continue
        e = np.array([r[k][0] for r, _, _ in res], float)
        c = np.array([r[k][1] for r, _, _ in res], float)
        t = np.array([r[k][2] for r, _, _ in res], float)
        er, cr, tr = e / be, c / opt, t / bt
        ci_mean, ci_med = _boot(er, rng)
        summ[k] = dict(exp_mean=float(er.mean()), exp_median=float(np.median(er)), exp_sum=float(e.sum() / be.sum()),
                       exp_mean_ci95=ci_mean, exp_median_ci95=ci_med, worse_than_astar=float((er > 1.0).mean()),
                       cost_mean=float(cr.mean()), cost_max=float(cr.max()), optimal=float((c == opt).mean()),
                       time_mean=float(tr.mean()), time_median=float(np.median(tr)), time_sum=float(t.sum() / bt.sum()),
                       ms_mean=float(1000 * t.mean()))
        raw[k] = dict(exp=[round(v, 4) for v in er], cost=[round(v, 4) for v in cr], time=[round(v, 4) for v in tr])
    return summ, raw


def evaluate(m, a, mix, dev, pool):
    import torch
    seen = set(train_kinds(mix)) if mix else set()
    if m is not None:
        m.eval()
        with torch.no_grad():                                     # 첫 호출(cuDNN 초기화)은 시간에서 뺀다
            m(torch.zeros(1, 3, a.size, a.size, a.size, device=dev))
    out, raws = {}, {}
    map_seed0 = getattr(a, 'map_seed0', 990_000)                  # 기본값 = 개발 중 쓴 테스트 맵. 잠근 재평가(eval_locked.py)만 바꾼다
    query_seed0 = getattr(a, 'query_seed0', 0)
    for ki, kind in enumerate(STRUCT_KINDS):
        jobs = []
        for mi in range(a.eval_maps):
            b, _ = GENS[a.gen].generate(kind, a.size, seed=map_seed0 + 10_000 * ki + mi, split=a.eval_split)
            for st, go in make_queries(b, a.eval_queries, seed=query_seed0 + mi):
                cf, inf_s = None, 0.0
                if m is not None:
                    x = torch.from_numpy(make_input(b, go, a.size))[None].to(dev)
                    if dev == 'cuda': torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.no_grad():
                        cf = m(x)[0].float().cpu().numpy()      # .cpu()가 GPU 작업이 끝날 때까지 기다림
                    if a.h_snap is not None and a.head == 'cf':                     # 거의 막힘 없는 칸은 정확한 맨해튼으로 (아래 --h_snap 설명)
                        cf = np.where(cf >= a.h_snap, np.float32(1.0), cf)
                    inf_s = time.perf_counter() - t
                jobs.append((b, st, go, cf, inf_s, a.head))
        t0 = time.time()
        res = pool.map(eval_query, jobs, chunksize=1)
        summ, raw = summarize(res)
        summ['seen_in_training'] = kind in seen
        summ['infer_ms'] = float(1000 * np.mean([j[4] for j in jobs]))
        out[kind], raws[kind] = summ, raw
        log(f'  eval {kind} ({"학습에 있던 종류" if kind in seen else "처음 보는 종류"}, split={a.eval_split}): '
            f'{summ["queries"]} queries, A* 평균 {summ["astar_expansions_mean"]:.0f} 노드 / {summ["astar_ms_mean"]:.0f} ms, '
            f'BFS {summ["bfs_nodes_mean"]:.0f} 칸, 추론 {summ["infer_ms"]:.1f} ms ({time.time() - t0:.0f}s)')
        for k, v in summ.items():
            if isinstance(v, dict):
                log(f'    {k:16s} 탐색 평균 {100 * v["exp_mean"]:6.1f}% [{100 * v["exp_mean_ci95"][0]:.0f}~{100 * v["exp_mean_ci95"][1]:.0f}] '
                    f'중앙 {100 * v["exp_median"]:6.1f}% 나빠짐 {100 * v["worse_than_astar"]:4.0f}% | '
                    f'비용 평균 {v["cost_mean"]:.3f} 최악 {v["cost_max"]:.3f} | 시간 평균 {100 * v["time_mean"]:6.1f}% 합계 {100 * v["time_sum"]:6.1f}%')
    return out, raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='beta_fig', help='beta_fig | beta | loo_<종류> | 종류 목록 (위 설명)')
    ap.add_argument('--name', default=None, help='결과 파일 이름 (기본: --train 값, arch/cond가 기본값이 아니면 붙음)')
    ap.add_argument('--gen', choices=['v2', 'v3'], default='v2', help='맵 생성기 (v3: 새 지형·동굴, 결과는 *_v5_*로 저장)')
    ap.add_argument('--cond', choices=['fixed', 'replay', 'stream'], default='stream',
                    help='stream: 매 스텝 새 맵 | fixed: n_fixed개를 RAM에 고정 후 에포크 셔플 | replay: n_fixed개 결정론적 시드 풀을 메모리 0으로 에포크 반복')
    ap.add_argument('--epochs', type=int, default=None,
                    help='fixed/replay에서 지정 시 steps = (n_fixed // bs) * epochs로 자동 설정')
    ap.add_argument('--save_epochs', default='',
                    help='fixed/replay에서 중간 체크포인트를 저장할 에포크 목록 (예: 1,2,4,8)')
    ap.add_argument('--arch', choices=['trans', 'small', 'trans_xl', 'trans_lite', 'trans_lite_coarse2', 'trans_lite_coarse2r', 'trans_lite_face2r', 'ds_lite', 'ds_tiny'], default='trans')
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay (예: 0.999). 0이면 끔')
    ap.add_argument('--grad_clip', type=float, default=0.0, help='Gradient norm clipping (예: 1.0). 0이면 끔')
    ap.add_argument('--save_steps', default='', help='중간 체크포인트를 저장할 스텝 목록 (예: 16000,32000,48000)')
    ap.add_argument('--ckpt_every', type=int, default=0,
                    help='이어하기용 전체 학습 상태(모델·옵티마이저·스케줄러·시드) 저장 주기(스텝). 0이면 끔')
    ap.add_argument('--resume', action='store_true',
                    help='ckpt_<tag>_<name>_latest.pt(.prev)가 있으면 마지막 저장 스텝부터 자동으로 이어서 학습')
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--log_every', type=int, default=200, help='진행 로그 간격 (스텝). 실행 화면 녹화용으로 줄일 수 있음')
    ap.add_argument('--no_eta', action='store_true', help='진행 로그에서 남은 시간 표시를 뺀다 (실행 화면 녹화용)')
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3, help='OneCycle 최대 학습률')
    ap.add_argument('--opt', choices=list(OPTIMIZERS), default='adamw',
                    help='옵티마이저 (학습률 스케줄은 모두 OneCycle). sgd는 --lr을 크게 (예: 0.05)')
    ap.add_argument('--no_amp', dest='amp', action='store_false',
                    help='bf16 혼합 정밀도 끄기 (기본은 켬: 학습 약 1.8배 빠름. 평가 추론은 항상 float32)')
    ap.add_argument('--n_fixed', type=int, default=1600)
    ap.add_argument('--prefetch', type=int, default=256)
    ap.add_argument('--eval_maps', type=int, default=100)
    ap.add_argument('--eval_queries', type=int, default=5)
    ap.add_argument('--eval_split', choices=['train', 'test'], default='test')
    ap.add_argument('--eval_only', default=None, help='저장된 모델(.pth)로 평가만')
    ap.add_argument('--baselines_only', action='store_true', help='모델 없이 기준선만 평가')
    ap.add_argument('--head', choices=['cf', 'resid', 'add'], default='cf',
                    help='cf: 보정계수 (TransPath, sigmoid). resid: log1p 우회. add: 선형 덧셈 우회 (D-M)/size (증폭 없음)')
    ap.add_argument('--loss', choices=['mse', 'pin'], default='mse', help='pin: 과대추정 벌점 (분위수) 손실')
    ap.add_argument('--pin_q', type=float, default=0.03, help='pin 손실이 예측할 h의 분위수 (작을수록 과소추정 쪽)')
    ap.add_argument('--hard_gamma', type=float, default=0.0,
                    help='어려운 칸 손실 가중치 (1/cf)^γ (cf 출력 전용). 0이면 모든 칸 같은 가중치 (기존과 같음)')
    ap.add_argument('--cons', type=float, default=0.0,
                    help='일관성 손실 가중치: 이웃 칸 h 차이가 1을 넘는 만큼의 평균 (cf/add 출력). 0이면 끔')
    ap.add_argument('--k_smooth', type=float, default=0.0,
                    help='거리 가중 1/cf 국소 잔물결 벌점 가중치 M*|ΔK - ΔK*| (cf 출력 전용). 0이면 끔')
    ap.add_argument('--h_snap', type=float, default=None,
                    help='평가 시 예측 cf가 이 값 이상이면 1로 (= 맨해튼 그대로). 개방 공간에서는 맨해튼이 이미 정확한데 '
                         'cf의 2~3%% 잡음이 A*의 직진(동점 처리)을 깨서 쉬운 쿼리에서 탐색이 10~40배 늘어나는 문제 대응')
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--seed', type=int, default=None,
                    help='초기 가중치와 학습 맵 순서를 고정하고 샘플 재사용을 끈다. 이름에 _s<시드>가 붙는다 (없으면 예전과 같음)')
    a = ap.parse_args()
    if a.hard_gamma > 0 and a.head != 'cf':
        raise SystemExit('--hard_gamma 는 --head cf 에서만 쓴다 (가중치를 cf 정답으로 계산)')
    if a.cons > 0 and a.head not in ('cf', 'add'):
        raise SystemExit('--cons 는 --head cf 또는 add 에서만 쓴다')
    if a.k_smooth > 0 and a.head != 'cf':
        raise SystemExit('--k_smooth 는 --head cf 에서만 쓴다')
    mix = None if a.baselines_only else parse_train(a.train)
    if a.quick:
        a.size, a.steps, a.n_fixed, a.prefetch, a.eval_maps, a.eval_queries = 32, 40, 32, 16, 3, 2
    if a.epochs is not None:
        if a.cond == 'stream':
            raise SystemExit('--epochs 는 --cond fixed 또는 replay 에서만 쓴다')
        a.steps = max(1, a.n_fixed // a.bs) * a.epochs
    if a.name is None:
        a.name = 'baselines' if a.baselines_only else a.train.replace(',', '+').replace(':', '')
        if a.arch != 'trans': a.name += f'_{a.arch}'
        if a.cond != 'stream':
            nf_tag = f'{a.n_fixed // 1000}k' if a.n_fixed >= 1000 and a.n_fixed % 1000 == 0 else str(a.n_fixed)
            a.name += f'_{a.cond}{nf_tag}'
            if a.epochs is not None:
                a.name += f'_ep{a.epochs}'
        if a.steps != 8000 and a.epochs is None and not a.quick and not a.baselines_only: a.name += f'_{a.steps // 1000}k'
        if a.head != 'cf': a.name += f'_{a.head}'
        if a.loss != 'mse': a.name += f'_{a.loss}'
        if a.hard_gamma > 0: a.name += f'_hw{a.hard_gamma:g}'
        if a.cons > 0: a.name += f'_cons{a.cons:g}'
        if a.k_smooth > 0: a.name += f'_ks{a.k_smooth:g}'
        if a.ema > 0: a.name += f'_ema{round(1000 * a.ema)}'
        if a.opt != 'adamw': a.name += f'_{a.opt}'
        if a.h_snap is not None: a.name += f'_snap{round(100 * a.h_snap):03d}'
        if a.seed is not None: a.name += f'_s{a.seed}'
        if a.quick: a.name += '_quick'
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log('=== v4 run', vars(a), dev)
    with Pool(a.procs) as pool:
        if a.baselines_only:
            m, info = None, {}
        elif a.eval_only:
            m, info = load_model(a, a.eval_only).to(dev), dict(eval_only=a.eval_only)
        else:
            m, info = train(a, mix, dev, pool)
        log('  train', info)
        res, raws = evaluate(m, a, mix, dev, pool)
    out = os.path.join(HERE, f'results_{TAG[a.gen]}_{a.name}.json')
    json.dump(dict(args=vars(a), train_mix=mix, train=info, results=res, raw=raws),
              open(out + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(out + '.tmp', out)                                  # 쓰다 멈춘 파일이 '끝난 결과'로 보이지 않게
    log('=== ALL DONE', os.path.basename(out))


if __name__ == '__main__':
    main()

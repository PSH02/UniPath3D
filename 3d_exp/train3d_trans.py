"""3D 학습 휴리스틱 실험: 한 종류 맵들로 학습 -> 안 본 종류에서 평가.

사용 예 (데스크톱, GPU):
  python train3d.py --size 64 --train_kinds random,cave,building --test_kinds random,cave,building,maze3d,terrain
  python train3d.py --quick          # 동작 확인용(작은 크기, 몇 분)

모델은 2D TransPath와 같은 방식이다: 보정계수 CF = 맨해튼 / 실제거리 (0~1]를 예측하고
휴리스틱 h = max(맨해튼, scale * 맨해튼 / CF). MSE와 분위수(pinball) 손실을 비교한다.
A*는 재오픈을 허용하므로 휴리스틱이 과대추정해도 결과는 항상 유효한 경로이고,
'최적 비율'은 정답 거리와 같은 경로 비용의 비율로 센다.
"""
import argparse, heapq, json, os, sys, time
from multiprocessing import Pool
import numpy as np

from maps3d import KINDS, generate, largest_component, bfs_dist, make_queries

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE_FOR_MODEL = 64
TARGET = 'cf'   # 'cf': 기존 보정계수, 'log': log(실제거리/맨해튼)  (--target 으로 설정)


def log(*a):
    msg = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(HERE, 'log3d.txt'), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


# ------------------------------------------------------------------ 데이터
def _one(args):
    kind, size, seed, goals_per_map = args
    b = generate(kind, size, seed=seed)
    comp = largest_component(b)
    cells = np.argwhere(comp)
    if len(cells) < 200:
        return []
    rng = np.random.default_rng(seed + 12345)
    out = []
    for gi in rng.choice(len(cells), size=goals_per_map, replace=False):
        goal = tuple(int(v) for v in cells[gi])
        d = bfs_dist(b, goal).astype(np.int16)
        out.append((b.astype(np.uint8), goal, d))
    return out


def build_dataset(kinds, size, maps_per_kind, goals_per_map, seed0, procs):
    jobs = [(k, size, seed0 + 1000 * ki + i, goals_per_map)
            for ki, k in enumerate(kinds) for i in range(maps_per_kind)]
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(_one, jobs, chunksize=4)
    B, G, D, K = [], [], [], []
    for job, r in zip(jobs, res):
        for b, g, d in r:
            B.append(b); G.append(g); D.append(d); K.append(job[0])
    log(f'dataset {kinds}: {len(B)} samples ({time.time() - t0:.0f}s)')
    return np.stack(B), np.array(G), np.stack(D), np.array(K)


def manhattan_field(goal, size):
    ax = [np.abs(np.arange(size) - goal[i]) for i in range(3)]
    return (ax[0][:, None, None] + ax[1][None, :, None] + ax[2][None, None, :]).astype(np.float32)


# ------------------------------------------------------------------ 모델
def make_model(arch='small', base=None):
    """small: 1차 실험 모델(풀링 3단계, base 16).
    large: 풀링 4단계(64^3 -> 최하단 4^3), base 32, 최하단에 전역 평균 풀링 특징을 채널 방향 concat."""
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                             nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())

    class UNet3D(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.e1 = block(3, base); self.e2 = block(base, base * 2)
            self.e3 = block(base * 2, base * 4); self.mid = block(base * 4, base * 4)
            self.pool = nn.MaxPool3d(2)
            self.up3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
            self.d3 = block(base * 8, base * 2)
            self.d2 = block(base * 4, base)
            self.d1 = block(base * 2, base)
            self.out = nn.Conv3d(base, 1, 1)

        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
            m = self.mid(self.pool(e3))
            d3 = self.d3(torch.cat([self.up3(m), e3], 1))
            d2 = self.d2(torch.cat([self.up3(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up3(d2), e1], 1))
            o = self.out(d1)[:, 0]
            return o if TARGET == 'log' else torch.sigmoid(o)   # CF in (0,1) 또는 log(실제/맨해튼)

    class UNet3DLarge(nn.Module):
        # 채널: c1=base, c2=2b, c3=4b, c4=8b; 해상도 64 -> 32 -> 16 -> 8 -> 4(mid)
        def __init__(self, base):
            super().__init__()
            c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
            self.e1 = block(3, c1); self.e2 = block(c1, c2); self.e3 = block(c2, c3); self.e4 = block(c3, c4)
            self.pool = nn.MaxPool3d(2)
            self.mid = block(c4 * 2, c4)                       # 입력 = 4^3 특징 + 전역 평균(브로드캐스트) concat
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
            self.d4 = block(c4 + c4, c3)
            self.d3 = block(c3 + c3, c2)
            self.d2 = block(c2 + c2, c1)
            self.d1 = block(c1 + c1, c1)
            self.out = nn.Conv3d(c1, 1, 1)

        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
            b = self.pool(e4)
            gl = b.mean(dim=(2, 3, 4), keepdim=True).expand_as(b)
            m = self.mid(torch.cat([b, gl], 1))
            d4 = self.d4(torch.cat([self.up(m), e4], 1))
            d3 = self.d3(torch.cat([self.up(d4), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            o = self.out(d1)[:, 0]
            return o if TARGET == 'log' else torch.sigmoid(o)

    class UNet3DTrans(UNet3D):
        """small UNet(64->32->16->8)의 최하단 8^3 = 512칸을 토큰으로 보고 트랜스포머 3층을 통과시킨다.
        TransPath/UPath의 인코더-트랜스포머-디코더 구조를 3D로 옮긴 것. 모든 칸이 서로를 볼 수 있어 먼 계단 정보 전달."""
        def __init__(self, base, size=64, d_model=128, heads=4, layers=3):
            super().__init__(base)
            c = base * 4
            n_tok = (size // 8) ** 3
            self.proj_in = nn.Linear(c, d_model)
            self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
            nn.init.normal_(self.pos, std=0.02)
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model, dropout=0.0,
                                             batch_first=True, norm_first=True, activation='gelu')
            self.tf = nn.TransformerEncoder(enc, layers)
            self.proj_out = nn.Linear(d_model, c)

        def forward_with_tokens(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
            m = self.mid(self.pool(e3))                      # (B, c, 8, 8, 8)
            B, C, D, H, W = m.shape
            t = m.flatten(2).transpose(1, 2)                 # (B, 512, c)
            t = self.tf(self.proj_in(t) + self.pos[:, :t.shape[1]])
            m = m + self.proj_out(t).transpose(1, 2).reshape(B, C, D, H, W)   # 잔차 연결
            d3 = self.d3(torch.cat([self.up3(m), e3], 1))
            d2 = self.d2(torch.cat([self.up3(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up3(d2), e1], 1))
            o = self.out(d1)[:, 0]
            out = o if TARGET == 'log' else torch.sigmoid(o)
            return out, t

        def forward(self, x):
            return self.forward_with_tokens(x)[0]

    class _OpennessFeat(nn.Module):
        """3ch 입력 [blocked, goal, manhattan] -> 5ch [+open6, +open26]. 외부 인터페이스 100% 호환."""
        def __init__(self):
            super().__init__()
            k6 = torch.zeros(1, 1, 3, 3, 3)
            k6[0, 0, 0, 1, 1] = k6[0, 0, 2, 1, 1] = 1.0 / 6.0
            k6[0, 0, 1, 0, 1] = k6[0, 0, 1, 2, 1] = 1.0 / 6.0
            k6[0, 0, 1, 1, 0] = k6[0, 0, 1, 1, 2] = 1.0 / 6.0
            k26 = torch.ones(1, 1, 3, 3, 3) / 26.0
            k26[0, 0, 1, 1, 1] = 0.0
            self.register_buffer('k6', k6, persistent=False)
            self.register_buffer('k26', k26, persistent=False)

        def forward(self, x):
            free = 1.0 - x[:, 0:1]
            o6 = nn.functional.conv3d(free, self.k6.to(x.dtype), padding=1)
            o26 = nn.functional.conv3d(free, self.k26.to(x.dtype), padding=1)
            return torch.cat([x, o6, o26], dim=1)

    class _ResBlock3D(nn.Module):
        def __init__(self, i, o, groups=8):
            super().__init__()
            g = min(groups, o)
            while o % g != 0:
                g -= 1
            self.conv1 = nn.Conv3d(i, o, 3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(g, o)
            self.conv2 = nn.Conv3d(o, o, 3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(g, o)
            self.act = nn.GELU()
            self.skip = nn.Identity() if i == o else nn.Conv3d(i, o, 1, bias=False)

        def forward(self, x):
            h = self.act(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            return self.act(h + self.skip(x))

    class _DSBlock3D(nn.Module):
        """Depthwise Separable 3D Residual Block (CPU/ONNX 초경량화용)."""
        def __init__(self, i, o, groups=4):
            super().__init__()
            g = min(groups, o)
            while o % g != 0:
                g -= 1
            self.dw1 = nn.Conv3d(i, i, 3, padding=1, groups=i, bias=False)
            self.pw1 = nn.Conv3d(i, o, 1, bias=False)
            self.gn1 = nn.GroupNorm(g, o)
            self.dw2 = nn.Conv3d(o, o, 3, padding=1, groups=o, bias=False)
            self.pw2 = nn.Conv3d(o, o, 1, bias=False)
            self.gn2 = nn.GroupNorm(g, o)
            self.act = nn.GELU()
            self.skip = nn.Identity() if i == o else nn.Conv3d(i, o, 1, bias=False)

        def forward(self, x):
            h = self.act(self.gn1(self.pw1(self.dw1(x))))
            h = self.gn2(self.pw2(self.dw2(h)))
            return self.act(h + self.skip(x))

    def _coarse_cf(x, f):
        """거친 격자 거리 채널 (12-04, LOG_1201.md 9-15). 입력 x의 벽(0번)과 목표(1번) 채널만 쓴다. 학습되는 값이 없다.
        f^3 칸 묶음이 모두 막혔을 때만 막힌 묶음으로 보고(좁은 틈은 열린 것으로 남김), 목표 묶음에서 6방향 BFS를 돌린다.
        거친 거리 dc, 거친 맨해튼 mc로 cf_c = (mc + 1) / (dc + 1)을 0~1로 내고(1 = 돌아갈 필요 없음, 도달 못 하는 묶음도 1),
        원래 해상도로 늘려 돌려준다. exp_coarse_1204.coarse_K와 같은 값(K_c = 1 / cf_c)이다."""
        with torch.no_grad():
            blk = -nn.functional.max_pool3d(-x[:, 0:1], f)              # 묶음 안이 모두 막혔으면 1
            goal = nn.functional.max_pool3d(x[:, 1:2], f) > 0.5
            free = (blk < 0.5) | goal
            B, _, n0, n1, n2 = blk.shape
            dist = torch.full(blk.shape, -1.0, device=x.device)
            dist[goal] = 0.0
            front = goal.clone()
            seen = goal.clone()
            for d in range(1, n0 + n1 + n2 + 1):
                nxt = torch.zeros_like(front)
                nxt[:, :, 1:] |= front[:, :, :-1]; nxt[:, :, :-1] |= front[:, :, 1:]
                nxt[:, :, :, 1:] |= front[:, :, :, :-1]; nxt[:, :, :, :-1] |= front[:, :, :, 1:]
                nxt[:, :, :, :, 1:] |= front[:, :, :, :, :-1]; nxt[:, :, :, :, :-1] |= front[:, :, :, :, 1:]
                nxt &= free & ~seen
                if not bool(nxt.any()):
                    break
                dist[nxt] = float(d)
                seen |= nxt
                front = nxt
            return _cf_from_dist(goal, dist, f, x.dtype)

    def _cf_from_dist(goal, dist, f, dtype):
        """거친 BFS 거리 dist(닿지 않으면 -1)와 목표 묶음 goal로 cf_c = (mc + 1) / (dc + 1)을 원래 해상도로 늘려 돌려준다."""
        n0, n1, n2 = dist.shape[2:]
        idx = [torch.arange(m, device=dist.device, dtype=torch.float32) for m in (n0, n1, n2)]
        gf = goal.float()
        gpos = [(gf * idx[i].view(*([1, 1] + [-1 if j == i else 1 for j in range(3)]))).sum(dim=(2, 3, 4), keepdim=True)
                for i in range(3)]
        mc = sum((idx[i].view(*([1, 1] + [-1 if j == i else 1 for j in range(3)])) - gpos[i]).abs() for i in range(3))
        cf = torch.where(dist >= 0, (mc + 1.0) / (dist + 1.0), torch.ones_like(dist)).clamp(max=1.0)
        return nn.functional.interpolate(cf, scale_factor=f, mode='nearest').to(dtype)

    def _face_cf(x, f):
        """면 연결 거친 격자 (12-10, PROTOCOL_face_resid_1210.md). exp_coarse_face_1204.face_coarse와 같은 값(K_c = 1 / cf_c).
        빈 칸이 하나라도 있는 f^3 묶음이 마디이고, 맞닿은 면을 건너는 두 원래 칸이 모두 빈 쌍이 있을 때만 이웃 묶음을 잇는다."""
        with torch.no_grad():
            free = x[:, 0:1] < 0.5
            n = free.shape[2]
            mp = lambda t, k: nn.functional.max_pool3d(t.float(), k) > 0.5
            node = mp(free, f)
            goal = mp(x[:, 1:2] > 0.5, f)
            ox = mp(free[:, :, f - 1:n - 1:f] & free[:, :, f::f], (1, f, f))
            oy = mp(free[:, :, :, f - 1:n - 1:f] & free[:, :, :, f::f], (f, 1, f))
            oz = mp(free[:, :, :, :, f - 1:n - 1:f] & free[:, :, :, :, f::f], (f, f, 1))
            dist = torch.full(node.shape, -1.0, device=x.device)
            dist[goal] = 0.0
            front = goal.clone()
            seen = goal.clone()
            for d in range(1, node.numel() + 1):
                nxt = torch.zeros_like(front)
                nxt[:, :, 1:] |= front[:, :, :-1] & ox; nxt[:, :, :-1] |= front[:, :, 1:] & ox
                nxt[:, :, :, 1:] |= front[:, :, :, :-1] & oy; nxt[:, :, :, :-1] |= front[:, :, :, 1:] & oy
                nxt[:, :, :, :, 1:] |= front[:, :, :, :, :-1] & oz; nxt[:, :, :, :, :-1] |= front[:, :, :, :, 1:] & oz
                nxt &= node & ~seen
                if not bool(nxt.any()):
                    break
                dist[nxt] = float(d)
                seen |= nxt
                front = nxt
            return _cf_from_dist(goal, dist, f, x.dtype)

    class UNet3DTransXL(nn.Module):
        """최강 교사 아키텍처: 순수 3ch 입력 + Residual 3D UNet (base=24) + 3D Axial PosEnc + 6-layer Transformer."""
        def __init__(self, base=24, size=64, d_model=192, heads=6, layers=6,
                     in_feat_9ch=False, zero_snap_log=False, coarse_f=0, coarse_resid=False, coarse_face=False):
            super().__init__()
            self.coarse_f = coarse_f            # >0: 거친 격자 거리 채널을 모델 안에서 계산해 4번째 입력으로 붙인다 (12-04, LOG 9-15)
            self.coarse_resid = coarse_resid    # True: 출력 cf = sigmoid(logit(cf_c) + o). 출력 층을 0으로 시작해 처음에는 거친 격자 휴리스틱과 같다 (LOG 9-16)
            self.coarse_face = coarse_face      # True: 거친 격자를 면 연결 판(_face_cf)으로 계산한다 (12-10)
            if coarse_resid:
                self.register_buffer('coarse_resid_flag', torch.ones(1))   # 체크포인트에서 구조를 알아보는 표시
            if coarse_face:
                self.register_buffer('coarse_face_flag', torch.ones(1))
            import math
            c1, c2, c3, cm = base, base * 2, base * 4, base * 4
            self.in_feat_9ch = in_feat_9ch
            self.zero_snap_log = zero_snap_log
            self._delta0 = math.log(1.0 + math.exp(-2.0))
            self._u_max = math.log(12.0)
            if in_feat_9ch:
                c_lin = torch.linspace(0.0, 1.0, size, dtype=torch.float32)
                self.register_buffer('coord_x', c_lin.view(1, 1, size, 1, 1), persistent=False)
                self.register_buffer('coord_y', c_lin.view(1, 1, 1, size, 1), persistent=False)
                self.register_buffer('coord_z', c_lin.view(1, 1, 1, 1, size), persistent=False)
            self.e1 = _ResBlock3D(9 if in_feat_9ch else (4 if coarse_f else 3), c1)
            self.e2 = _ResBlock3D(c1, c2)
            self.e3 = _ResBlock3D(c2, c3)
            self.mid = _ResBlock3D(c3, cm)
            self.pool = nn.MaxPool3d(2)
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
            g = size // 8
            self.g = g
            self.proj_in = nn.Linear(cm, d_model)
            self.pos_x = nn.Parameter(torch.zeros(1, g, 1, 1, d_model))
            self.pos_y = nn.Parameter(torch.zeros(1, 1, g, 1, d_model))
            self.pos_z = nn.Parameter(torch.zeros(1, 1, 1, g, d_model))
            nn.init.normal_(self.pos_x, std=0.02)
            nn.init.normal_(self.pos_y, std=0.02)
            nn.init.normal_(self.pos_z, std=0.02)
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model, dropout=0.0,
                                             batch_first=True, norm_first=True, activation='gelu')
            self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.tf_norm = nn.LayerNorm(d_model)
            self.proj_out = nn.Linear(d_model, cm)
            self.d3 = _ResBlock3D(cm + c3, c2)
            self.d2 = _ResBlock3D(c2 + c2, c1)
            self.d1 = _ResBlock3D(c1 + c1, c1)
            self.out = nn.Conv3d(c1, 1, 1)
            if coarse_resid:
                nn.init.zeros_(self.out.weight)
                nn.init.zeros_(self.out.bias)

        def forward_with_tokens(self, x):
            if self.in_feat_9ch:
                B, _, D0, H0, W0 = x.shape
                g = x[:, 1:2]
                cx = self.coord_x.to(x.dtype)
                cy = self.coord_y.to(x.dtype)
                cz = self.coord_z.to(x.dtype)
                gx = (g * cx).sum(dim=(2, 3, 4), keepdim=True)
                gy = (g * cy).sum(dim=(2, 3, 4), keepdim=True)
                gz = (g * cz).sum(dim=(2, 3, 4), keepdim=True)
                dx = (cx - gx).expand(B, 1, D0, H0, W0)
                dy = (cy - gy).expand(B, 1, D0, H0, W0)
                dz = (cz - gz).expand(B, 1, D0, H0, W0)
                free = 1.0 - x[:, 0:1]
                o3 = nn.functional.avg_pool3d(free, 3, stride=1, padding=1)
                o7 = nn.functional.avg_pool3d(free, 7, stride=1, padding=3)
                o15 = nn.functional.avg_pool3d(free, 15, stride=1, padding=7)
                x_in = torch.cat([x, dx, dy, dz, o3, o7, o15], dim=1)
            elif self.coarse_f:
                cfc = (_face_cf if self.coarse_face else _coarse_cf)(x, self.coarse_f)
                x_in = torch.cat([x, cfc], dim=1)
            else:
                x_in = x
            e1 = self.e1(x_in)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            m = self.mid(self.pool(e3))
            B, C, D, H, W = m.shape
            pos = (self.pos_x[:, :D] + self.pos_y[:, :, :H] + self.pos_z[:, :, :, :W]).reshape(1, D * H * W, -1)
            t = m.flatten(2).transpose(1, 2)
            t = self.tf_norm(self.tf(self.proj_in(t) + pos))
            m = m + self.proj_out(t).transpose(1, 2).reshape(B, C, D, H, W)
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            o = self.out(d1)[:, 0]
            if TARGET == 'log':
                out = o
            elif self.coarse_resid:
                c = torch.clamp(cfc[:, 0].float(), 0.02, 0.98)        # 로짓 공간 보정: 올리고 내리는 쪽 모두 기울기가 남는다
                out = torch.sigmoid(torch.log(c / (1.0 - c)) + o.float())
            elif self.zero_snap_log:
                u = torch.clamp(nn.functional.softplus(o) - self._delta0, min=0.0, max=self._u_max)
                out = torch.exp(-u)
            else:
                out = torch.sigmoid(o)
            return out, t

        def forward(self, x):
            return self.forward_with_tokens(x)[0]

    class UNet3DDSLite(nn.Module):
        """CPU 고속 경량 학생 아키텍처: 64^3 풀 해상도 + 8^3(512토큰) 병목 필수 유지 + Depthwise Separable 3D Conv."""
        def __init__(self, base=12, size=64, d_model=64, heads=4, layers=2):
            super().__init__()
            c1, c2, c3, cm = base, base * 2, base * 4, base * 4
            # 첫 층 64^3은 3ch -> c1 일반 3x3x3 Conv 1회로 1칸 통로/벽 경계를 손실 없이 추출한 뒤 DW-Separable로 압축
            g1 = 4 if c1 % 4 == 0 else (2 if c1 % 2 == 0 else 1)
            self.e1 = nn.Sequential(
                nn.Conv3d(3, c1, 3, padding=1, bias=False),
                nn.GroupNorm(g1, c1), nn.GELU(),
                _DSBlock3D(c1, c1, groups=g1),
            )
            self.e2 = _DSBlock3D(c1, c2)       # 32^3
            self.e3 = _DSBlock3D(c2, c3)       # 16^3
            self.mid = _DSBlock3D(c3, cm)      # 8^3
            self.pool = nn.MaxPool3d(2)
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
            g = size // 8                      # 8 -> 8^3 = 512 tokens
            self.proj_in = nn.Linear(cm, d_model)
            self.pos_x = nn.Parameter(torch.zeros(1, g, 1, 1, d_model))
            self.pos_y = nn.Parameter(torch.zeros(1, 1, g, 1, d_model))
            self.pos_z = nn.Parameter(torch.zeros(1, 1, 1, g, d_model))
            nn.init.normal_(self.pos_x, std=0.02)
            nn.init.normal_(self.pos_y, std=0.02)
            nn.init.normal_(self.pos_z, std=0.02)
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=0.0,
                                             batch_first=True, norm_first=True, activation='gelu')
            self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.tf_norm = nn.LayerNorm(d_model)
            self.proj_out = nn.Linear(d_model, cm)
            self.d3 = _DSBlock3D(cm + c3, c2)  # 16^3
            self.d2 = _DSBlock3D(c2 + c2, c1)  # 32^3
            self.d1 = _DSBlock3D(c1 + c1, c1, groups=g1)  # 64^3
            self.out = nn.Conv3d(c1, 1, 1)

        def forward_with_tokens(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            m = self.mid(self.pool(e3))
            B, C, D, H, W = m.shape
            pos = (self.pos_x[:, :D] + self.pos_y[:, :, :H] + self.pos_z[:, :, :, :W]).reshape(1, D * H * W, -1)
            t = m.flatten(2).transpose(1, 2)
            t = self.tf_norm(self.tf(self.proj_in(t) + pos))
            m = m + self.proj_out(t).transpose(1, 2).reshape(B, C, D, H, W)
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            o = self.out(d1)[:, 0]
            out = o if TARGET == 'log' else torch.sigmoid(o)
            return out, t

        def forward(self, x):
            return self.forward_with_tokens(x)[0]

    class UNet3DDSTiny(nn.Module):
        """CPU/ONNX 초경량 학생 아키텍처: 순수 3ch + Stride-2 stem(32^3) + Depthwise Separable 3D UNet + 4^3(64tok) Transformer."""
        def __init__(self, base=12, size=64, d_model=64, heads=4, layers=2):
            super().__init__()
            c1, c2, c3, c4 = base, base * 2, base * 4, base * 4
            self.stem = nn.Sequential(
                nn.Conv3d(3, c1, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(4, c1), nn.GELU(),
            )
            self.e1 = _DSBlock3D(c1, c1)       # 32^3
            self.e2 = _DSBlock3D(c1, c2)       # 16^3
            self.e3 = _DSBlock3D(c2, c3)       # 8^3
            self.mid = _DSBlock3D(c3, c4)      # 4^3
            self.pool = nn.MaxPool3d(2)
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
            g = size // 16
            self.proj_in = nn.Linear(c4, d_model)
            self.pos_x = nn.Parameter(torch.zeros(1, g, 1, 1, d_model))
            self.pos_y = nn.Parameter(torch.zeros(1, 1, g, 1, d_model))
            self.pos_z = nn.Parameter(torch.zeros(1, 1, 1, g, d_model))
            nn.init.normal_(self.pos_x, std=0.02)
            nn.init.normal_(self.pos_y, std=0.02)
            nn.init.normal_(self.pos_z, std=0.02)
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=0.0,
                                             batch_first=True, norm_first=True, activation='gelu')
            self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.tf_norm = nn.LayerNorm(d_model)
            self.proj_out = nn.Linear(d_model, c4)
            self.d3 = _DSBlock3D(c4 + c3, c2)  # 8^3
            self.d2 = _DSBlock3D(c2 + c2, c1)  # 16^3
            self.d1 = _DSBlock3D(c1 + c1, c1)  # 32^3
            # 64^3 복원: 32^3 특징 업샘플 + 3ch 원본 입력과 경량 1x1x1 융합 (64^3 3x3x3 Conv 회피 -> CPU 초고속)
            self.head = nn.Sequential(
                nn.Conv3d(c1 + 3, c1, 1, bias=False),
                nn.GELU(),
                nn.Conv3d(c1, 1, 1),
            )

        def forward(self, x):
            s = self.stem(x)
            e1 = self.e1(s)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            m = self.mid(self.pool(e3))
            B, C, D, H, W = m.shape
            pos = (self.pos_x[:, :D] + self.pos_y[:, :, :H] + self.pos_z[:, :, :, :W]).reshape(1, D * H * W, -1)
            t = m.flatten(2).transpose(1, 2)
            t = self.tf_norm(self.tf(self.proj_in(t) + pos))
            m = m + self.proj_out(t).transpose(1, 2).reshape(B, C, D, H, W)
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            o = self.head(torch.cat([self.up(d1), x], 1))[:, 0]
            return o if TARGET == 'log' else torch.sigmoid(o)

    if arch == 'small':
        return UNet3D(base or 16)
    if arch == 'trans':
        return UNet3DTrans(base or 16, size=SIZE_FOR_MODEL)
    if arch == 'trans_xl':
        return UNet3DTransXL(base or 24, size=SIZE_FOR_MODEL, d_model=192, heads=6, layers=6)
    if arch == 'trans_lite':
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=2)
    if arch == 'trans_lite_9ch_log':
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=2,
                             in_feat_9ch=True, zero_snap_log=True)
    if arch == 'trans_lite_coarse2':   # trans_lite + 2칸 묶음 거친 격자 거리 채널
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=2, coarse_f=2)
    if arch == 'trans_lite_coarse2r':  # 위와 같고, 출력을 거친 격자 cf_c에 곱하는 보정으로 바꿈
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=2, coarse_f=2, coarse_resid=True)
    if arch == 'trans_lite_face2r':    # 위와 같고, 거친 격자를 면 연결 판으로 바꿈 (12-10)
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=2, coarse_f=2, coarse_resid=True,
                             coarse_face=True)
    if arch.startswith('trans_lite_l'):   # trans_lite_l<n>: trans_lite와 같은 폭, 트랜스포머만 n층
        return UNet3DTransXL(base or 12, size=SIZE_FOR_MODEL, d_model=96, heads=4, layers=int(arch[12:]))
    if arch == 'ds_lite':
        return UNet3DDSLite(base or 8, size=SIZE_FOR_MODEL, d_model=64, heads=4, layers=2)
    if arch == 'ds_tiny':
        return UNet3DDSTiny(base or 12, size=SIZE_FOR_MODEL, d_model=64, heads=4, layers=2)
    if arch == 'large':
        return UNet3DLarge(base or 32)
    raise ValueError(arch)


def infer_arch_from_state(sd):
    """체크포인트 state_dict 키와 텐서 모양으로 아키텍처 자동 판별."""
    if 'stem.0.weight' in sd:
        return 'ds_tiny'
    if 'e2.dw1.weight' in sd:
        return 'ds_lite'
    if 'pos_x' in sd:
        c1 = sd['e1.conv1.weight'].shape[0]
        if c1 > 14:
            return 'trans_xl'
        if sd['e1.conv1.weight'].shape[1] == 9:
            return 'trans_lite_9ch_log'
        if sd['e1.conv1.weight'].shape[1] == 4:
            if 'coarse_face_flag' in sd:
                return 'trans_lite_face2r'
            return 'trans_lite_coarse2r' if 'coarse_resid_flag' in sd else 'trans_lite_coarse2'
        n_layers = len({k.split('.')[2] for k in sd if k.startswith('tf.layers.')})
        return 'trans_lite' if n_layers == 2 else f'trans_lite_l{n_layers}'
    if 'pos' in sd:
        return 'trans'
    if 'e4.0.weight' in sd:
        return 'large'
    return 'small'


def make_input(blocked, goal, size):
    """채널: 벽, 목표 위치, 목표까지 맨해튼(정규화)."""
    g = np.zeros_like(blocked, dtype=np.float32)
    g[goal] = 1.0
    man = manhattan_field(goal, size) / (3.0 * size)
    return np.stack([blocked.astype(np.float32), g, man])


def batch_tensors(B, G, D, idx, size, dev):
    import torch
    X = np.stack([make_input(B[i], tuple(G[i]), size) for i in idx])
    M = np.stack([manhattan_field(tuple(G[i]), size) for i in idx])
    dist = D[idx].astype(np.float32)
    valid = (dist > 0) & (M > 0)
    if TARGET == 'log':
        y = np.where(valid, np.log(np.maximum(dist, 1) / np.maximum(M, 1)), 0.0).astype(np.float32)
    else:
        y = np.where(valid, M / np.maximum(dist, 1), 1.0).astype(np.float32)
    return (torch.from_numpy(X).to(dev), torch.from_numpy(y).to(dev),
            torch.from_numpy(valid).to(dev))


def train(kind, tau, data, size, dev, steps, bs, lr, tag, arch='small', base=None):
    import torch
    B, G, D, _ = data
    m = make_model(arch, base).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = rng.choice(len(B), size=bs, replace=False)
        x, y, mask = batch_tensors(B, G, D, idx, size, dev)
        pred = m(x)
        e = ((y - pred) if TARGET == 'cf' else (pred - y))[mask]   # e>0 이면 휴리스틱 과대추정
        loss = (e ** 2).mean() if kind == 'mse' else torch.maximum(tau * e, (tau - 1) * e).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == steps:
            if dev == 'cuda':
                torch.cuda.synchronize()
            el = time.time() - t0
            log(f'  {tag} step {step}/{steps} loss {loss.item():.5f} ({el:.0f}s, {1000 * el / step:.0f} ms/step)')
    torch.save(m.state_dict(), os.path.join(HERE, f'ft3d_{tag}.pth'))
    log(f'  {tag} train time {time.time() - t0:.0f}s ({1000 * (time.time() - t0) / steps:.0f} ms/step)')
    return m


def predict_cf(m, blocked, goal, size, dev):
    import torch
    x = torch.from_numpy(make_input(blocked, goal, size))[None].to(dev)
    with torch.no_grad():
        o = m(x)[0]
        if TARGET == 'log':
            o = torch.exp(-torch.clamp(o, min=0.0))       # CF = 맨해튼/실제 = exp(-log비율)
        return o.cpu().numpy()


# ------------------------------------------------------------------ A* (재오픈 허용)
def astar_h(blocked, start, goal, h_arr):
    """h_arr: 맵과 같은 모양의 float 휴리스틱. 재오픈 허용. (확장 수, 경로 비용)"""
    n = blocked.shape[0]
    m = n + 2
    pad = np.ones((m, m, m), bool); pad[1:-1, 1:-1, 1:-1] = blocked
    hp = np.zeros((m, m, m), np.float32); hp[1:-1, 1:-1, 1:-1] = h_arr
    flat, hflat = pad.ravel(), hp.ravel()
    s = (start[0] + 1) * m * m + (start[1] + 1) * m + (start[2] + 1)
    g = (goal[0] + 1) * m * m + (goal[1] + 1) * m + (goal[2] + 1)
    offs = (1, -1, m, -m, m * m, -m * m)
    gbest = {s: 0}
    heap = [(float(hflat[s]), 0, s)]          # (f, -g, node): 동점이면 g 큰 쪽 우선 (2D run.py와 동일)
    expanded = 0
    while heap:
        f, neg, i = heapq.heappop(heap)
        gi = -neg
        if gi > gbest[i]:
            continue
        expanded += 1
        if i == g:
            return expanded, gi
        for o in offs:
            j = i + o
            if flat[j]:
                continue
            gj = gi + 1
            if gj < gbest.get(j, 1 << 30):
                gbest[j] = gj
                heapq.heappush(heap, (gj + float(hflat[j]), -gj, j))
    return expanded, -1


def evaluate(m, kinds, size, n_maps, n_q, scales, dev, seed0=900000):
    """안 본 맵(seed 영역이 학습과 다름)에서 종류별로 평가. m=None 이면 A*(맨해튼)와 BFS 기준 행."""
    res = {}
    for kind in kinds:
        rows = {s: dict(opt=0, exp=0.0, cost=0.0, n=0) for s in scales}
        base_exp, bfs_exp, nq = 0.0, 0.0, 0
        inf_t, inf_n = 0.0, 0
        for mi in range(n_maps):
            b = generate(kind, size, seed=seed0 + 77 * mi + KINDS.index(kind))
            qs = make_queries(b, n_q, seed=mi)
            for st, go in qs:
                man = manhattan_field(go, size)
                d = bfs_dist(b, go)
                opt = int(d[st])
                be, _ = astar_h(b, st, go, man)
                base_exp += be; bfs_exp += int((d >= 0).sum()); nq += 1
                if m is None:
                    continue
                if dev == 'cuda':
                    import torch; torch.cuda.synchronize()
                t_inf = time.time()
                cf = predict_cf(m, b, go, size, dev)
                inf_t += time.time() - t_inf; inf_n += 1
                for s in scales:
                    h = np.maximum(man, s * man / np.maximum(cf, 1e-3))
                    e, c = astar_h(b, st, go, h)
                    r = rows[s]; r['n'] += 1; r['opt'] += (c == opt); r['exp'] += e / be; r['cost'] += c / opt
        out = dict(queries=nq, astar_expansions=base_exp / max(nq, 1),
                   bfs_nodes=bfs_exp / max(nq, 1))
        if m is not None:
            out['infer_ms'] = 1000 * inf_t / max(inf_n, 1)
            out['scales'] = {str(s): dict(optimal=r['opt'] / r['n'], exp_vs_astar=r['exp'] / r['n'],
                                          cost=r['cost'] / r['n']) for s, r in rows.items()}
        res[kind] = out
        log(f'  eval {kind}: A* {out["astar_expansions"]:.0f} nodes, BFS {out["bfs_nodes"]:.0f} nodes')
        if m is not None:
            log(f'    inference {out["infer_ms"]:.1f} ms/map (single, incl. CPU->GPU copy)')
            for s, v in out['scales'].items():
                log(f'    x{s}: optimal {100 * v["optimal"]:.1f}%  exp/A* {100 * v["exp_vs_astar"]:.1f}%  cost {v["cost"]:.4f}')
    return res


# ------------------------------------------------------------------ 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--train_kinds', default='random,cave,building')
    ap.add_argument('--test_kinds', default=','.join(KINDS))
    ap.add_argument('--maps_per_kind', type=int, default=150)
    ap.add_argument('--goals_per_map', type=int, default=4)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--tau', type=float, default=0.97)
    ap.add_argument('--eval_maps', type=int, default=6)
    ap.add_argument('--eval_queries', type=int, default=5)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default='results3d.json')
    ap.add_argument('--arch', default='large', choices=['small', 'large', 'trans'])
    ap.add_argument('--base', type=int, default=None, help='채널 기본값 (small 16, large 32)')
    ap.add_argument('--target', default='cf', choices=['cf', 'log'])
    ap.add_argument('--skip_mse', action='store_true', help='MSE 학습·평가 생략(분위수만)')
    a = ap.parse_args()
    global TARGET, SIZE_FOR_MODEL
    TARGET = a.target
    SIZE_FOR_MODEL = a.size
    if a.quick:
        a.size, a.maps_per_kind, a.goals_per_map, a.steps, a.bs = 32, 6, 2, 60, 4
        a.eval_maps, a.eval_queries, a.procs = 2, 2, 2
        if not a.out.endswith('_quick.json'):          # 동작 확인이 본 실행 결과·체크포인트를 덮어쓰지 않게
            a.out = os.path.splitext(a.out)[0] + '_quick.json'
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log('=== 3D run', vars(a), dev)
    tr = a.train_kinds.split(','); te = a.test_kinds.split(',')
    data = build_dataset(tr, a.size, a.maps_per_kind, a.goals_per_map, 0, a.procs)
    stem = os.path.splitext(a.out)[0]                  # 체크포인트를 실행별로 분리(1차 ft3d_mse.pth 등 덮어쓰기 방지)
    models = {} if a.skip_mse else {'MSE': train('mse', 0, data, a.size, dev, a.steps, a.bs, a.lr, f'{stem}_mse', a.arch, a.base)}
    models[f'pinball {a.tau}'] = train('pin', a.tau, data, a.size, dev, a.steps, a.bs, a.lr, f'{stem}_pin', a.arch, a.base)
    scales_mse = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    scales_pin = [1.2, 1.1, 1.0, 0.97, 0.95, 0.9, 0.85]
    results = {}
    for name, m in models.items():
        m.eval()
        log(f'--- evaluating {name}')
        results[name] = evaluate(m, te, a.size, a.eval_maps, a.eval_queries,
                                 scales_pin if 'pinball' in name else scales_mse, dev)
    json.dump(dict(args=vars(a), train_kinds=tr, results=results),
              open(os.path.join(HERE, a.out), 'w'), indent=1)
    log('=== ALL DONE')


if __name__ == '__main__':
    main()

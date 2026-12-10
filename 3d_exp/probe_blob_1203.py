"""떠 있는 큰 장애물 가설 시험 (12-03 밤, 사후 진단).

가설: 학습 맵에는 작은 덩어리 수천 개(평균 13~73칸)와 판·벽만 있고, 빈 공간에 큰 덩어리 몇 개가 떠 있는 맵은 없다.
그래서 모델이 Warframe의 소행성 같은 큰 덩어리 뒤의 우회를 예측하지 못한다.
시험: 빈 64^3 맵에 모양 하나만 놓고, 목표를 한쪽에 둔 뒤 그림자(우회가 필요한 칸, cf* < 0.9)에서 되찾은 보정을 잰다.
되찾은 보정 = 평균(1 - cf) / 평균(1 - cf*). 1이면 필요한 만큼, 0이면 장애물을 무시(가중 A*와 같음).
출력: ext_warframe/probe_blob_1203.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from maps3d import bfs_dist  # noqa: E402
from train3d_v3 import make_input, manhattan_field  # noqa: E402

N = 64
C = np.indices((N, N, N))


def sphere(r, c=(32, 32, 32)):
    return ((C[0] - c[0]) ** 2 + (C[1] - c[1]) ** 2 + (C[2] - c[2]) ** 2) <= r * r


def box(lo, hi):
    return np.all([(C[i] >= lo[i]) & (C[i] < hi[i]) for i in range(3)], axis=0)


def shapes():
    rng = np.random.default_rng(0)
    # 맵을 가로지르는 판: z=32 평면 전체를 막고 한 모서리(4x4)만 열어 둔다
    wall = (C[2] == 32) & ~((C[0] >= 60) & (C[1] >= 60))
    return {
        '구 r=6 (떠 있음)': sphere(6),
        '구 r=10 (떠 있음)': sphere(10),
        '구 r=16 (떠 있음)': sphere(16),
        '정육면체 20 (떠 있음)': box((22, 22, 22), (42, 42, 42)),
        '얇은 판 40x40 (떠 있음)': box((12, 12, 32), (52, 52, 33)),
        '기둥 20x20 (x축 끝까지)': box((0, 22, 22), (N, 42, 42)),
        '맵 가로지르는 판 (모서리 구멍)': wall,
        '구 r=10 + 잡음 10%': sphere(10) | (rng.random((N, N, N)) < 0.10),
    }


def main():
    import torch
    import val_eval as VE
    from fast_geo_open import apply_geo_open_gpu_fused

    lock = json.load(open(os.path.join(HERE, 'LOCK_warframe_ref_1203.json'), encoding='utf-8'))
    models = {c: ([VE.load(os.path.join(HERE, m), 'cuda') for m in cfg['models']], cfg)
              for c, cfg in lock['candidates'].items() if c != 'single_building'}
    goal = (32, 32, 6)  # 모양 중심(z=32)의 한쪽. 그림자는 z가 큰 쪽에 생긴다
    res = {}
    for name, b in shapes().items():
        b = b.copy()
        b[goal] = False
        d = bfs_dist(b, goal)
        M = manhattan_field(goal, N)
        valid = (d > 0) & (M > 0)
        cf_true = np.where(valid, M / np.maximum(d, 1), 1.0)
        shadow = valid & (cf_true < 0.9)
        row = dict(fill=float(b.mean()), shadow_cells=int(shadow.sum()), cf_true_shadow=float(cf_true[shadow].mean()))
        x = torch.from_numpy(make_input(b, goal, N))[None].cuda()
        with torch.no_grad():
            for c, (ms, cfg) in models.items():
                cf_t = ms[0](x).float() if len(ms) == 1 else torch.stack([m(x).float() for m in ms]).mean(0)
                if cfg['postproc'] == 'apply_geo_open_gpu_fused':
                    cf_t, _ = apply_geo_open_gpu_fused(cf_t, x)
                cf = cf_t[0].cpu().numpy()
                row[c] = dict(recovered=float((1 - cf[shadow]).mean() / (1 - cf_true[shadow]).mean()),
                              cf_shadow=float(cf[shadow].mean()),
                              false_corr=float((1 - cf[valid & (cf_true >= 0.99)]).mean()))
        res[name] = row
        print(f'{name:28s} 막힘 {100*row["fill"]:5.1f}% 그림자 {row["shadow_cells"]:6d}칸 cf* {row["cf_true_shadow"]:.3f} | '
              + ' | '.join(f'{c} 되찾음 {row[c]["recovered"]:.2f} (cf {row[c]["cf_shadow"]:.3f}, 헛보정 {row[c]["false_corr"]:.3f})'
                           for c in models), flush=True)
    with open(os.path.join(HERE, 'ext_warframe', 'probe_blob_1203.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()

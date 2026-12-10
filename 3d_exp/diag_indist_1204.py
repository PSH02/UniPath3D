"""학습한 보정이 왜 거친 격자만 쓴 휴리스틱보다 나쁜가 (12-04 아침, 사후 진단. 판정에 쓰지 않는다).
두 가지를 가른다.
(가) 학습 맵과 같은 분포에서는 학습 모델이 거친 격자보다 낫다 -> 학습 맵에서 배운 보정이 검증 구조로 옮겨 가지 않는 일반화 문제.
(나) 학습 맵에서도 거친 격자보다 나쁘다 -> cf 제곱 오차를 줄이는 학습 목표가 탐색 성능과 맞지 않는 문제.
또 검증 3종에서 cf 제곱 오차(빈 칸 평균)를 함께 보고, 오차 순서와 탐색량 순서가 같은지 본다.
학습 맵: 지금 쓰는 학습 맵 7종, 종류당 30맵(시드 8_800_000+), 맵당 선행 연구 필터 1문제.
출력: ext_warframe/diag_indist_1204.json
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import eval_geoctx_pilot_1203 as E  # noqa: E402
import eval_ratio_stage2_1204 as S2  # noqa: E402
import exp_coarse_1204 as X  # noqa: E402
import val_eval as VE  # noqa: E402
import warframe3d_ref as R  # noqa: E402
from maps3d import bfs_dist, largest_component  # noqa: E402
from train3d_v3 import make_input, manhattan_field  # noqa: E402

TRAIN_KINDS = ['beta', 'beta_fig', 'beta_layer', 'beta_struct2', 'beta_stack', 'beta_layer_open', 'beta_layer_open_noisy']
MODELS = {
    '지금 입력 s1': 'ft3d_v5_gt_old7_lite_8k_s1.pth', '지금 입력 s2': 'ft3d_v5_gt_old7_lite_8k_s2.pth',
    '거친 거리 채널 s1': 'ft3d_v5_gt_old7_coarse2_lite_8k_s1.pth', '거친 거리 채널 s2': 'ft3d_v5_gt_old7_coarse2_lite_8k_s2.pth',
    '거친 격자 보정 s1': 'ft3d_v5_gt_old7_coarse2r_lite_8k_s1.pth', '거친 격자 보정 s2': 'ft3d_v5_gt_old7_coarse2r_lite_8k_s2.pth',
    '최종 학생': 'ft3d_v5_kd_lite_broad_48k_geo1_s1.pth',
}


def train_set():
    import train3d_v4 as T4
    qs = {}
    for ki, kind in enumerate(TRAIN_KINDS):
        out = []
        for mi in range(30):
            seed = 8_800_000 + 1000 * ki + mi
            b = T4.make_sample((seed, 64, [(kind, 1.0)], 'v3'))[0].astype(bool)
            cells = np.argwhere(largest_component(b))
            rng = np.random.default_rng(seed)
            for _ in range(200):
                st, go, opt, man, ok = R.draw(b, cells, rng)
                if ok:
                    out.append((b, st, go))
                    break
        qs['train:' + kind] = out
    return qs


def cf_true(b, go):
    d = bfs_dist(b, go).astype(np.float32)
    M = manhattan_field(go, 64).astype(np.float32)
    valid = (~b) & (d > 0) & (M > 0)
    return np.where(valid, M / np.maximum(d, 1), 1.0).astype(np.float32), valid


def mse_job(args):
    b, go, cfs = args
    t, valid = cf_true(b, go)
    return {k: float(((v.astype(np.float32) - t)[valid] ** 2).mean()) for k, v in cfs.items()}


def main():
    import torch
    sets = train_set()
    vsets = S2.build_sets()
    for k in S2.VAL:
        sets[k] = vsets[k]
    flat = [(name, q) for name, qs in sets.items() for q in qs]
    names = np.array([n for n, _ in flat])
    is_train = np.array([n.startswith('train:') for n in names])
    print({k: len(v) for k, v in sets.items()}, flush=True)
    cfs = [dict() for _ in flat]
    for i, (_, (b, st, go)) in enumerate(flat):
        cfs[i]['거친 격자만'] = (1.0 / X.coarse_K(b, go, 2)).astype(np.float16)
    for label, fn in MODELS.items():
        m = VE.load(os.path.join(HERE, fn), 'cuda')
        with torch.no_grad():
            for i, (_, (b, st, go)) in enumerate(flat):
                cfs[i][label] = m(torch.from_numpy(make_input(b, go, 64))[None].cuda()).float()[0].cpu().numpy().astype(np.float16)
        del m
        torch.cuda.empty_cache()
    labels = ['거친 격자만', *MODELS]
    with mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        mse = pool.map(mse_job, [(b, go, cfs[i]) for i, (_, (b, st, go)) in enumerate(flat)], chunksize=4)
        tr = [i for i in range(len(flat)) if is_train[i]]
        base = pool.map(E.base_job, [flat[i][1] for i in tr], chunksize=2)
        a = np.array([r['a'] for r in base], float)
        opt = np.array([r['opt'] for r in base], float)
        srch = {}
        for label in labels:
            res = pool.map(E.model_job, [(*flat[i][1], cfs[i][label]) for i in tr], chunksize=2)
            srch[label] = (np.array([r[0] for r in res], float) / a, np.array([r[1] for r in res], float) / opt)
        srch['WA*1.5'] = (np.array([r['wa'] for r in base], float) / a, np.array([r['wc'] for r in base], float) / opt)
    out = {}
    tnames = names[is_train]
    for sname in sets:
        i = names == sname
        row = {l: dict(mse=float(np.mean([mse[j][l] for j in np.where(i)[0]]))) for l in labels}
        if sname.startswith('train:'):
            ti = tnames == sname
            for l in [*labels, 'WA*1.5']:
                row.setdefault(l, {}).update(exp=float(srch[l][0][ti].mean()), cost=float(srch[l][1][ti].mean()))
        out[sname] = row
    allt = {l: dict(exp=float(srch[l][0].mean()), cost=float(srch[l][1].mean())) for l in [*labels, 'WA*1.5']}
    for l in labels:
        allt[l]['mse'] = float(np.mean([mse[j][l] for j in np.where(is_train)[0]]))
    out['train:전체'] = allt
    with open(os.path.join(HERE, 'ext_warframe', 'diag_indist_1204.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('탐색량 (학습 맵 문제, A* 대비) / cf 제곱 오차 x1000')
    print('묶음'.ljust(30) + ''.join(l.ljust(14) for l in labels))
    for sname, row in out.items():
        print(f'{sname:30s}' + ''.join((f'{100*row[l]["exp"]:5.1f}% ' if 'exp' in row[l] else '       ') + f'{1000*row[l]["mse"]:5.1f}'.ljust(7) for l in labels))
    print(f'WA*1.5 학습 맵 전체 {100*allt["WA*1.5"]["exp"]:.1f}%')


if __name__ == '__main__':
    main()

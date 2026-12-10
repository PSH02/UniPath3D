"""외부 벤치마크 고정 평가: Warframe에서 UniPath3D (PROTOCOL_warframe_face_mix_1210.md). 한 번만 돌린다.
문제 선택은 warframe3d_ref.make_ref_instances(12-03과 같은 설정, 새 조각 시드), 계산은 eval_locked_1210.job과 같다.
출력: results_warframe_face_mix_1210.json
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import eval_locked_1210 as L  # noqa: E402
import warframe3d_ref as R  # noqa: E402

LOCK = json.load(open(os.path.join(HERE, 'LOCK_warframe_face_mix_1210.json'), encoding='utf-8'))
OUT = os.path.join(HERE, 'results_warframe_face_mix_1210.json')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def main(out=OUT, seed0=None, max_maps=None):
    import val_eval as VE
    if os.path.exists(out):
        raise SystemExit(f'{out}가 이미 있다. 고정 평가는 한 번만 돌린다.')
    for f, h in LOCK['files'].items():
        got = sha256(os.path.join(HERE, f))
        if got != h:
            raise SystemExit(f'해시 불일치: {f} {got} != {h}')
    print('해시 확인 통과', flush=True)
    mc = LOCK['maps']
    pool = mp.get_context('spawn').Pool(max(1, (os.cpu_count() or 2) - 2))
    crops, draw_log = R.make_ref_instances(None, mc['cap_per_crop'], mc['draws_per_crop'], mc['draws_per_map'],
                                           mc['max_crops_per_map'], mc['crop_seed0'] if seed0 is None else seed0, pool)
    if max_maps:                                              # 짧은 확인용
        keep = sorted({c[0] for c in crops})[:max_maps]
        crops = [c for c in crops if c[0] in keep]
    qs = [(b, st, go) for _, _, b, sg in crops for st, go in sg]
    maps = np.array([name for name, _, _, sg in crops for _ in sg])
    print(f'문제 {len(qs)}개, 맵 {len(set(maps))}개', flush=True)
    m = VE.load(os.path.join(HERE, L.STUDENT), 'cuda')
    ks = L.student_K(m, qs)
    res = pool.map(L.job, [(*q, k) for q, k in zip(qs, ks)], chunksize=4)
    pool.close()
    summ = L.summarize(res)
    rng = np.random.default_rng(1)
    a = np.array([r['a'][0] for r in res], float)
    er = {n: np.array([r[n][0] for r in res], float) / a for n in L.METHODS}
    d_wa = er['face_mix'] - er['wa']
    summ['diff_face_mix_minus_wa'] = dict(mean=float(d_wa.mean()), ci95=L.boot_ci(d_wa, rng))
    summ['per_map_mean'] = {n: float(np.mean([er[n][maps == mp_].mean() for mp_ in sorted(set(maps))])) for n in L.METHODS}
    fm = summ['methods']['face_mix']
    lc = summ['diff_face_mix_minus_face']['ci95']
    verdict = dict(goal=bool(fm['exp_mean'] <= 0.50 and fm['cost_mean'] <= 1.05),
                   beats_wa=bool(summ['diff_face_mix_minus_wa']['ci95'][1] < 0),
                   learning=('정보를 더함' if lc[1] < 0 else ('해로움' if lc[0] > 0 else '가를 수 없음')))
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(dict(lock=LOCK, summary=summ, verdict=verdict, draw_log=draw_log), f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(summary=summ, verdict=verdict), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

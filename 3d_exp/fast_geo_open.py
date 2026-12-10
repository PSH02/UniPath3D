"""geo_open 후처리 고속화 모듈 (GPU 슬라이스 융합 + CPU 정적 맵 캐싱).

ens_eval.apply_geo_open_cf / distill3d.apply_geo_open_gpu 와 수학적으로 동일한 출력을
더 낮은 지연 시간으로 계산하고, 동등성 및 속도를 자가 검증한다.
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _sum6_torch(t):
    """3D 배치 텐서 (B, N, N, N)에 대해 자기 자신 + 6-이웃 합을 슬라이스 덧셈으로 계산한다."""
    s = t.clone()
    s[:, :-1] += t[:, 1:]
    s[:, 1:] += t[:, :-1]
    s[:, :, :-1] += t[:, :, 1:]
    s[:, :, 1:] += t[:, :, :-1]
    s[:, :, :, :-1] += t[:, :, :, 1:]
    s[:, :, :, 1:] += t[:, :, :, :-1]
    return s


def apply_geo_open_gpu_fused(cf, x):
    """distill3d.apply_geo_open_gpu의 슬라이스 융합 GPU 버전. (cf_out, K_out) 반환."""
    import torch
    K = 1.0 / cf.clamp(min=1e-3)
    free = x[:, 0] < 0.5
    valid = free & (x[:, 1] < 0.5)
    v = valid.float()
    inv_c = _sum6_torch(v).clamp_(min=1.0).reciprocal_()

    g1 = torch.where(valid, _sum6_torch(K * v) * inv_c, K)
    g2 = torch.where(valid, _sum6_torch(g1 * v) * inv_c, g1)

    interior = free.clone()
    interior[:, :-1] &= free[:, 1:]
    interior[:, 1:] &= free[:, :-1]
    interior[:, :, :-1] &= free[:, :, 1:]
    interior[:, :, 1:] &= free[:, :, :-1]
    interior[:, :, :, :-1] &= free[:, :, :, 1:]
    interior[:, :, :, 1:] &= free[:, :, :, :-1]
    interior &= valid

    K_out = torch.where(interior, g2, K).clamp_(min=1.0)
    return 1.0 / K_out, K_out


def _sum6_np(t, out=None):
    """3D NumPy float32 배열 (N, N, N)에 대해 자기 자신 + 6-이웃 합을 계산한다."""
    if out is None:
        s = t.copy()
    else:
        np.copyto(out, t)
        s = out
    s[:-1] += t[1:]
    s[1:] += t[:-1]
    s[:, :-1] += t[:, 1:]
    s[:, 1:] += t[:, :-1]
    s[:, :, :-1] += t[:, :, 1:]
    s[:, :, 1:] += t[:, :, :-1]
    return s


class GeoOpenCPUCache:
    """맵 b (N, N, N bool)에 대해 불변인 free/interior/c_free를 1회 사전 계산한다."""

    def __init__(self, b):
        free = ~np.asarray(b, dtype=bool)
        self.shape = free.shape
        self.free = free
        self.free_f = free.astype(np.float32)
        self.c_free = _sum6_np(self.free_f)

        interior = free.copy()
        interior[:-1] &= free[1:]
        interior[1:] &= free[:-1]
        interior[:, :-1] &= free[:, 1:]
        interior[:, 1:] &= free[:, :-1]
        interior[:, :, :-1] &= free[:, :, 1:]
        interior[:, :, 1:] &= free[:, :, :-1]
        self.interior = interior

        # 재사용 작업 버퍼 (단일 스레드/쿼리 루프 내 할당 감소)
        self._c_valid = np.empty(self.shape, dtype=np.float32)
        self._buf_kv = np.empty(self.shape, dtype=np.float32)
        self._buf_s = np.empty(self.shape, dtype=np.float32)


def _dec_goal_neighbors(c_arr, go):
    gx, gy, gz = int(go[0]), int(go[1]), int(go[2])
    nx, ny, nz = c_arr.shape
    c_arr[gx, gy, gz] -= 1.0
    if gx > 0:
        c_arr[gx - 1, gy, gz] -= 1.0
    if gx + 1 < nx:
        c_arr[gx + 1, gy, gz] -= 1.0
    if gy > 0:
        c_arr[gx, gy - 1, gz] -= 1.0
    if gy + 1 < ny:
        c_arr[gx, gy + 1, gz] -= 1.0
    if gz > 0:
        c_arr[gx, gy, gz - 1] -= 1.0
    if gz + 1 < nz:
        c_arr[gx, gy, gz + 1] -= 1.0


def apply_geo_open_cpu_fast(cf, go, cache, return_cf=False):
    """정적 맵 캐시 기반으로 K_out (기본) 또는 (cf_out, K_out)를 계산한다."""
    K = 1.0 / np.maximum(np.asarray(cf, dtype=np.float32), np.float32(1e-3))
    c_valid = cache._c_valid
    np.copyto(c_valid, cache.c_free)
    _dec_goal_neighbors(c_valid, go)
    np.maximum(c_valid, np.float32(1.0), out=c_valid)
    np.reciprocal(c_valid, out=c_valid)  # inv_c

    valid = cache.free
    kv = cache._buf_kv
    s = cache._buf_s

    # Pass 1
    np.multiply(K, cache.free_f, out=kv)
    kv[go] = 0.0
    _sum6_np(kv, out=s)
    s *= c_valid
    g1 = np.where(valid, s, K)
    g1[go] = K[go]

    # Pass 2
    np.multiply(g1, cache.free_f, out=kv)
    kv[go] = 0.0
    _sum6_np(kv, out=s)
    s *= c_valid

    K_out = np.where(cache.interior, s, K)
    K_out[go] = K[go]
    np.maximum(K_out, np.float32(1.0), out=K_out)
    if return_cf:
        return (1.0 / K_out).astype(np.float32), K_out
    return K_out


def benchmark_and_verify():
    import torch
    import maps3d_v3 as V3
    from maps3d import make_queries
    from train3d_v3 import make_input
    import ens_eval as EE
    import distill3d as D3
    import val_eval as VE

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_path = os.path.join(HERE, 'ft3d_v5_best_trans_xl_96k_s1.pth')
    model = VE.load(model_path, dev) if os.path.exists(model_path) else None

    rng = np.random.default_rng(1201)
    samples = []
    for mi in range(10):
        kind = ('building', 'cave', 'maze3d', 'terrain')[mi % 4]
        b, _ = V3.generate(kind, 64, seed=990_000 + mi, split='test')
        qs = make_queries(b, 1, seed=mi)
        st, go = [tuple(int(v) for v in p) for p in qs[0]]
        if model is not None:
            x = torch.from_numpy(make_input(b, go, 64))[None].to(dev)
            with torch.no_grad():
                cf = model(x)[0].float().cpu().numpy()
        else:
            cf = rng.uniform(0.2, 1.0, size=(64, 64, 64)).astype(np.float32)
            x = torch.from_numpy(make_input(b, go, 64))[None].to(dev)
        samples.append((b, go, cf, x))

    max_err_cpu = 0.0
    max_err_gpu = 0.0
    for b, go, cf, x in samples:
        cf_orig = EE.apply_geo_open_cf(cf, b, go)
        k_orig = 1.0 / np.maximum(cf_orig, np.float32(1e-3))
        cache = GeoOpenCPUCache(b)
        cf_fast, k_fast = apply_geo_open_cpu_fast(cf, go, cache, return_cf=True)
        max_err_cpu = max(max_err_cpu, float(np.max(np.abs(k_fast - k_orig))), float(np.max(np.abs(cf_fast - cf_orig))))

        if dev == 'cuda':
            cf_t = torch.from_numpy(cf)[None].to(dev)
            cf_gpu_orig = D3.apply_geo_open_gpu(cf_t, x)[0].float().cpu().numpy()
            cf_gpu_fast, k_gpu_fast = apply_geo_open_gpu_fused(cf_t, x)
            cf_gpu_fast = cf_gpu_fast[0].float().cpu().numpy()
            k_gpu_fast = k_gpu_fast[0].float().cpu().numpy()
            max_err_gpu = max(
                max_err_gpu,
                float(np.max(np.abs(cf_gpu_fast - cf_orig))),
                float(np.max(np.abs(cf_gpu_fast - cf_gpu_orig))),
                float(np.max(np.abs(k_gpu_fast - k_orig))),
            )

    print(f'[동등성 검증] max|err_cpu| = {max_err_cpu:.3e}, max|err_gpu| = {max_err_gpu:.3e}')
    assert max_err_cpu < 1e-4 and max_err_gpu < 1e-4, f'수치 오차 초과: cpu={max_err_cpu}, gpu={max_err_gpu}'

    # 속도 벤치마크 (50회 반복)
    b0, go0, cf0, x0 = samples[0]
    cache0 = GeoOpenCPUCache(b0)
    for _ in range(5):
        EE.apply_geo_open_cf(cf0, b0, go0)
        apply_geo_open_cpu_fast(cf0, go0, cache0)

    n_rep = 50
    t0 = time.perf_counter()
    for _ in range(n_rep):
        EE.apply_geo_open_cf(cf0, b0, go0)
    cpu_orig_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        apply_geo_open_cpu_fast(cf0, go0, cache0)
    cpu_fast_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

    # 캐시 생성 포함 1회성 비용도 별도 측정
    t0 = time.perf_counter()
    for _ in range(n_rep):
        c_tmp = GeoOpenCPUCache(b0)
        apply_geo_open_cpu_fast(cf0, go0, c_tmp)
    cpu_cold_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

    print(f'[CPU 속도] orig={cpu_orig_ms:.2f} ms | cached_fast={cpu_fast_ms:.2f} ms (-{100*(1-cpu_fast_ms/cpu_orig_ms):.1f}%) | cold_fast={cpu_cold_ms:.2f} ms (-{100*(1-cpu_cold_ms/cpu_orig_ms):.1f}%)')

    if dev == 'cuda':
        cf_t = torch.from_numpy(cf0)[None].to(dev)
        for _ in range(10):
            D3.apply_geo_open_gpu(cf_t, x0)
            apply_geo_open_gpu_fused(cf_t, x0)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_rep):
            D3.apply_geo_open_gpu(cf_t, x0)
        torch.cuda.synchronize()
        gpu_orig_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

        t0 = time.perf_counter()
        for _ in range(n_rep):
            apply_geo_open_gpu_fused(cf_t, x0)
        torch.cuda.synchronize()
        gpu_fast_ms = 1000.0 * (time.perf_counter() - t0) / n_rep
        print(f'[GPU 속도] conv3d_orig={gpu_orig_ms:.2f} ms | slice_fused={gpu_fast_ms:.2f} ms (-{100*(1-gpu_fast_ms/gpu_orig_ms):.1f}%)')


if __name__ == '__main__':
    benchmark_and_verify()

"""Tiled FlashAttention forward pass in CUDA, with online softmax.

Standard attention materializes the full (N x N) score and probability matrices.
FlashAttention streams K/V through shared memory in tiles and keeps, per query row,
a running max `m`, running sum `l` and unnormalized output `o`, rescaling them as each
tile arrives. The N x N matrix never exists, so extra memory is O(N*d) instead of O(N^2).

Run:  pip install ninja   (PyTorch needs it to compile the CUDA code; Colab doesn't ship it)
      python flash_attn.py   (CPU: checks the algorithm; CUDA GPU: also builds and benchmarks the kernel)
"""
import math
import statistics
import torch

D, BR, BC = 64, 32, 32  # head dim (GPT-2), query rows per block, key/value rows per tile


def standard_attention(q, k, v, causal):
    s = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(q.size(-1)))  # (B, H, N, N): the memory hog
    if causal:
        N = q.size(2)
        s.masked_fill_(torch.ones(N, N, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return s.softmax(dim=-1) @ v


def flash_reference(q, k, v, causal):
    """The kernel's algorithm in plain PyTorch (all rows at once, K/V in tiles of BC). CPU-checkable."""
    N, scale = q.size(2), 1 / math.sqrt(q.size(-1))
    m = torch.full(q.shape[:-1] + (1,), float("-inf"))  # running max per row
    l = torch.zeros(q.shape[:-1] + (1,))                # running softmax denominator
    o = torch.zeros_like(q)                              # running unnormalized output
    rows = torch.arange(N)[:, None]
    for j0 in range(0, N, BC):
        kj, vj = k[..., j0:j0 + BC, :], v[..., j0:j0 + BC, :]
        s = (q @ kj.transpose(-2, -1)) * scale
        if causal:
            s = s.masked_fill(torch.arange(j0, j0 + kj.size(2))[None, :] > rows, float("-inf"))
        m_new = torch.maximum(m, s.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)  # rescale what was accumulated under the old max
        p = torch.exp(s - m_new)
        l = l * alpha + p.sum(-1, keepdim=True)
        o = o * alpha + p @ vj
        m = m_new
    return o / l


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

constexpr int D = 64, BR = 32, BC = 32;

// One thread block = BR query rows of one (batch, head). One thread = one query row.
// ponytail: 32-thread blocks, fp32, one row per thread: simple, not fast. Upgrade: warp-level
// tiles with tensor cores (fp16/bf16), more rows per block, double-buffered K/V loads.
__global__ void flash_fwd(const float* __restrict__ Q, const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O,
                          int N, float scale, bool causal) {
    const size_t base = (size_t)blockIdx.y * N * D;   // start of this (batch, head)
    const float *Qb = Q + base, *Kb = K + base, *Vb = V + base;
    const int qi = blockIdx.x * BR + threadIdx.x;      // this thread's query row

    __shared__ float Ks[BC][D];
    __shared__ float Vs[BC][D];

    float q[D], o[D];
    for (int d = 0; d < D; d++) {
        q[d] = qi < N ? Qb[(size_t)qi * D + d] * scale : 0.f;
        o[d] = 0.f;
    }
    float m = -INFINITY, l = 0.f;

    // Causal: keys after this block's last query are never needed.
    const int kv_end = causal ? min(N, (int)(blockIdx.x + 1) * BR) : N;
    for (int kv0 = 0; kv0 < kv_end; kv0 += BC) {
        // Cooperative, coalesced load of one K/V tile into shared memory (zero-pad past N).
        for (int i = threadIdx.x; i < BC * D; i += BR) {
            int r = i / D, c = i % D, kj = kv0 + r;
            Ks[r][c] = kj < N ? Kb[(size_t)kj * D + c] : 0.f;
            Vs[r][c] = kj < N ? Vb[(size_t)kj * D + c] : 0.f;
        }
        __syncthreads();

        float s[BC], m_tile = -INFINITY;
        for (int j = 0; j < BC; j++) {
            int kj = kv0 + j;
            float x = -INFINITY;
            if (kj < N && !(causal && kj > qi)) {
                x = 0.f;
                for (int d = 0; d < D; d++) x += q[d] * Ks[j][d];
            }
            s[j] = x;
            m_tile = fmaxf(m_tile, x);
        }
        // Online softmax. Tile 0 always holds key 0, which every row may see,
        // so m_new is finite and alpha = exp(-inf) = 0 on the first tile (no NaN).
        float m_new = fmaxf(m, m_tile);
        float alpha = expf(m - m_new);
        l *= alpha;
        for (int d = 0; d < D; d++) o[d] *= alpha;
        for (int j = 0; j < BC; j++) {
            float p = expf(s[j] - m_new);  // masked keys: exp(-inf) = 0
            l += p;
            for (int d = 0; d < D; d++) o[d] += p * Vs[j][d];
        }
        m = m_new;
        __syncthreads();  // everyone done with this tile before it is overwritten
    }
    if (qi < N)
        for (int d = 0; d < D; d++) O[base + (size_t)qi * D + d] = o[d] / l;
}

torch::Tensor flash_attn_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(q.dim() == 4 && q.size(3) == D, "shape must be (B, H, N, 64)");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v shapes must match");
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous();
    const int N = q.size(2);
    auto o = torch::empty_like(q);
    dim3 grid((N + BR - 1) / BR, q.size(0) * q.size(1));
    flash_fwd<<<grid, BR, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
        N, 1.0f / sqrtf((float)D), causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}
"""


def load_kernel():
    from torch.utils.cpp_extension import load_inline
    return load_inline(
        name="flash_attn_ext",
        cpp_sources="torch::Tensor flash_attn_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);",
        cuda_sources=CUDA_SRC,
        functions=["flash_attn_forward"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    ).flash_attn_forward


def measure(fn, q, k, v):
    """Returns (output, extra bytes allocated during the call incl. the output, median ms)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn(q, k, v, True)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(q, k, v, True)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return out, extra, statistics.median(times)


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) Algorithm check on CPU: tiled online softmax == standard softmax attention.
    for N in (1, 31, 100, 257):
        q, k, v = (torch.randn(2, 3, N, D) for _ in range(3))
        for causal in (False, True):
            ref = standard_attention(q, k, v, causal)
            assert torch.allclose(flash_reference(q, k, v, causal), ref, atol=1e-5), (N, causal)
    print("OK: online-softmax reference == standard attention (CPU)")

    if not torch.cuda.is_available():
        print("No CUDA GPU: skipping kernel build and benchmark. Run this on an NVIDIA GPU (e.g. Colab).")
        raise SystemExit

    # 2) Kernel check on GPU, including N not divisible by the tile size.
    flash = load_kernel()
    for N in (1, 31, 100, 1000, 1024):
        q, k, v = (torch.randn(2, 3, N, D, device="cuda") for _ in range(3))
        for causal in (False, True):
            err = (flash(q, k, v, causal) - standard_attention(q, k, v, causal)).abs().max().item()
            assert err < 1e-4, f"N={N} causal={causal} max error {err}"
    print("OK: CUDA kernel == standard attention (GPU)")

    # 3) Memory + time: one GPT-2 attention layer (batch 1, 12 heads, d=64), causal, fp32.
    print(f"\n{torch.cuda.get_device_name()}  batch=1 heads=12 d=64 causal fp32")
    print(f"{'N':>6} {'standard MiB':>13} {'flash MiB':>10} {'mem ratio':>10} {'standard ms':>12} {'flash ms':>9}")
    for N in (1024, 2048, 4096, 8192):
        q, k, v = (torch.randn(1, 12, N, D, device="cuda") for _ in range(3))
        o_std, mem_std, t_std = measure(standard_attention, q, k, v)
        o_fl, mem_fl, t_fl = measure(flash, q, k, v)
        assert (o_std - o_fl).abs().max().item() < 1e-4
        del o_std, o_fl
        print(f"{N:>6} {mem_std / 2**20:>13.1f} {mem_fl / 2**20:>10.1f} {mem_std / mem_fl:>9.0f}x {t_std:>12.2f} {t_fl:>9.2f}")
    print("MiB = extra GPU memory allocated during the call, including the output (inputs excluded).")

# Issues resolved

## Step 1: GPT-2 from scratch

### Default Python is too new for PyTorch
- **Found:** Homebrew's `python3` is 3.15; installing `torch` into it isn't possible (no wheels for 3.15 yet).
- **Fixed:** created a project venv on Python 3.12 with `uv venv -p 3.12 .venv`, and installed torch 2.16, transformers 5.27 and tiktoken there.

### Editor reported "Import torch could not be resolved"
- **Found:** Pyright diagnostics on `gpt2.py` after the code was written, even though the script ran fine.
- **Fixed:** added `pyrightconfig.json` pointing Pyright at `.venv`.

### Hugging Face GPT-2 weights don't load directly into `nn.Linear`
- **Found:** while writing the loader: HF stores attention/MLP projections as `Conv1D` with shape (in, out); `nn.Linear` expects (out, in). HF's checkpoint also has a causal-mask buffer (`attn.bias`) and a separate `lm_head` that's tied to the token embeddings.
- **Fixed:** transpose `c_attn`, `c_proj` and `c_fc` weights; skip `attn.bias` and `lm_head`; compute logits with `wte.weight.T`.
- **Verified:** logits match HF within 1e-3, and 20 greedy tokens match HF's `generate` exactly (self-check in `gpt2.py`).

### Editor still flagged imports after adding `pyrightconfig.json`
- **Found:** new files still showed "Import torch could not be resolved".
- **Checked:** `pyright gpt2.py` from the command line resolves every import, so the config is right; the editor's language server loaded before the config existed and needs a restart.
- **Accepted:** one remaining Pyright error on `hf.generate(...)` is a false positive in transformers' type hints; the code runs and the check passes.

## Step 2: KV cache

### Position embeddings must continue from the cached length
- **Found:** while writing the cache: with a cache, the model only sees the new token, so `arange(T)` would give it position 0 instead of its real position.
- **Fixed:** positions start at `past = cached length`.

### Causal mask must handle cached keys
- **Found:** queries now see `past + T` keys, not `T`, so a square `T×T` mask no longer fits.
- **Fixed:** mask is `T × (past+T)` with `tril(diagonal=past)`: query `i` sits at absolute position `past+i`.

### Uncached `generate` silently cropped context past 1024 tokens
- **Found:** step 1 used `idx[:, -CTX:]`; a cache can't be cropped the same way (positions would shift).
- **Fixed:** replaced the crop with an assert that the sequence fits GPT-2's 1024-token context, for both paths.
- **Verified:** cached and uncached greedy generation give identical tokens (self-check in `gpt2.py`).

### Benchmark: what "decode latency" means
- **Decision:** measure one decode step at context length L (median of 10 runs after a warmup, batch 1, fp32, 4 CPU threads): no cache = forward over L tokens; cache = forward over 1 token with L-1 cached. Prefill isn't timed.
- **Result (this Mac):** 2.6× at 64 tokens, 9.5× at 512, 20.8× at 1024. Speedup grows with length because uncached cost grows with L while cached cost stays nearly flat.
- **Known limit:** `torch.cat` reallocates the cache every step (marked `ponytail:` in `gpt2.py`); fine at GPT-2 scale.

## Step 3: Prefix-sharing KV cache

### Expanding the shared prefix would silently copy it
- **Found:** while designing: `prefix_kv.expand(B, ...)` is free, but step 2's `torch.cat([cached, new])` would materialize a full per-row copy on the first step, so memory wouldn't actually be shared.
- **Fixed:** the prefix K/V is kept separate (batch size 1) and never concatenated into the per-row cache. Attention computes prefix scores by folding the batch into the query dimension, `(H, B*T, D) @ (H, D, prefix)`, against the single stored copy, then does one softmax over prefix + own keys together.

### Prompts in a batch have different suffix lengths
- **Found:** a batch needs a rectangular tensor, but suffixes vary (8–32 tokens in the benchmark).
- **Fixed:** left-pad suffixes, pass a per-row key mask (`False` = padding), and pass explicit per-row position ids so each real token keeps its true position (padding doesn't shift positions).

### Left-padding the whole prompt would produce NaNs
- **Found:** with `[pad][prefix][suffix]`, a pad query at position 0 can see no real key; every score is `-inf`, softmax gives NaN, and `0 × NaN` leaks NaN into real rows through `att @ v`.
- **Fixed:** layout is `[prefix][pad][suffix]` in both paths, so every query, padding included, sees at least the prefix.
- **Verified:** for each prompt, shared batched output == unshared batched output == generating that prompt alone, unpadded (self-check in `prefix_share.py`).

### Benchmark definition and result
- **Workload:** batch 16, random 512-token shared prefix, suffixes 8–32 tokens, 32 new tokens, greedy, fp32. Both paths use the KV cache, so only prefix sharing differs. End-to-end time (prefill + decode), median of 3 runs after a warmup.
- **Result (this Mac, CPU):** 8.61 s → 2.00 s (**4.31× faster**), KV cache 646.9 MiB → 106.9 MiB (**6.05× smaller**).
- **Result (Colab GPU, same workload):** correctness check passes on GPU; 1.191 s → 0.503 s (**2.37× faster**), same 6.05× smaller KV cache. The GPU gain is smaller than the CPU gain, likely because the GPU handles the redundant prefix work in parallel, so recomputing it costs relatively less; not profiled.

## Step 4: FlashAttention CUDA kernel

### No CUDA on the development machine
- **Found:** this Mac has no NVIDIA GPU and no `nvcc`, so the kernel can't be compiled or run locally.
- **Workaround:** `flash_attn.py` contains a plain-PyTorch version of the exact algorithm the kernel runs (K/V in tiles of 32, running max/sum, rescaling). It's checked against standard attention on CPU for N = 1, 31, 100, 257, causal and not: passes. The CUDA kernel itself is checked and benchmarked when the same file runs on a GPU.
- **Result (Colab, Tesla T4, `runner.ipynb`):** kernel builds and matches standard attention (max error < 1e-4) for every tested N, causal and not.

| N | standard MiB | flash MiB | memory ratio | standard ms | flash ms |
|---:|---:|---:|---:|---:|---:|
| 1024 | 99 | 3 | 33× | 3.02 | 3.48 |
| 2048 | 390 | 6 | 65× | 11.61 | 11.21 |
| 4096 | 1548 | 12 | 129× | 36.07 | 17.34 |
| 8192 | 6168 | 24 | **257×** | 155.57 | 61.65 |

The ratio doubles with N, as expected from O(N²) vs O(N·d). The simple fp32 kernel is slightly slower than PyTorch at 1K tokens, but 2.5× faster at 8K, where standard attention is bound by moving the N×N matrices through GPU memory.

### Online softmax can produce NaN on the first tile
- **Found:** while writing the update: the running max starts at `-inf`; if a whole tile were masked, `m_new` would also be `-inf` and `exp(-inf - -inf)` = NaN.
- **Resolved:** tile 0 always contains key 0, which every query (causal or not) may see, so `m_new` is finite after the first tile and `alpha = exp(-inf) = 0`. Later all-masked tiles keep the old finite max. Documented in the kernel.

### Sequence lengths that aren't a multiple of the tile size
- **Fixed:** out-of-range K/V rows load as zeros and get score `-inf`; out-of-range query threads still join the loads and `__syncthreads()` (so the block can't deadlock) but don't write output. The GPU test includes N = 1, 31, 100, 1000.

### Causal blocks were doing wasted work
- **Fixed:** with a causal mask, a block stops loading K/V tiles after its last query row (`kv_end`), roughly halving work.

### "1000× less memory" depends on what is counted
- **Decision:** the benchmark reports extra GPU memory allocated during the call, including the output, excluding the inputs. Standard attention holds the N×N score and probability matrices (~2·N² floats per head); the kernel holds only the output (N·d floats per head), so the ratio should be around 2N/d ≈ 256× at N = 8192. Counting only the N×N matrices against the kernel's per-row `m`/`l` stats would give a much larger number; whichever definition is used must be stated with the number.

### Kernel build failed on Colab: "Ninja is required to load C++ extensions"
- **Found:** first GPU run on Colab. The CPU algorithm check passed, then `load_inline` stopped before compiling: PyTorch builds inline CUDA extensions with the `ninja` build tool, and Colab's image doesn't include it.
- **Fixed:** `pip install ninja` before running; added to the run instructions at the top of `flash_attn.py`. Not a code bug.

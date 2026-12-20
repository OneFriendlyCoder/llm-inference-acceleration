# LLM Inference Acceleration

Three techniques for faster, lighter LLM inference, built on a from-scratch PyTorch GPT-2 (124M):

1. **KV caching**: reuse past keys/values instead of recomputing them every token.
2. **Prefix-sharing KV cache**: in a batch whose prompts share a prefix (e.g. a system prompt), compute and store that prefix once.
3. **FlashAttention CUDA kernel**: tiled attention with online softmax that never materializes the N×N score matrix.

Every optimization is checked against a reference: outputs must match exactly (or within float tolerance for the kernel).

## Results

### 1. KV caching: per-token decode latency (CPU, Apple Silicon, fp32, batch 1, 4 threads)

| Context length | No cache | KV cache | Speedup |
|---:|---:|---:|---:|
| 64 | 51.5 ms | 20.0 ms | 2.6× |
| 128 | 70.8 ms | 19.9 ms | 3.6× |
| 256 | 129.9 ms | 22.3 ms | 5.8× |
| 512 | 271.1 ms | 28.4 ms | 9.5× |
| 1024 | 718.3 ms | 34.5 ms | **20.8×** |

Without a cache each step costs O(L); with one, the cost stays nearly flat.

### 2. Prefix sharing: end-to-end batched generation

Workload: 16 prompts, 512-token shared prefix, 8–32-token suffixes, 32 new tokens, greedy, fp32. Both sides use the KV cache, so only prefix sharing differs.

| Device | No sharing | Shared prefix | Speedup | KV cache memory |
|---|---:|---:|---:|---:|
| CPU (Apple Silicon) | 8.61 s | 2.00 s | **4.31×** | 646.9 → 106.9 MiB (6.05× smaller) |
| GPU (Tesla T4) | 1.191 s | 0.503 s | **2.37×** | 646.9 → 106.9 MiB (6.05× smaller) |

### 3. FlashAttention kernel vs standard attention (Tesla T4, 1 batch, 12 heads, d = 64, causal, fp32)

| Tokens | Standard memory | Flash memory | Memory ratio | Standard time | Flash time |
|---:|---:|---:|---:|---:|---:|
| 1024 | 99 MiB | 3 MiB | 33× | 3.02 ms | 3.48 ms |
| 2048 | 390 MiB | 6 MiB | 65× | 11.61 ms | 11.21 ms |
| 4096 | 1548 MiB | 12 MiB | 129× | 36.07 ms | 17.34 ms |
| 8192 | 6168 MiB | 24 MiB | **257×** | 155.57 ms | **61.65 ms** |

Memory = extra GPU memory allocated during the call, including the output, excluding the inputs. The ratio grows linearly with N (O(N²) vs O(N·d)).

## How it works

### GPT-2 from scratch (`gpt2.py`)
A plain PyTorch GPT-2 small that loads OpenAI's pretrained weights from Hugging Face. HF stores projection weights as `Conv1D` (in, out), so they're transposed for `nn.Linear`; the LM head is tied to the token embeddings.

### KV cache (`gpt2.py`)
Each attention layer returns its K/V; on the next step only the new token is run, and its K/V are appended. Two details matter:
- **Positions** continue from the cached length, not from 0.
- **Causal mask** is `T × (past + T)` with `tril(diagonal=past)`, since query `i` sits at absolute position `past + i`.

### Prefix sharing (`prefix_share.py`, attention in `gpt2.py`)
- The prefix is prefilled once with batch size 1. Its K/V are kept **separate** from the per-row cache and never concatenated into it (concatenating an `expand`ed tensor would silently copy it B times).
- Attention to the prefix folds the batch into the query dimension, one `(H, B·T, D) @ (H, D, prefix)` matmul against the single stored copy, then a single softmax over prefix + own keys.
- Variable-length suffixes are padded with layout `[prefix][pad][suffix]`, a per-row key mask, and explicit per-row position ids. Padding goes *after* the prefix so every query has at least one real key; padding first gives an all-`-inf` row → NaN that leaks into real rows.

### FlashAttention kernel (`flash_attn.py`)
- One thread block = 32 query rows of one (batch, head); one thread = one query row, held in registers.
- K/V stream through shared memory in tiles of 32 rows with coalesced loads.
- **Online softmax:** each thread keeps a running max `m`, running sum `l` and unnormalized output `o`. For each tile: `m_new = max(m, tile max)`, rescale `l` and `o` by `exp(m − m_new)`, add the tile's `exp(s − m_new)` terms. Output is `o / l`.
- Causal blocks stop after their last query row's tile, roughly halving the work.
- Lengths not divisible by 32: out-of-range K/V load as zeros with score `-inf`; out-of-range query threads still join loads and `__syncthreads()` but don't write.
- A plain-PyTorch copy of the same algorithm (`flash_reference`) lets the math be checked on a machine without CUDA.

## Running it

### Setup
Built and tested with Python 3.12 (PyTorch couldn't be installed on 3.15 at the time):

```bash
uv venv -p 3.12 .venv
```
```bash
uv pip install -p .venv torch transformers tiktoken
```

### Commands

| Command | Does | Needs |
|---|---|---|
| `python gpt2.py` | Checks against Hugging Face; checks KV cache output == no cache | CPU |
| `python bench_kv.py` | KV cache latency benchmark | CPU |
| `python prefix_share.py cpu` | Prefix-sharing correctness check + benchmark | CPU |
| `python prefix_share.py cuda` | Same, on GPU | NVIDIA GPU |
| `python flash_attn.py` | CPU: checks the algorithm. GPU: builds the kernel, checks it, runs the benchmark | NVIDIA GPU + `pip install ninja` for the kernel |

The first run downloads GPT-2's weights (~550 MB). The kernel build takes 1–2 minutes the first time.

### On Google Colab
Runtime → Change runtime type → T4 GPU, upload the `.py` files, then run the cells in [`runner.ipynb`](runner.ipynb):

```bash
!pip install -q ninja tiktoken
```
```bash
!python flash_attn.py
```
```bash
!python prefix_share.py cuda
```

## Files

| File | Contents |
|---|---|
| `gpt2.py` | GPT-2 model, weight loading, KV cache, shared-prefix attention, greedy `generate` |
| `bench_kv.py` | KV cache decode latency benchmark |
| `prefix_share.py` | Batched generation with/without prefix sharing, check, benchmark |
| `flash_attn.py` | CUDA kernel, PyTorch reference of its algorithm, check, benchmark |
| `runner.ipynb` | Colab run with outputs |
| `workflow_documentation/issues_resolved.md` | Every problem hit during the build and how it was resolved |

## Limitations
- **The kernel is written for clarity, not peak speed:** fp32, one row per thread, 32-thread blocks, forward pass only, head dim fixed at 64. A production kernel would use fp16/bf16 tensor cores, larger warp-level tiles and overlapped loads.
- The KV cache grows by `torch.cat` each step (a reallocation); a preallocated buffer would avoid the copies.
- GPT-2's 1024-token context limits the generation benchmarks; the kernel benchmark uses random tensors up to 8K tokens.
- Results depend on hardware and workload (batch size, prefix length, tokens generated); the numbers above come with their settings.

## References
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022.
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.

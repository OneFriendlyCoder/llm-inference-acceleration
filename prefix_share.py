"""Prefix-sharing KV cache for batched generation.

A batch of prompts = one shared prefix (e.g. a system prompt) + a different suffix per row.
  share=False: every row prefills prefix+suffix and stores its own copy of the prefix K/V.
  share=True:  the prefix is prefilled once (batch 1) and its K/V stored once; every row
               attends to that single copy. Only suffixes and new tokens are per-row.
Both use the KV cache from step 2 for decoding, so the comparison isolates prefix sharing.

Suffixes differ in length, so they are left-padded: [prefix][pad..pad][suffix]. Padding sits
after the prefix, so even a pad query always has real (prefix) keys to attend to.
"""
import statistics
import sys
import time
import torch
from gpt2 import GPT2


@torch.no_grad()
def generate_batch(model, prefix, suffixes, n_new, share):
    """prefix: 1-D token tensor. suffixes: list of 1-D token tensors. Greedy decoding.
    Returns (new tokens (B, n_new), KV-cache bytes held at the end)."""
    dev = prefix.device
    B, P = len(suffixes), len(prefix)
    lens = torch.tensor([len(s) for s in suffixes], device=dev)
    S = int(lens.max())
    pad = S - lens  # left padding per row
    suf = torch.zeros(B, S, dtype=torch.long, device=dev)
    for b, s in enumerate(suffixes):
        suf[b, pad[b]:] = s
    smask = torch.arange(S, device=dev) >= pad[:, None]  # True = real token
    spos = P + (torch.arange(S, device=dev) - pad[:, None]).clamp(min=0)  # real suffix starts at P

    if share:
        _, pre = model(prefix[None])  # prefix K/V computed once, batch size 1
        inp, pos, mask = suf, spos, smask
    else:
        pre = None
        inp = torch.cat([prefix.expand(B, P), suf], dim=1)
        pos = torch.cat([torch.arange(P, device=dev).expand(B, P), spos], dim=1)
        mask = torch.cat([torch.ones(B, P, dtype=torch.bool, device=dev), smask], dim=1)

    cache, out = None, []
    for t in range(n_new):
        logits, cache = model(inp, cache, prefix=pre, pos=pos, key_mask=mask)
        nxt = logits[:, -1].argmax(-1, keepdim=True)  # last column is always a real token
        out.append(nxt)
        inp, pos = nxt, (P + lens + t)[:, None]
        mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)

    kv_bytes = sum(t.numel() * t.element_size() for c in (cache or [], pre or []) for kv in c for t in kv)
    return torch.cat(out, dim=1), kv_bytes


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def median_s(fn, dev, runs=3):
    fn()  # warmup
    times = []
    for _ in range(runs):
        sync(dev)
        t0 = time.perf_counter()
        fn()
        sync(dev)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


if __name__ == "__main__":
    import tiktoken

    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GPT2.from_pretrained().to(dev)
    enc = tiktoken.get_encoding("gpt2")

    # --- Correctness: both batched paths must equal generating each prompt alone, unpadded.
    prefix = torch.tensor(enc.encode("You are a helpful assistant. Answer briefly and clearly.\n"), device=dev)
    qs = ["Q: What is the capital of France?\nA:", "Q: Name a color.\nA:", "Q: Why is the sky blue? Explain.\nA:"]
    suffixes = [torch.tensor(enc.encode(q), device=dev) for q in qs]
    shared, _ = generate_batch(model, prefix, suffixes, 15, share=True)
    unshared, _ = generate_batch(model, prefix, suffixes, 15, share=False)
    for b, s in enumerate(suffixes):
        alone = model.generate(torch.cat([prefix, s])[None], 15)[0, -15:]
        assert torch.equal(shared[b], alone), f"row {b}: shared differs from single-prompt generation"
        assert torch.equal(unshared[b], alone), f"row {b}: unshared differs from single-prompt generation"
    print("OK: shared == unshared == one-at-a-time generation")
    for q, t in zip(qs, shared):
        print(repr(q + enc.decode(t.tolist())))

    # --- Benchmark: long shared prefix, short varied suffixes (system-prompt workload).
    B, P, N = 16, 512, 32
    g = torch.Generator().manual_seed(0)
    prefix = torch.randint(0, 50257, (P,), generator=g).to(dev)
    suffixes = [torch.randint(0, 50257, (int(L),), generator=g).to(dev)
                for L in torch.randint(8, 33, (B,), generator=g)]
    print(f"\ndevice={dev}  batch={B}  prefix={P}  suffix=8-32  new tokens={N}  fp32")
    res = {}
    for share in (False, True):
        t = median_s(lambda: generate_batch(model, prefix, suffixes, N, share), dev)
        _, kv = generate_batch(model, prefix, suffixes, N, share)
        res[share] = (t, kv)
        print(f"{'shared' if share else 'no sharing':>10}: {t:7.3f} s   KV cache {kv / 2**20:7.1f} MiB")
    print(f"speedup {res[False][0] / res[True][0]:.2f}x   KV memory {res[False][1] / res[True][1]:.2f}x smaller")

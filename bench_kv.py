"""Per-token decode latency on CPU, with vs without KV cache, at several context lengths.

One decode step at context length L:
  no cache: forward over all L tokens, take the last position's logits.
  cache:    forward over 1 new token, attending to L-1 cached K/V.
"""
import statistics
import time
import torch
from gpt2 import GPT2

LENGTHS = [64, 128, 256, 512, 1024]
RUNS = 10  # timed runs per point; median reported


def median_ms(fn):
    fn()  # warmup
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT2.from_pretrained()
    print(f"threads={torch.get_num_threads()}  runs={RUNS}  batch=1  fp32 CPU")
    print(f"{'ctx len':>8} {'no cache ms':>12} {'cache ms':>10} {'speedup':>8}")
    with torch.no_grad():
        for L in LENGTHS:
            seq = torch.randint(0, 50257, (1, L))
            _, cache = model(seq[:, :-1])  # prefill L-1 tokens (not timed)
            no_cache = median_ms(lambda: model(seq))
            with_cache = median_ms(lambda: model(seq[:, -1:], cache))
            print(f"{L:>8} {no_cache:>12.2f} {with_cache:>10.2f} {no_cache / with_cache:>7.2f}x")

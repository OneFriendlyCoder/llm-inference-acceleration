"""GPT-2 (124M) from scratch in PyTorch, with an optional KV cache."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LAYER, N_HEAD, N_EMBD, VOCAB, CTX = 12, 12, 768, 50257, 1024


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(N_EMBD, 3 * N_EMBD)  # fused Q, K, V
        self.c_proj = nn.Linear(N_EMBD, N_EMBD)

    def forward(self, x, kv=None, prefix_kv=None, key_mask=None):
        """
        kv:        this layer's per-row cached (K, V) from earlier tokens, or None.
        prefix_kv: (K, V) with batch size 1, shared by every row; it comes before all of `kv`.
        key_mask:  (B, own keys) bool, False marks padding in kv + the new tokens.
        Returns (out, new_kv). The shared prefix is never copied into new_kv.
        """
        B, T, C = x.shape
        H, D = N_HEAD, C // N_HEAD
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        if kv is not None:  # prepend cached keys/values: only the new tokens were computed
            # ponytail: torch.cat reallocates every step; preallocate a max-length buffer if copies show up in profiles
            k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
        P = k.size(2) - T  # number of past (cached) tokens
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D)
        # query i sits at absolute position P+i, so it may see keys 0..P+i
        mask = torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(diagonal=P)
        if key_mask is not None:
            mask = mask & key_mask[:, None, None, :]  # (B, 1, T, keys): hide padding
        att = att.masked_fill(~mask, float("-inf"))
        if prefix_kv is None:
            y = att.softmax(dim=-1) @ v
        else:
            # Every row attends to the same prefix, so fold the batch into the query dimension:
            # one (H, B*T, D) @ (H, D, Pre) matmul against the single stored copy, no per-row expand.
            pk, pv = prefix_kv[0][0], prefix_kv[1][0]  # (H, Pre, D)
            Pre = pk.size(1)
            qf = q.transpose(0, 1).reshape(H, B * T, D)
            pre_att = (qf @ pk.transpose(-2, -1) / math.sqrt(D)).view(H, B, T, Pre).transpose(0, 1)
            w = torch.cat([pre_att, att], dim=-1).softmax(dim=-1)  # softmax over prefix + own keys together
            w_pre = w[..., :Pre].transpose(0, 1).reshape(H, B * T, Pre)
            y = (w_pre @ pv).view(H, B, T, D).transpose(0, 1) + w[..., Pre:] @ v
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.c_proj(y), (k, v)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = nn.Linear(N_EMBD, 4 * N_EMBD)
        self.c_proj = nn.Linear(4 * N_EMBD, N_EMBD)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(N_EMBD), Attention()
        self.ln_2, self.mlp = nn.LayerNorm(N_EMBD), MLP()

    def forward(self, x, kv=None, prefix_kv=None, key_mask=None):
        a, kv = self.attn(self.ln_1(x), kv, prefix_kv, key_mask)
        x = x + a
        return x + self.mlp(self.ln_2(x)), kv


class GPT2(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, N_EMBD)
        self.wpe = nn.Embedding(CTX, N_EMBD)
        self.h = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD)

    def forward(self, idx, cache=None, prefix=None, pos=None, key_mask=None):
        """
        cache:    list of per-layer (K, V), or None.
        prefix:   list of per-layer shared (K, V) with batch size 1 (prefix sharing), or None.
        pos:      (B, T) position ids; default continues from the cache length.
        key_mask: (B, cached + T) bool, False = padding.
        Returns (logits, new_cache).
        """
        if pos is None:
            past = cache[0][0].size(2) if cache else 0
            pos = torch.arange(past, past + idx.size(1), device=idx.device)  # continue from cached length
        assert pos.max() < CTX, "sequence longer than GPT-2's 1024-token context"
        x = self.wte(idx) + self.wpe(pos)
        new_cache = []
        for i, block in enumerate(self.h):
            x, kv = block(x, cache[i] if cache else None, prefix[i] if prefix else None, key_mask)
            new_cache.append(kv)
        return self.ln_f(x) @ self.wte.weight.T, new_cache  # tied LM head

    @classmethod
    def from_pretrained(cls):
        from transformers import GPT2LMHeadModel
        hf = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()
        model = cls()
        sd = {}
        for k, v in hf.items():
            if not k.startswith("transformer.") or k.endswith(".attn.bias"):
                continue  # skip lm_head (tied) and HF's causal-mask buffer
            # HF uses Conv1D (in, out); nn.Linear wants (out, in)
            if k.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                v = v.T
            sd[k.removeprefix("transformer.")] = v
        model.load_state_dict(sd)
        return model.eval()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, use_cache=True):
        """Greedy decoding.
        use_cache=False: re-runs the whole sequence every step (O(n^2) total).
        use_cache=True: runs the prompt once (prefill), then one token per step."""
        cache, inp = None, idx
        for _ in range(max_new_tokens):
            logits, new_cache = self(inp, cache)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
            cache, inp = (new_cache, nxt) if use_cache else (None, idx)
        return idx


if __name__ == "__main__":
    import tiktoken
    from transformers import GPT2LMHeadModel

    enc = tiktoken.get_encoding("gpt2")
    model = GPT2.from_pretrained()
    idx = torch.tensor([enc.encode("The meaning of life is")])

    # Self-check: logits and greedy output must match Hugging Face's reference model.
    hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    with torch.no_grad():
        assert torch.allclose(model(idx)[0], hf(idx).logits, atol=1e-3), "logits mismatch"
    ours = model.generate(idx, 20, use_cache=False)
    ref = hf.generate(idx, max_new_tokens=20, do_sample=False, pad_token_id=enc.eot_token)
    assert torch.equal(ours, ref), "greedy output mismatch"
    print("OK: matches Hugging Face")

    # KV cache must not change the output.
    cached = model.generate(idx, 20, use_cache=True)
    assert torch.equal(cached, ours), "KV-cache output differs from uncached"
    print("OK: KV cache matches uncached")
    print(enc.decode(ours[0].tolist()))

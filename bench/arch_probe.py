#!/usr/bin/env python
"""Measure parameter count, VRAM, and throughput for small dense and MoE language model candidates.

This is a probe, not the training implementation. It uses plain PyTorch + SDPA,
a per-expert Python loop for MoE dispatch, and chunked cross-entropy so the
vocabulary logits do not dominate the memory measurement.

Usage:
  .venv/bin/python -I bench/arch_probe.py --list
  .venv/bin/python -I bench/arch_probe.py --config moe1100 --batch 4 --seq 2048
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

# Compiled once; torch.compile specializes per sequence length on first call.
FLEX_ATTN = torch.compile(flex_attention, dynamic=False)


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

@dataclass
class Config:
    name: str
    vocab: int = 49152
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 2560          # dense FFN width, or per-expert width for MoE
    n_experts: int = 0              # 0 = dense
    top_k: int = 0
    shared_ffn: int = 0             # 0 = no shared expert
    seq_len: int = 2048
    rope_theta: float = 100_000.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    norm_eps: float = 1e-6
    attention_window: int = 0       # 0 = full causal; >0 = sliding window
    global_every: int = 0           # every Nth layer is full attention


CONFIGS = {
    # Small rung: pipeline smoke test. 30 layers x 576 is the MobileLLM/SmolLM2
    # shape at this size; the 49k vocab matches the tokenizer used in the later runs.
    "dense135": Config(
        name="dense135", d_model=576, n_layers=30, n_heads=9, n_kv_heads=3,
        head_dim=64, ffn_hidden=1536,
    ),
    # Control / fallback: SmolLM2-360M shape, modernized with QK-norm.
    "dense360": Config(
        name="dense360", d_model=960, n_layers=32, n_heads=15, n_kv_heads=5,
        head_dim=64, ffn_hidden=2560,
    ),
    # Dense 0.5B class: the measured reasoning floor from the data note.
    "dense506": Config(
        name="dense506", d_model=1024, n_layers=30, n_heads=16, n_kv_heads=4,
        head_dim=64, ffn_hidden=4096,
    ),
    # Flagship: 703.7M total / 261.3M active, ~2x dense-360M capacity.
    "moe700": Config(
        name="moe700", d_model=960, n_layers=24, n_heads=15, n_kv_heads=5,
        head_dim=64, ffn_hidden=640, n_experts=12, top_k=2, shared_ffn=960,
    ),
    # Same flagship with 5:1 local/global attention (sliding window 2048).
    "moe700_flex": Config(
        name="moe700_flex", d_model=960, n_layers=24, n_heads=15, n_kv_heads=5,
        head_dim=64, ffn_hidden=640, n_experts=12, top_k=2, shared_ffn=960,
        attention_window=2048, global_every=6,
    ),
    # Stretch: 1.095B total / 302.4M active, ~3x dense-360M capacity.
    "moe1100": Config(
        name="moe1100", d_model=1024, n_layers=24, n_heads=16, n_kv_heads=4,
        head_dim=64, ffn_hidden=768, n_experts=16, top_k=2, shared_ffn=1024,
    ),
    "moe1100_flex": Config(
        name="moe1100_flex", d_model=1024, n_layers=24, n_heads=16, n_kv_heads=4,
        head_dim=64, ffn_hidden=768, n_experts=16, top_k=2, shared_ffn=1024,
        attention_window=2048, global_every=6,
    ),
    # Deeper 0.7B variant: 32 layers, same total capacity, narrower experts.
    "moe700_32l": Config(
        name="moe700_32l", d_model=960, n_layers=32, n_heads=15, n_kv_heads=5,
        head_dim=64, ffn_hidden=448, n_experts=12, top_k=2, shared_ffn=960,
    ),
    # Balanced 0.7B: 28 layers, 12 experts at 512.
    "moe700_28l": Config(
        name="moe700_28l", d_model=960, n_layers=28, n_heads=15, n_kv_heads=5,
        head_dim=64, ffn_hidden=512, n_experts=12, top_k=2, shared_ffn=960,
    ),
    # Deeper 1.1B variant: 28 layers, narrower experts, same total.
    "moe1100_28l": Config(
        name="moe1100_28l", d_model=1024, n_layers=28, n_heads=16, n_kv_heads=4,
        head_dim=64, ffn_hidden=640, n_experts=16, top_k=2, shared_ffn=1024,
    ),
}


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def precompute_rope(seq_len: int, head_dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # [T, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)          # [T, D]
    return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int = 0):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.is_global = (
            cfg.attention_window == 0
            or cfg.global_every == 0
            or (layer_idx + 1) % cfg.global_every == 0
        )
        d = cfg.d_model
        self.q_proj = nn.Linear(d, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, d, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                block_mask=None) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if self.is_global or block_mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            o = FLEX_ATTN(q, k, v, block_mask=block_mask, enable_gqa=True)
        o = o.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(o)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    """Sigmoid router, top-k selection, always-on shared expert, no token dropping."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        d = cfg.d_model
        self.router = nn.Linear(d, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d, cfg.ffn_hidden) for _ in range(cfg.n_experts)])
        self.shared = SwiGLU(d, cfg.shared_ffn) if cfg.shared_ffn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        n_tokens = flat.shape[0]
        scores = torch.sigmoid(self.router(flat))
        top_v, top_i = scores.topk(self.top_k, dim=-1)
        weights = top_v / (top_v.sum(dim=-1, keepdim=True) + 1e-9)

        out = self.shared(flat) if self.shared is not None else torch.zeros_like(flat)

        # One entry per (token, chosen expert) pair.
        pair_expert = top_i.reshape(-1)
        pair_token = torch.arange(n_tokens, device=x.device).repeat_interleave(self.top_k)
        pair_weight = weights.reshape(-1)
        order = pair_expert.argsort()
        pair_expert = pair_expert[order]
        pair_token = pair_token[order]
        pair_weight = pair_weight[order]

        counts = torch.bincount(pair_expert, minlength=self.n_experts)
        offsets = torch.cat((torch.zeros(1, device=x.device, dtype=counts.dtype), counts.cumsum(0)))
        for e in range(self.n_experts):
            start, end = int(offsets[e]), int(offsets[e + 1])
            if start == end:
                continue
            tok = pair_token[start:end]
            w = pair_weight[start:end].unsqueeze(-1)
            out.index_add_(0, tok, self.experts[e](flat[tok]) * w)
        return out.view(b, t, d)


class Block(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int = 0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, layer_idx)
        self.ffn = MoE(cfg) if cfg.n_experts else SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, x, cos, sin, block_mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, block_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LM(nn.Module):
    def __init__(self, cfg: Config, device="cuda"):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope(cfg.seq_len, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if cfg.attention_window:
            def _sliding(b, h, qi, ki):
                return (ki <= qi) & (ki > qi - cfg.attention_window)
            self.block_mask = create_block_mask(
                _sliding, B=None, H=None, Q_LEN=cfg.seq_len, KV_LEN=cfg.seq_len, device=device
            )
        else:
            self.block_mask = None
        self.apply(self._init)
        # Scale residual output projections (GPT-2 style).
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def hidden(self, idx):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin, self.block_mask)
        return self.norm(x)

    def loss(self, idx, targets, logit_chunk=1024):
        h = self.hidden(idx)
        flat = h.reshape(-1, h.shape[-1])
        tgt = targets.reshape(-1)
        total = flat.new_zeros(())
        for i in range(0, flat.shape[0], logit_chunk):
            logits = self.lm_head(flat[i:i + logit_chunk])
            total = total + F.cross_entropy(logits.float(), tgt[i:i + logit_chunk], reduction="sum")
        return total / tgt.numel()

    def active_params(self) -> int:
        cfg = self.cfg
        emb = cfg.vocab * cfg.d_model  # tied head shares the matrix
        attn = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim * cfg.d_model + cfg.n_heads * cfg.head_dim * cfg.d_model
        norm = 2 * cfg.d_model + (2 * cfg.head_dim if cfg.qk_norm else 0)
        if cfg.n_experts:
            ffn = cfg.shared_ffn * 3 * cfg.d_model + cfg.top_k * cfg.ffn_hidden * 3 * cfg.d_model + cfg.d_model * cfg.n_experts
        else:
            ffn = cfg.ffn_hidden * 3 * cfg.d_model
        return emb + cfg.n_layers * (attn + ffn + norm) + cfg.d_model

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def human(n: float) -> str:
    return f"{n / 1e9:.3f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def config_from_json(path: str) -> Config:
    """Map a JSON config file onto the probe dataclass."""
    with open(path) as f:
        d = json.load(f)
    is_moe = bool(d.get("n_experts"))
    return Config(
        name=d["name"],
        vocab=d["vocab_size"],
        d_model=d["n_embd"],
        n_layers=d["n_layer"],
        n_heads=d["n_head"],
        n_kv_heads=d["n_kv_head"],
        head_dim=d["head_dim"],
        ffn_hidden=d["expert_ffn"] if is_moe else d["n_inner"],
        n_experts=d.get("n_experts", 0),
        top_k=d.get("n_experts_active", 0),
        shared_ffn=d.get("shared_ffn", 0),
        seq_len=d.get("pretrain_context", d["n_positions"]),
        rope_theta=float(d["rope_theta"]),
        tie_embeddings=d["tie_word_embeddings"],
        qk_norm=d["qk_norm"],
        attention_window=d.get("attention_window", 0),
        global_every=d.get("global_every", 0),
    )


def run(cfg: Config, batch: int, seq: int, steps: int, checkpointing: bool, lr: float):
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg.seq_len = seq
    model = LM(cfg).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    n_total = model.total_params()
    n_active = model.active_params()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    def step():
        idx = torch.randint(0, cfg.vocab, (batch, seq), device="cuda")
        tgt = torch.randint(0, cfg.vocab, (batch, seq), device="cuda")
        if checkpointing:
            h = model.tok_emb(idx)
            for block in model.blocks:
                h = checkpoint(block, h, model.cos, model.sin, model.block_mask, use_reentrant=False)
            h = model.norm(h)
            flat = h.reshape(-1, h.shape[-1])
            tf = tgt.reshape(-1)
            loss = flat.new_zeros(())
            for i in range(0, flat.shape[0], 1024):
                logits = model.lm_head(flat[i:i + 1024])
                loss = loss + F.cross_entropy(logits.float(), tf[i:i + 1024], reduction="sum")
            loss = loss / tf.numel()
        else:
            loss = model.loss(idx, tgt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    # Warmup (also allocates optimizer state).
    for _ in range(2):
        step()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        step()
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / steps
    tokens = batch * seq
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30

    print(json.dumps({
        "config": cfg.name,
        "params_total": n_total,
        "params_total_h": human(n_total),
        "params_active": n_active,
        "params_active_h": human(n_active),
        "batch": batch,
        "seq": seq,
        "tokens_per_step": tokens,
        "ms_per_step": round(ms, 2),
        "tokens_per_s": round(tokens / (ms / 1000)),
        "checkpointing": checkpointing,
        "peak_alloc_gib": round(peak_alloc, 2),
        "peak_reserved_gib": round(peak_reserved, 2),
        "config_detail": asdict(cfg),
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="moe700")
    ap.add_argument("--config-file", default=None, help="path to a JSON config")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=None, help="defaults to the config's pretrain_context")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name, cfg in CONFIGS.items():
            print(name, asdict(cfg))
        return

    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device not available")
    cfg = config_from_json(args.config_file) if args.config_file else CONFIGS[args.config]
    seq = args.seq if args.seq is not None else cfg.seq_len
    run(cfg, args.batch, seq, args.steps, args.checkpointing, args.lr)


if __name__ == "__main__":
    main()
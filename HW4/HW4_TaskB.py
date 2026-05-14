"""
ME 5920 HW4 — Ag/Bio Task B
Improvements on the nanoGPT-style notebook over `tips-ML-Phenotype.txt`.

Outputs (./outputs_task_b/):
  - loss_curve_<run>.png.     (a and b)
  - loss_curve_sweep_<n_layer>_<n_embd>.png.     (c)
  - sweep_heatmap.png         (final val loss vs. n_layer and n_embd)
"""

from __future__ import annotations
import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import tiktoken
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Seed
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Tokenizers
class CharTokenizer:
    name = "char"
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]
    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

class TiktokenTokenizer:
    name = "tiktoken"
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.enc.n_vocab
    def encode(self, s: str) -> list[int]:
        return self.enc.encode(s)
    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

# Model
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    pos_encoding: str = "learned"
    tokenizer: str = "char"

# RoPE implementation
def build_rope_cache(seq_len: int, head_dim: int, device, base: float = 10000.0):
    assert head_dim % 2 == 0
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(0).unsqueeze(0)  
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot

# Self-attention block
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.use_rope = (cfg.pos_encoding == "rope")
        self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size))
                             .view(1, 1, cfg.block_size, cfg.block_size),persistent=False)

    def forward(self, x, rope_cache=None):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope:
            cos, sin = rope_cache
            cos = cos[:T]
            sin = sin[:T]
            q, k = apply_rope(q, k, cos, sin)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))

class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, rope_cache=None):
        x = x + self.attn(self.ln1(x), rope_cache=rope_cache)
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.use_rope = (cfg.pos_encoding == "rope")
        if not self.use_rope:
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        self._rope_cache = None

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, device):
        if self._rope_cache is None:
            head_dim = self.cfg.n_embd // self.cfg.n_head
            cos, sin = build_rope_cache(self.cfg.block_size, head_dim, device)
            self._rope_cache = (cos, sin)
        return self._rope_cache

    def forward(self, idx, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        if not self.use_rope:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)

        rope_cache = self._get_rope(idx.device) if self.use_rope else None
        for blk in self.blocks:
            x = blk(x, rope_cache=rope_cache)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# Training
def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device):
    ix = torch.randint(0, data.size(0) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size,
                  eval_iters, device):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def train_one_run(
    cfg: GPTConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    max_iters: int,
    eval_interval: int,
    eval_iters: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    run_name: str,
    early_stop_patience: int = 0,
):
    set_seed(42)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                              betas=(0.9, 0.95), weight_decay=weight_decay)

    history = []
    best_val = float("inf")
    best_iter = 0
    bad_evals = 0
    t0 = time.time()
    for it in range(1, max_iters + 1):
        x, y = get_batch(train_data, cfg.block_size, batch_size, device)
        _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

        if it % eval_interval == 0 or it == max_iters:
            losses = estimate_loss(model, train_data, val_data,
                                   cfg.block_size, batch_size,
                                   eval_iters, device)
            elapsed = time.time() - t0
            history.append({"iter": it, **losses})

            if losses["val"] < best_val - 1e-4:
                best_val = losses["val"]
                best_iter = it
                bad_evals = 0
            else:
                bad_evals += 1
                if early_stop_patience > 0 and bad_evals >= early_stop_patience:
                    break

    return model, history, n_params, best_val, best_iter

# Plot
def plot_loss_curve(history, out_path: Path, title: str):
    iters = [h["iter"] for h in history]
    tr = [h["train"] for h in history]
    va = [h["val"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(iters, tr, label="train", marker="o")
    ax.plot(iters, va, label="val", marker="s")
    ax.set_xlabel("iter")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_sweep_heatmap(df: pd.DataFrame, out_path: Path):
    pivot = df.pivot(index="n_layer", columns="n_embd", values="final_val_loss")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("n_embd")
    ax.set_ylabel("n_layer")
    ax.set_title("Final val loss — Task B sweep")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}",
                    ha="center", va="center",
                    color="white" if pivot.values[i, j] > pivot.values.mean() else "black",
                    fontsize=10)
    fig.colorbar(im, ax=ax, label="val loss")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# Data processing
def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Place tips-ML-Phenotype.txt next to "
            f"this script, or pass --data-path."
        )
    return path.read_text(encoding="utf-8")

def encode_split(text: str, tokenizer, train_frac: float = 0.9):
    ids = tokenizer.encode(text)
    ids = torch.tensor(ids, dtype=torch.long)
    n = int(train_frac * len(ids))
    return ids[:n], ids[n:]

def _result_path(out_dir: Path, run_name: str) -> Path:
    return out_dir / f"result_{run_name}.json"
def run_done(out_dir: Path, run_name: str) -> bool:
    return _result_path(out_dir, run_name).exists()
def save_result(out_dir: Path, row: dict) -> None:
    _result_path(out_dir, row["run"]).write_text(json.dumps(row, indent=2))
def load_result(out_dir: Path, run_name: str) -> dict:
    return json.loads(_result_path(out_dir, run_name).read_text())

# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="./tips_ML_Phenotype.txt")
    parser.add_argument("--out-dir", type=str, default="./outputs_task_b")
    parser.add_argument("--mode", choices=["all", "ablation", "sweep"], default="all")
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    set_seed(42)
    device = torch.device("cuda")
    text = load_text(Path(args.data_path))
    char_tok = CharTokenizer(text)
    char_train, char_val = encode_split(text, char_tok)

    tt_tok = None
    tt_train = tt_val = None
    if args.mode in ("all", "ablation"):
        tt_tok = TiktokenTokenizer("cl100k_base")
        tt_train, tt_val = encode_split(text, tt_tok)

    common = dict(
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        early_stop_patience=args.early_stop_patience,
    )

    #  (a) & (b) We initially set n_layer=4, n_embd=128, n_head=4. We ran tokenizer & positional-encoding ablations for the following 4 configurations:
    #   1. char + learned    (the given transformer notebook)
    #   2. char + RoPE
    #   3. tiktoken + learned
    #   4. tiktoken + RoPE
    
    ablation_rows = []
    if args.mode in ("all", "ablation"):
        ablation_settings = [
            ("char",     "learned", char_tok,  char_train,  char_val),
            ("char",     "rope",    char_tok,  char_train,  char_val),
            ("tiktoken", "learned", tt_tok,    tt_train,    tt_val),
            ("tiktoken", "rope",    tt_tok,    tt_train,    tt_val),
        ]
        for tok_name, pe_name, tok, tr, va in ablation_settings:
            run_name = f"abl_{tok_name}_{pe_name}"
            if not args.no_resume and run_done(out_dir, run_name):
                ablation_rows.append(load_result(out_dir, run_name))
                continue
            cfg = GPTConfig(
                vocab_size=tok.vocab_size,
                block_size=args.block_size,
                n_layer=4,
                n_head=args.n_head,
                n_embd=128,
                dropout=args.dropout,
                pos_encoding=pe_name,
                tokenizer=tok_name,
            )
            model, hist, n_params, best_val, best_iter = train_one_run(
                cfg, tr, va, run_name=run_name, **common)
            plot_loss_curve(hist, out_dir / f"loss_curve_{run_name}.png",
                            f"{tok_name} + {pe_name}")

            ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
            sample_ids = model.generate(ctx, max_new_tokens=200, top_k=50)[0].tolist()
            sample_txt = tok.decode(sample_ids)
            (out_dir / f"sample_{run_name}.txt").write_text(sample_txt, encoding="utf-8")
            row = {
                "run": run_name,
                "tokenizer": tok_name,
                "pos_encoding": pe_name,
                "n_layer": cfg.n_layer,
                "n_embd": cfg.n_embd,
                "params_M": round(n_params / 1e6, 3),
                "final_train_loss": round(hist[-1]["train"], 4),
                "final_val_loss":   round(hist[-1]["val"], 4),
                "best_val_loss":    round(best_val, 4),
                "best_iter":        best_iter,
            }
            save_result(out_dir, row)
            ablation_rows.append(row)


    # (c): Hyperparameter sweep over n_layer & n_embd. We report the FINAL pretraining loss.
    # We use the best ablation configuration (tiktoken + RoPE if it wins, else char + RoPE) as the backbone.
    sweep_rows = []
    if args.mode in ("all", "sweep"):
        # Decide backbone for the sweep.
        if args.mode == "all" and ablation_rows:
            best = min(ablation_rows,
                       key=lambda r: r.get("best_val_loss", r["final_val_loss"]))
            tok_name = best["tokenizer"]
            pe_name = best["pos_encoding"]
        else:
            tok_name, pe_name = "tiktoken", "rope"
            if tt_tok is None:
                tt_tok = TiktokenTokenizer("cl100k_base")
                tt_train, tt_val = encode_split(text, tt_tok)

        if tok_name == "char":
            tok, tr, va = char_tok, char_train, char_val
        else:
            tok, tr, va = tt_tok, tt_train, tt_val

        for n_layer in (4, 6, 8):
            for n_embd in (64, 128, 256):
                run_name = f"sweep_L{n_layer}_E{n_embd}"
                if not args.no_resume and run_done(out_dir, run_name):
                    sweep_rows.append(load_result(out_dir, run_name))
                    continue
                n_head = 4 if (n_embd % 4 == 0) else 2
                cfg = GPTConfig(
                    vocab_size=tok.vocab_size,
                    block_size=args.block_size,
                    n_layer=n_layer,
                    n_head=n_head,
                    n_embd=n_embd,
                    dropout=args.dropout,
                    pos_encoding=pe_name,
                    tokenizer=tok_name,
                )
                model, hist, n_params, best_val, best_iter = train_one_run(
                    cfg, tr, va, run_name=run_name, **common)
                plot_loss_curve(hist, out_dir / f"loss_curve_{run_name}.png",
                                f"L={n_layer}, E={n_embd}")
                row = {
                    "run": run_name,
                    "n_layer": n_layer,
                    "n_embd": n_embd,
                    "n_head": n_head,
                    "params_M": round(n_params / 1e6, 3),
                    "final_train_loss": round(hist[-1]["train"], 4),
                    "final_val_loss":   round(hist[-1]["val"], 4),
                    "best_val_loss":    round(best_val, 4),
                    "best_iter":        best_iter,
                    "tokenizer": tok_name,
                    "pos_encoding": pe_name,
                }
                save_result(out_dir, row)
                sweep_rows.append(row)

        sweep_df = pd.DataFrame(sweep_rows)
        plot_sweep_heatmap(sweep_df, out_dir / "sweep_heatmap.png")

if __name__ == "__main__":
    main()

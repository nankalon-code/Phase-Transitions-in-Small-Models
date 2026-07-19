"""
train.py ? Training pipeline for grokking on modular arithmetic.

Trains a small transformer on (a + b) mod P, saving full checkpoints
every CHECKPOINT_EVERY steps. Tracks train/test loss and accuracy at
every step. Designed for Google Colab free-tier (T4 GPU).

Usage:
    python train.py
    python train.py --p 113 --steps 10000 --lr 1e-3 --wd 1.0
"""

from __future__ import annotations

import math
import json
import argparse
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------
# Configuration
# ----------------------------------------------

@dataclass
class Config:
    # Problem
    p: int = 113                   # modulus
    train_frac: float = 0.30       # fraction of data used for training

    # Architecture
    d_model: int = 128             # embedding / hidden dimension
    n_heads: int = 4               # number of attention heads
    n_layers: int = 1              # number of transformer blocks
    d_ff: int = 512                # feedforward hidden dim
    dropout: float = 0.0           # no dropout ? weight decay is the regulariser

    # Optimisation
    lr: float = 1e-3
    weight_decay: float = 1.0       # restored to 1.0 for grokking
    betas: tuple = (0.85, 0.98)     # lower b? to reduce stale-gradient momentum
    steps: int = 10_000            # total gradient steps

    # Logging / IO
    checkpoint_every: int = 50
    run_dir: str = "runs/grokking"
    seed: int = 42

    # Early stopping ? useful on free Colab tiers where sessions time out
    early_stop: bool = False           # enable early stopping
    early_stop_acc: float = 0.90       # accuracy threshold to trigger
    early_stop_patience: int = 50      # raised: 20 was too short, noisy test acc resets streak

    # Derived (set in __post_init__)
    vocab_size: int = 0            # p + 2 (tokens: 0..p-1, "+", "=")
    n_ctx: int = 4                 # sequence length: [a, +, b, =]

    def __post_init__(self):
        self.vocab_size = self.p + 2   # tokens 0..p-1, then "+", "="
        self.betas = tuple(self.betas)  # normalise list->tuple after JSON round-trip


# ----------------------------------------------
# Dataset
# ----------------------------------------------


def plus_token(p: int) -> int:
    """Token index for the '+' operator."""
    return p


def equals_token(p: int) -> int:
    """Token index for the '=' operator."""
    return p + 1


def build_dataset(cfg: Config, device: torch.device):
    """
    Returns train_loader, test_loader, and the full dataset as tensors.
    Each sequence: [a, PLUS, b, EQUALS], label = (a+b) % p
    """
    plus   = plus_token(cfg.p)
    equals = equals_token(cfg.p)

    pairs, labels = [], []
    for a in range(cfg.p):
        for b in range(cfg.p):
            seq = [a, plus, b, equals]
            pairs.append(seq)
            labels.append((a + b) % cfg.p)

    pairs  = torch.tensor(pairs,  dtype=torch.long, device=device)  # (p?, 4)
    labels = torch.tensor(labels, dtype=torch.long, device=device)  # (p?,)

    # Shuffle with config seed for reproducibility
    rng = torch.Generator(device='cpu')
    rng.manual_seed(cfg.seed)
    perm   = torch.randperm(len(pairs), generator=rng)
    pairs  = pairs[perm]
    labels = labels[perm]

    n_train = int(cfg.train_frac * len(pairs))
    train_x, train_y = pairs[:n_train],  labels[:n_train]
    test_x,  test_y  = pairs[n_train:],  labels[n_train:]

    train_ds = TensorDataset(train_x, train_y)
    test_ds  = TensorDataset(test_x,  test_y)

    # Full-batch dataloaders (dataset small enough to fit in GPU RAM)
    # shuffle=False: data is already permuted by the seeded rng above, and
    # full-batch training loads the entire dataset in one step anyway ?
    # shuffle=True would only add non-reproducibility for zero benefit.
    train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=len(test_ds),  shuffle=False)

    print(f"[data] p={cfg.p}  total={len(pairs)}  "
          f"train={len(train_ds)}  test={len(test_ds)}")
    return train_loader, test_loader


# ----------------------------------------------
# Model
# ----------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.qkv     = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out     = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):                        # (B, T, D)
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)             # each (B, T, H, d)
        q = q.transpose(1, 2)                    # (B, H, T, d)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale   = math.sqrt(self.d_head)
        attn    = (q @ k.transpose(-2, -1)) / scale
        attn    = F.softmax(attn, dim=-1)
        out     = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln1  = nn.LayerNorm(d_model)
        self.ln2  = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class GrokkingTransformer(nn.Module):
    """
    Small decoder-only transformer.
    Reads [a, +, b, =] and predicts the next token (the answer).
    We use the representation at position 3 (the "=" token) to classify.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.n_ctx,      cfg.d_model)
        self.blocks  = nn.Sequential(*[
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.head     = nn.Linear(cfg.d_model, cfg.p, bias=False)  # classify into p classes

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, x):                              # (B, T=4)
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device)
        h   = self.tok_emb(x) + self.pos_emb(pos)     # (B, T, D)
        h   = self.blocks(h)
        h   = self.ln_final(h)
        return self.head(h[:, -1, :])                  # (B, p) ? classify from last position

    @property
    def embedding_matrix(self) -> np.ndarray:
        """Returns the token embedding weights as (vocab_size, d_model) numpy array."""
        return self.tok_emb.weight.detach().cpu().numpy()


# ----------------------------------------------
# Training helpers
# ----------------------------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        loss   = F.cross_entropy(logits, y)
        preds  = logits.argmax(-1)
        total_loss    += loss.item() * len(y)
        total_correct += (preds == y).sum().item()
        total         += len(y)
    model.train()
    return total_loss / total, total_correct / total


def _should_checkpoint(step: int, cfg: Config) -> bool:
    """Return True if this step should be checkpointed."""
    return step % cfg.checkpoint_every == 0


def save_checkpoint(model, step, tr_acc, te_acc, run_dir: str = "grokking"):
    """Save a lean checkpoint to run_dir/checkpoints/checkpoint_step_{N}.pt."""
    ckpt_dir = Path(run_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"checkpoint_step_{step}.pt"
    torch.save({
        "step":      step,
        "train_acc": tr_acc,
        "test_acc":  te_acc,
        "model":     model.state_dict(),
    }, path)
    return str(path)


# ----------------------------------------------
# Main training loop
# ----------------------------------------------

def train(cfg: Optional[Config] = None):
    if cfg is None:
        cfg = Config()

    # -- reproducibility --
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # -- data --
    train_loader, test_loader = build_dataset(cfg, device)

    # -- model --
    model = GrokkingTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters")

    # -- optimiser ? AdamW with high weight decay --
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
    )

    # -- run directory --
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)

    # -- history container --
    history = {
        "step":           [],
        "train_loss":     [],
        "test_loss":      [],
        "train_acc":      [],
        "test_acc":       [],
        "weight_norm":    [],
        "checkpoint_paths": {},
    }

    # -- save step-0 checkpoint (random init) --
    ck = save_checkpoint(model, 0, 0.0, 0.0, str(run_dir))
    history["checkpoint_paths"][0] = ck
    print(f"[ckpt] step=0 -> {ck}")

    # -- training --
    model.train()
    step        = 0
    t0          = time.time()
    _acc_streak = 0   # consecutive steps with te_acc >= cfg.early_stop_acc

    # Pre-fetch full-batch tensors (avoids DataLoader overhead each step)
    train_x_full, train_y_full = next(iter(train_loader))

    while step < cfg.steps:
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_x_full)
        loss   = F.cross_entropy(logits, train_y_full)
        loss.backward()
        optimizer.step()
        step += 1

        # -- train metrics from existing logits (no redundant forward pass) --
        # Note: tr_loss is the pre-step loss (the loss that caused the gradient).
        # This is standard practice in ML training ? not a bug.
        with torch.no_grad():
            tr_loss = loss.item()
            tr_acc  = (logits.argmax(-1) == train_y_full).float().mean().item()
            # Exclude LayerNorm params (near-constant throughout training)
            # so the norm is a clean proxy for weight compression.
            w_norm  = sum(
                p.norm(2).item()
                for name, p in model.named_parameters()
                if "ln" not in name
            )

        # -- test evaluation every step --
        te_loss, te_acc = evaluate(model, test_loader, device)

        history["step"].append(step)
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)
        history["weight_norm"].append(w_norm)

        # -- early stopping --
        if cfg.early_stop:
            if te_acc >= cfg.early_stop_acc:
                _acc_streak += 1
                if _acc_streak >= cfg.early_stop_patience:
                    print(f"\n[early stop] test_acc>={cfg.early_stop_acc:.0%} "
                          f"for {cfg.early_stop_patience} consecutive steps ? "
                          f"stopping at step {step}.")
                    break
            else:
                _acc_streak = 0

        # -- periodic logging --
        if step % 100 == 0 or step == 1:
            elapsed = time.time() - t0
            print(
                f"step {step:6d} | "
                f"train_loss={tr_loss:.4f} | test_loss={te_loss:.4f} | "
                f"train_acc={tr_acc:.3f} | test_acc={te_acc:.3f} | "
                f"elapsed={elapsed:.1f}s"
            )

        # -- checkpoint (dense in transition window, sparse elsewhere) --
        if _should_checkpoint(step, cfg):
            ck = save_checkpoint(model, step, tr_acc, te_acc, str(run_dir))
            history["checkpoint_paths"][step] = ck
            if step % 500 == 0:
                tag = "[ckpt]"
                print(f"{tag} step={step} -> {ck}")

    # -- save final checkpoint if the last step wasn't already checkpointed --
    if not _should_checkpoint(step, cfg):
        ck = save_checkpoint(
            model, step,
            history["train_acc"][-1],
            history["test_acc"][-1],
            str(run_dir)
        )
        history["checkpoint_paths"][step] = ck

    # -- persist history --
    hist_path = run_dir / "history.json"
    # Convert checkpoint_paths keys to strings for JSON serialisation
    history_json = {k: v for k, v in history.items()}
    history_json["checkpoint_paths"] = {
        str(k): v for k, v in history["checkpoint_paths"].items()
    }
    with open(hist_path, "w") as f:
        json.dump(history_json, f, indent=2)
    print(f"[done] history saved -> {hist_path}")

    # -- save config --
    cfg_path = run_dir / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    return history, cfg


# ----------------------------------------------
# CLI entry point
# ----------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train transformer on modular addition (grokking)")
    parser.add_argument("--p",           type=int,   default=113,    help="Modulus")
    parser.add_argument("--steps",       type=int,   default=10000,  help="Total training steps")
    parser.add_argument("--lr",          type=float, default=1e-3,   help="Learning rate")
    parser.add_argument("--wd",          type=float, default=0.5,    help="Weight decay")
    parser.add_argument("--d_model",     type=int,   default=128,    help="Embedding dimension")
    parser.add_argument("--n_layers",    type=int,   default=1,      help="Number of transformer layers")
    parser.add_argument("--run_dir",     type=str,   default="runs/grokking", help="Output directory")
    parser.add_argument("--ckpt_every",  type=int,   default=50,     help="Checkpoint frequency (steps)")
    parser.add_argument("--early_stop",  action="store_true",        help="Enable early stopping")
    parser.add_argument("--early_stop_acc",      type=float, default=0.90, help="Accuracy threshold for early stop")
    parser.add_argument("--early_stop_patience", type=int,   default=10,  help="Consecutive steps before early stop")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = Config(
        p                   = args.p,
        steps               = args.steps,
        lr                  = args.lr,
        weight_decay        = args.wd,
        d_model             = args.d_model,
        n_layers            = args.n_layers,
        run_dir             = args.run_dir,
        checkpoint_every    = args.ckpt_every,
        early_stop          = args.early_stop,
        early_stop_acc      = args.early_stop_acc,
        early_stop_patience = args.early_stop_patience,
    )
    train(cfg)

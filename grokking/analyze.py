"""
analyze.py — Fourier analysis of token embeddings at each checkpoint.

For every saved checkpoint:
  1. Load the token embedding matrix W ∈ ℝ^(p × d_model)
  2. For each embedding dimension d, compute the 1D FFT over the p input tokens
  3. Compute the power spectrum |F|²
  4. Fourier concentration score = fraction of total spectral power in top-k frequencies,
     averaged across all embedding dimensions.

A well-trained grokking model concentrates almost all its embedding power
in a small set of Fourier frequencies — this is the geometric signature of
the learned algorithm.

Note on pos_emb: we analyse tok_emb exclusively, consistent with Nanda et al.
(2023). This is a deliberate choice, not a gap — position embeddings span only
4 fixed positions [a, +, b, =], so their Fourier structure is uninformative.
Analysing them would add noise, not signal.

Usage:
    python analyze.py
    python analyze.py --run_dir runs/grokking --top_k 4
    python analyze.py --top_k_frac 0.07   # top 7% of spectrum (scales with p)
    python analyze.py --threshold 0.95    # custom grokking accuracy threshold
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


# ──────────────────────────────────────────────
# Core Fourier machinery
# ──────────────────────────────────────────────

def fourier_power_spectrum(emb: np.ndarray) -> np.ndarray:
    """
    Compute the 1D DFT power spectrum of the embedding matrix.

    Parameters
    ----------
    emb : (p, d_model)   token embedding matrix

    Returns
    -------
    power : (d_model, p//2 + 1)  one-sided power spectrum per dimension
            (we use rfft, so frequencies 0 … p//2)
    """
    # rfft along the token axis (axis=0); result shape (p//2+1, d_model)
    F     = np.fft.rfft(emb, axis=0)           # (n_freq, d_model)
    power = (np.abs(F) ** 2).T                  # (d_model, n_freq)
    return power


def fourier_concentration_score(emb: np.ndarray, top_k: int = 4) -> float:
    """
    Fraction of total spectral power sitting in the top-k frequencies,
    averaged across all embedding dimensions.

    Returns a scalar in [0, 1].
    A value near 1 means the embedding is highly "Fourier concentrated"
    on a few frequencies → the model has learned a periodic algorithm.
    """
    power    = fourier_power_spectrum(emb)         # (d_model, n_freq)
    total    = power.sum(axis=1, keepdims=True)    # (d_model, 1)
    # avoid division by zero for dead dimensions
    total    = np.where(total == 0, 1.0, total)

    sorted_p = np.sort(power, axis=1)[:, ::-1]    # descending per dim
    top_sum  = sorted_p[:, :top_k].sum(axis=1)    # (d_model,)
    fractions = top_sum / total[:, 0]              # (d_model,)
    return float(fractions.mean())


def dominant_frequencies(emb: np.ndarray, top_k: int = 4) -> np.ndarray:
    """
    Returns the top-k frequency indices by total power summed across all dims.
    Shape: (top_k,)
    """
    power        = fourier_power_spectrum(emb)     # (d_model, n_freq)
    total_per_f  = power.sum(axis=0)               # (n_freq,)
    top_idx      = np.argsort(total_per_f)[::-1][:top_k]
    return top_idx


def fourier_concentration_global(emb: np.ndarray, top_k: int = 4) -> float:
    """
    Global Fourier concentration: find the top-k frequencies by total power
    across all dimensions, then measure what fraction of each dimension's
    power sits in *those same* frequencies. Averaged across dimensions.

    This tests the stronger hypothesis that all embedding dimensions
    concentrate on the *same* Fourier components (Nanda et al. 2023).
    """
    power       = fourier_power_spectrum(emb)          # (d_model, n_freq)
    total_per_f = power.sum(axis=0)                    # (n_freq,)
    top_freq_idx = np.argsort(total_per_f)[::-1][:top_k]

    total_per_dim = power.sum(axis=1)                  # (d_model,)
    total_per_dim = np.where(total_per_dim == 0, 1.0, total_per_dim)

    top_power = power[:, top_freq_idx].sum(axis=1)     # (d_model,)
    fractions = top_power / total_per_dim               # (d_model,)
    return float(fractions.mean())


# ──────────────────────────────────────────────
# Checkpoint loading
# ──────────────────────────────────────────────

def load_embedding(ckpt_path: str) -> np.ndarray:
    """
    Load the token embedding matrix from a checkpoint file.
    Returns (vocab_size, d_model) numpy array.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    emb  = ckpt["model"]["tok_emb.weight"].float().numpy()
    return emb


def get_input_embeddings(emb: np.ndarray, p: int) -> np.ndarray:
    """Extract only the first p rows (the input token embeddings, not +/=)."""
    return emb[:p]   # (p, d_model)


# ──────────────────────────────────────────────
# Analysis over all checkpoints
# ──────────────────────────────────────────────

def analyze_run(run_dir: str, top_k: int = 4,
                top_k_frac: Optional[float] = None,
                threshold: float = 0.90) -> Dict:
    """
    Iterate over all checkpoints in run_dir/checkpoints/, compute the
    Fourier concentration score, and return a structured results dict.

    Results are also saved to run_dir/fourier_analysis.json.
    """
    run_dir  = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"

    # Load config
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    p = cfg["p"]

    # top_k_frac overrides top_k — ensures comparability when sweeping primes
    if top_k_frac is not None:
        n_freq = p // 2 + 1
        top_k  = max(1, round(top_k_frac * n_freq))
        print(f"[analyze] top_k_frac={top_k_frac:.3f} → top_k={top_k} "
              f"(of {n_freq} one-sided frequencies for p={p})")

    # Load history for step ordering
    with open(run_dir / "history.json") as f:
        history = json.load(f)

    ckpt_paths = sorted(ckpt_dir.glob("step_*.pt"),
                         key=lambda x: int(x.stem.split("_")[1]))

    if len(ckpt_paths) == 0:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    print(f"[analyze] Found {len(ckpt_paths)} checkpoints in {ckpt_dir}")

    steps        : List[int]   = []
    scores       : List[float] = []
    global_scores: List[float] = []
    dom_freqs_log: Dict[int, List[int]] = {}

    for ck_path in ckpt_paths:
        step_num = int(ck_path.stem.split("_")[1])
        try:
            full_emb = load_embedding(str(ck_path))
            emb      = get_input_embeddings(full_emb, p)   # (p, d_model)
            score    = fourier_concentration_score(emb, top_k=top_k)
            g_score  = fourier_concentration_global(emb, top_k=top_k)
            dom_f    = dominant_frequencies(emb, top_k=top_k).tolist()
        except Exception as e:
            print(f"  [warn] Could not process {ck_path.name}: {e}")
            continue

        steps.append(step_num)
        scores.append(score)
        global_scores.append(g_score)
        dom_freqs_log[step_num] = dom_f

        if step_num % 500 == 0 or step_num == 0:
            print(f"  step={step_num:6d}  per_dim={score:.4f}  "
                  f"global={g_score:.4f}  dom_freqs={dom_f}")

    # ── Sanity check ──
    score_init    = scores[0]
    score_final   = scores[-1]
    g_score_init  = global_scores[0]
    g_score_final = global_scores[-1]
    print(f"\n[sanity] Per-dim score  : init={score_init:.4f}  final={score_final:.4f}")
    print(f"[sanity] Global score  : init={g_score_init:.4f}  final={g_score_final:.4f}")
    if score_final > score_init and g_score_final > g_score_init:
        print("[sanity] ✓  Both scores grew — Fourier concentration increased as expected.")
    elif score_final > score_init:
        print("[sanity] ~  Per-dim score grew but global score didn't — dimensions may "
              "concentrate on different frequencies.")
    else:
        print("[sanity] ✗  Scores did NOT increase — check training / checkpoint loading.")

    # ── Find grokking transition (test_acc crosses 90%) ──
    grok_step = find_grokking_step(history, threshold=threshold)
    fourier_rise_step = find_fourier_rise_step(steps, scores)

    total_steps = max(steps) if steps else 1

    print(f"\n[grokking] Test accuracy crosses 90% at step : "
          f"{grok_step if grok_step is not None else 'N/A (not reached)'}")
    print(f"[grokking] Fourier score starts rising at step : "
          f"{fourier_rise_step if fourier_rise_step is not None else 'N/A'}")

    if grok_step is not None and fourier_rise_step is not None:
        lead_lag = grok_step - fourier_rise_step
        lead_pct = abs(lead_lag) / total_steps * 100
        if lead_lag > 0:
            print(f"[grokking] Fourier rise LEADS grokking by {lead_lag} steps "
                  f"({lead_pct:.1f}% of training).")
        elif lead_lag < 0:
            print(f"[grokking] Grokking LEADS Fourier rise by {-lead_lag} steps "
                  f"({lead_pct:.1f}% of training).")
        else:
            print(f"[grokking] Fourier rise and grokking happen simultaneously.")
    else:
        lead_lag = None

    results = {
        "p":                    p,
        "top_k":                top_k,
        "grokking_threshold":   threshold,
        "steps":             steps,
        "fourier_scores":    scores,
        "fourier_scores_global": global_scores,
        "dominant_freqs":    {str(k): v for k, v in dom_freqs_log.items()},
        "grokking_step":     grok_step,
        "fourier_rise_step": fourier_rise_step,
        "lead_lag_steps":    lead_lag,
        "total_steps":       total_steps,
        "score_random_init": score_init,
        "score_final":       score_final,
        "global_score_random_init": g_score_init,
        "global_score_final":       g_score_final,
    }

    out_path = run_dir / "fourier_analysis.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] Fourier analysis saved → {out_path}")

    return results


# ──────────────────────────────────────────────
# Transition detection helpers
# ──────────────────────────────────────────────

def find_grokking_step(history: Dict, threshold: float = 0.90) -> Optional[int]:
    """
    Return the first training step where test accuracy exceeds `threshold`.
    """
    steps    = history["step"]
    test_acc = history["test_acc"]
    for s, a in zip(steps, test_acc):
        if a >= threshold:
            return s
    return None


def find_fourier_rise_step(steps: List[int], scores: List[float],
                           smooth_size: int = 10,
                           sustain: int = 5) -> Optional[int]:
    """
    Find the first step where the Fourier concentration score begins a
    sustained rise — robust to noise and independent of checkpoint frequency.

    Algorithm:
      1. Smooth the score curve with a uniform filter (size=smooth_size)
      2. Compute the first-order difference (derivative proxy)
      3. Estimate the baseline noise from the first 20% of the derivative
      4. Find the first point where the derivative stays above
         2× baseline noise for `sustain` consecutive checkpoints

    Returns the training step at which the rise begins, or None.
    """
    arr = np.array(scores, dtype=float)
    n   = len(arr)
    if n < smooth_size + sustain:
        return None

    # Step 1: smooth
    # Manual uniform filter to avoid scipy dependency on Colab
    kernel = np.ones(smooth_size) / smooth_size
    # Pad edges with reflection to avoid boundary artifacts
    padded = np.pad(arr, smooth_size // 2, mode='reflect')
    smoothed = np.convolve(padded, kernel, mode='valid')[:n]

    # Step 2: first-order difference
    deriv = np.diff(smoothed)

    # Step 3: baseline noise — std of derivative in the first 20% of training
    baseline_end = max(5, n // 5)
    baseline_std = np.std(deriv[:baseline_end])
    threshold    = 2.0 * baseline_std  # 2σ above noise

    # Step 4: find first sustained positive run
    if threshold < 1e-8:
        threshold = 1e-4  # fallback if baseline is flat

    run_count = 0
    for i in range(len(deriv)):
        if deriv[i] > threshold:
            run_count += 1
            if run_count >= sustain:
                # Rise started `sustain` checkpoints ago
                start_idx = i - sustain + 1
                return steps[start_idx]
        else:
            run_count = 0

    return None


# ──────────────────────────────────────────────
# Per-checkpoint embedding extraction helper
# (used by visualize.py)
# ──────────────────────────────────────────────

def get_checkpoint_embedding(run_dir: str, step: int, p: int) -> np.ndarray:
    """Load embedding at a specific step. Returns (p, d_model)."""
    ckpt_path = Path(run_dir) / "checkpoints" / f"step_{step:07d}.pt"
    full_emb  = load_embedding(str(ckpt_path))
    return get_input_embeddings(full_emb, p)


def get_power_spectrum_1d(emb: np.ndarray, dim_idx: int = 0) -> np.ndarray:
    """
    Compute the power spectrum for a single embedding dimension across all p tokens.
    Returns (n_freq,) array.
    """
    signal = emb[:, dim_idx]                        # (p,)
    F      = np.fft.rfft(signal)                    # (p//2+1,)
    return np.abs(F) ** 2


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Fourier analysis of grokking embeddings")
    parser.add_argument("--run_dir",    type=str,   default="runs/grokking")
    parser.add_argument("--top_k",      type=int,   default=4,
                        help="Number of top frequencies for concentration score")
    parser.add_argument("--top_k_frac", type=float, default=None,
                        help="Top-k as fraction of one-sided spectrum (overrides --top_k). "
                             "E.g. 0.07 → top 7%% of frequencies. "
                             "Use this when comparing across different primes.")
    parser.add_argument("--threshold",  type=float, default=0.90,
                        help="Test accuracy threshold for grokking step detection")
    return parser.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    results = analyze_run(args.run_dir, top_k=args.top_k,
                          top_k_frac=args.top_k_frac,
                          threshold=args.threshold)

    print("\n" + "═" * 60)
    print("SUMMARY")
    print("═" * 60)
    print(f"  Fourier score at random init : {results['score_random_init']:.4f}")
    print(f"  Fourier score at final step  : {results['score_final']:.4f}")
    print(f"  Grokking step (test_acc≥90%) : {results['grokking_step']}")
    print(f"  Fourier rise step            : {results['fourier_rise_step']}")
    ll = results['lead_lag_steps']
    if ll is not None:
        if ll > 0:
            print(f"  Lead/Lag                     : Fourier leads grokking by {ll} steps")
        elif ll < 0:
            print(f"  Lead/Lag                     : Grokking leads Fourier by {-ll} steps")
        else:
            print("  Lead/Lag                     : simultaneous")
    print("═" * 60)

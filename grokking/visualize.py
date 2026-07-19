"""
visualize.py — Publication-quality visualisation of the grokking experiment.

Generates a single high-resolution figure with 5 panels:

  Panel 1  — Train + test loss vs step (log-scale y-axis)
  Panel 2  — Train + test accuracy vs step
  Panel 3  — Fourier concentration score vs step
  Panel 4  — Embedding matrix heatmaps at 3 key checkpoints (side by side)
  Panel 5  — FFT power spectrum of one embedding dimension at 3 checkpoints

Panels 1-3 share the x-axis and have a vertical dashed line marking the
grokking transition (where test accuracy crosses 90%).

Usage:
    python visualize.py
    python visualize.py --run_dir runs/grokking --out_dir figures --emb_dim 0
"""

import json
import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import seaborn as sns

# Use seaborn style globally
sns.set_theme(style="darkgrid", context="paper", font_scale=1.15)

from analyze import (
    get_checkpoint_embedding,
    get_power_spectrum_1d,
)


# ──────────────────────────────────────────────
# Colour palette  (publication-friendly)
# ──────────────────────────────────────────────

PALETTE = {
    "train":        "#4FC3F7",   # sky blue
    "test":         "#FF8A65",   # warm orange
    "fourier":      "#A5D6A7",   # muted green
    "transition":   "#EF5350",   # red  (grokking line)
    "before":       "#B39DDB",   # lavender
    "during":       "#FFD54F",   # amber
    "after":        "#80CBC4",   # teal
    "llc":          "#AB47BC",   # purple
    "bg":           "#1A1A2E",   # deep navy background
    "panel_bg":     "#16213E",   # panel background
    "grid":         "#2D2D4A",   # grid lines
    "text":         "#E0E0E0",   # primary text
    "text_dim":     "#9E9E9E",   # secondary text
}

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def load_history(run_dir: str) -> dict:
    with open(Path(run_dir) / "history.json") as f:
        return json.load(f)


def load_fourier_results(run_dir: str) -> dict:
    with open(Path(run_dir) / "fourier_analysis.json") as f:
        return json.load(f)

def load_llc_results(run_dir: str) -> Optional[dict]:
    p = Path(run_dir) / "llc_analysis.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def load_config(run_dir: str) -> dict:
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)


def pick_key_checkpoints(fourier_results: dict, history: dict,
                          n_checkpoints: int = 3) -> List[int]:
    """
    Choose 3 representative checkpoint steps:
      - 'before': closest checkpoint step to fourier_rise_step (or 10% of training)
      - 'during': halfway between rise and grokking
      - 'after' : closest checkpoint step to or just after grokking_step
    Falls back gracefully if grokking was not observed.
    """
    steps_ckpt = fourier_results["steps"]   # steps where checkpoints exist
    grok_step  = fourier_results.get("grokking_step")
    rise_step  = fourier_results.get("fourier_rise_step")

    total_steps = max(steps_ckpt)

    # ── before ──
    if rise_step is not None:
        before_target = max(0, rise_step - int(0.05 * total_steps))
    else:
        before_target = int(0.10 * total_steps)
    step_before = _nearest_ckpt(steps_ckpt, before_target)

    # ── after ──
    if grok_step is not None:
        after_target = grok_step + int(0.05 * total_steps)
    else:
        after_target = int(0.90 * total_steps)
    step_after = _nearest_ckpt(steps_ckpt, after_target)

    # ── during ──
    mid_target  = (step_before + step_after) // 2
    step_during = _nearest_ckpt(steps_ckpt, mid_target)

    return [step_before, step_during, step_after]


def _nearest_ckpt(steps: List[int], target: int) -> int:
    arr = np.array(steps)
    idx = np.argmin(np.abs(arr - target))
    return int(arr[idx])


def add_transition_line(ax, grok_step: Optional[int],
                         label: bool = True, linestyle: str = "--",
                         alpha: float = 0.85):
    """Draw a vertical dashed line at the grokking transition step."""
    if grok_step is None:
        return
    ax.axvline(grok_step, color=PALETTE["transition"],
               linestyle=linestyle, linewidth=1.8, alpha=alpha,
               label="Grokking (test_acc≥90%)" if label else "_nolegend_",
               zorder=5)


def smooth(values: List[float], window: int = 5) -> np.ndarray:
    """Moving-average smoothing via np.convolve with edge replication."""
    arr = np.array(values, dtype=float)
    if window <= 1 or len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    padded = np.pad(arr, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


# ──────────────────────────────────────────────
# Figure construction
# ──────────────────────────────────────────────

def build_figure(run_dir: str, out_dir: str, emb_dim: int = 0,
                 smooth_window: int = 5, dpi: int = 180):
    """
    Create and save the publication-quality 5-panel figure.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load data ──
    history  = load_history(str(run_dir))
    fourier  = load_fourier_results(str(run_dir))
    cfg      = load_config(str(run_dir))
    p        = cfg["p"]

    steps_train  = np.array(history["step"])
    train_loss   = np.array(history["train_loss"])
    test_loss    = np.array(history["test_loss"])
    train_acc    = np.array(history["train_acc"])
    test_acc     = np.array(history["test_acc"])
    weight_norm  = np.array(history.get("weight_norm", []))

    llc_results  = load_llc_results(str(run_dir))
    has_llc      = llc_results is not None

    steps_fourier = np.array(fourier["steps"])
    f_scores      = np.array(fourier["fourier_scores"])
    f_scores_g    = np.array(fourier.get("fourier_scores_global", fourier["fourier_scores"]))

    grok_step = fourier.get("grokking_step")
    rise_step = fourier.get("fourier_rise_step")

    key_steps = pick_key_checkpoints(fourier, history)
    step_labels = ["Before transition", "During transition", "After transition"]
    step_colors = [PALETTE["before"], PALETTE["during"], PALETTE["after"]]

    # ── global styling ──
    matplotlib.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["panel_bg"],
        "axes.edgecolor":    PALETTE["grid"],
        "axes.labelcolor":   PALETTE["text"],
        "axes.titlecolor":   PALETTE["text"],
        "xtick.color":       PALETTE["text_dim"],
        "ytick.color":       PALETTE["text_dim"],
        "legend.facecolor":  "#1E1E3A",
        "legend.edgecolor":  PALETTE["grid"],
        "legend.labelcolor": PALETTE["text"],
        "grid.color":        PALETTE["grid"],
        "grid.linewidth":    0.6,
        "text.color":        PALETTE["text"],
        "font.family":       "DejaVu Sans",
    })

    # ── layout ──
    has_wnorm = len(weight_norm) > 0
    n_top = 3
    if has_wnorm: n_top += 1
    if has_llc: n_top += 1

    fig = plt.figure(figsize=(22, 22 if n_top > 3 else 18), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"Grokking on Modular Addition — (a + b) mod {p}\n"
        f"d_model={cfg['d_model']}, layers={cfg['n_layers']}, "
        f"lr={cfg['lr']}, wd={cfg['weight_decay']}, "
        f"train_frac={cfg['train_frac']}",
        fontsize=15, fontweight="bold", color=PALETTE["text"], y=0.98
    )

    # Outer GridSpec: top block (shared-x panels) + bottom block (image panels)
    outer_gs = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.4 if has_wnorm else 1.2, 1.0],
        hspace=0.35,
        top=0.94, bottom=0.05
    )

    # Top: shared-x panels (loss, accuracy, fourier, weight norm)
    top_gs = gridspec.GridSpecFromSubplotSpec(
        n_top, 1, subplot_spec=outer_gs[0],
        hspace=0.08,
    )
    ax1 = fig.add_subplot(top_gs[0])                 # loss
    ax2 = fig.add_subplot(top_gs[1], sharex=ax1)     # accuracy
    ax3 = fig.add_subplot(top_gs[2], sharex=ax1)     # fourier
    curr_ax = 3
    ax_wnorm = None
    if has_wnorm:
        ax_wnorm = fig.add_subplot(top_gs[curr_ax], sharex=ax1)
        curr_ax += 1
    ax_llc = None
    if has_llc:
        ax_llc = fig.add_subplot(top_gs[curr_ax], sharex=ax1)

    # Bottom: 2 panels side by side
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer_gs[1],
        wspace=0.35,
    )
    # Panel 5: heatmaps (3 side-by-side inside the left cell)
    hm_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=bot_gs[0], wspace=0.08
    )
    ax4a = fig.add_subplot(hm_gs[0])
    ax4b = fig.add_subplot(hm_gs[1])
    ax4c = fig.add_subplot(hm_gs[2])
    ax4_list = [ax4a, ax4b, ax4c]

    ax5  = fig.add_subplot(bot_gs[1])   # FFT spectra overlay

    # ── Panel 1 — Loss ────────────────────────────────
    _plot_loss(ax1, steps_train, train_loss, test_loss,
               grok_step, smooth_window)

    # ── Panel 2 — Accuracy ────────────────────────────
    _plot_accuracy(ax2, steps_train, train_acc, test_acc,
                   grok_step, smooth_window)

    # ── Panel 3 — Fourier score ────────────────────────
    _plot_fourier_score(ax3, steps_fourier, f_scores, f_scores_g,
                        grok_step, rise_step, key_steps, step_colors)

    # ── Panel 4 — Weight norm ─────────────────────────
    if has_wnorm:
        _plot_weight_norm(ax_wnorm, steps_train, weight_norm,
                          grok_step, smooth_window)

    # ── Panel 4b — LLC ─────────────────────────
    if has_llc:
        _plot_llc(ax_llc, llc_results, grok_step)

    # ── Panel 5 — Embedding heatmaps ─────────────────
    _plot_heatmaps(ax4_list, run_dir, key_steps, step_labels, step_colors, p)

    # ── Panel 6 — FFT power spectra ───────────────────
    _plot_fft_spectra(ax5, run_dir, key_steps, step_labels, step_colors, p, emb_dim)

    hidden_axes = [ax1, ax2]
    if has_wnorm:
        hidden_axes.append(ax3)
    if has_llc:
        if has_wnorm:
            hidden_axes.append(ax_wnorm)
        else:
            hidden_axes.append(ax3)
    
    for ax in hidden_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
        
    bottom_shared = ax_llc if has_llc else (ax_wnorm if has_wnorm else ax3)
    bottom_shared.set_xlabel("Training Step", fontsize=12)

    # ── save ──
    out_path = out_dir / f"grokking_p{p}.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"[save] Figure → {out_path}")
    plt.close(fig)
    
    if has_llc:
        _plot_comparison(run_dir, out_dir, p, steps_fourier, f_scores_g, steps_train, test_acc, llc_results, grok_step, dpi)
        
    return str(out_path)


# ──────────────────────────────────────────────
# Individual panel plotters
# ──────────────────────────────────────────────

def _plot_loss(ax, steps, train_loss, test_loss,
               grok_step, smooth_window):
    # Raw (faint) + smoothed
    ax.semilogy(steps, train_loss, color=PALETTE["train"],
                alpha=0.20, linewidth=0.6)
    ax.semilogy(steps, test_loss,  color=PALETTE["test"],
                alpha=0.20, linewidth=0.6)
    ax.semilogy(steps, smooth(train_loss, smooth_window),
                color=PALETTE["train"], linewidth=2.0, label="Train loss")
    ax.semilogy(steps, smooth(test_loss,  smooth_window),
                color=PALETTE["test"],  linewidth=2.0, label="Test loss")

    add_transition_line(ax, grok_step, label=True)

    ax.set_ylabel("Loss (log scale)", fontsize=11)
    ax.set_title("Panel 1 — Loss Curves", fontsize=12, fontweight="bold", pad=6)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
    ax.yaxis.set_minor_locator(ticker.LogLocator(numticks=10, subs="auto"))
    _style_ax(ax)


def _plot_accuracy(ax, steps, train_acc, test_acc,
                   grok_step, smooth_window):
    ax.plot(steps, train_acc, color=PALETTE["train"],
            alpha=0.20, linewidth=0.6)
    ax.plot(steps, test_acc,  color=PALETTE["test"],
            alpha=0.20, linewidth=0.6)
    ax.plot(steps, smooth(train_acc, smooth_window),
            color=PALETTE["train"], linewidth=2.0, label="Train accuracy")
    ax.plot(steps, smooth(test_acc,  smooth_window),
            color=PALETTE["test"],  linewidth=2.0, label="Test accuracy")

    # 90% threshold line
    ax.axhline(0.90, color=PALETTE["fourier"], linestyle=":",
               linewidth=1.4, alpha=0.8, label="90% threshold")

    add_transition_line(ax, grok_step, label=False)

    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_title("Panel 2 — Accuracy Curves", fontsize=12, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.7)
    _style_ax(ax)

    # Annotate grokking transition
    if grok_step is not None:
        ax.annotate(
            f"Grokking @ step {grok_step}",
            xy=(grok_step, 0.90),
            xytext=(grok_step + max(steps) * 0.04, 0.70),
            color=PALETTE["transition"],
            fontsize=9, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["transition"],
                            lw=1.4),
        )


def _plot_fourier_score(ax, steps_f, f_scores, f_scores_g,
                         grok_step, rise_step, key_steps, step_colors):
    # Per-dimension score (primary)
    ax.plot(steps_f, f_scores, color=PALETTE["fourier"],
            linewidth=2.2, label="Per-dim concentration")
    ax.fill_between(steps_f, 0, f_scores,
                    color=PALETTE["fourier"], alpha=0.10)

    # Global score (shared top-k frequencies across all dims)
    ax.plot(steps_f, f_scores_g, color="#CE93D8",
            linewidth=2.0, linestyle="-", alpha=0.9,
            label="Global concentration (same freqs)")
    ax.fill_between(steps_f, 0, f_scores_g,
                    color="#CE93D8", alpha=0.08)

    add_transition_line(ax, grok_step, label=False)

    # Mark fourier rise step
    if rise_step is not None:
        ax.axvline(rise_step, color=PALETTE["during"],
                   linestyle="-.", linewidth=1.6, alpha=0.85,
                   label=f"Fourier rise (step {rise_step})")
        # Clean annotation: find score at rise step directly
        rise_idx = int(np.argmin(np.abs(steps_f - rise_step)))
        score_at_rise = f_scores[rise_idx]
        ax.annotate(
            f"Fourier rises\n@ step {rise_step}",
            xy=(rise_step, score_at_rise),
            xytext=(rise_step + max(steps_f) * 0.05, score_at_rise + 0.15),
            color=PALETTE["during"], fontsize=8,
            arrowprops=dict(arrowstyle="->", color=PALETTE["during"], lw=1.2),
        )

    # Mark the 3 key checkpoint steps
    for s, col in zip(key_steps, step_colors):
        idx = int(np.argmin(np.abs(steps_f - s)))
        ax.scatter(steps_f[idx], f_scores[idx], color=col,
                   s=90, zorder=7, edgecolors="white", linewidths=0.8)

    ax.set_ylabel("Fourier Concentration", fontsize=11)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Panel 3 — Fourier Concentration Score", fontsize=12,
                 fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.7)
    _style_ax(ax)

    # Lead/lag annotation
    if grok_step is not None and rise_step is not None:
        lead = grok_step - rise_step
        direction = "leads" if lead > 0 else "lags"
        ax.text(0.98, 0.08,
                f"Fourier {direction} grokking\nby |{abs(lead)}| steps",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color=PALETTE["text_dim"],
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#1E1E3A", edgecolor=PALETTE["grid"],
                          alpha=0.8))


def _plot_weight_norm(ax, steps, weight_norm, grok_step, smooth_window):
    """Plot L2 norm of all model weights over training."""
    ax.plot(steps, weight_norm, color="#FFAB91",
            alpha=0.20, linewidth=0.6)
    ax.plot(steps, smooth(weight_norm, smooth_window),
            color="#FFAB91", linewidth=2.0, label="‖W‖₂ (all params)")

    add_transition_line(ax, grok_step, label=False)

    ax.set_ylabel("‖W‖₂", fontsize=11)
    ax.set_title("Panel 4 — Weight Norm (WD drives compression)",
                 fontsize=12, fontweight="bold", pad=6)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
    _style_ax(ax)

def _plot_llc(ax, llc_results, grok_step):
    steps = np.array(llc_results["steps"])
    means = np.array(llc_results["llc_mean"])
    stds = np.array(llc_results["llc_std"])
    
    ax.plot(steps, means, color=PALETTE["llc"], linewidth=2.2, label="LLC (mean)")
    ax.fill_between(steps, means - stds, means + stds, color=PALETTE["llc"], alpha=0.2, label="±1σ")
    
    add_transition_line(ax, grok_step, label=False)
    
    llc_rise = llc_results.get("llc_rise_step")
    if llc_rise is not None:
        ax.axvline(llc_rise, color=PALETTE["llc"], linestyle="-.", linewidth=1.6, alpha=0.8, label=f"LLC drop (step {llc_rise})")

    ax.set_ylabel("Local Learning Coeff", fontsize=11)
    ax.set_title("Panel 6 — LLC Estimation via devinterp SGLD", fontsize=12, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.7)
    _style_ax(ax)

def _plot_comparison(run_dir, out_dir, p, steps_fourier, f_scores, steps_train, test_acc, llc_results, grok_step, dpi):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel_bg"])
    
    # Normalize Fourier
    f_norm = (f_scores - np.min(f_scores)) / (np.max(f_scores) - np.min(f_scores) + 1e-9)
    ax.plot(steps_fourier, f_norm, color=PALETTE["fourier"], linewidth=2.5, label="Fourier Score (norm)")
    
    # Normalize LLC
    means = np.array(llc_results["llc_mean"])
    l_norm = (means - np.min(means)) / (np.max(means) - np.min(means) + 1e-9)
    ax.plot(llc_results["steps"], l_norm, color=PALETTE["llc"], linewidth=2.5, label="LLC Mean (norm)")
    
    # Accuracy
    ax.plot(steps_train, test_acc, color=PALETTE["test"], linewidth=2.5, linestyle="--", label="Test Accuracy")
    
    add_transition_line(ax, grok_step, label=True)
    
    ax.set_title("Phase 2 Comparison: LLC vs Fourier vs Accuracy", color=PALETTE["text"], fontsize=13, fontweight="bold")
    ax.set_xlabel("Training Step", color=PALETTE["text"])
    ax.set_ylabel("Normalized Value", color=PALETTE["text"])
    ax.legend(facecolor="#1E1E3A", edgecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
    
    _style_ax(ax)
    
    out_path = Path(out_dir) / f"comparison_p{p}.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)


def _plot_heatmaps(ax_list, run_dir, key_steps, step_labels, step_colors, p):
    """Plot embedding matrix heatmaps at 3 checkpoints."""
    # Compute global vmin/vmax for consistent colour scale
    embs = []
    for s in key_steps:
        try:
            embs.append(get_checkpoint_embedding(str(run_dir), s, p))
        except Exception:
            embs.append(np.zeros((p, 1)))

    vabs = max(np.abs(e).max() for e in embs)

    for ax, emb, s, label, col in zip(ax_list, embs, key_steps, step_labels, step_colors):
        # Show a slice for readability: first 32 embedding dims
        n_show = min(32, emb.shape[1])
        im = ax.imshow(
            emb[:, :n_show].T,   # (d, p) → rows=dims, cols=tokens
            aspect="auto",
            cmap="RdYlBu_r",
            vmin=-vabs, vmax=vabs,
            interpolation="nearest",
        )
        ax.set_title(f"{label}\nstep {s}", fontsize=9, color=col,
                     fontweight="bold", pad=4)
        ax.set_xlabel(f"Token (0…{p-1})", fontsize=8)
        if ax == ax_list[0]:
            ax.set_ylabel("Embedding dim", fontsize=9)
        else:
            ax.set_yticklabels([])

        # Coloured border
        for spine in ax.spines.values():
            spine.set_edgecolor(col)
            spine.set_linewidth(2.5)

        ax.tick_params(axis="both", which="both",
                       labelsize=7, color=PALETTE["text_dim"])

    # Add a shared colorbar
    fig = ax_list[0].get_figure()
    cbar = fig.colorbar(im, ax=ax_list, fraction=0.015, pad=0.02,
                         label="Embedding value")
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text_dim"])
    cbar.ax.tick_params(labelsize=8, colors=PALETTE["text_dim"])

    ax_list[0].get_figure().text(
        0.27, 0.04,
        "Panel 4 — Token Embedding Heatmaps (first 32 dims)",
        ha="center", va="bottom", fontsize=11,
        fontweight="bold", color=PALETTE["text"]
    )


def _plot_fft_spectra(ax, run_dir, key_steps, step_labels, step_colors, p, emb_dim):
    """Overlay FFT power spectra for one embedding dimension at 3 checkpoints."""
    freq_axis = np.fft.rfftfreq(p, d=1.0 / p)   # frequencies in units of 1/p

    for s, label, col in zip(key_steps, step_labels, step_colors):
        try:
            emb   = get_checkpoint_embedding(str(run_dir), s, p)
            power = get_power_spectrum_1d(emb, dim_idx=emb_dim)
        except Exception:
            power = np.zeros(p // 2 + 1)

        # Normalise to make comparison easier
        total_p = power.sum() + 1e-12
        ax.plot(freq_axis, power / total_p,
                color=col, linewidth=2.0, alpha=0.9, label=f"{label} (step {s})")
        ax.fill_between(freq_axis, 0, power / total_p,
                        color=col, alpha=0.10)

    ax.set_xlabel("Frequency", fontsize=11)
    ax.set_ylabel("Normalised Power", fontsize=11)
    ax.set_title(
        f"Panel 5 — FFT Power Spectrum\n"
        f"(embedding dim {emb_dim}, normalised)",
        fontsize=12, fontweight="bold", pad=6
    )
    ax.legend(fontsize=9, framealpha=0.7)
    ax.set_xlim(0, p // 2)
    _style_ax(ax)

    # Annotate dominant frequency
    try:
        emb_final = get_checkpoint_embedding(
            str(run_dir), key_steps[-1], p
        )
        power_final = get_power_spectrum_1d(emb_final, dim_idx=emb_dim)
        dom_f = freq_axis[np.argmax(power_final)]
        ax.axvline(dom_f, color=PALETTE["after"], linestyle=":",
                   linewidth=1.2, alpha=0.7,
                   label=f"Dom. freq ≈ {dom_f:.0f}")
        ax.annotate(
            f"f ≈ {dom_f:.0f}",
            xy=(dom_f, max(power_final) / power_final.sum()),
            xytext=(dom_f + p * 0.05,
                    max(power_final) / power_final.sum() * 0.85),
            fontsize=8, color=PALETTE["after"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["after"], lw=1.2),
        )
    except Exception:
        pass


def _style_ax(ax):
    """Apply consistent dark-theme styling to an axis."""
    ax.tick_params(axis="both", which="major", labelsize=9,
                   labelcolor=PALETTE["text_dim"])
    ax.grid(True, which="major", linestyle="--",
            color=PALETTE["grid"], linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])


# ──────────────────────────────────────────────
# Summary printout
# ──────────────────────────────────────────────

def print_summary(run_dir: str):
    fourier = load_fourier_results(run_dir)
    cfg     = load_config(run_dir)

    grok  = fourier.get("grokking_step")
    rise  = fourier.get("fourier_rise_step")
    ll    = fourier.get("lead_lag_steps")
    total = fourier.get("total_steps", cfg.get("steps", 1))
    s_i   = fourier.get("score_random_init", 0)
    s_f   = fourier.get("score_final", 0)
    g_i   = fourier.get("global_score_random_init", 0)
    g_f   = fourier.get("global_score_final", 0)

    print("\n" + "═" * 65)
    print("  GROKKING EXPERIMENT — SUMMARY")
    print("═" * 65)
    print(f"  Problem            : (a + b) mod {cfg['p']}")
    print(f"  Architecture       : {cfg['n_layers']}-layer transformer, "
          f"d_model={cfg['d_model']}")
    print(f"  Optimiser          : AdamW  lr={cfg['lr']}  wd={cfg['weight_decay']}")
    print(f"  Train fraction     : {cfg['train_frac']}")
    print()
    print(f"  Per-dim Fourier score  : init={s_i:.4f}  final={s_f:.4f}  Δ={s_f - s_i:+.4f}")
    print(f"  Global  Fourier score  : init={g_i:.4f}  final={g_f:.4f}  Δ={g_f - g_i:+.4f}")
    if abs(s_f - g_f) > 0.05:
        print(f"  ⚠ Scores diverge by {abs(s_f - g_f):.3f} — dims may use different frequencies")
    else:
        print(f"  ✓ Scores agree — all dims concentrate on the same Fourier components")
    print()

    # ── THE RESULT ──
    print("─" * 65)
    if rise is not None:
        print(f"  Fourier score starts rising at step : {rise:,}")
    else:
        print("  Fourier score starts rising at step : NOT DETECTED")
    if grok is not None:
        print(f"  Test accuracy crosses 90% at step   : {grok:,}")
    else:
        print("  Test accuracy crosses 90% at step   : NOT REACHED")
    if ll is not None:
        lead_pct = abs(ll) / total * 100
        if ll > 0:
            print(f"  Lead time: {ll:,} steps ({lead_pct:.1f}% of total training)")
            print("  → Fourier structure emerges BEFORE generalisation")
        elif ll < 0:
            print(f"  Lag time: {-ll:,} steps ({lead_pct:.1f}% of total training)")
            print("  → Generalisation happens BEFORE Fourier structure")
        else:
            print("  → Simultaneous")
    print("─" * 65)
    print("═" * 65 + "\n")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Visualise grokking experiment")
    parser.add_argument("--run_dir",      type=str, default="runs/grokking")
    parser.add_argument("--out_dir",      type=str, default="figures")
    parser.add_argument("--emb_dim",      type=int, default=0,
                        help="Embedding dimension index for Panel 5 FFT plot")
    parser.add_argument("--smooth",       type=int, default=5,
                        help="Moving-average window for loss/accuracy smoothing")
    parser.add_argument("--dpi",          type=int, default=180)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_summary(args.run_dir)
    out = build_figure(
        run_dir      = args.run_dir,
        out_dir      = args.out_dir,
        emb_dim      = args.emb_dim,
        smooth_window= args.smooth,
        dpi          = args.dpi,
    )
    print(f"Figure saved to: {out}")

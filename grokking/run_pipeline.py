"""
run_pipeline.py — End-to-end driver script for the grokking research pipeline.

Run this on Google Colab (T4 GPU) or locally:

    python run_pipeline.py
    python run_pipeline.py --steps 15000 --wd 2.0

Multi-seed mode (for credible results):

    python run_pipeline.py --seeds 42 123 456

It will:
  1. Train the transformer (train.py)
  2. Run Fourier analysis on all checkpoints (analyze.py)
  3. Generate publication-quality figures (visualize.py)
  4. Print the lead/lag summary
  5. (Multi-seed) Print cross-seed mean ± std
"""

import sys
import json
import argparse
from pathlib import Path


def check_deps():
    """Ensure required packages are installed."""
    missing = []
    for pkg in ["torch", "numpy", "matplotlib", "seaborn"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing missing packages: {missing}")
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q"] + missing
        )


def maybe_install_colab():
    """On Colab, optionally verify GPU availability."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[GPU] CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("[GPU] No CUDA — training on CPU (will be slower)")
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end grokking research pipeline"
    )
    p.add_argument("--p",        type=int,   default=113,
                   help="Modulus for (a+b) mod p")
    p.add_argument("--steps",    type=int,   default=10000,
                   help="Total training steps")
    p.add_argument("--lr",       type=float, default=1e-3,
                   help="Learning rate")
    p.add_argument("--wd",       type=float, default=1.0,
                   help="Weight decay (essential for grokking)")
    p.add_argument("--d_model",  type=int,   default=128,
                   help="Embedding dimension")
    p.add_argument("--n_layers", type=int,   default=1,
                   help="Number of transformer layers")
    p.add_argument("--run_dir",  type=str,   default="runs/grokking",
                   help="Output directory (seed is appended in multi-seed mode)")
    p.add_argument("--out_dir",  type=str,   default="figures")
    p.add_argument("--top_k",      type=int,   default=4,
                   help="Top-k frequencies for Fourier score")
    p.add_argument("--top_k_frac", type=float, default=None,
                   help="Top-k as fraction of spectrum (overrides --top_k). "
                        "Use when sweeping across different primes.")
    p.add_argument("--threshold",  type=float, default=0.90,
                   help="Test accuracy threshold for grokking detection")
    p.add_argument("--ckpt_every", type=int,   default=50,
                   help="Checkpoint every N steps")
    p.add_argument("--early_stop", action="store_true",
                   help="Stop training early once test_acc stays above --threshold")
    p.add_argument("--early_stop_acc",      type=float, default=0.90,
                   help="Accuracy threshold for early stopping (default: 0.90)")
    p.add_argument("--early_stop_patience", type=int,   default=10,
                   help="Consecutive steps above threshold before stopping")
    p.add_argument("--seeds",      type=int,   nargs="+", default=[42, 123, 456],
                   help="Random seeds. Multiple seeds = multi-run with summary. "
                        "Example: --seeds 42 123 456")
    p.add_argument("--skip_train",   action="store_true",
                   help="Skip training (use existing checkpoints)")
    p.add_argument("--skip_analyze", action="store_true",
                   help="Skip Fourier analysis (use existing results)")
    p.add_argument("--skip_llc", action="store_true",
                   help="Skip LLC estimation (Phase 2)")
    return p.parse_args()


def run_single(args, seed: int, run_dir: str):
    """Run train → analyze → visualize for a single seed. Returns fourier results dict."""

    # ── STEP 1: Training ───────────────────────────────────────────────
    if not args.skip_train:
        print("\n" + "═"*60)
        print(f"STEP 1 / 3 — TRAINING  (seed={seed})")
        print("═"*60)
        from train import Config, train
        cfg = Config(
            p                   = args.p,
            steps               = args.steps,
            lr                  = args.lr,
            weight_decay        = args.wd,
            d_model             = args.d_model,
            n_layers            = args.n_layers,
            run_dir             = run_dir,
            checkpoint_every    = args.ckpt_every,
            seed                = seed,
            early_stop          = args.early_stop,
            early_stop_acc      = args.early_stop_acc,
            early_stop_patience = args.early_stop_patience,
        )
        train(cfg)
    else:
        print("[skip] Training skipped.")

    # ── STEP 2: Fourier Analysis ───────────────────────────────────────
    if not args.skip_analyze:
        print("\n" + "═"*60)
        print(f"STEP 2 / 3 — FOURIER ANALYSIS  (seed={seed})")
        print("═"*60)
        from analyze import analyze_run
        analyze_run(run_dir, top_k=args.top_k,
                    top_k_frac=args.top_k_frac,
                    threshold=args.threshold)
    else:
        print("[skip] Fourier analysis skipped.")

    # ── STEP 2.5: LLC Estimation ──────────────────────────────────────
    if not args.skip_llc:
        print("\n" + "═"*60)
        print(f"STEP 2.5 / 3 — LLC ESTIMATION  (seed={seed})")
        print("═"*60)
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "llc.py", "--run_dir", run_dir, "--seed", str(seed)])
    else:
        print("[skip] LLC estimation skipped.")

    # ── STEP 3: Visualisation ─────────────────────────────────────────
    print("\n" + "═"*60)
    print(f"STEP 3 / 3 — VISUALISATION  (seed={seed})")
    print("═"*60)
    from visualize import build_figure, print_summary
    print_summary(run_dir)
    fig_path = build_figure(
        run_dir       = run_dir,
        out_dir       = args.out_dir,
        emb_dim       = 0,
        smooth_window = 5,
        dpi           = 180,
    )
    print(f"  Figure  : {fig_path}")

    # Load and return fourier results for cross-seed summary
    with open(Path(run_dir) / "fourier_analysis.json") as f:
        return json.load(f)


def main():
    check_deps()
    maybe_install_colab()
    args = parse_args()

    seeds = args.seeds
    multi = len(seeds) > 1

    all_results = []
    for i, seed in enumerate(seeds):
        if multi:
            run_dir = f"{args.run_dir}_seed{seed}"
            print("\n" + "#"*60)
            print(f"  RUN {i+1} / {len(seeds)}  —  seed={seed}")
            print("#"*60)
        else:
            run_dir = args.run_dir

        result = run_single(args, seed, run_dir)
        all_results.append(result)

    # ── Cross-seed summary ────────────────────────────────────────────
    if multi:
        import numpy as np

        grok_steps   = [r["grokking_step"]    for r in all_results if r.get("grokking_step")    is not None]
        rise_steps   = [r["fourier_rise_step"] for r in all_results if r.get("fourier_rise_step") is not None]
        lead_lags    = [r["lead_lag_steps"]    for r in all_results if r.get("lead_lag_steps")    is not None]
        final_scores = [r["score_final"]       for r in all_results]
        g_finals     = [r.get("global_score_final", 0) for r in all_results]

        print("\n" + "═"*65)
        print(f"  MULTI-SEED SUMMARY  ({len(seeds)} runs)")
        print("═"*65)
        print(f"  Seeds: {seeds}")
        print()

        if grok_steps:
            print(f"  Grokking step  : {np.mean(grok_steps):.0f} ± {np.std(grok_steps):.0f}  "
                  f"(range: {min(grok_steps)}–{max(grok_steps)})")
        else:
            print("  Grokking step  : NOT REACHED in any run")

        if rise_steps:
            print(f"  Fourier rise   : {np.mean(rise_steps):.0f} ± {np.std(rise_steps):.0f}  "
                  f"(range: {min(rise_steps)}–{max(rise_steps)})")
        else:
            print("  Fourier rise   : NOT DETECTED in any run")

        if lead_lags:
            mean_ll = np.mean(lead_lags)
            std_ll  = np.std(lead_lags)
            total   = all_results[0].get("total_steps", args.steps)
            print()
            print(f"  Lead/lag       : {mean_ll:.0f} ± {std_ll:.0f} steps")
            print(f"                   ({abs(mean_ll)/total*100:.1f}% of training)")
            if mean_ll > 0 and all(ll > 0 for ll in lead_lags):
                print(f"  ✓ Fourier rise consistently leads grokking across all {len(lead_lags)} seeds")
            elif mean_ll > 0:
                print(f"  ~ Fourier rise leads on average, but not consistently across all seeds")
        print()
        print(f"  Final per-dim score  : {np.mean(final_scores):.4f} ± {np.std(final_scores):.4f}")
        print(f"  Final global score   : {np.mean(g_finals):.4f} ± {np.std(g_finals):.4f}")
        print("═"*65)

        # Print LLC Multi-seed summary
        llc_results = []
        for seed in seeds:
            rd = f"{args.run_dir}_seed{seed}" if multi else args.run_dir
            llc_path = Path(rd) / "llc_analysis.json"
            if llc_path.exists():
                with open(llc_path) as f:
                    llc_results.append(json.load(f))
        
        if llc_results:
            print("\n" + "═"*40)
            print(f"LLC MULTI-SEED SUMMARY ({len(llc_results)} runs)")
            print("═"*40)
            print("Seed | LLC rise | Fourier rise | Grokking | LLC leads Fourier by")
            llc_leads = []
            grok_leads = []
            for r in llc_results:
                s = r["seed"]
                lr = r.get("llc_rise_step")
                fr = r.get("fourier_rise_step")
                gr = r.get("grokking_step")
                lf = r.get("lead_lag_vs_fourier")
                lg = r.get("lead_lag_vs_grokking")
                
                s_lr = str(lr) if lr is not None else "N/A"
                s_fr = str(fr) if fr is not None else "N/A"
                s_gr = str(gr) if gr is not None else "N/A"
                s_lf = f"{lf} steps" if lf is not None else "N/A"
                print(f"{s:<4} | {s_lr:<8} | {s_fr:<12} | {s_gr:<8} | {s_lf}")
                
                if lf is not None: llc_leads.append(lf)
                if lg is not None: grok_leads.append(lg)
                
            print("─"*40)
            if llc_leads:
                print(f"Mean | -        | -            | -        | {np.mean(llc_leads):.0f} ± {np.std(llc_leads):.0f} steps")
            print("═"*40)
            if llc_leads:
                mean_lf = np.mean(llc_leads)
                lf_verb = "leads" if mean_lf > 0 else "lags" if mean_lf < 0 else "tracks"
                print(f"\nRESULT: LLC {lf_verb} Fourier score by {abs(mean_lf):.0f} steps on average")
            if grok_leads:
                mean_lg = np.mean(grok_leads)
                lg_verb = "leads" if mean_lg > 0 else "lags" if mean_lg < 0 else "tracks"
                print(f"        LLC {lg_verb} grokking by {abs(mean_lg):.0f} steps on average")
    else:
        print(f"\n✓ All done.")
        print(f"  Run dir : {args.run_dir}/")
        print(f"\n  Tip: for credible results, re-run with multiple seeds:")
        print(f"    python run_pipeline.py --seeds 42 123 456")


if __name__ == "__main__":
    main()

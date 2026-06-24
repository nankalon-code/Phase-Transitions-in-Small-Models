# Grokking Phase Transition Research Pipeline
# ============================================================
# Auto-generated Colab notebook — paste into a .ipynb cell or
# run top-to-bottom in Google Colab (Runtime → Run all).
# Requires a T4 GPU (Runtime → Change runtime type → GPU T4).

# ── Cell 1: Install dependencies ──────────────────────────────
# !pip install -q torch numpy matplotlib seaborn

# ── Cell 2: Clone / upload your scripts ───────────────────────
# Option A — if using GitHub:
# !git clone https://github.com/YOUR_REPO/grokking .
#
# Option B — manually upload train.py, analyze.py, visualize.py
# via Files panel on the left, then run this notebook.
#
# Option C — just paste the contents of each .py file into
# separate Colab cells and run them.

# ── Cell 3: Run the full pipeline ─────────────────────────────
import subprocess, sys

result = subprocess.run(
    [sys.executable, "run_pipeline.py",
     "--p",        "113",
     "--steps",    "10000",
     "--lr",       "1e-3",
     "--wd",       "1.0",
     "--d_model",  "128",
     "--n_layers", "1",
     "--run_dir",  "runs/grokking",
     "--out_dir",  "figures",
     "--ckpt_every", "50",
    ],
    capture_output=False,
    text=True,
)

# ── Cell 4: Display the figure ────────────────────────────────
from IPython.display import Image, display
import glob

figs = sorted(glob.glob("figures/*.png"))
if figs:
    display(Image(figs[-1], width=1200))
else:
    print("No figure found — check that run_pipeline.py completed successfully.")

# ── Cell 5: Download results ──────────────────────────────────
from google.colab import files
import os

for f in figs:
    files.download(f)

# Also download the analysis JSON
for f in ["runs/grokking/history.json",
          "runs/grokking/fourier_analysis.json"]:
    if os.path.exists(f):
        files.download(f)

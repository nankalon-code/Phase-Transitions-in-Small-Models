# Phase Transitions in Small Models

This repository contains codebases for investigating and visualizing phase transitions in small, low-parameter neural network architectures. Phase transitions—such as **grokking** (delayed generalization)—represent sudden, qualitative changes in model capabilities and internal representations during training.

## Directory Structure

- [`grokking/`](./grokking/) — A complete, modular research pipeline for studying modular addition grokking in 1-layer transformer models, including:
  - Phase transition tracking (train vs. test metrics).
  - High-resolution visualization of loss, accuracy, weight norms, and embedding dynamics.
  - Periodic Fourier analysis to track the emergence of circular algorithmic representations.
  - Multi-seed statistical reporting.

## Installation & Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/nankalon-code/Phase-Transitions-in-Small-Models.git
   cd Phase-Transitions-in-Small-Models
   ```

2. Install dependencies:
   ```bash
   pip install -r grokking/requirements.txt
   ```

## Getting Started

To run the modular addition grokking pipeline:
```bash
python grokking/run_pipeline.py --seeds 42 123 456 --early_stop
```

For more details on the grokking implementation, experimental details, and parameters, see the [Grokking Subdirectory README](./grokking/README.md).

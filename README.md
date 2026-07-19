# Phase Transitions in Small Models: Grokking & Singular Learning Theory

This repository contains my research pipeline investigating **grokking** (delayed generalization) on modular addition. It tracks how a model's internal representation transitions from a high-complexity "memorization" phase to a low-complexity "generalization" phase. 

I've instrumented this pipeline to track both mechanistic interpretability progress measures (Fourier spectral concentration) and topological complexity metrics derived from Singular Learning Theory (Local Learning Coefficient via SGLD).

## The Phenomenon & Task

**Grokking** is a fascinating training dynamic where a network quickly overfits to the training data (reaching ~100% train accuracy and ~0% test accuracy), stays there for a long time, and then suddenly "groks" the underlying algorithm, with validation accuracy shooting up to 100%.

Here, we train on modular addition:
$$x \cdot y = (a + b) \pmod p$$
(Default $p = 113$, with 30% of the data used for training and 70% held out for validation). The network reads `[a, +, b, =]` and predicts the modular sum.

## Model Architecture
It's a tiny decoder-only Transformer built from scratch in `train.py`:
- **Dimensions:** 1-layer, 4 attention heads, `d_model=128`, feedforward hidden dim of 512.
- **Regularization:** Heavy weight decay ($1.0$) is critical. It acts as the primary driver for compression, pushing the network to discard the "lookup table" solution and find the generalizing circular algorithm.

## Analysis Pipeline

I split the analysis into two distinct phases to capture the phase transition:

### Phase 1: Fourier Concentration (Mechanistic)
Early in training, the token embeddings look like random noise. After grokking, they organize into beautiful circular waves. I track this by taking the 1D Fast Fourier Transform (FFT) of the embedding matrix at each checkpoint. 
- We compute a **Per-dimension score** (power concentrated in the dominant frequencies).
- We compute a **Global score** (verifying that all dimensions agree on the same frequencies).
*Finding: The Fourier structure emerges significantly before the jump in test accuracy.*

### Phase 2: Local Learning Coefficient (SLT)
Using Singular Learning Theory (SLT), we can measure the "effective number of parameters" or complexity of the model at a given checkpoint by estimating the Local Learning Coefficient (LLC). 
- I use Stochastic Gradient Langevin Dynamics (SGLD) via the `devinterp` library to sample the posterior landscape at each checkpoint. 
- A high LLC indicates memorization (sharp minima, high complexity), while a drop in LLC indicates the model has settled into a generalizing state (broad minima, lower complexity).

## Usage

To run the full end-to-end multi-seed pipeline (Train → Fourier → LLC → Plots):
```bash
python grokking/run_pipeline.py --seeds 42 123 456
```

To skip Phase 2 (LLC estimation) if you just want to run the standard Fourier analysis:
```bash
python grokking/run_pipeline.py --skip_llc
```

To re-run the LLC estimation on existing checkpoints without retraining:
```bash
python grokking/llc.py --run_dir runs/grokking_seed42 --seed 42
```

## References
- Nanda et al. (2023). *Progress Measures for Grokking: Case Studies in Algorithmic Generalization*. 
- Power et al. (2022). *Grokking: Generalization and Systematicity on Algorithmic Datasets*.
- Lau et al. (2023). *Quantifying Degeneracy in Neural Network Training*. (For the SLT / Devinterp methodologies).

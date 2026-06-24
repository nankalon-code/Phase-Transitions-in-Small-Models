# Grokking Modular Addition

This folder contains a production-grade research pipeline designed to study and visualize **grokking** (delayed generalization) on modular addition. It reproduces the phase transitions and representation dynamics described in mechanistic interpretability literature (e.g., Nanda et al., "Progress Measures for Grokking", 2023).

## The Phenomenon & Task

**Grokking** is the phenomenon where a model trained on a small algorithmic task initially overfits (achieving 100% training accuracy but 0% validation accuracy) and then, after prolonged training, suddenly generalizes to 100% validation accuracy.

The model is trained on modular addition:
$$x \cdot y = (a + b) \pmod p$$
where $p$ is a prime number (default: $113$).

- **Sequence Format:** The model reads a sequence of length 4: `[a, +, b, =]`.
- **Target:** The next token prediction is the modular sum $(a + b) \pmod p$.
- **Data Split:** A fraction (default: $0.30$) of the $p^2$ total pairs is used for training, while the remaining $0.70$ fraction is kept as the validation set.

---

## Model Architecture

The model is a small decoder-only Transformer implemented in `train.py`:
- **Dimension (`d_model`):** 128
- **Attention:** 1 layer with 4 attention heads
- **Feedforward:** Hidden dimension of 512
- **Regularization:** No dropout. High weight decay (default: $1.0$) is used to drive the compression of model weights, forcing the network to transition from a lookup-table memorize phase to a low-complexity periodic generalization phase.
- **Classification:** Linear readout from the final position (`=`) projecting to the $p$ possible token classes.

---

## Analysis & Metrics

The pipeline tracks several diagnostic indicators of the phase transition:

1. **Clean Weight Norm Tracking:** We monitor the $L_2$ norm of model weights, excluding LayerNorm parameters. As weight decay runs, the model is penalized for carrying unstructured representations, causing weight compression right as generalization begins.
2. **Fourier Concentration Scores:**
   - **Per-dimension score:** The fraction of spectral power concentrated in the top-$k$ frequencies of the 1D Fast Fourier Transform (FFT) of the token embedding matrix, averaged across all embedding dimensions.
   - **Global score:** Evaluates whether all embedding dimensions concentrate on the *same* dominant frequencies, proving the model has converged to a unified circular algorithm.
3. **Token Embedding Heatmaps:** Visualization of the embedding matrix $W \in \mathbb{R}^{p \times d_{\text{model}}}$ showing the emergence of clean periodic structure.
4. **FFT Power Spectrum:** Shows the distribution of power across different frequencies, demonstrating that the late-stage embeddings are concentrated almost entirely on a single or few dominant frequencies.

---

## File Structure

- [`train.py`](./train.py) — Core training script. Manages dataset generation (reproducibly split), training loop, validation loops, weight norm calculations, and checkpoint generation.
- [`analyze.py`](./analyze.py) — Fourier analysis module. Computes per-checkpoint FFT power spectra, per-dimension and global concentration scores, and calculates lead/lag metrics.
- [`visualize.py`](./visualize.py) — Generates high-resolution multi-panel plots overlaying losses, accuracies, Fourier concentration, weight norms, embedding heatmaps, and frequency spectra.
- [`run_pipeline.py`](./run_pipeline.py) — End-to-end orchestration script. Integrates training, analysis, and visualization. Supports multi-seed runs to compute mean $\pm$ standard deviation for reliable statistical conclusions.

---

## CLI Reference & Usage

### 1. Simple Single-Run

Train the model and run the full analysis pipeline on a single seed:
```bash
python grokking/run_pipeline.py --p 113 --steps 10000 --wd 1.0
```

### 2. Multi-Seed Statistical Validation

Run the pipeline across multiple seeds to report statistical bounds for grokking onset:
```bash
python grokking/run_pipeline.py --seeds 42 123 456
```
This prints a summary block at the end detailing:
- Grokking step (mean $\pm$ std)
- Fourier rise step (mean $\pm$ std)
- Mean lead/lag time between structural emergence and generalization.

### 3. Early Stopping (Highly Recommended for Colab)

To prevent wasting compute after the model has generalized successfully, run with `--early_stop`:
```bash
python grokking/run_pipeline.py --seeds 42 123 456 --early_stop --early_stop_acc 0.90 --early_stop_patience 10
```

### 4. Cross-Prime Comparison Configuration

To keep the Fourier concentration scores comparable when sweeping different primes, use `--top_k_frac` instead of a hardcoded `--top_k`:
```bash
python grokking/run_pipeline.py --p 59 --top_k_frac 0.07
```
This automatically scales the number of monitored dominant frequencies to be exactly $7\%$ of the one-sided FFT spectrum.

---

## References

- Nanda, N., Lawrence, L., Deutsch, T., & Tegmark, M. (2023). *Progress Measures for Grokking: Case Studies in Algorithmic Generalization*. arXiv preprint arXiv:2301.05217.
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization and Systematicity on Algorithmic Datasets*. arXiv preprint arXiv:2201.02177.

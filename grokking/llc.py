import argparse
import json
import torch
import numpy as np
from pathlib import Path
from datasets import Dataset as HFDataset

from devinterp.slt.llc import llc

from train import Config, GrokkingTransformer

def get_hf_dataset(cfg, device):
    plus = cfg.p
    equals = cfg.p + 1

    pairs = []
    labels = []
    for a in range(cfg.p):
        for b in range(cfg.p):
            seq = [a, plus, b, equals]
            pairs.append(seq)
            labels.append((a + b) % cfg.p)
    
    pairs = torch.tensor(pairs, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)
    
    rng = torch.Generator(device='cpu')
    rng.manual_seed(cfg.seed)
    perm = torch.randperm(len(pairs), generator=rng)
    pairs = pairs[perm]
    labels = labels[perm]
    
    n_train = int(cfg.train_frac * len(pairs))
    train_x = pairs[:n_train]
    
    return HFDataset.from_dict({"input_ids": train_x.tolist()})

def custom_loss_fn(model, input_ids):
    # Our model takes input_ids of shape (B, 4) and outputs logits (B, p)
    # The actual label is (a + b) % p
    p = model.head.out_features
    a = input_ids[:, 0]
    b = input_ids[:, 2]
    target = (a + b) % p
    
    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(logits, target, reduction='none')
    
    # devinterp expects loss of shape (batch, seq_len-1)
    res = torch.zeros((input_ids.size(0), input_ids.size(1) - 1), device=logits.device)
    res[:, -1] = loss
    return res

def find_llc_drop_step(steps, means):
    if len(means) < 2: return None
    init_mean = np.mean(means[:3])
    drop_thresh = init_mean * 0.8
    for s, m in zip(steps, means):
        if m < drop_thresh:
            return s
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with open(run_dir / "config.json") as f:
        cfg = Config(**json.load(f))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    hf_ds = get_hf_dataset(cfg, device)
    
    model = GrokkingTransformer(cfg).to(device)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_paths = sorted(ckpt_dir.glob("step_*.pt"), key=lambda x: int(x.stem.split("_")[1]))

    steps = []
    llc_means = []
    llc_stds = []

    for ckpt_path in ckpt_paths:
        step = int(ckpt_path.stem.split("_")[1])
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
        except Exception as e:
            print(f"[WARN] Could not load checkpoint {ckpt_path}: {e}")
            continue

        print(f"Estimating LLC for step {step}...")
        try:
            res = llc(
                model=model,
                dataset=hf_ds,
                observables={},
                lr=0.0001,
                n_beta=float(len(hf_ds)),
                num_chains=4,
                num_draws=20,
                num_burnin_steps=50,
                num_steps_bw_draws=1,
                batch_size=min(32, len(hf_ds)),
                device=str(device),
                loss_fn=custom_loss_fn,
                output_path=None
            )
            mean = float(res.llc_mean.values)
            std = float(res.llc_std.values)
            
            steps.append(step)
            llc_means.append(mean)
            llc_stds.append(std)
            
            print(f"  Step {step}: LLC Mean = {mean:.4f}, Std = {std:.4f}")
            if std > 0.3 * mean and mean > 0:
                print(f"  [WARN] Step {step} LLC std > 30% of mean.")
        except Exception as e:
            print(f"  [WARN] LLC estimation failed for step {step}: {e}")

    llc_drop = find_llc_drop_step(steps, llc_means)
    
    if len(llc_means) >= 2 and llc_means[0] < llc_means[-1]:
        print("[WARN] LLC at random init is LOWER than final step! (Expected higher)")
    
    fourier_path = run_dir / "fourier_analysis.json"
    grok_step, fourier_step = None, None
    if fourier_path.exists():
        with open(fourier_path) as f:
            fourier = json.load(f)
        grok_step = fourier.get("grokking_step")
        fourier_step = fourier.get("fourier_rise_step")
        
    out = {
        "seed": args.seed,
        "steps": steps,
        "llc_mean": llc_means,
        "llc_std": llc_stds,
        "llc_rise_step": llc_drop,
        "grokking_step": grok_step,
        "fourier_rise_step": fourier_step,
        "lead_lag_vs_grokking": (grok_step - llc_drop) if grok_step is not None and llc_drop is not None else None,
        "lead_lag_vs_fourier": (fourier_step - llc_drop) if fourier_step is not None and llc_drop is not None else None
    }

    out_path = run_dir / "llc_analysis.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved LLC results to {out_path}")

if __name__ == "__main__":
    main()

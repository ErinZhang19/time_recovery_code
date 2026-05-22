#!/usr/bin/env python3
"""
Global recovery retraining with post-hoc ΔW readouts.

This script intentionally does not compare learning mechanisms. For each
baseline inactivation set and batch size, the recovery run updates the full
learned model (all non-structural-mask parameters). The colored curves in the
output figure are post-hoc ΔW measurements over predefined parameter
subsets.
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
import models
import task
import training


VALID_BATCH_SIZES = [1, 5, 10]
DEFAULT_BATCH_SIZES = [5]

READOUT_SUBSETS = {
    "1a_lip_internal": {
        "label": "1a: LIP internal",
        "keywords": ["lip_l."],
        "color": "#0072B2",
    },
    "1b_lip_pfc_pathway": {
        "label": "1b: LIP → PFC pathway",
        "keywords": ["W_pl."],
        "color": "#D55E00",
    },
    "2a_bilateral_lip": {
        "label": "2a: bilateral LIP",
        "keywords": ["lip_l.", "lip_r."],
        "color": "#009E73",
    },
    "2b_distributed": {
        "label": "2b: distributed",
        "keywords": ["lip_l.", "lip_r.", "W_lr.", "W_rl.", "W_pl.", "W_pr."],
        "color": "#CC79A7",
    },
}

DEFAULT_LR_BY_MODE = {
    "1a_lip_internal": 5.00e-5,
    "1b_lip_pfc_pathway": 1.05e-4,
    "2a_bilateral_lip": 3.20e-5,
    "2b_distributed": 2.40e-5,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_baselines(selection_csv, max_baselines=10):
    with open(selection_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if max_baselines is not None:
        rows = rows[:max_baselines]
    if len(rows) == 0:
        raise ValueError(f"No baselines found in {selection_csv}")
    return rows


def parse_indices(text):
    return [int(x.strip()) for x in text.replace(" ", ",").split(",") if x.strip()]


def parse_batch_sizes(text):
    batch_sizes = [int(x.strip()) for x in text.split(",") if x.strip()]
    unknown = [batch_size for batch_size in batch_sizes if batch_size not in VALID_BATCH_SIZES]
    if unknown:
        raise ValueError(f"Unknown batch size(s): {unknown}; expected subset of {VALID_BATCH_SIZES}")
    return batch_sizes


def parse_mode_keys(text):
    mode_keys = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [key for key in mode_keys if key not in READOUT_SUBSETS]
    if unknown:
        raise ValueError(f"Unknown mode(s): {unknown}; expected subset of {list(READOUT_SUBSETS)}")
    return mode_keys


def parse_lr_by_mode(text, mode_keys):
    lr_by_mode = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Expected mode:lr entry, got {item!r}")
        mode_key, lr_text = item.split(":", 1)
        mode_key = mode_key.strip()
        if mode_key not in READOUT_SUBSETS:
            raise ValueError(f"Unknown mode in --lr-by-mode: {mode_key!r}")
        lr_by_mode[mode_key] = float(lr_text.strip())

    missing = [mode_key for mode_key in mode_keys if mode_key not in lr_by_mode]
    if missing:
        raise ValueError(f"--lr-by-mode is missing mode(s): {missing}")
    return lr_by_mode


def find_pretrained_checkpoint(seed, pretrained_glob=None):
    if pretrained_glob is None:
        pretrained_glob = (
            f"../rnns/multiRNN_time-delay_batch100_lip60_lr0.001_"
            f"pfc60_steps10000_seed{seed}_*.pt"
        )
    pattern = pretrained_glob.format(seed=seed)
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(pattern)
    return candidates[0]


def configure_lesion(indices):
    config.inactivation_n_lip_l = len(indices)
    config.inactivation_n_lip_r = 0
    config.inactivation_n_pfc = 0
    config.reset_fixed_lesion()
    config._fixed_idx_lip_l = torch.tensor(indices, dtype=torch.long)
    return config.get_specs()


def ensure_global_trainability(net):
    """
    Keep fixed structural masks fixed, and make every learned weight/bias trainable.
    """
    structural_masks = []
    for name, param in net.named_parameters():
        if name.endswith("_mask"):
            param.requires_grad = False
            structural_masks.append(name)
        else:
            param.requires_grad = True

    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in net.parameters())
    print(f"Trainable parameters: {n_trainable} / {n_total}")
    if structural_masks:
        print("Non-trainable structural masks:")
        for name in structural_masks:
            print(f"  {name}")
    return n_trainable, n_total


def match_subset_names(net, subset_key, keywords):
    names = [
        name
        for name, _ in net.named_parameters()
        if not name.endswith("_mask") and any(kw in name for kw in keywords)
    ]
    print(f"\n[READOUT] {subset_key} keywords={keywords}")
    if not names:
        warnings.warn(f"Subset {subset_key} matched no parameters.")
    for name in names:
        print(f"  {name}")
    return names


def snapshot_state_dict(net):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in net.state_dict().items()
        if not name.endswith("_mask")
    }


def compute_delta_w(state_t, state_0, names):
    delta_sq = 0.0
    base_sq = 0.0
    for name in names:
        wt = state_t[name].detach().cpu()
        w0 = state_0[name]
        delta_sq += torch.sum((wt - w0) ** 2).item()
        base_sq += torch.sum(w0 ** 2).item()
    delta = float(np.sqrt(delta_sq))
    normalized = float(delta / np.sqrt(base_sq)) if base_sq > 0 else np.nan
    return delta, normalized


def compute_all_readouts(state_t, state_0, subset_names):
    row = {}
    for subset_key, names in subset_names.items():
        delta, normalized = compute_delta_w(state_t, state_0, names)
        row[f"{subset_key}_delta_w"] = delta
        row[f"{subset_key}_normalized_delta_w"] = normalized
    return row


def run_global_retraining(
    net,
    dataset,
    n_steps,
    lr,
    output_size,
    save_steps,
    checkpoint_dir,
    state_0,
    subset_names,
    grad_clip=None,
):
    net.train()
    device = next(net.parameters()).device
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    running_loss = 0.0
    start_time = time.time()
    save_steps = set(save_steps)

    state_t = snapshot_state_dict(net)
    rows.append({"step": 0, "loss": np.nan, **compute_all_readouts(state_t, state_0, subset_names)})
    torch.save(net.state_dict(), checkpoint_dir / "global_retrain_step0000.pt")

    print(
        "Training network with lesion ON using the all-trainable training.py loss path; "
        "all learned parameters are trainable."
    )
    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        specs = config.get_specs()
        optimizer.zero_grad()
        (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)

        logits = out_pfc.view(-1, output_size)
        loss_vec = criterion(logits, labels)
        loss = (loss_vec * mask).sum() / mask.sum()
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad], grad_clip
            )
        optimizer.step()

        step = i + 1
        running_loss += float(loss.item())
        if step in save_steps:
            state_t = snapshot_state_dict(net)
            rows.append(
                {
                    "step": step,
                    "loss": float(loss.item()),
                    **compute_all_readouts(state_t, state_0, subset_names),
                }
            )
            torch.save(net.state_dict(), checkpoint_dir / f"global_retrain_step{step:04d}.pt")

        if step % 100 == 0:
            print(
                f"[TRAIN] step={step:5d} loss={running_loss / 100.0:.4f} "
                f"time={time.time() - start_time:.1f}s"
            )
            running_loss = 0.0

    return pd.DataFrame(rows)


def maybe_run_experiments(args):
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    batch_sizes = parse_batch_sizes(args.batch_sizes)
    mode_keys = parse_mode_keys(args.mode_keys)
    baselines = load_baselines(args.selection_csv, args.max_baselines)
    if args.baseline_index is not None:
        if args.baseline_index < 0 or args.baseline_index >= len(baselines):
            raise ValueError(
                f"--baseline-index {args.baseline_index} outside available range 0..{len(baselines)-1}"
            )
        baselines = [baselines[args.baseline_index]]
    lr_by_mode = parse_lr_by_mode(args.lr_by_mode, mode_keys)
    save_steps = training.make_step_schedule(args.steps)
    if args.save_every and args.save_every > 0:
        save_steps = sorted(set(save_steps) | set(range(args.save_every, args.steps + 1, args.save_every)))
    save_steps = [s for s in save_steps if s <= args.steps]

    print(f"[SETUP] batch sizes: {batch_sizes}")
    print(f"[SETUP] modes: {mode_keys}")
    print(f"[SETUP] learning rates by mode: {lr_by_mode}")
    print(f"[SETUP] baselines: {len(baselines)} from {args.selection_csv}")
    print(f"[SETUP] checkpoint/readout steps: {[0] + save_steps}")

    for batch_size in batch_sizes:
        config.batch_size = batch_size
        config.n_train_steps = args.steps

        for baseline in baselines:
            seed = int(baseline["seed"])
            baseline_id = baseline.get("baseline_id", f"seed{seed}")
            repeat_id = baseline.get("repeat_id", "NA")
            indices = parse_indices(baseline["indices"])

            for mode_key in mode_keys:
                lr = lr_by_mode[mode_key]
                config.lr = lr

                run_dir = output_root / f"batch_size_{batch_size}" / mode_key / baseline_id
                csv_path = run_dir / "delta_w_readouts.csv"
                if args.skip_existing and csv_path.exists():
                    print(f"[SKIP] {csv_path}")
                    continue
                if run_dir.exists():
                    print(f"[CLEAN] removing prior run directory before retraining: {run_dir}")
                    shutil.rmtree(run_dir)

                print("\n" + "=" * 88)
                print(
                    f"[RUN] batch_size={batch_size} mode={mode_key} baseline={baseline_id} "
                    f"lr={lr:g} seed={seed} repeat={repeat_id} indices={indices}"
                )
                print("=" * 88)

                set_seed(seed)
                env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
                net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt)

                pretrained_ckpt = find_pretrained_checkpoint(seed, args.pretrained_glob)
                net.load_state_dict(torch_load(pretrained_ckpt, map_location="cpu"))
                ensure_global_trainability(net)

                subset_names = {
                    key: match_subset_names(net, key, spec["keywords"])
                    for key, spec in READOUT_SUBSETS.items()
                }
                state_0 = snapshot_state_dict(net)

                specs = configure_lesion(indices)
                for sp in specs:
                    n_units = 0 if sp.unit_idx is None else int(sp.unit_idx.numel())
                    print(f"[LESION] {sp.region}: n={n_units}")

                dataset = task.batched_dataset_fn(env, config.batch_size)
                df = run_global_retraining(
                    net=net,
                    dataset=dataset,
                    n_steps=args.steps,
                    lr=lr,
                    output_size=config.output_size,
                    save_steps=save_steps,
                    checkpoint_dir=run_dir / "checkpoints",
                    state_0=state_0,
                    subset_names=subset_names,
                    grad_clip=args.grad_clip,
                )

                run_dir.mkdir(parents=True, exist_ok=True)
                df.to_csv(csv_path, index=False)
                with open(run_dir / "run_manifest.json", "w") as f:
                    json.dump(
                        {
                            "batch_size": batch_size,
                            "mode_key": mode_key,
                            "mode_label": READOUT_SUBSETS[mode_key]["label"],
                            "baseline_id": baseline_id,
                            "seed": seed,
                            "repeat_id": repeat_id,
                            "indices": indices,
                            "steps": args.steps,
                            "lr": lr,
                            "lr_by_mode": lr_by_mode,
                            "pretrained_ckpt": pretrained_ckpt,
                            "readout_subsets": {
                                key: {
                                    "label": spec["label"],
                                    "keywords": spec["keywords"],
                                    "parameter_names": subset_names[key],
                                }
                                for key, spec in READOUT_SUBSETS.items()
                            },
                            "interpretation": (
                                "Global retraining: all learned parameters were trainable. "
                                "Each mode is rerun with its own learning rate; plotted curves "
                                "use the matching mode's post-hoc ΔW readout."
                            ),
                        },
                        f,
                        indent=2,
                    )
                print(f"[SAVED] {csv_path}")


def load_readout_csvs(output_dir, batch_sizes, mode_keys):
    data = {}
    for batch_size in batch_sizes:
        batch_dir = Path(output_dir) / f"batch_size_{batch_size}"
        data[batch_size] = {}
        for mode_key in mode_keys:
            csvs = sorted((batch_dir / mode_key).glob("*/delta_w_readouts.csv"))
            if not csvs:
                warnings.warn(
                    f"No readout CSVs found for batch_size={batch_size}, mode={mode_key} "
                    f"in {batch_dir / mode_key}"
                )
            data[batch_size][mode_key] = []
            for csv_path in csvs:
                df = pd.read_csv(csv_path).sort_values("step")
                df["baseline_id"] = csv_path.parent.name
                df["mode_key"] = mode_key
                data[batch_size][mode_key].append(df)
    return data


def checkpoint_step(path):
    match = re.search(r"global_retrain_step(\d+)\.pt$", path.name)
    if match is None:
        return None
    return int(match.group(1))


def load_stepwise_checkpoint_readouts(output_dir, batch_sizes, mode_keys, normalized=False):
    data = {}
    for batch_size in batch_sizes:
        batch_dir = Path(output_dir) / f"batch_size_{batch_size}"
        data[batch_size] = {}
        for mode_key in mode_keys:
            mode_dir = batch_dir / mode_key
            run_dirs = sorted(path for path in mode_dir.glob("*") if path.is_dir())
            if not run_dirs:
                warnings.warn(f"No run directories found for batch_size={batch_size}, mode={mode_key} in {mode_dir}")

            data[batch_size][mode_key] = []
            for run_dir in run_dirs:
                manifest_path = run_dir / "run_manifest.json"
                checkpoint_dir = run_dir / "checkpoints"
                if not manifest_path.exists() or not checkpoint_dir.exists():
                    continue

                with open(manifest_path) as f:
                    manifest = json.load(f)
                subset_names = {
                    key: manifest["readout_subsets"][key]["parameter_names"]
                    for key in READOUT_SUBSETS
                }

                checkpoint_paths = []
                for path in checkpoint_dir.glob("global_retrain_step*.pt"):
                    step = checkpoint_step(path)
                    if step is not None:
                        checkpoint_paths.append((step, path))
                checkpoint_paths = sorted(checkpoint_paths)
                if len(checkpoint_paths) < 2:
                    warnings.warn(f"Need at least two checkpoints for stepwise readout in {checkpoint_dir}")
                    continue

                rows = []
                prev_step, prev_path = checkpoint_paths[0]
                prev_state = torch_load(prev_path, map_location="cpu")
                for step, path in checkpoint_paths[1:]:
                    state = torch_load(path, map_location="cpu")
                    row = {"step": step, "from_step": prev_step}
                    for subset_key, names in subset_names.items():
                        delta, normalized_delta = compute_delta_w(state, prev_state, names)
                        row[f"{subset_key}_delta_w"] = delta
                        row[f"{subset_key}_normalized_delta_w"] = normalized_delta
                    rows.append(row)
                    prev_step = step
                    prev_state = state

                df = pd.DataFrame(rows)
                df["baseline_id"] = run_dir.name
                df["mode_key"] = mode_key
                data[batch_size][mode_key].append(df)
    return data


def aggregate_curves(data, normalized=False):
    value_suffix = "normalized_delta_w" if normalized else "delta_w"
    aggregated = {}
    for batch_size, mode_frames in data.items():
        aggregated[batch_size] = {}
        for mode_key, frames in mode_frames.items():
            col = f"{mode_key}_{value_suffix}"
            curves = []
            steps = None
            for df in frames:
                if col not in df.columns:
                    continue
                if steps is None:
                    steps = df["step"].to_numpy()
                if not np.array_equal(steps, df["step"].to_numpy()):
                    warnings.warn(
                        f"Step mismatch for batch_size={batch_size}, mode={mode_key}; "
                        "using inner merge is not implemented."
                    )
                    continue
                curves.append(df[col].to_numpy(dtype=float))
            if curves and steps is not None:
                arr = np.vstack(curves)
                aggregated[batch_size][mode_key] = {
                    "steps": steps,
                    "mean": np.nanmean(arr, axis=0),
                    "std": np.nanstd(arr, axis=0),
                    "n": arr.shape[0],
                }
    return aggregated


def plot_delta_w(output_dir, batch_sizes, mode_keys, normalized=False, stepwise=False):
    data = (
        load_stepwise_checkpoint_readouts(output_dir, batch_sizes, mode_keys, normalized=normalized)
        if stepwise
        else load_readout_csvs(output_dir, batch_sizes, mode_keys)
    )
    aggregated = aggregate_curves(data, normalized=normalized)

    fig_width = 6.8 if len(batch_sizes) == 1 else 5.3 * len(batch_sizes)
    fig, axes = plt.subplots(1, len(batch_sizes), figsize=(fig_width, 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    if stepwise:
        title = "Step-wise ΔW readouts under mode-specific global retraining"
        subtitle = "Batch size 5 by default; each mode is rerun with its own learning rate."
    else:
        title = "ΔW readouts under mode-specific global retraining"
        subtitle = "Batch size 5 by default; each mode is rerun with its own learning rate."
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.925,
        subtitle,
        ha="center",
        va="center",
        fontsize=11,
    )

    ylabel = "Normalized ΔW magnitude" if normalized else "ΔW magnitude"
    for ax, batch_size in zip(axes, batch_sizes):
        ax.set_title(f"Batch size = {batch_size}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Training step")
        ax.grid(True, alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for mode_key in mode_keys:
            spec = READOUT_SUBSETS[mode_key]
            curve = aggregated.get(batch_size, {}).get(mode_key)
            if curve is None:
                continue
            steps = curve["steps"]
            mean = curve["mean"]
            std = curve["std"]
            color = spec["color"]
            ax.plot(steps, mean, color=color, linewidth=2.5, label=f"{spec['label']} (n={curve['n']})")
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)

    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0.02, 0.08, 1.0, 0.88])
    if stepwise:
        filename = "global_retraining_stepwise_normalized_delta_w" if normalized else "global_retraining_stepwise_delta_w"
    else:
        filename = "global_retraining_normalized_delta_w" if normalized else "global_retraining_delta_w"
    out_base = Path(output_dir) / filename
    fig.savefig(f"{out_base}.png", dpi=400, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIGURE] saved {out_base}.png")
    print(f"[FIGURE] saved {out_base}.pdf")


def main():
    parser = argparse.ArgumentParser(
        description="Run global recovery retraining and plot post-hoc ΔW readouts."
    )
    parser.add_argument("--selection-csv", default="recovery_baseline_selection.csv")
    parser.add_argument("--output-dir", default="../rnns/global_recovery_delta_w_batch5_mode_lr")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-sizes", default=",".join(str(x) for x in DEFAULT_BATCH_SIZES))
    parser.add_argument("--mode-keys", default=",".join(READOUT_SUBSETS.keys()))
    parser.add_argument(
        "--lr-by-mode",
        default=",".join(f"{key}:{value:g}" for key, value in DEFAULT_LR_BY_MODE.items()),
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-baselines", type=int, default=10)
    parser.add_argument("--baseline-index", type=int, default=None)
    parser.add_argument("--pretrained-glob", default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--normalized", action="store_true", help="Plot normalized ΔW instead.")
    parser.add_argument(
        "--stepwise",
        action="store_true",
        help="Plot per-checkpoint ||W_next - W_previous|| from saved checkpoints.",
    )
    args = parser.parse_args()
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    mode_keys = parse_mode_keys(args.mode_keys)

    if not args.analysis_only:
        maybe_run_experiments(args)
    if not args.skip_plot:
        plot_delta_w(args.output_dir, batch_sizes, mode_keys, normalized=args.normalized, stepwise=args.stepwise)


if __name__ == "__main__":
    main()

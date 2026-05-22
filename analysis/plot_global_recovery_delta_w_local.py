#!/usr/bin/env python3
"""
Plot mode-specific global recovery Delta W results without submitting an sbatch job.

By default this reproduces the step-wise checkpoint plot from the new batch-5,
mode-specific output directory. Use --from-csv to plot the saved cumulative
delta_w_readouts.csv files without importing torch.
"""

import argparse
import json
import os
import re
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


READOUT_SUBSETS = {
    "1a_lip_internal": {
        "label": "1a: LIP internal",
        "color": "#0072B2",
    },
    "1b_lip_pfc_pathway": {
        "label": "1b: LIP -> PFC pathway",
        "color": "#D55E00",
    },
    "2a_bilateral_lip": {
        "label": "2a: bilateral LIP",
        "color": "#009E73",
    },
    "2b_distributed": {
        "label": "2b: distributed",
        "color": "#CC79A7",
    },
}


def torch_load(path, map_location="cpu"):
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def compute_delta_w(state_t, state_0, names):
    import torch

    delta_sq = 0.0
    base_sq = 0.0
    for name in names:
        wt = state_t[name].detach().cpu()
        w0 = state_0[name].detach().cpu()
        delta_sq += torch.sum((wt - w0) ** 2).item()
        base_sq += torch.sum(w0 ** 2).item()
    delta = float(np.sqrt(delta_sq))
    normalized = float(delta / np.sqrt(base_sq)) if base_sq > 0 else np.nan
    return delta, normalized


def checkpoint_step(path):
    match = re.search(r"global_retrain_step(\d+)\.pt$", path.name)
    return None if match is None else int(match.group(1))


def load_stepwise_checkpoint_readouts(output_dir, batch_size, mode_keys, normalized=False):
    data = {batch_size: {}}
    batch_dir = Path(output_dir) / f"batch_size_{batch_size}"

    for mode_key in mode_keys:
        mode_dir = batch_dir / mode_key
        run_dirs = sorted(path for path in mode_dir.glob("*") if path.is_dir())
        if not run_dirs:
            warnings.warn(f"No run directories found for mode={mode_key} in {mode_dir}")

        frames = []
        for run_dir in run_dirs:
            manifest_path = run_dir / "run_manifest.json"
            checkpoint_dir = run_dir / "checkpoints"
            if not manifest_path.exists() or not checkpoint_dir.exists():
                continue

            with open(manifest_path) as f:
                manifest = json.load(f)
            names = manifest["readout_subsets"][mode_key]["parameter_names"]

            checkpoint_paths = []
            for path in checkpoint_dir.glob("global_retrain_step*.pt"):
                step = checkpoint_step(path)
                if step is not None:
                    checkpoint_paths.append((step, path))
            checkpoint_paths = sorted(checkpoint_paths)
            if len(checkpoint_paths) < 2:
                warnings.warn(f"Need at least two checkpoints for {checkpoint_dir}")
                continue

            rows = []
            prev_step, prev_path = checkpoint_paths[0]
            prev_state = torch_load(prev_path, map_location="cpu")
            for step, path in checkpoint_paths[1:]:
                state = torch_load(path, map_location="cpu")
                delta, normalized_delta = compute_delta_w(state, prev_state, names)
                rows.append(
                    {
                        "step": step,
                        "from_step": prev_step,
                        f"{mode_key}_delta_w": delta,
                        f"{mode_key}_normalized_delta_w": normalized_delta,
                    }
                )
                prev_step = step
                prev_state = state

            df = pd.DataFrame(rows)
            df["baseline_id"] = run_dir.name
            frames.append(df)

        data[batch_size][mode_key] = frames
    return data


def load_csv_readouts(output_dir, batch_size, mode_keys):
    data = {batch_size: {}}
    batch_dir = Path(output_dir) / f"batch_size_{batch_size}"

    for mode_key in mode_keys:
        csvs = sorted((batch_dir / mode_key).glob("*/delta_w_readouts.csv"))
        if not csvs:
            warnings.warn(f"No CSV files found for mode={mode_key} in {batch_dir / mode_key}")
        frames = []
        for csv_path in csvs:
            df = pd.read_csv(csv_path).sort_values("step")
            df["baseline_id"] = csv_path.parent.name
            frames.append(df)
        data[batch_size][mode_key] = frames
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
                    warnings.warn(f"Step mismatch for batch_size={batch_size}, mode={mode_key}")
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


def plot_delta_w(output_dir, batch_size, mode_keys, normalized=False, stepwise=True):
    data = (
        load_stepwise_checkpoint_readouts(output_dir, batch_size, mode_keys, normalized=normalized)
        if stepwise
        else load_csv_readouts(output_dir, batch_size, mode_keys)
    )
    aggregated = aggregate_curves(data, normalized=normalized)

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.8), sharey=True)
    title_kind = "Step-wise" if stepwise else "Cumulative"
    fig.suptitle(
        f"{title_kind} Delta W readouts under mode-specific global retraining",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.91,
        f"Batch size = {batch_size}; each mode uses its own learning rate.",
        ha="center",
        va="center",
        fontsize=10,
    )

    ax.set_title(f"Batch size = {batch_size}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Normalized Delta W magnitude" if normalized else "Delta W magnitude")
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
        ax.plot(steps, mean, color=spec["color"], linewidth=2.5, label=f"{spec['label']} (n={curve['n']})")
        ax.fill_between(steps, mean - std, mean + std, color=spec["color"], alpha=0.16, linewidth=0)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0.02, 0.08, 1.0, 0.87])
    filename = "global_retraining_stepwise_delta_w" if stepwise else "global_retraining_delta_w"
    if normalized:
        filename = filename.replace("delta_w", "normalized_delta_w")
    out_base = Path(output_dir) / filename
    fig.savefig(f"{out_base}.png", dpi=400, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIGURE] saved {out_base}.png")
    print(f"[FIGURE] saved {out_base}.pdf")


def main():
    parser = argparse.ArgumentParser(description="Plot global recovery Delta W results locally.")
    parser.add_argument(
        "--output-dir",
        default="/scratch/jt4994/time_recovery/rnns/global_recovery_delta_w_batch5_mode_lr",
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--mode-keys", default=",".join(READOUT_SUBSETS.keys()))
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Plot saved cumulative delta_w_readouts.csv files instead of step-wise checkpoints.",
    )
    args = parser.parse_args()

    mode_keys = [x.strip() for x in args.mode_keys.split(",") if x.strip()]
    unknown = [mode_key for mode_key in mode_keys if mode_key not in READOUT_SUBSETS]
    if unknown:
        raise ValueError(f"Unknown mode(s): {unknown}")

    plot_delta_w(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        mode_keys=mode_keys,
        normalized=args.normalized,
        stepwise=not args.from_csv,
    )


if __name__ == "__main__":
    main()

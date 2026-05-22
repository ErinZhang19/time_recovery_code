#!/usr/bin/env python3
"""
Recovery analysis with inactivation: merging pre-inactivation (500 steps)
+ inactivation (1500 steps).

Creates a 4x3 plot:
- Rows 1-3: bias, sensitivity, PSE from CSV evals
- Row 4: true ||w_{i+1} - w_i|| from consecutive checkpoints
- Columns: batch sizes 1, 5, 10

Data from jobs:
- 5300840 (batch_size=1)
- 5300900 (batch_size=5)
- 5300920 (batch_size=10)
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

job_configs = {
    1: "5300840",
    5: "5300900",
    10: "5300920",
}

base_dir = Path("/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2")

modes = [
    "1a_lip_l_internal",
    "1b_lip_l_pathway",
    "2a_bilateral_internal",
    "2b_bilateral_distributed",
]

mode_colors = {
    "1a_lip_l_internal": "#1f77b4",
    "1b_lip_l_pathway": "#ff7f0e",
    "2a_bilateral_internal": "#2ca02c",
    "2b_bilateral_distributed": "#d62728",
}

mode_labels = {
    "1a_lip_l_internal": "1a: LIP-L internal",
    "1b_lip_l_pathway": "1b: LIP-L pathway",
    "2a_bilateral_internal": "2a: BiLIP internal",
    "2b_bilateral_distributed": "2b: BiLIP distributed",
}

BILATERAL_PREFIXES = ("lip_l.", "lip_r.", "W_lr.", "W_rl.", "W_pl.", "W_pr.")

MODE_TRAINABLE_PREFIXES = {
    "1a_lip_l_internal": ("lip_l.",),
    "1b_lip_l_pathway": ("W_pl.",),
    "2a_bilateral_internal": ("lip_l.", "lip_r."),
    "2b_bilateral_distributed": BILATERAL_PREFIXES,
}


def get_batch_dir(batch_size):
    return base_dir / f"job_{job_configs[batch_size]}"


def extract_parameter_vector(state_dict, prefixes):
    """Flatten the checkpoint parameters whose names start with the given prefixes."""
    vectors = []
    for name, value in state_dict.items():
        if name.endswith("_mask"):
            continue
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        vectors.append(value.detach().float().reshape(-1).cpu())

    if not vectors:
        raise ValueError(f"No parameters found for prefixes: {prefixes}")

    return torch.cat(vectors)


def parse_checkpoint_step(path):
    """
    Convert checkpoint filename step to the global x-axis step.
    inact0 stays in [0, 500], inact6 is shifted by +500.
    """
    match = re.search(r"_step(\d+)_inact(\d+)_", path.name)
    if match is None:
        raise ValueError(f"Could not parse step/inact from {path.name}")

    local_step = int(match.group(1))
    inact = int(match.group(2))
    return local_step if inact == 0 else local_step + 500


def load_csv_data_merged(batch_size, mode_name):
    """
    Merge inact0 (0-500) and inact6 (500-2000) psychometric CSVs across seeds.
    """
    batch_dir = get_batch_dir(batch_size)
    if not batch_dir.exists():
        print(f"WARNING: {batch_dir} not found")
        return None

    seed_dirs = sorted(d for d in batch_dir.iterdir() if d.is_dir() and d.name.startswith("seed"))
    all_bias = []
    all_sensitivity = []
    all_pse = []
    all_steps = None

    for seed_dir in seed_dirs:
        mode_dir = seed_dir / mode_name
        if not mode_dir.exists():
            continue

        csv_inact0 = list(mode_dir.glob("*inact0*.csv"))
        csv_inact6 = list(mode_dir.glob("*inact6*.csv"))
        if not csv_inact0 or not csv_inact6:
            print(f"    Warning: Missing inact0 or inact6 files in {mode_dir}")
            continue

        try:
            df_inact0 = pd.read_csv(csv_inact0[0])
            df_inact6 = pd.read_csv(csv_inact6[0]).copy()
            df_inact6["step"] = df_inact6["step"] + 500

            df_combined = pd.concat([df_inact0, df_inact6], ignore_index=True)
            df_combined = df_combined.sort_values("step").reset_index(drop=True)

            if all_steps is None:
                all_steps = df_combined["step"].to_numpy()

            all_bias.append(df_combined["beta0_bias"].to_numpy())
            all_sensitivity.append(df_combined["beta1_sensitivity"].to_numpy())
            all_pse.append(df_combined["pse"].to_numpy())
        except Exception as exc:
            print(f"    Error reading merged CSVs in {mode_dir}: {exc}")

    if not all_bias:
        print(f"    No CSV data loaded for {mode_name} at batch_size={batch_size}")
        return None

    return {
        "step": all_steps,
        "bias_mean": np.mean(all_bias, axis=0),
        "bias_std": np.std(all_bias, axis=0),
        "sensitivity_mean": np.mean(all_sensitivity, axis=0),
        "sensitivity_std": np.std(all_sensitivity, axis=0),
        "pse_mean": np.mean(all_pse, axis=0),
        "pse_std": np.std(all_pse, axis=0),
    }


def load_delta_w_data_merged(batch_size, mode_name):
    """
    Compute true ||w_{i+1} - w_i|| from consecutive checkpoints across seeds,
    restricted to the parameters that were trainable in that recovery mode.
    """
    batch_dir = get_batch_dir(batch_size)
    if not batch_dir.exists():
        print(f"WARNING: {batch_dir} not found")
        return None

    trainable_prefixes = MODE_TRAINABLE_PREFIXES[mode_name]

    seed_dirs = sorted(d for d in batch_dir.iterdir() if d.is_dir() and d.name.startswith("seed"))
    delta_series = []

    for seed_dir in seed_dirs:
        mode_dir = seed_dir / mode_name
        if not mode_dir.exists():
            continue

        checkpoints = sorted(
            mode_dir.glob("retrain_*_seed*.pt"),
            key=parse_checkpoint_step,
        )
        if len(checkpoints) < 2:
            print(f"    Warning: Need at least 2 checkpoints in {mode_dir}")
            continue

        steps = []
        values = []
        prev_vec = None

        for ckpt_path in checkpoints:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            curr_vec = extract_parameter_vector(state_dict, trainable_prefixes)
            curr_step = parse_checkpoint_step(ckpt_path)

            if prev_vec is not None:
                steps.append(curr_step)
                values.append(float(torch.norm(curr_vec - prev_vec).item()))

            prev_vec = curr_vec

        seed_series = pd.Series(values, index=steps, dtype=float)
        seed_series = seed_series[~seed_series.index.duplicated(keep="last")]
        delta_series.append(seed_series)

    if not delta_series:
        print(f"    No checkpoint delta data loaded for {mode_name} at batch_size={batch_size}")
        return None

    merged = pd.concat(delta_series, axis=1).sort_index()
    return {
        "delta_w_step": merged.index.to_numpy(dtype=int),
        "delta_w_mean": merged.mean(axis=1, skipna=True).to_numpy(dtype=float),
        "delta_w_std": merged.std(axis=1, skipna=True, ddof=0).fillna(0.0).to_numpy(dtype=float),
    }


print("=" * 80)
print("LOADING RECOVERY DATA WITH INACTIVATION (500+1500 steps)")
print("=" * 80)

data_by_batch = {}
for batch_size in [1, 5, 10]:
    print(f"\nBatch size = {batch_size} (job {job_configs[batch_size]})")
    data_by_batch[batch_size] = {}

    for mode in modes:
        print(f"  Loading {mode}...", end=" ")
        csv_data = load_csv_data_merged(batch_size, mode)
        delta_data = load_delta_w_data_merged(batch_size, mode)

        if csv_data is None:
            print("✗ (no CSV metrics)")
            continue

        if delta_data is None:
            delta_data = {
                "delta_w_step": np.array([], dtype=int),
                "delta_w_mean": np.array([], dtype=float),
                "delta_w_std": np.array([], dtype=float),
            }

        data = {**csv_data, **delta_data}
        data_by_batch[batch_size][mode] = data

        if len(data["delta_w_step"]) > 0:
            print(
                f"✓ ({len(data['step'])} metric steps, "
                f"{len(data['delta_w_step'])} delta-w steps, "
                f"||Δw||: {np.nanmin(data['delta_w_mean']):.6f}→{np.nanmax(data['delta_w_mean']):.6f})"
            )
        else:
            print(f"✓ ({len(data['step'])} metric steps, NO delta-w checkpoint data)")


print("\n" + "=" * 80)
print("CREATING 4x3 COMPREHENSIVE PLOT WITH INACTIVATION")
print("=" * 80)

fig, axes = plt.subplots(4, 3, figsize=(18, 16))
fig.suptitle(
    "Recovery Analysis with Inactivation (2000 steps: 500 pre + 1500 inact)\n"
    "(Batch Sizes: 1, 5, 10 | Modes: 1a, 1b, 2a, 2b | Row 4 = ||w_{i+1}-w_i||)",
    fontsize=16,
    fontweight="bold",
    y=0.995,
)

rows_config = [
    ("bias", "Bias (β₀)", 0),
    ("sensitivity", "Sensitivity (β₁)", 1),
    ("pse", "PSE", 2),
    ("delta_w", "||wᵢ₊₁ - wᵢ|| (trainable subset)", 3),
]

inactivation_step = 500

all_delta_w = []
for batch_data in data_by_batch.values():
    for data in batch_data.values():
        if len(data["delta_w_mean"]) > 0:
            all_delta_w.extend(data["delta_w_mean"])

for row_name, y_label, row_idx in rows_config:
    for col_idx, batch_size in enumerate([1, 5, 10]):
        ax = axes[row_idx, col_idx]
        has_data = False

        for mode in modes:
            if mode not in data_by_batch.get(batch_size, {}):
                continue

            data = data_by_batch[batch_size][mode]
            if row_name == "bias":
                steps = data["step"]
                values = data["bias_mean"]
                std = data["bias_std"]
            elif row_name == "sensitivity":
                steps = data["step"]
                values = data["sensitivity_mean"]
                std = data["sensitivity_std"]
            elif row_name == "pse":
                steps = data["step"]
                values = data["pse_mean"]
                std = data["pse_std"]
            else:
                steps = data["delta_w_step"]
                values = data["delta_w_mean"]
                std = data["delta_w_std"]

            if len(values) == 0 or np.all(np.isnan(values)):
                continue

            has_data = True
            color = mode_colors[mode]
            label = mode_labels[mode]

            ax.plot(steps, values, linewidth=2.5, label=label, marker="o", markersize=5, color=color)
            ax.fill_between(steps, values - std, values + std, alpha=0.15, color=color)

        ax.axvline(
            x=inactivation_step,
            color="red",
            linestyle="--",
            linewidth=2,
            alpha=0.5,
            label="Inactivation begins",
        )

        ax.set_xlabel("Training Step", fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle="--")

        if row_idx == 0:
            ax.set_title(f"Batch Size = {batch_size}", fontweight="bold", fontsize=12)

        if col_idx == 0:
            ax.text(
                -0.25,
                0.5,
                y_label,
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
                ha="right",
                va="center",
                rotation=90,
            )

        if row_idx == 0 and col_idx == 0 and has_data:
            ax.legend(loc="best", fontsize=9, framealpha=0.95)

        if row_name == "delta_w" and has_data and all_delta_w:
            y_min = float(np.min(all_delta_w))
            y_max = float(np.max(all_delta_w))
            padding = (y_max - y_min) * 0.05
            if padding == 0:
                padding = max(y_max * 0.05, 1e-6)
            ax.set_ylim([y_min - padding, y_max + padding])
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
            ax.ticklabel_format(style="plain", axis="y")

plt.tight_layout()

output_dir = Path("/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_with_inactivation_plot")
output_dir.mkdir(exist_ok=True)

fig_path = output_dir / "00_COMPREHENSIVE_all_metrics_4x3_with_inactivation_delta_w.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"\n✓ Saved comprehensive plot to:\n  {fig_path}")

print("\n" + "=" * 80)
print("PLOT SUMMARY - INACTIVATION ANALYSIS")
print("=" * 80)
print("Data structure:")
print("  - Steps 0-500: Pre-inactivation (baseline network)")
print("  - Steps 500-2000: Inactivation regime (red dashed line marks transition)")
print("\nRows:")
print("  1. Bias (β₀) - Offset of psychometric curve")
print("  2. Sensitivity (β₁) - Slope of psychometric curve (task learning)")
print("  3. PSE - Point of subjective equality")
print("  4. ||w_{i+1} - w_i|| - checkpoint-to-checkpoint change in each mode's trainable parameters")
print("\nColumns: Batch sizes 1, 5, 10")
print("\nColors (Modes):")
for mode, color in mode_colors.items():
    print(f"  {mode_labels[mode]:30s} {color}")
print("\nKey observations:")
print("  • Red dashed line at step 500 marks when inactivation begins")
print("  • Pre-inactivation (0-500): baseline recovery dynamics")
print("  • Inactivation (500-2000): impact of silencing LIP region")
print("  • Row 4 uses true checkpoint deltas, not absolute ||w||")
print("  • Row 4 now measures only the parameters unfrozen in each recovery mode")
print("  • Mode 1a: only lip_l.* contributes to delta W")
print("  • Mode 1b: only W_pl.* contributes to delta W")
print("  • Mode 2a: only lip_l.* + lip_r.* contribute to delta W")
print("  • Mode 2b: all bilateral trainable parameters contribute to delta W")
print("=" * 80)

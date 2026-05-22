#!/usr/bin/env python3
"""
Plot batch-size-5, mode-specific-LR recovery results locally.

Default behavior:
- Reads the newest job_* directory under recovery_baseline_v2_batch5_mode_lr.
- Uses only lesion recovery CSVs (*inact6*.csv), so x-axis is recovery step 0..1500.
- Plots Bias, Sensitivity, and PSE across the four specific-update modes.

Use --include-warmup to prepend inact0 warmup CSVs and shift recovery by +warmup-steps.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODES = [
    "1a_lip_l_internal",
    "1b_lip_l_pathway",
    "2a_bilateral_internal",
    "2b_bilateral_distributed",
]

MODE_LABELS = {
    "1a_lip_l_internal": "1a: LIP-L internal",
    "1b_lip_l_pathway": "1b: LIP-L pathway",
    "2a_bilateral_internal": "2a: BiLIP internal",
    "2b_bilateral_distributed": "2b: BiLIP distributed",
}

MODE_COLORS = {
    "1a_lip_l_internal": "#1f77b4",
    "1b_lip_l_pathway": "#ff7f0e",
    "2a_bilateral_internal": "#2ca02c",
    "2b_bilateral_distributed": "#CC79A7",
}

METRICS = [
    ("beta0_bias", "Bias (beta0)"),
    ("beta1_sensitivity", "Sensitivity (beta1)"),
    ("pse", "PSE"),
]


def newest_job_dir(run_root):
    job_dirs = sorted(
        [path for path in Path(run_root).glob("job_*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not job_dirs:
        raise FileNotFoundError(f"No job_* directories found under {run_root}")
    return job_dirs[0]


def resolve_job_dir(run_root, job_id):
    run_root = Path(run_root)
    if job_id:
        job_dir = run_root / f"job_{job_id}"
        if not job_dir.exists():
            raise FileNotFoundError(job_dir)
        return job_dir
    return newest_job_dir(run_root)


def read_one_mode(job_dir, mode, include_warmup=False, warmup_steps=500):
    frames = []
    seed_dirs = sorted(path for path in job_dir.iterdir() if path.is_dir() and path.name.startswith("seed"))
    for seed_dir in seed_dirs:
        mode_dir = seed_dir / mode
        if not mode_dir.exists():
            continue

        csvs = []
        if include_warmup:
            csvs.extend((0, path) for path in sorted(mode_dir.glob("*inact0*.csv")))
        csvs.extend((warmup_steps if include_warmup else 0, path) for path in sorted(mode_dir.glob("*inact6*.csv")))

        if not csvs:
            print(f"[WARN] no inact6 CSV found in {mode_dir}")
            continue

        per_seed = []
        for step_offset, csv_path in csvs:
            df = pd.read_csv(csv_path).copy()
            df["step"] = df["step"] + step_offset
            df["baseline_id"] = seed_dir.name
            df["mode"] = mode
            df["source_csv"] = str(csv_path)
            per_seed.append(df)

        if per_seed:
            frames.append(pd.concat(per_seed, ignore_index=True).sort_values("step"))

    return frames


def aggregate(frames, metric):
    series = []
    for df in frames:
        if metric not in df.columns:
            continue
        s = df[["step", metric]].dropna().drop_duplicates("step", keep="last")
        s = s.set_index("step")[metric].sort_index()
        series.append(s)

    if not series:
        return None

    merged = pd.concat(series, axis=1).sort_index()
    return {
        "step": merged.index.to_numpy(dtype=float),
        "mean": merged.mean(axis=1, skipna=True).to_numpy(dtype=float),
        "std": merged.std(axis=1, skipna=True, ddof=0).fillna(0.0).to_numpy(dtype=float),
        "n": int(merged.shape[1]),
    }


def load_all(job_dir, include_warmup=False, warmup_steps=500):
    data = {}
    for mode in MODES:
        frames = read_one_mode(job_dir, mode, include_warmup=include_warmup, warmup_steps=warmup_steps)
        data[mode] = frames
        print(f"[LOAD] {mode}: n={len(frames)} baselines")
    return data


def plot_metrics(data, out_path, title):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.0), sharex=True)

    for ax, (metric, ylabel) in zip(axes, METRICS):
        for mode in MODES:
            curve = aggregate(data[mode], metric)
            if curve is None:
                continue
            step = curve["step"]
            mean = curve["mean"]
            std = curve["std"]
            color = MODE_COLORS[mode]
            ax.plot(step, mean, color=color, linewidth=2.4, label=f"{MODE_LABELS[mode]} (n={curve['n']})")
            ax.fill_between(step, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)

        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Training step")
    axes[0].set_title(title, fontsize=13, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))

    fig.tight_layout(rect=[0.02, 0.06, 1.0, 0.98])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=350, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[FIGURE] saved {out_path}")
    print(f"[FIGURE] saved {out_path.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(description="Plot batch-5 mode-specific-LR recovery metrics locally.")
    parser.add_argument(
        "--run-root",
        default="/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_batch5_mode_lr",
    )
    parser.add_argument("--job-id", default=None, help="Use a specific job_<id>; default is newest job_* dir.")
    parser.add_argument("--include-warmup", action="store_true", help="Prepend inact0 warmup and shift inact6 by +500.")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    job_dir = resolve_job_dir(args.run_root, args.job_id)
    print(f"[JOB] using {job_dir}")
    data = load_all(job_dir, include_warmup=args.include_warmup, warmup_steps=args.warmup_steps)

    suffix = "with_warmup" if args.include_warmup else "recovery_only"
    out_path = args.out
    if out_path is None:
        out_path = Path(args.run_root) / f"batch5_mode_lr_bias_sensitivity_pse_{suffix}.png"

    title = "Batch Size = 5"
    plot_metrics(data, out_path, title)


if __name__ == "__main__":
    main()

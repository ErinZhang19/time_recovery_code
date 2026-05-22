#!/usr/bin/env python3
"""
Comprehensive recovery analysis with weight norm tracking.
Creates 4x3 plot: metrics (bias, sensitivity, PSE, weight_norm) × batch_sizes (1, 5, 10)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

# Job IDs and batch size mapping
job_configs = {
    5: "5255713",    # batch_size = 5
    10: "5268809",   # batch_size = 10
    1: "5268865"     # batch_size = 1
}

# Base directory
base_dir = Path("/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2")

# Recovery modes
modes = [
    "1a_lip_l_internal",
    "1b_lip_l_pathway",
    "2a_bilateral_internal",
    "2b_bilateral_distributed"
]

# Colors for modes
mode_colors = {
    "1a_lip_l_internal": "#1f77b4",
    "1b_lip_l_pathway": "#ff7f0e",
    "2a_bilateral_internal": "#2ca02c",
    "2b_bilateral_distributed": "#d62728"
}

# Mode labels for display
mode_labels = {
    "1a_lip_l_internal": "1a: LIP-L internal",
    "1b_lip_l_pathway": "1b: LIP-L pathway",
    "2a_bilateral_internal": "2a: BiLIP internal",
    "2b_bilateral_distributed": "2b: BiLIP distributed"
}

def get_batch_dir(batch_size):
    """Get the correct directory for a batch size."""
    job_id = job_configs[batch_size]
    
    if batch_size == 10:
        return base_dir / f"job_{job_id}"
    elif batch_size == 5:
        return base_dir / f"job_{job_id}"
    else:  # batch_size == 1
        return base_dir / f"job_{job_id}"

def load_csv_data(batch_size, mode_name):
    """Load and average data across all seeds for a given mode."""
    batch_dir = get_batch_dir(batch_size)
    
    if not batch_dir.exists():
        print(f"WARNING: {batch_dir} not found")
        return None
    
    seed_dirs = sorted([d for d in batch_dir.iterdir() 
                       if d.is_dir() and d.name.startswith('seed')])
    
    if not seed_dirs:
        print(f"  No seed directories found in {batch_dir}")
        return None
    
    all_steps = None
    all_bias = []
    all_sensitivity = []
    all_pse = []
    all_weight_combined = []  # Combined norm of all region norms
    
    for seed_dir in seed_dirs:
        mode_dir = seed_dir / mode_name
        if not mode_dir.exists():
            continue
        
        csv_files = list(mode_dir.glob("bias_sens_*.csv"))
        if not csv_files:
            continue
        
        try:
            df = pd.read_csv(csv_files[0])
            
            if all_steps is None:
                all_steps = df['step'].values
            
            # Load standard metrics
            all_bias.append(df['beta0_bias'].values)
            all_sensitivity.append(df['beta1_sensitivity'].values)
            all_pse.append(df['pse'].values)
            
            # Load individual region norms and compute combined norm
            # W = sqrt(lip_l² + lip_r² + W_lr² + W_rl² + W_pl² + W_pr²)
            region_cols = ['weight_norm_lip_l', 'weight_norm_lip_r', 
                          'weight_norm_W_lr', 'weight_norm_W_rl', 
                          'weight_norm_W_pl', 'weight_norm_W_pr']
            
            if all(col in df.columns for col in region_cols):
                # Extract region norms and compute combined norm for each step
                regions_array = df[region_cols].values  # (n_steps, 6)
                combined_norm = np.linalg.norm(regions_array, axis=1)  # L2 norm along column axis
                all_weight_combined.append(combined_norm)
                
        except Exception as e:
            print(f"  Error reading {csv_files[0]}: {e}")
            continue
    
    if not all_bias:
        print(f"  No data loaded for {mode_name} at batch_size={batch_size}")
        return None
    
    # Compute means and stds
    result = {
        'step': all_steps,
        'bias_mean': np.mean(all_bias, axis=0),
        'bias_std': np.std(all_bias, axis=0),
        'sensitivity_mean': np.mean(all_sensitivity, axis=0),
        'sensitivity_std': np.std(all_sensitivity, axis=0),
        'pse_mean': np.mean(all_pse, axis=0),
        'pse_std': np.std(all_pse, axis=0),
    }
    
    # Combined weight norm: W = ||[lip_l, lip_r, W_lr, W_rl, W_pl, W_pr]||
    if all_weight_combined:
        result['weight_norm_mean'] = np.mean(all_weight_combined, axis=0)
        result['weight_norm_std'] = np.std(all_weight_combined, axis=0)
    else:
        result['weight_norm_mean'] = np.full_like(all_steps, np.nan, dtype=float)
        result['weight_norm_std'] = np.zeros_like(all_steps, dtype=float)
    
    return result


print("="*80)
print("LOADING RECOVERY DATA WITH WEIGHT NORMS")
print("="*80)

# Load all data
data_by_batch = {}
for batch_size in [1, 5, 10]:
    print(f"\nBatch size = {batch_size} (job {job_configs[batch_size]})")
    data_by_batch[batch_size] = {}
    
    for mode in modes:
        print(f"  Loading {mode}...", end=" ")
        data = load_csv_data(batch_size, mode)
        if data is not None:
            data_by_batch[batch_size][mode] = data
            # Print weight norm info
            if not np.all(np.isnan(data['weight_norm_mean'])):
                w_min = np.nanmin(data['weight_norm_mean'])
                w_max = np.nanmax(data['weight_norm_mean'])
                w_change = w_max - w_min
                print(f"✓ ({len(data['step'])} steps, weight_norm: {w_min:.6f}→{w_max:.6f}, Δ={w_change:.6f})")
            else:
                print(f"✓ ({len(data['step'])} steps, NO weight norm data)")
        else:
            print("✗ (no data)")

# Create comprehensive 4×3 figure
print("\n" + "="*80)
print("CREATING 4×3 COMPREHENSIVE PLOT")
print("="*80)

fig, axes = plt.subplots(4, 3, figsize=(18, 16))
fig.suptitle('Complete Recovery Analysis with Weight Norm Tracking\n(Batch Sizes: 1, 5, 10 | Modes: 1a, 1b, 2a, 2b)', 
             fontsize=16, fontweight='bold', y=0.995)

# Define rows: (data_key, y_label, row_idx)
rows_config = [
    ('bias', 'Bias (β₀)', 0),
    ('sensitivity', 'Sensitivity (β₁)', 1),
    ('pse', 'PSE', 2),
    ('weight_norm', 'Bilateral Weight Norm', 3),
]

# Plot each cell
for row_name, y_label, row_idx in rows_config:
    for col_idx, batch_size in enumerate([1, 5, 10]):
        ax = axes[row_idx, col_idx]
        
        # Plot each mode
        has_data = False
        for mode in modes:
            if batch_size not in data_by_batch or mode not in data_by_batch[batch_size]:
                continue
            
            data = data_by_batch[batch_size][mode]
            steps = data['step']
            
            if row_name == 'bias':
                values = data['bias_mean']
                std = data['bias_std']
            elif row_name == 'sensitivity':
                values = data['sensitivity_mean']
                std = data['sensitivity_std']
            elif row_name == 'pse':
                values = data['pse_mean']
                std = data['pse_std']
            elif row_name == 'weight_norm':
                values = data['weight_norm_mean']
                std = data['weight_norm_std']
            
            # Skip if all NaN
            if np.all(np.isnan(values)):
                continue
            
            has_data = True
            color = mode_colors[mode]
            label = mode_labels[mode]
            
            ax.plot(steps, values, linewidth=2.5, label=label, marker='o', 
                   markersize=5, color=color)
            ax.fill_between(steps, values - std, values + std, alpha=0.15, color=color)
        
        # Formatting
        ax.set_xlabel('Training Step', fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Title for top row
        if row_idx == 0:
            ax.set_title(f'Batch Size = {batch_size}', fontweight='bold', fontsize=12)
        
        # Left label for leftmost column
        if col_idx == 0:
            ax.text(-0.25, 0.5, y_label, transform=ax.transAxes, 
                   fontsize=12, fontweight='bold', ha='right', va='center', rotation=90)
        
        # Legend on first plot
        if row_idx == 0 and col_idx == 0:
            ax.legend(loc='best', fontsize=9, framealpha=0.95)
        
        # For weight norm (row 3), always use tight scale to see differences clearly
        if row_name == 'weight_norm' and has_data:
            # Collect all weight norm values across ALL modes and batches for this row
            all_weight_norms = []
            for b_size in data_by_batch:
                for m, d in data_by_batch[b_size].items():
                    if not np.all(np.isnan(d['weight_norm_mean'])):
                        all_weight_norms.extend(d['weight_norm_mean'])
            
            if all_weight_norms:
                global_y_min = np.min(all_weight_norms)
                global_y_max = np.max(all_weight_norms)
                
                # Set tight scale with 5% padding on each side
                padding = (global_y_max - global_y_min) * 0.05
                ax.set_ylim([global_y_min - padding, global_y_max + padding])
                
                # Use fewer but readable tick marks
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
                
                # Format y-axis to show more decimal places if needed
                ax.ticklabel_format(style='plain', axis='y')

plt.tight_layout()

# Save figure
output_dir = Path("/scratch/jt4994/time_recovery/codes/recovery_baseline_v2_consolidated")
output_dir.mkdir(exist_ok=True)

fig_path = output_dir / "00_COMPREHENSIVE_all_metrics_4x3_with_weights.png"
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved comprehensive plot to:")
print(f"  {fig_path}")

plt.show()

# Print summary
print("\n" + "="*80)
print("PLOT SUMMARY")
print("="*80)
print("Rows:")
print("  1. Bias (β₀) - Offset of psychometric curve")
print("  2. Sensitivity (β₁) - Slope of psychometric curve (task learning)")
print("  3. PSE - Point of subjective equality")
print("  4. Bilateral Weight Norm - Sum of all LIP-related weight changes")
print("\nColumns: Batch sizes 1, 5, 10")
print("\nColors (Modes):")
for mode, color in mode_colors.items():
    print(f"  {mode_labels[mode]:30s} {color}")
print("\nKey observations:")
print("  • Row 4 (weight norm) shows which mode's parameters change most")
print("  • Mode 1a: only lip_l updates → small norm change")
print("  • Mode 1b: only W_pl updates → very small norm change")
print("  • Mode 2a: lip_l + lip_r update → moderate norm change")
print("  • Mode 2b: all bilateral params → largest norm change")
print("="*80)

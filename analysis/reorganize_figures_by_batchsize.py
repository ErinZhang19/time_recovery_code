#!/usr/bin/env python3
"""
Reorganize recovery baseline v2 figures by batch size.
Creates new visualizations organized as:
- One master figure per metric (bias, sensitivity, pse)
- Three subset figures per metric for each batch size
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set up paths
consolidated_dir = Path("/scratch/jt4994/time_recovery/codes/recovery_baseline_v2_consolidated")
figures_dir = consolidated_dir / "figures_by_batchsize"
figures_dir.mkdir(exist_ok=True)

# Load data
bias_all = pd.read_csv(consolidated_dir / "bias_all_inactivations_all_batchsizes.csv")
sensitivity_all = pd.read_csv(consolidated_dir / "sensitivity_all_inactivations_all_batchsizes.csv")
pse_all = pd.read_csv(consolidated_dir / "pse_all_inactivations_all_batchsizes.csv")

# Style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 10

print("=" * 80)
print("REORGANIZING FIGURES BY BATCH SIZE")
print("=" * 80)

# ============================================================================
# BIAS FIGURES
# ============================================================================
print("\nGenerating BIAS figures...")

# Master bias figure (all batch sizes)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('BIAS Recovery Across Batch Sizes and Inactivation Types', fontsize=14, fontweight='bold')

for idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[idx]
    batch_data = bias_all[bias_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['bias'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.2)
    
    ax.set_title(f'Batch Size = {batch_size}', fontweight='bold')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Bias (β0)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = figures_dir / "01_BIAS_all_batchsizes_combined.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved: {fig_path.name}")
plt.close()

# Individual batch size figures for bias
for batch_size in [10, 5, 1]:
    fig, ax = plt.subplots(figsize=(12, 6))
    batch_data = bias_all[bias_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['bias'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2.5, label=inact_type, marker='o')
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'BIAS Recovery - Batch Size = {batch_size}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('Bias (β0)', fontsize=11)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = figures_dir / f"02_BIAS_batch{batch_size}_individual.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {fig_path.name}")
    plt.close()

# ============================================================================
# SENSITIVITY FIGURES
# ============================================================================
print("\nGenerating SENSITIVITY figures...")

# Master sensitivity figure (all batch sizes)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('SENSITIVITY (β1) Across Batch Sizes and Inactivation Types', fontsize=14, fontweight='bold')

for idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[idx]
    batch_data = sensitivity_all[sensitivity_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['sensitivity'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.2)
    
    ax.set_title(f'Batch Size = {batch_size}', fontweight='bold')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Sensitivity (β1)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = figures_dir / "03_SENSITIVITY_all_batchsizes_combined.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved: {fig_path.name}")
plt.close()

# Individual batch size figures for sensitivity
for batch_size in [10, 5, 1]:
    fig, ax = plt.subplots(figsize=(12, 6))
    batch_data = sensitivity_all[sensitivity_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['sensitivity'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2.5, label=inact_type, marker='s')
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'SENSITIVITY (β1) - Batch Size = {batch_size}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('Sensitivity (β1)', fontsize=11)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = figures_dir / f"04_SENSITIVITY_batch{batch_size}_individual.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {fig_path.name}")
    plt.close()

# ============================================================================
# PSE FIGURES
# ============================================================================
print("\nGenerating PSE figures...")

# Master PSE figure (all batch sizes)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('PSE Across Batch Sizes and Inactivation Types', fontsize=14, fontweight='bold')

for idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[idx]
    batch_data = pse_all[pse_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['pse'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.2)
    
    ax.set_title(f'Batch Size = {batch_size}', fontweight='bold')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('PSE (β0)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = figures_dir / "05_PSE_all_batchsizes_combined.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved: {fig_path.name}")
plt.close()

# Individual batch size figures for PSE
for batch_size in [10, 5, 1]:
    fig, ax = plt.subplots(figsize=(12, 6))
    batch_data = pse_all[pse_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['pse'].agg(['mean', 'std'])
        
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2.5, label=inact_type, marker='^')
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'PSE - Batch Size = {batch_size}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('PSE', fontsize=11)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = figures_dir / f"06_PSE_batch{batch_size}_individual.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {fig_path.name}")
    plt.close()

# ============================================================================
# BONUS: All metrics in one comparison figure (3x3 grid)
# ============================================================================
print("\nGenerating comprehensive 3x3 comparison...")

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle('Complete Recovery Baseline V2 Analysis - All Metrics & Batch Sizes', 
             fontsize=16, fontweight='bold')

# Row 0: BIAS
for col_idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[0, col_idx]
    batch_data = bias_all[bias_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['bias'].agg(['mean', 'std'])
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'BIAS - Batch {batch_size}', fontweight='bold')
    ax.set_ylabel('Bias (β0)')
    ax.grid(True, alpha=0.3)
    if col_idx == 1:
        ax.legend(fontsize=8)

# Row 1: SENSITIVITY
for col_idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[1, col_idx]
    batch_data = sensitivity_all[sensitivity_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['sensitivity'].agg(['mean', 'std'])
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'SENSITIVITY - Batch {batch_size}', fontweight='bold')
    ax.set_ylabel('Sensitivity (β1)')
    ax.grid(True, alpha=0.3)

# Row 2: PSE
for col_idx, batch_size in enumerate([1, 5, 10]):
    ax = axes[2, col_idx]
    batch_data = pse_all[pse_all['batch_size'] == batch_size]
    
    for inact_type in sorted(batch_data['inactivation_type'].unique()):
        inact_data = batch_data[batch_data['inactivation_type'] == inact_type]
        step_stats = inact_data.groupby('step')['pse'].agg(['mean', 'std'])
        ax.plot(step_stats.index, step_stats['mean'], linewidth=2, label=inact_type)
        ax.fill_between(step_stats.index,
                       step_stats['mean'] - step_stats['std'],
                       step_stats['mean'] + step_stats['std'],
                       alpha=0.15)
    
    ax.set_title(f'PSE - Batch {batch_size}', fontweight='bold')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('PSE')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = figures_dir / "00_COMPREHENSIVE_all_metrics_3x3.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  ✓ Saved: {fig_path.name}")
plt.close()

print("\n" + "=" * 80)
print("FIGURE REORGANIZATION COMPLETE!")
print("=" * 80)
print(f"\nAll figures saved to: {figures_dir}")
print("\nFigure Organization:")
print("  00_COMPREHENSIVE_all_metrics_3x3.png      - Master overview (BEST FOR PRESENTATIONS)")
print("  01_BIAS_all_batchsizes_combined.png       - All bias batch comparison")
print("  02_BIAS_batch10_individual.png            - Bias: batch size 10 only")
print("  02_BIAS_batch5_individual.png             - Bias: batch size 5 only")
print("  02_BIAS_batch1_individual.png             - Bias: batch size 1 only")
print("  03_SENSITIVITY_all_batchsizes_combined.png - All sensitivity batch comparison")
print("  04_SENSITIVITY_batch10_individual.png     - Sensitivity: batch size 10 only")
print("  04_SENSITIVITY_batch5_individual.png      - Sensitivity: batch size 5 only")
print("  04_SENSITIVITY_batch1_individual.png      - Sensitivity: batch size 1 only")
print("  05_PSE_all_batchsizes_combined.png        - All PSE batch comparison")
print("  06_PSE_batch10_individual.png             - PSE: batch size 10 only")
print("  06_PSE_batch5_individual.png              - PSE: batch size 5 only")
print("  06_PSE_batch1_individual.png              - PSE: batch size 1 only")
print("\n" + "=" * 80)

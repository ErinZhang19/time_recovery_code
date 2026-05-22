#!/usr/bin/env python3
"""
Consolidate recovery baseline v2 results across different batch sizes.
Combines bias, sensitivity, and pse data from batch sizes 10, 5, and 1.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
from collections import defaultdict

# Set up paths
base_dir = Path("/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2")
output_dir = Path("/scratch/jt4994/time_recovery/codes/recovery_baseline_v2_consolidated")
output_dir.mkdir(exist_ok=True)

# Define batch sizes and their directories
batch_configs = {
    10: base_dir / "batch_size = 10" / "job_4004319",
    5: base_dir / "job_4180909_batch_size = 5",
    1: base_dir / "job_4180993_batch_size = 1"
}

# Inactivation types to process
inactivation_types = [
    "1a_lip_l_internal",
    "1b_lip_l_pathway",
    "2a_bilateral_internal",
    "2b_bilateral_distributed"
]

def load_csv_files():
    """Load all bias_sens CSV files grouped by metric and inactivation type."""
    data = {
        'bias': {},
        'sensitivity': {},
        'pse': {}
    }
    
    for batch_size, batch_dir in batch_configs.items():
        print(f"\nProcessing batch_size={batch_size} from {batch_dir}")
        
        if not batch_dir.exists():
            print(f"  WARNING: Directory not found: {batch_dir}")
            continue
        
        # Find all seed directories
        seed_dirs = sorted([d for d in batch_dir.iterdir() if d.is_dir() and d.name.startswith('seed')])
        print(f"  Found {len(seed_dirs)} seed directories")
        
        for seed_dir in seed_dirs:
            seed_name = seed_dir.name
            
            for inact_type in inactivation_types:
                inact_dir = seed_dir / inact_type
                if not inact_dir.exists():
                    continue
                
                # Find the CSV file
                csv_files = list(inact_dir.glob("bias_sens_*.csv"))
                if not csv_files:
                    continue
                
                csv_file = csv_files[0]
                
                try:
                    df = pd.read_csv(csv_file)
                    
                    # Initialize nested dicts if needed
                    if inact_type not in data['bias']:
                        data['bias'][inact_type] = {}
                        data['sensitivity'][inact_type] = {}
                        data['pse'][inact_type] = {}
                    
                    if batch_size not in data['bias'][inact_type]:
                        data['bias'][inact_type][batch_size] = []
                        data['sensitivity'][inact_type][batch_size] = []
                        data['pse'][inact_type][batch_size] = []
                    
                    # Extract metrics using correct column names
                    # Columns: step, beta0_bias, beta1_sensitivity, pse, n_trials
                    if 'beta0_bias' in df.columns:
                        data['bias'][inact_type][batch_size].append({
                            'seed': seed_name,
                            'step': df['step'].values,
                            'values': df['beta0_bias'].values
                        })
                    
                    if 'beta1_sensitivity' in df.columns:
                        data['sensitivity'][inact_type][batch_size].append({
                            'seed': seed_name,
                            'step': df['step'].values,
                            'values': df['beta1_sensitivity'].values
                        })
                    
                    if 'pse' in df.columns:
                        data['pse'][inact_type][batch_size].append({
                            'seed': seed_name,
                            'step': df['step'].values,
                            'values': df['pse'].values
                        })
                    
                    print(f"    Loaded {seed_name}/{inact_type}")
                except Exception as e:
                    print(f"    ERROR loading {csv_file}: {e}")
    
    return data

def consolidate_metrics(data, metric_name):
    """Consolidate all data for a given metric across batch sizes."""
    consolidated = {}
    
    for inact_type in inactivation_types:
        if inact_type not in data[metric_name]:
            continue
        
        batch_data = data[metric_name][inact_type]
        
        # Create a combined DataFrame
        all_dfs = []
        
        for batch_size in sorted(batch_data.keys()):
            seed_list = batch_data[batch_size]
            
            # Convert each seed's values to a DataFrame
            for seed_info in seed_list:
                seed_name = seed_info['seed']
                values = seed_info['values']
                steps = seed_info['step']
                
                df_seed = pd.DataFrame({
                    'inactivation_type': inact_type,
                    'batch_size': batch_size,
                    'seed': seed_name,
                    'step': steps,
                    metric_name: values
                })
                all_dfs.append(df_seed)
        
        if all_dfs:
            consolidated[inact_type] = pd.concat(all_dfs, ignore_index=True)
    
    return consolidated

def save_consolidated_files(data):
    """Save consolidated data to CSV files."""
    print("\n" + "="*70)
    print("SAVING CONSOLIDATED DATA")
    print("="*70)
    
    metrics = ['bias', 'sensitivity', 'pse']
    
    for metric in metrics:
        consolidated = consolidate_metrics(data, metric)
        
        # Save individual files per inactivation type
        for inact_type, df in consolidated.items():
            filename = output_dir / f"{metric}_{inact_type}_all_batchsizes.csv"
            df.to_csv(filename, index=False)
            print(f"Saved: {filename}")
        
        # Create a combined file with all inactivation types
        all_data = []
        for inact_type, df in consolidated.items():
            all_data.append(df)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            filename = output_dir / f"{metric}_all_inactivations_all_batchsizes.csv"
            combined_df.to_csv(filename, index=False)
            print(f"Saved: {filename}")

def summarize_patterns(data):
    """Summarize the overall patterns across batch sizes."""
    print("\n" + "="*70)
    print("OVERALL PATTERN SUMMARY")
    print("="*70)
    
    summary_report = []
    
    metrics = ['bias', 'sensitivity', 'pse']
    
    for metric in metrics:
        print(f"\n{metric.upper()}")
        print("-" * 70)
        
        consolidated = consolidate_metrics(data, metric)
        
        for inact_type, df in sorted(consolidated.items()):
            print(f"\n  {inact_type}")
            
            for batch_size in sorted(df['batch_size'].unique()):
                batch_data = df[df['batch_size'] == batch_size][metric]
                
                mean_val = batch_data.mean()
                std_val = batch_data.std()
                min_val = batch_data.min()
                max_val = batch_data.max()
                
                summary_report.append({
                    'metric': metric,
                    'inactivation_type': inact_type,
                    'batch_size': batch_size,
                    'mean': mean_val,
                    'std': std_val,
                    'min': min_val,
                    'max': max_val
                })
                
                print(f"    batch_size={batch_size:2d}: mean={mean_val:.4f}±{std_val:.4f} "
                      f"(min={min_val:.4f}, max={max_val:.4f})")
    
    # Save summary report
    summary_df = pd.DataFrame(summary_report)
    summary_file = output_dir / "summary_statistics.csv"
    summary_df.to_csv(summary_file, index=False)
    print(f"\n\nDetailed summary saved to: {summary_file}")
    
    return summary_df

def create_visualizations(data):
    """Create visualization comparing batch sizes."""
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    
    metrics = ['bias', 'sensitivity', 'pse']
    
    for metric in metrics:
        consolidated = consolidate_metrics(data, metric)
        
        # Create a figure for each metric with subplots for each inactivation type
        n_inact = len(consolidated)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, (inact_type, df) in enumerate(sorted(consolidated.items())):
            ax = axes[idx]
            
            for batch_size in sorted(df['batch_size'].unique()):
                batch_data = df[df['batch_size'] == batch_size]
                
                # Calculate mean and std per step
                step_stats = batch_data.groupby('step')[metric].agg(['mean', 'std'])
                
                ax.plot(step_stats.index, step_stats['mean'], 
                       label=f'batch={batch_size}', linewidth=2)
                ax.fill_between(step_stats.index,
                               step_stats['mean'] - step_stats['std'],
                               step_stats['mean'] + step_stats['std'],
                               alpha=0.2)
            
            ax.set_title(inact_type, fontsize=12, fontweight='bold')
            ax.set_xlabel('Training Step')
            ax.set_ylabel(metric.capitalize())
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = output_dir / f"{metric}_comparison_batchsizes.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {fig_path}")
        plt.close()

if __name__ == "__main__":
    print("=" * 70)
    print("CONSOLIDATING RECOVERY BASELINE V2 RESULTS")
    print("=" * 70)
    
    # Load all data
    data = load_csv_files()
    
    # Save consolidated files
    save_consolidated_files(data)
    
    # Summarize patterns
    summary_df = summarize_patterns(data)
    
    # Create visualizations
    create_visualizations(data)
    
    print("\n" + "=" * 70)
    print("CONSOLIDATION COMPLETE!")
    print(f"All outputs saved to: {output_dir}")
    print("=" * 70)

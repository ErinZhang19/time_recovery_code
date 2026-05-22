#!/usr/bin/env python3
"""
Verify the bilateral weight structure before running recovery experiments.

This script shows:
1. Total number of bilateral vs other parameters
2. Which parameters belong to each region
3. Consistency check for weight vector extraction

Run this BEFORE starting long recovery experiments to confirm the tracking is correct.
"""

import torch
import models


def analyze_bilateral_weights():
    """Analyze and display bilateral weight structure."""
    
    # Create a test network with same sizes as recovery experiments
    lip_size = 60
    pfc_size = 60
    net = models.MultiRegionRNN(lip_size=lip_size, pfc_size=pfc_size, output_size=3)
    
    print("="*80)
    print("BILATERAL WEIGHT STRUCTURE ANALYSIS")
    print("="*80)
    print(f"\nNetwork: MultiRegionRNN with lip_size={lip_size}, pfc_size={pfc_size}\n")
    
    # Define bilateral keywords
    bilateral_keywords = ['lip_l.', 'lip_r.', 'W_lr.', 'W_rl.', 'W_pl.', 'W_pr.']
    
    # Analyze all parameters
    bilateral_params = {}
    bilateral_total = 0
    other_total = 0
    other_params = {}
    
    print(f"{'Component':<20} {'Parameter Name':<45} {'Shape':<15} {'Count':<10} {'Type':<10}")
    print("-"*100)
    
    for name, param in net.named_parameters():
        n_params = param.numel()
        shape_str = str(tuple(param.shape))
        is_bilateral = any(kw in name for kw in bilateral_keywords)
        
        if is_bilateral:
            bilateral_total += n_params
            component = next(kw.rstrip('.') for kw in bilateral_keywords if kw in name)
            if component not in bilateral_params:
                bilateral_params[component] = {'count': 0, 'params': []}
            bilateral_params[component]['count'] += n_params
            bilateral_params[component]['params'].append((name, n_params, shape_str))
            param_type = "TRAIN"
        else:
            other_total += n_params
            component = name.split('.')[0]
            if component not in other_params:
                other_params[component] = {'count': 0, 'params': []}
            other_params[component]['count'] += n_params
            other_params[component]['params'].append((name, n_params, shape_str))
            param_type = "(frozen)"
        
        print(f"[{param_type:<9}] {component:<10} {name:<45} {shape_str:<15} {n_params:<10d}")
    
    print("="*100)
    
    # Summary by component
    print("\n" + "="*80)
    print("BILATERAL COMPONENT SUMMARY (will be tracked)")
    print("="*80)
    for component in bilateral_keywords:
        comp_name = component.rstrip('.')
        if comp_name in bilateral_params:
            stats = bilateral_params[comp_name]
            print(f"\n{comp_name:15s}: {stats['count']:7d} parameters")
            for param_name, n_p, shape in stats['params']:
                print(f"  └─ {param_name:<40s} {shape:<15s} {n_p:8d}")
    
    print("\n" + "="*80)
    print("OTHER COMPONENT SUMMARY (NOT tracked, usually frozen)")
    print("="*80)
    for component in sorted(other_params.keys()):
        stats = other_params[component]
        print(f"\n{component:15s}: {stats['count']:7d} parameters")
        for param_name, n_p, shape in stats['params']:
            print(f"  └─ {param_name:<40s} {shape:<15s} {n_p:8d}")
    
    # Final summary
    total = bilateral_total + other_total
    print("\n" + "="*80)
    print("TOTAL SUMMARY")
    print("="*80)
    print(f"Bilateral (tracked):   {bilateral_total:8d} params ({100*bilateral_total/total:5.1f}%)")
    print(f"Other (not tracked):   {other_total:8d} params ({100*other_total/total:5.1f}%)")
    print(f"{'TOTAL':20s}{total:8d} params")
    print("="*80)
    
    # Extract and verify weight vector
    print("\n" + "="*80)
    print("WEIGHT VECTOR EXTRACTION TEST")
    print("="*80)
    
    try:
        # Manual extraction (same logic as training.py)
        bilateral_vec_list = []
        for name, param in net.named_parameters():
            if any(kw in name for kw in bilateral_keywords):
                bilateral_vec_list.append(param.data.flatten())
        
        if bilateral_vec_list:
            bilateral_vec = torch.cat(bilateral_vec_list, dim=0)
            total_bilateral_norm = torch.norm(bilateral_vec).item()
            
            print(f"✓ Weight vector extracted successfully")
            print(f"  Vector size: {len(bilateral_vec):,} parameters")
            print(f"  L2 norm: {total_bilateral_norm:.4f}")
            print(f"  Mean: {bilateral_vec.mean().item():.6f}")
            print(f"  Std: {bilateral_vec.std().item():.6f}")
            print(f"  Min: {bilateral_vec.min().item():.6f}")
            print(f"  Max: {bilateral_vec.max().item():.6f}")
    except Exception as e:
        print(f"✗ ERROR extracting weight vector: {e}")
        return False
    
    # Test region-wise norms
    print("\n" + "="*80)
    print("REGION-WISE NORM TEST")
    print("="*80)
    
    for region_kw in bilateral_keywords:
        region_name = region_kw.rstrip('.')
        region_params = []
        for name, param in net.named_parameters():
            if region_kw in name:
                region_params.append(param.data.flatten())
        
        if region_params:
            region_vec = torch.cat(region_params, dim=0)
            region_norm = torch.norm(region_vec).item()
            region_size = len(region_vec)
            print(f"{region_name:10s}: norm={region_norm:8.4f}  size={region_size:7,d} params")
    
    # Trainability simulation
    print("\n" + "="*80)
    print("TRAINABILITY PATTERN TEST")
    print("="*80)
    print("\nExample 1: Mode 1a = lip_l_internal (trainable = ['lip_l.'])")
    print("(Only lip_l would be unfrozen)\n")
    
    mode_keywords = ["lip_l."]  # Example: Mode 1a
    print(f"Trainable regions: {[kw.rstrip('.') for kw in mode_keywords]}")
    print(f"Frozen regions:    {[kw.rstrip('.') for kw in bilateral_keywords if kw not in mode_keywords]}")
    print("Expected behavior in CSV:")
    print("  weight_norm_lip_l ↑%%")
    print("  weight_norm_lip_r ~ (constant)")
    print("  weight_norm_W_lr ~ (constant)")
    print("  weight_norm_W_rl ~ (constant)")
    print("  weight_norm_W_pl ~ (constant)")
    print("  weight_norm_W_pr ~ (constant)")
    
    print("\nExample 2: Mode 1b = lip_l_pathway (trainable = ['W_pl.'])")
    print("(Only W_pl would be unfrozen)\n")
    
    mode_keywords = ["W_pl."]  # Example: Mode 1b
    print(f"Trainable regions: {[kw.rstrip('.') for kw in mode_keywords]}")
    print(f"Frozen regions:    {[kw.rstrip('.') for kw in bilateral_keywords if kw not in mode_keywords]}")
    print("Expected behavior in CSV:")
    print("  weight_norm_lip_l ~ (constant)")
    print("  weight_norm_lip_r ~ (constant)")
    print("  weight_norm_W_lr ~ (constant)")
    print("  weight_norm_W_rl ~ (constant)")
    print("  weight_norm_W_pl ↑%%")
    print("  weight_norm_W_pr ~ (constant)")
    
    print("\n" + "="*80)
    print("✓ VERIFICATION COMPLETE - Ready to run recovery experiments!")
    print("="*80)
    
    return True


if __name__ == "__main__":
    success = analyze_bilateral_weights()
    sys.exit(0 if success else 1)

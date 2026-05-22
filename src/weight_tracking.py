"""
Weight tracking utilities for recovery analysis.

Only tracks bilateral LIP-related weights:
- lip_l.* : LIP-left recurrent network
- lip_r.* : LIP-right recurrent network  
- W_lr.*  : LIP-left ← LIP-right connection
- W_rl.*  : LIP-right ← LIP-left connection
- W_pl.*  : PFC → LIP-left connection
- W_pr.*  : PFC → LIP-right connection

These are the main learnable pathways. This excludes:
- W_lp, W_rp (LIP → PFC, not in bilateral scenario)
- pfc.* (PFC internal, not in bilateral scenario)
- fc_out (output decoder, not core computation)
"""

import torch
import numpy as np


# Keywords for bilateral LIP-related parameters
BILATERAL_KEYWORDS = ['lip_l.', 'lip_r.', 'W_lr.', 'W_rl.', 'W_pl.', 'W_pr.']


def get_bilateral_param_names(net):
    """Get all parameter names matching bilateral keywords."""
    matching_names = []
    for name, param in net.named_parameters():
        if any(kw in name for kw in BILATERAL_KEYWORDS):
            matching_names.append(name)
    return matching_names


def get_bilateral_weight_vector(net):
    """
    Extract all bilateral-related parameters as a single flattened vector.
    
    Returns:
        flat_vector: torch.Tensor of shape (total_params,)
        param_names: list of parameter names in order
        param_shapes: list of parameter shapes (for reconstruction if needed)
    """
    vectors = []
    names = []
    shapes = []
    
    for name, param in net.named_parameters():
        if any(kw in name for kw in BILATERAL_KEYWORDS):
            vectors.append(param.data.flatten())
            names.append(name)
            shapes.append(param.shape)
    
    if not vectors:
        raise ValueError(f"No parameters found matching keywords: {BILATERAL_KEYWORDS}")
    
    flat_vector = torch.cat(vectors, dim=0)
    return flat_vector, names, shapes


def get_weight_stats(net):
    """
    Compute statistics for bilateral-related weights.
    
    Returns:
        dict with keys: 'norm', 'mean', 'std', 'n_params'
    """
    flat_vec, names, shapes = get_bilateral_weight_vector(net)
    
    stats = {
        'norm': float(torch.norm(flat_vec).item()),
        'mean': float(flat_vec.mean().item()),
        'std': float(flat_vec.std().item()),
        'n_params': len(flat_vec),
    }
    return stats


def get_weight_norms_by_region(net):
    """
    Get L2 norms broken down by region (lip_l, lip_r, W_lr, W_rl, W_pl, W_pr).
    
    Returns:
        dict mapping region name -> norm value
    """
    region_norms = {}
    
    for region in BILATERAL_KEYWORDS:
        region_vectors = []
        for name, param in net.named_parameters():
            if region in name:
                region_vectors.append(param.data.flatten())
        
        if region_vectors:
            region_vec = torch.cat(region_vectors, dim=0)
            region_norms[region.rstrip('.')] = float(torch.norm(region_vec).item())
    
    return region_norms


def print_parameter_breakdown(net):
    """
    Print a detailed breakdown of all parameters, highlighting bilateral ones.
    """
    print("\n" + "="*80)
    print("PARAMETER BREAKDOWN")
    print("="*80)
    
    bilateral_total = 0
    other_total = 0
    
    for name, param in net.named_parameters():
        n_params = param.numel()
        is_bilateral = any(kw in name for kw in BILATERAL_KEYWORDS)
        
        marker = "✓ BILATERAL" if is_bilateral else "  (excluded)"
        print(f"{marker:20s} {name:40s} {n_params:8d} params")
        
        if is_bilateral:
            bilateral_total += n_params
        else:
            other_total += n_params
    
    total = bilateral_total + other_total
    print("="*80)
    print(f"{'BILATERAL':20s} {bilateral_total:8d} params ({100*bilateral_total/total:.1f}%)")
    print(f"{'OTHER (excluded)':20s} {other_total:8d} params ({100*other_total/total:.1f}%)")
    print(f"{'TOTAL':20s} {total:8d} params")
    print("="*80 + "\n")
    
    return bilateral_total, other_total


def verify_weight_vector_consistency(net, verbose=False):
    """
    Verify that weight vector extraction is consistent across calls.
    
    Returns:
        True if consistent, False otherwise
    """
    vec1, names1, shapes1 = get_bilateral_weight_vector(net)
    vec2, names2, shapes2 = get_bilateral_weight_vector(net)
    
    consistent = (
        len(vec1) == len(vec2) and 
        names1 == names2 and 
        shapes1 == shapes2 and
        torch.allclose(vec1, vec2)
    )
    
    if verbose or not consistent:
        print(f"Weight vector size: {len(vec1)}")
        print(f"Consistency check: {'PASS' if consistent else 'FAIL'}")
        print(f"Parameters included: {len(names1)}")
        if verbose:
            for name, shape in zip(names1, shapes1):
                print(f"  {name:40s} {shape}")
    
    return consistent


if __name__ == "__main__":
    """
    Quick test to show parameter structure.
    """
    import models
    import config
    
    # Create a test network
    net = models.MultiRegionRNN(lip_size=60, pfc_size=60, output_size=3)
    
    # Show breakdown
    print_parameter_breakdown(net)
    
    # Get weight vector
    vec, names, shapes = get_bilateral_weight_vector(net)
    print(f"\nTotal bilateral weight vector size: {len(vec):,} parameters")
    
    # Get stats
    stats = get_weight_stats(net)
    print(f"\nWeight statistics:")
    print(f"  L2 norm: {stats['norm']:.4f}")
    print(f"  Mean:    {stats['mean']:.6f}")
    print(f"  Std:     {stats['std']:.6f}")
    
    # Get region norms
    region_norms = get_weight_norms_by_region(net)
    print(f"\nRegion-wise norms:")
    for region, norm in region_norms.items():
        print(f"  {region:15s}: {norm:.4f}")
    
    # Verify consistency
    verify_weight_vector_consistency(net, verbose=True)

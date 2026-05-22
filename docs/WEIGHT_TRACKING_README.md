# Weight Norm Tracking for Recovery Experiments

## Overview

The recovery training code now tracks **bilateral LIP-related weight norms** during training. These norms are logged to CSV files alongside psychometric metrics (bias, sensitivity, PSE).

This allows you to see how different weight components evolve across different training modes and batch sizes.

## Your 4 Recovery Modes

| Mode | Function Name | Trainable | Frozen | CSV File Pattern |
|------|---------------|-----------|--------|------------------|
| **1a** | `retrain_lesion_lip_l_internal` | `lip_l.*` | All others | `bias_sens_lip_l_internal_inact*` |
| **1b** | `retrain_lesion_lip_l_pathway` | `W_pl.*` | All others | `bias_sens_lip_l_pathway_inact*` |
| **2a** | `retrain_lesion_bilateral_lip_internal` | `lip_l.*, lip_r.*` | `W_*` connections | `bias_sens_bilip_internal_inact*` |
| **2b** | `retrain_lesion_bilateral_lip_distributed` | `lip_l.*, lip_r.*, W_*` | None | `bias_sens_bilip_distributed_2b_inact*` |

## Parameters Being Tracked

**All bilateral-related parameters (ONLY):**
- `lip_l.*` - LIP-left recurrent network (input2h, h2h weights and biases)
- `lip_r.*` - LIP-right recurrent network (input2h, h2h weights and biases)
- `W_lr.*` - LIP-left ← LIP-right connection (weight, bias)
- `W_rl.*` - LIP-right ← LIP-left connection (weight, bias)
- `W_pl.*` - PFC → LIP-left connection (weight, bias)
- `W_pr.*` - PFC → LIP-right connection (weight, bias)

**Parameters NOT tracked:**
- `W_lp.*`, `W_rp.*` (LIP → PFC connections)
- `pfc.*` (PFC internal parameters)
- `fc_out*` (output decoders)

## Why Bilateral Only?

The bilateral parameters form the **largest coherent weight group** in your recovery scenarios:
- ~26K-30K parameters (depending on hidden sizes)
- By tracking only these, weight norm changes are **clearly visible** (not swamped by frozen PFC/output layers)
- **Fair comparison across modes**: Each mode trains a subset of these bilateral parameters, while others are frozen
- This lets you see which bi-neural components respond fastest/slowest to lesion recovery

## CSV Output Fields

Each recovery CSV now contains:

```
step, beta0_bias, beta1_sensitivity, pse, n_trials, 
weight_norm_bilateral,     # L2 norm of all bilateral params
weight_norm_lip_l,         # Norm of lip_l.* only
weight_norm_lip_r,         # Norm of lip_r.* only
weight_norm_W_lr,          # Norm of W_lr.* only
weight_norm_W_rl,          # Norm of W_rl.* only
weight_norm_W_pl,          # Norm of W_pl.* only
weight_norm_W_pr           # Norm of W_pr.* only
```

## Trainability by Mode

### Mode 1: lip_l internal (`retrain_lesion_lip_l_internal`)
- **Trainable**: `lip_l.*` ONLY
- **Frozen**: `lip_r.*, W_lr.*, W_rl.*, W_pl.*, W_pr.*`

```
weight_norm_bilateral ↑    (only lip_l is trainable)
weight_norm_lip_l ↑↑↑      (main trained component)
weight_norm_lip_r ~ (constant—frozen)
weight_norm_W_lr ~ (constant—frozen)
weight_norm_W_rl ~ (constant—frozen)
weight_norm_W_pl ~ (constant—frozen)
weight_norm_W_pr ~ (constant—frozen)
```

### Mode 2: lip_l pathway (`retrain_lesion_lip_l_pathway`)
- **Trainable**: `W_pl.*` ONLY
- **Frozen**: `lip_l.*, lip_r.*, W_lr.*, W_rl.*, W_pr.*`

```
weight_norm_bilateral ↑    (only W_pl is trainable)
weight_norm_lip_l ~ (constant—frozen)
weight_norm_lip_r ~ (constant—frozen)
weight_norm_W_lr ~ (constant—frozen)
weight_norm_W_rl ~ (constant—frozen)
weight_norm_W_pl ↑↑↑      (only component being trained)
weight_norm_W_pr ~ (constant—frozen)
```

### Mode 3: bilateral internal (`retrain_lesion_bilateral_lip_internal`)
- **Trainable**: `lip_l.*, lip_r.*`
- **Frozen**: `W_lr.*, W_rl.*, W_pl.*, W_pr.*`

```
weight_norm_bilateral ↑↑   (lip_l and lip_r trainable)
weight_norm_lip_l ↑↑↑      (trainable)
weight_norm_lip_r ↑↑↑      (trainable)
weight_norm_W_lr ~ (constant—frozen)
weight_norm_W_rl ~ (constant—frozen)
weight_norm_W_pl ~ (constant—frozen)
weight_norm_W_pr ~ (constant—frozen)
```

### Mode 4: bilateral distributed (`retrain_lesion_bilateral_lip_distributed`)
- **Trainable**: `lip_l.*, lip_r.*, W_lr.*, W_rl.*, W_pl.*, W_pr.*` (all bilateral!)
- **Frozen**: None

```
weight_norm_bilateral ↑↑↑↑ (fastest growth—all trainable)
weight_norm_lip_l ↑↑↑
weight_norm_lip_r ↑↑↑
weight_norm_W_lr ↑↑↑
weight_norm_W_rl ↑↑↑
weight_norm_W_pl ↑↑↑
weight_norm_W_pr ↑↑↑
```

## Usage in Plotting

When creating your comprehensive plot (with one row per metric), you can now add another row:
```python
def plot_weight_norm_row(ax, batch_results):
    """
    batch_results: dict of {mode: dataframe}
    Each dataframe has columns: step, weight_norm_bilateral, weight_norm_lip_l, weight_norm_W_pl, ...
    """
    # Mode names: "1a_lip_l_internal", "1b_lip_l_pathway", "2a_bilateral_internal", "2b_bilateral_distributed"
    for mode, df in batch_results.items():
        ax.plot(df['step'], df['weight_norm_bilateral'], label=mode, marker='o')
    ax.set_ylabel('Bilateral Weight Norm')
    ax.set_xlabel('Epoch / Recovery Step')
    ax.legend()
```

Then create a figure with subplots:
- Row 1: Bias vs Epoch
- Row 2: Sensitivity vs Epoch  
- Row 3: PSE vs Epoch
- **Row 4: Bilateral Weight Norm vs Epoch** (NEW!)
- Columns: One per batch size (1, 5, 10)

This enables comparison of:
1. **Task recovery** (rows 1-3): How fast does behavior recover?
2. **Weight dynamics** (row 4): How fast do weights change?
3. **Batch size effects** (columns): Does batch size affect convergence speed?
4. **Training constraints** (each mode has different trainable params):
   - Mode 1a: Only LIP-left updates
   - Mode 1b: Only PFC→LIP connection updates  
   - Mode 2a: Both LIP regions update
   - Mode 2b: All bilateral components update

## Notes

- Weight norms are **L2 norms** of flattened parameter vectors
- Frozen parameters maintain constant norm (by definition)
- If a mode has some bilateral params frozen, their norm will stay ~constant
- This creates a **visual signature** per mode in the weight norm plot

## To Re-run Recovery with Weight Tracking

All `retrain_lesion_*` functions now automatically log weight norms. Just run your existing scripts:

```bash
python main-multi.py  # Will track all bilateral weight norms now
```

The CSV files will automatically include the new `weight_norm_*` columns.

from dataclasses import dataclass
import torch

@dataclass
class PerturbSpec:
    region: str                 # "pfc", "lip_l", or "lip_r"
    unit_idx: torch.Tensor      # 1D LongTensor of unit indices to perturb
    t_on: int                   # inclusive timestep
    t_off: int                  # exclusive timestep
    mode: str = "zero"          # "zero" | "scale" | "noise"
    gain: float = 0.2           # used when mode == "scale"
    sigma: float = 0.05          # used when mode == "noise"

def _apply_perturb(h, t, specs, region):
    """
    Clamp a subset of units for `region` at time t by masking activations.
    Works with:
      - specs as dict: {region: spec or [spec, ...]}
      - specs as list: [spec, ...] where each spec has .region, .t_on, .t_off, .unit_idx
    Returns a NEW tensor (no in-place on `h`), so autograd is happy.
    """
    if specs is None:
        return h

    # Normalize to a list of specs for this region
    if isinstance(specs, dict):
        spec_list = specs.get(region, [])
        if isinstance(spec_list, dict) or hasattr(spec_list, "unit_idx"):
            spec_list = [spec_list]
    else:
        spec_list = [sp for sp in specs if getattr(sp, "region", None) == region]

    if not spec_list:
        return h

    # Keep-mask: 1 for active units, 0 for silenced
    keep = torch.ones(h.shape[-1], dtype=h.dtype, device=h.device)

    t_inf = float("inf")
    for sp in spec_list:
        t_on  = getattr(sp, "t_on",  -t_inf)
        t_off = getattr(sp, "t_off",  t_inf)
        if t_on <= t < t_off:
            unit_idx = getattr(sp, "unit_idx", None)
            if unit_idx is None:
                continue
            idx = torch.as_tensor(unit_idx, device=h.device)
            if idx.numel() > 0:
                # modify the MASK (safe), not `h`
                keep.index_fill_(0, idx.long(), 0.0)

    # Out-of-place masking; broadcasts [H] over [B,H]
    return h * keep

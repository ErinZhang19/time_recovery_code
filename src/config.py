import torch
import perturbation
torch.manual_seed(42)
lip_size = 60
pfc_size = 60
output_size = 3
dt = 10
batch_size = 100
n_train_steps=10000
lr = 0.001
sigma = 2.5
lip_contribution=0.3
inactivation_n_lip_r = 0
inactivation_n_lip_l = 0
inactivation_n_pfc = 0

_fixed_idx_lip_r = None
_fixed_idx_lip_l = None
_fixed_idx_pfc = None


def reset_fixed_lesion():
    """Call this before a run if you want a new random lesion mask."""
    global _fixed_idx_lip_r, _fixed_idx_lip_l, _fixed_idx_pfc
    _fixed_idx_lip_r = None
    _fixed_idx_lip_l = None
    _fixed_idx_pfc = None


def _maybe_init_fixed_lesion():
    global _fixed_idx_lip_r, _fixed_idx_lip_l, _fixed_idx_pfc

    if inactivation_n_lip_r <= 0:
        _fixed_idx_lip_r = None
    elif _fixed_idx_lip_r is None or len(_fixed_idx_lip_r) != inactivation_n_lip_r:
        _fixed_idx_lip_r = torch.randperm(lip_size)[:inactivation_n_lip_r]

    if inactivation_n_lip_l <= 0:
        _fixed_idx_lip_l = None
    elif _fixed_idx_lip_l is None or len(_fixed_idx_lip_l) != inactivation_n_lip_l:
        _fixed_idx_lip_l = torch.randperm(lip_size)[:inactivation_n_lip_l]

    if inactivation_n_pfc <= 0:
        _fixed_idx_pfc = None
    elif _fixed_idx_pfc is None or len(_fixed_idx_pfc) != inactivation_n_pfc:
        _fixed_idx_pfc = torch.randperm(pfc_size)[:inactivation_n_pfc]


def get_specs():
    _maybe_init_fixed_lesion()
    return [
        perturbation.PerturbSpec(
            'lip_r',
            _fixed_idx_lip_r,
            0, 400, 'zero'
        ),
        perturbation.PerturbSpec(
            'lip_l',
            _fixed_idx_lip_l,
            0, 400, 'zero'
        ),
        perturbation.PerturbSpec(
            'pfc',
            _fixed_idx_pfc,
            0, 400, 'zero'
        ),
    ]


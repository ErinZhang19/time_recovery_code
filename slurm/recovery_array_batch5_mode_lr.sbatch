#!/bin/bash
#SBATCH --job-name=recovery_b5_mode_lr
#SBATCH --account=torch_pr_468_general
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-39
#SBATCH --output=/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_batch5_mode_lr/logs/%x_%A_%a.out
#SBATCH --error=/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_batch5_mode_lr/logs/%x_%A_%a.err

source ~/.bashrc
set -euo pipefail

# Allow overriding the conda env at submit time:
# sbatch --export=ALL,ENV_NAME=torch recovery_array.sbatch
ENV_NAME="${ENV_NAME:-torchclean}"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda activate "${ENV_NAME}"
else
    echo "[ERROR] conda env '${ENV_NAME}' not found."
    conda info --envs || true
    exit 1
fi

cd /scratch/jt4994/time_recovery/codes
mkdir -p /scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_batch5_mode_lr/logs

python - <<'PY'
import csv
import glob
import os
import random
import numpy as np
import torch
import config, task, models, training

idx = int(os.environ["SLURM_ARRAY_TASK_ID"])  # 0..39
modes = [
    ("1a_lip_l_internal", "retrain_lesion_lip_l_only"),
    ("1b_lip_l_pathway", "retrain_lesion_lip_l_pathway"),
    ("2a_bilateral_internal", "retrain_lesion_bilateral_lip_internal"),
    ("2b_bilateral_distributed", "retrain_lesion_bilateral_lip_distributed"),
]
lr_by_mode = {
    "1a_lip_l_internal": 5.00e-5,
    "1b_lip_l_pathway": 1.05e-4,
    "2a_bilateral_internal": 3.20e-5,
    "2b_bilateral_distributed": 2.40e-5,
}
selection_csv = "recovery_baseline_selection.csv"

with open(selection_csv, newline="") as f:
    selections = list(csv.DictReader(f))

n_baselines = len(selections)
baseline = selections[idx % n_baselines]

inact = 6
mode_name, mode_fn_name = modes[idx // n_baselines]
seed = int(baseline["seed"])
repeat_id = int(baseline["repeat_id"])
baseline_id = baseline["baseline_id"]
fixed_idx_text = baseline["indices"].replace(" ", ",")
job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "local")

recovery_steps = int(os.environ.get("RECOVERY_STEPS", "1500"))
recovery_batch_size = int(os.environ.get("RECOVERY_BATCH_SIZE", "5"))
recovery_lr = float(os.environ.get("RECOVERY_LR", str(lr_by_mode[mode_name])))
save_every = int(os.environ.get("RECOVERY_SAVE_EVERY", "100"))
warmup_steps = int(os.environ.get("WARMUP_STEPS", "500"))  # First 500 steps without lesion

run_root = os.environ.get(
    "RECOVERY_RUN_ROOT",
    "/scratch/jt4994/time_recovery/rnns/recovery_baseline_v2_batch5_mode_lr",
)
run_dir = os.path.join(run_root, f"job_{job_id}", baseline_id, mode_name)
os.makedirs(run_dir, exist_ok=True)

random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt)

pattern = f"../rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed{seed}_*.pt"
cands = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
if not cands:
    raise FileNotFoundError(pattern)
pretrained_ckpt = cands[0]
net.load_state_dict(torch.load(pretrained_ckpt, map_location="cpu", weights_only=True))

config.n_train_steps = recovery_steps
config.batch_size = recovery_batch_size
config.lr = recovery_lr
config.inactivation_n_lip_l = 0  # No lesion during warmup
config.inactivation_n_lip_r = 0
config.inactivation_n_pfc = 0
config.reset_fixed_lesion()
print(f"[WARMUP] Phase 1: {warmup_steps} steps without lesion")

# Parse fixed_idx early for metadata
fixed_idx = [int(x.strip()) for x in fixed_idx_text.split(",") if x.strip()]
if len(fixed_idx) != inact:
    raise ValueError(
        f"Baseline {baseline_id} has {len(fixed_idx)} indices, expected {inact}: {fixed_idx_text}"
    )

dataset = task.batched_dataset_fn(env, config.batch_size)

meta_dir = os.path.join(run_root, "selected_idx")
os.makedirs(meta_dir, exist_ok=True)
meta_path = os.path.join(
    meta_dir,
    f"{baseline_id}_{mode_name}_job{job_id}_task{idx}.txt",
)
with open(meta_path, "w") as f:
    f.write(f"baseline_id={baseline_id}\n")
    f.write(f"seed={seed}\n")
    f.write(f"repeat_id={repeat_id}\n")
    f.write(f"mode={mode_name}\n")
    f.write(f"mode_fn={mode_fn_name}\n")
    f.write(f"inact={inact}\n")
    f.write(f"warmup_steps={warmup_steps}\n")
    f.write(f"recovery_steps={recovery_steps}\n")
    f.write(f"recovery_batch_size={recovery_batch_size}\n")
    f.write(f"recovery_lr={recovery_lr}\n")
    f.write(f"lr_by_mode={lr_by_mode}\n")
    f.write(f"save_every={save_every}\n")
    f.write(f"run_dir={run_dir}\n")
    f.write(f"pretrained_ckpt={pretrained_ckpt}\n")
    f.write(f"indices_csv={fixed_idx_text}\n")
    f.write(f"indices_space={' '.join(str(x) for x in fixed_idx)}\n")
    f.write("phase1_trainable=all_parameters\n")
    f.write(f"phase2_trainable={mode_name}\n")
print(f"[LESION] wrote manifest: {meta_path}")

# PHASE 1: Warmup without lesion
training.warmup_all_params_no_lesion(
    net,
    dataset,
    warmup_steps,  # 500 steps without lesion
    lr=config.lr,
    save_dir=run_dir,
    save_every=save_every,
)

# PHASE 2: Main recovery with lesion
print(f"[RECOVERY] Phase 2: {recovery_steps} steps with lesion (inact={inact})")
config.inactivation_n_lip_l = inact  # Apply lesion for main recovery
config.inactivation_n_lip_r = 0
config.inactivation_n_pfc = 0
config.reset_fixed_lesion()

config._fixed_idx_lip_l = torch.tensor(fixed_idx, dtype=torch.long)
print(f"[LESION] using baseline={baseline_id} seed={seed} repeat={repeat_id} lip_l indices: {fixed_idx}")

# Generate a new dataset with same config for phase 2
dataset = task.batched_dataset_fn(env, config.batch_size)

# Run the main recovery training
train_fn = getattr(training, mode_fn_name)
train_fn(
    net,
    dataset,
    config.n_train_steps,
    lr=config.lr,
    save_dir=run_dir,
    save_every=save_every,
)

with open(os.path.join(run_dir, "run_manifest.txt"), "w") as f:
    f.write(f"baseline_id={baseline_id}\n")
    f.write(f"seed={seed}\n")
    f.write(f"repeat_id={repeat_id}\n")
    f.write(f"mode={mode_name}\n")
    f.write(f"mode_fn={mode_fn_name}\n")
    f.write(f"inact={inact}\n")
    f.write(f"warmup_steps={warmup_steps}\n")
    f.write(f"recovery_steps={recovery_steps}\n")
    f.write(f"recovery_batch_size={recovery_batch_size}\n")
    f.write(f"recovery_lr={recovery_lr}\n")
    f.write(f"lr_by_mode={lr_by_mode}\n")
    f.write(f"save_every={save_every}\n")
    f.write(f"pretrained_ckpt={pretrained_ckpt}\n")
    f.write(f"indices_csv={fixed_idx_text}\n")
    f.write(f"indices_space={' '.join(str(x) for x in fixed_idx)}\n")
    f.write(f"job_id={job_id}\n")
    f.write(f"task_id={idx}\n")
    f.write(f"phase1_lesion=0 (no lesion during warmup)\n")
    f.write("phase1_trainable=all_parameters\n")
    f.write(f"phase2_lesion={inact} (lesion applied during recovery)\n")
    f.write(f"phase2_trainable={mode_name}\n")
print(f"[RUN] wrote run manifest: {os.path.join(run_dir, 'run_manifest.txt')}")

if not os.path.exists(meta_path):
    raise RuntimeError(f"Expected manifest not found: {meta_path}")

if not os.path.isdir(run_dir):
    raise RuntimeError(f"Expected run directory not found: {run_dir}")

if mode_name == "1a_lip_l_internal":
    pass
elif mode_name == "1b_lip_l_pathway":
    pass
elif mode_name == "2a_bilateral_internal":
    pass
elif mode_name == "2b_bilateral_distributed":
    pass
else:
    raise ValueError(f"Unknown mode: {mode_name}")

print(
    f"DONE baseline={baseline_id} mode={mode_name} inact={inact} "
    f"seed={seed} repeat={repeat_id} lip_l_idx={fixed_idx}"
)
PY

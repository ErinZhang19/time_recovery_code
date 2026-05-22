import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import functional as F
import torch.optim as optim
import time
import config
import os 
import task, models, evaluation, training, utils
import matplotlib as mpl
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']

### <<< ADDED >>> ###
import numpy as np
import csv
try:
    from sklearn.linear_model import LogisticRegression
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False
### <<< ADDED >>> ###

### <<< ADDED >>> ###
def make_step_schedule(max_step):
    """
    Recovery evaluation schedule:
    20,40,60,80,100,150,200,250,300,350,400,450,500, then every 100.
    Step 0 is handled by the caller.
    """
    steps = [20, 40, 60, 80, 100]
    steps += list(range(150, min(max_step, 500) + 1, 50))
    if max_step > 500:
        steps += list(range(600, max_step + 1, 100))
    return sorted(set(steps))


def extract_xy_from_trial_infos(trial_infos):
    xs, ys = [], []
    for info in trial_infos.values():
        # stimulus
        x = float(info["delta_t"])

        choice = info["choice"]
        if choice == 0:
            continue              # drop fixation trials
        
        # choice = 1 means stimulus 1 comesfirst = contralateral evidence comes first
        # y=0 for isipilateral; y=1 for contralateral
        y = 1 if choice == 1 else 0
        xs.append(x)
        ys.append(y)

    return np.array(xs, float), np.array(ys, int)


def fit_psychometric_logistic(x, y):
    """
    Fit: P(left|x) = sigmoid(beta0 + beta1*x)
    Returns beta0 (bias), beta1 (sensitivity), pse=-beta0/beta1
    """
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).astype(int)

    # Degenerate cases can happen under strong lesions (all choices in one class).
    # Return a stable summary instead of crashing sklearn.
    if y.size == 0:
        return np.nan, np.nan, np.nan
    classes = np.unique(y)
    if classes.size < 2:
        eps = 1e-6
        p = float(np.clip(y.mean(), eps, 1.0 - eps))
        beta0 = float(np.log(p / (1.0 - p)))
        beta1 = 0.0
        pse = np.nan
        return beta0, beta1, pse

    if not _HAS_SKLEARN:
        raise ImportError(
            "scikit-learn not available. Install it or replace this with a torch/np optimizer."
        )

    clf = LogisticRegression(C=1e6, solver="lbfgs", fit_intercept=True, max_iter=2000)
    clf.fit(x, y)
    beta1 = float(clf.coef_[0, 0])
    beta0 = float(clf.intercept_[0])
    pse = np.nan if abs(beta1) < 1e-12 else -beta0 / beta1
    return beta0, beta1, pse


def append_metrics_csv(csv_path, row_dict, fieldnames):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow(row_dict)


### <<< WEIGHT NORM TRACKING - BILATERAL ONLY >>> ###
def get_bilateral_weight_norms(net):
    """
    Compute norm of ONLY bilateral-related weights:
    - lip_l.* (LIP-left)
    - lip_r.* (LIP-right)
    - W_lr.* (LIP-left ← LIP-right)
    - W_rl.* (LIP-right ← LIP-left)
    - W_pl.* (PFC → LIP-left)
    - W_pr.* (PFC → LIP-right)
    
    Also returns per-region norms for visualization.
    """
    bilateral_keywords = ['lip_l.', 'lip_r.', 'W_lr.', 'W_rl.', 'W_pl.', 'W_pr.']
    
    # Compute total bilateral norm
    bilateral_params = []
    for name, param in net.named_parameters():
        if any(kw in name for kw in bilateral_keywords):
            bilateral_params.append(param.data.flatten())
    
    if bilateral_params:
        bilateral_vec = torch.cat(bilateral_params, dim=0)
        total_bilateral_norm = torch.norm(bilateral_vec).item()
    else:
        total_bilateral_norm = 0.0
    
    # Compute per-region norms
    norms_by_region = {}
    for region in bilateral_keywords:
        region_params = []
        for name, param in net.named_parameters():
            if region in name:
                region_params.append(param.data.flatten())
        
        if region_params:
            region_vec = torch.cat(region_params, dim=0)
            norms_by_region[region.rstrip('.')] = torch.norm(region_vec).item()
    
    return total_bilateral_norm, norms_by_region


def print_weight_structure(train_keywords):
    """
    Print which bilateral weight groups are trainable for a given mode.
    Helpful for verification during recovery runs.
    """
    bilateral_keywords = ['lip_l', 'lip_r', 'W_lr', 'W_rl', 'W_pl', 'W_pr']
    trainable = []
    
    for region in bilateral_keywords:
        for kw in train_keywords:
            if kw.rstrip('.') == region or (kw in region):
                trainable.append(region)
                break
    
    frozen = [g for g in bilateral_keywords if g not in trainable]
    
    print(f"\n{'='*70}")
    print(f"WEIGHT TRAINABILITY PATTERN")
    print(f"{'='*70}")
    print(f"Trainable:  {', '.join(trainable) if trainable else 'NONE'}")
    print(f"Frozen:     {', '.join(frozen) if frozen else 'NONE'}")
    print(f"{'='*70}\n")


### <<< END WEIGHT NORM TRACKING >>> ###


@torch.no_grad()
def eval_and_log_psychometric(net, env, step, metrics_csv, metrics_fields, num_trials=2000):
    net.eval()
    trial_infos, _, _, _ = evaluation.evaluate_model(net, env, num_trials)
    x, y = extract_xy_from_trial_infos(trial_infos)
    beta0, beta1, pse = fit_psychometric_logistic(x, y)
    
    # Compute bilateral weight norms
    total_bilateral_norm, norms_by_region = get_bilateral_weight_norms(net)
    
    row = {
        "step": int(step),
        "beta0_bias": beta0,
        "beta1_sensitivity": beta1,
        "pse": pse,
        "n_trials": int(len(y)),
        "weight_norm_bilateral": total_bilateral_norm,
        "weight_norm_lip_l": norms_by_region.get("lip_l", 0.0),
        "weight_norm_lip_r": norms_by_region.get("lip_r", 0.0),
        "weight_norm_W_lr": norms_by_region.get("W_lr", 0.0),
        "weight_norm_W_rl": norms_by_region.get("W_rl", 0.0),
        "weight_norm_W_pl": norms_by_region.get("W_pl", 0.0),
        "weight_norm_W_pr": norms_by_region.get("W_pr", 0.0),
    }
    append_metrics_csv(metrics_csv, row, metrics_fields)
    print(f"[PSY] step {step:4d} beta0={beta0:+.3f} beta1={beta1:+.3f} pse={pse:+.3f} | bilateral_w_norm={total_bilateral_norm:.3f}")
    net.train()
### <<< ADDED >>> ###


@torch.no_grad()
def eval_acc_pfc(net, dataset, n_eval_batches=20, output_size=3, use_inactivation=False):
    """
    Returns accuracy computed on masked time points, using out_pfc logits.
    Uses the SAME dataset() generator; just runs net in eval mode.
    """
    net.eval()
    device = next(net.parameters()).device

    correct, total = 0, 0
    for _ in range(n_eval_batches):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        if use_inactivation:
            specs = config.get_specs()
            (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)
        else:
            (_, _, out_pfc), _ = net(inputs)

        logits = out_pfc.view(-1, output_size)
        preds = logits.argmax(dim=1)

        valid = mask > 0
        correct += (preds[valid] == labels[valid]).sum().item()
        total += valid.sum().item()

    net.train()
    return correct / max(total, 1)


def train_model(net, dataset, n_steps, lr=0.001, output_size=3, alpha=0.3):
    # Use Adam optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')

    running_loss = 0
    running_acc = 0
    start_time = time.time()
    loss_history = []
    # Loop over training batches
    print('Training network...')
    for i in range(n_steps):
        # Generate input and target, convert to pytorch tensor
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).type(torch.float)
        labels = torch.from_numpy(labels.flatten()).type(torch.long)
        mask = torch.from_numpy(mask).float()

        # boiler plate pytorch training:
        optimizer.zero_grad()   # zero the gradient buffers
        (out_lip_l, out_lip_r, out_pfc), _ = net(inputs)
        

        # Flatten for loss computation
        mask = mask.view(-1)

        def masked_loss_fn(output):
            output = output.view(-1, output_size)
            loss = criterion(output, labels)
            return (loss * mask).sum() / mask.sum()

    

        # Compute masked loss for each region
        loss_pfc = masked_loss_fn(out_pfc)

        # Combine losses (weight LIP losses with alpha)
        total_loss = loss_pfc

        total_loss.backward()    
        optimizer.step()

        loss_history.append(total_loss.item())
        # Compute the running loss every 100 steps
        running_loss += total_loss.item()
        if i % 100 == 99:
            running_loss /= 100
            print('Step {}, Loss {:0.4f}, Time {:0.1f}s'.format(
                i+1, running_loss, time.time() - start_time))
            running_loss = 0

    # # plot
    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(7,4))
    # plt.plot(loss_history, label="Train Loss")
    # plt.xlabel("Training Step")
    # plt.ylabel("Loss")
    # plt.title("Loss Curve Multi")
    # plt.grid(True)
    # plt.legend()

    # save_path = "loss_curve_multi.png"
    # plt.savefig(save_path)
    # print(f"Loss curve saved to {save_path}")

    return net

def train_model_inactivation(net, dataset, n_steps, lr=0.001, output_size=3, alpha=0.3):
    # Use Adam optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')

    running_loss = 0
    running_acc = 0
    start_time = time.time()
    # Loop over training batches
    print('Training network...')
    for i in range(n_steps):
        # Generate input and target, convert to pytorch tensor
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).type(torch.float)
        labels = torch.from_numpy(labels.flatten()).type(torch.long)
        mask = torch.from_numpy(mask).float()

        # boiler plate pytorch training:
        specs = config.get_specs()
        optimizer.zero_grad()   # zero the gradient buffers
        (out_lip_l, out_lip_r, out_pfc), _ = net(inputs, perturb_specs=specs)

        # Flatten for loss computation
        mask = mask.view(-1)

        def masked_loss_fn(output):
            output = output.view(-1, output_size)
            loss = criterion(output, labels)
            return (loss * mask).sum() / mask.sum()

        # Compute masked loss for each region
        loss_pfc = masked_loss_fn(out_pfc)

        # Combine losses (weight LIP losses with alpha)
        total_loss = loss_pfc

        total_loss.backward()    
        optimizer.step()

        # Compute the running loss every 100 steps
        running_loss += total_loss.item()
        if (i + 1) % 100 == 0:
            avg_loss = running_loss / 10
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")

            # --- save checkpoint every 10 steps ---
            save_dir = "../rnns/"
            os.makedirs(save_dir, exist_ok=True)
            fname = f"ckpt_step{i+1}.pt"
            torch.save(net.state_dict(), os.path.join(save_dir, fname))
            print(f"Saved checkpoint: {fname}")

            running_loss = 0.0

    return net

def train_model_inactivation_fc_out_only(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None
):
    net.train()
    device = next(net.parameters()).device

    # 1) Freeze everything, then unfreeze only fc_out (weight + bias if present)
    for p in net.parameters():
        p.requires_grad = False

    train_params = [net.fc_out.weight]
    net.fc_out.weight.requires_grad = True
    if net.fc_out.bias is not None:
        net.fc_out.bias.requires_grad = True
        train_params.append(net.fc_out.bias)

    # 2) Optimizer only over fc_out params
    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')

    running_loss = 0.0
    start_time = time.time()
    print('Training (PFC-only loss; updating ONLY fc_out; inactivation ON)...')

    for i in range(n_steps):
        # Batch
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        # Inactivation specs kept ON
        specs = config.get_specs()

        optimizer.zero_grad()
        (out_lip_l, out_lip_r, out_pfc), _ = net(inputs, perturb_specs=specs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        total_loss = (loss_vec * mask).sum() / denom

        total_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += total_loss.item()
        if (i + 1) % 100 == 0:
            avg_loss = running_loss / 10
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            save_dir = "../rnns/"
            os.makedirs(save_dir, exist_ok=True)
            fname = f"ckpt_step{i+1}.pt"
            torch.save(net.state_dict(), os.path.join(save_dir, fname))
            print(f"Saved checkpoint: {fname}")

            running_loss = 0.0

    return net

# helper function: choose the parameters to freeze and unfreeze
def _set_trainable_by_keywords(net, train_keywords):
    """
    Freeze all params, then unfreeze params whose name contains any keyword.
    Returns the list of trainable parameters.
    """
    for p in net.parameters():
        p.requires_grad = False

    train_params = []
    for name, p in net.named_parameters():
        if any(kw in name for kw in train_keywords):
            p.requires_grad = True
            train_params.append(p)

    if len(train_params) == 0:
        raise ValueError(f"No parameters matched keywords: {train_keywords}")
    return train_params


def warmup_all_params_no_lesion(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None,
    save_dir="../rnns/", save_every=10
):
    net.train()
    device = next(net.parameters()).device
    env = task.time_delay_task(dt=config.dt, sigma=2.5)

    for p in net.parameters():
        p.requires_grad = True
    train_params = list(net.parameters())

    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    eval_steps_set = set(make_step_schedule(n_steps))
    seed_val = int(torch.initial_seed() % (2**32))
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_csv = os.path.join(
        save_dir, f"bias_sens_warmup_all_params_inact{config.inactivation_n_lip_l}_seed{seed_val}_{run_ts}.csv"
    )
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials", "weight_norm_bilateral", "weight_norm_lip_l", "weight_norm_lip_r", "weight_norm_W_lr", "weight_norm_W_rl", "weight_norm_W_pl", "weight_norm_W_pr"]

    running_loss = 0.0
    start_time = time.time()
    print("Warmup: lesion OFF, updating ALL parameters")
    eval_and_log_psychometric(net, env, step=0, metrics_csv=metrics_csv, metrics_fields=metrics_fields)

    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        optimizer.zero_grad()
        (_, _, out_pfc), _ = net(inputs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        loss = (loss_vec * mask).sum() / denom

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += loss.item()

        step = i + 1
        if step in eval_steps_set:
            eval_and_log_psychometric(
                net, env, step=step, metrics_csv=metrics_csv, metrics_fields=metrics_fields
            )

        if (i + 1) < 10 or (i + 1) % save_every == 0:
            avg_loss = running_loss / save_every
            print(f"Warmup step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                net.state_dict(),
                os.path.join(
                    save_dir,
                    f"warmup_all_params_step{i+1}_inact{config.inactivation_n_lip_l}_seed{seed_val}.pt",
                ),
            )
            running_loss = 0.0

    if os.path.exists(metrics_csv):
        plot_bias_sens_from_csv(metrics_csv, save_dir)
        print(f"[PLOT] saved warmup bias/sensitivity plots to {save_dir}")


# plot function for bias and sensitivity
### <<< ADDED >>> ###
### modify the name if change the recovery area settings!!
def plot_bias_sens_from_csv(csv_path, out_dir):
    import pandas as pd
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    # Derive a unique run tag from CSV name, e.g. lip_l_only_inact12_seed2
    run_tag = os.path.splitext(os.path.basename(csv_path))[0].replace("bias_sens_", "")

    df = pd.read_csv(csv_path).sort_values("step")

    plt.figure()
    plt.plot(df["step"], df["beta0_bias"], marker="o")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Step")
    plt.ylabel("Bias (beta0)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"bias_vs_step_{run_tag}.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(df["step"], df["beta1_sensitivity"], marker="o")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Step")
    plt.ylabel("Sensitivity (beta1)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"sensitivity_vs_step_{run_tag}.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(df["step"], df["pse"], marker="o")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Step")
    plt.ylabel("PSE = -beta0/beta1")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"pse_vs_step_{run_tag}.png"), dpi=200)
    plt.close()
### <<< ADDED >>> ###

# step1: only updates weights of lip_l
def retrain_lesion_lip_l_only(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None,
    save_dir="../rnns/", save_every=10
):
    net.train()
    device = next(net.parameters()).device
    env = task.time_delay_task(dt=config.dt, sigma=2.5)

    # Train ONLY LIP-l internal weights
    train_keywords = ["lip_l."]
    train_params = _set_trainable_by_keywords(net, train_keywords=train_keywords)
    print_weight_structure(train_keywords)

    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    eval_steps_set = set(make_step_schedule(n_steps))
    seed_val = int(torch.initial_seed() % (2**32))
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_csv = os.path.join(
        save_dir, f"bias_sens_lip_l_internal_1a_inact{config.inactivation_n_lip_l}_seed{seed_val}_{run_ts}.csv"
    )
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials", "weight_norm_bilateral", "weight_norm_lip_l", "weight_norm_lip_r", "weight_norm_W_lr", "weight_norm_W_rl", "weight_norm_W_pl", "weight_norm_W_pr"]

    running_loss = 0.0
    start_time = time.time()
    print("Retraining: lesion ON, updating ONLY lip_l")
    eval_and_log_psychometric(net, env, step=0, metrics_csv=metrics_csv, metrics_fields=metrics_fields)

    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        specs = config.get_specs()  # fixed lesion indices (after config patch)
        optimizer.zero_grad()

        (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        loss = (loss_vec * mask).sum() / denom

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += loss.item()

        step = i + 1
        if step in eval_steps_set:
            eval_and_log_psychometric(
                net, env, step=step, metrics_csv=metrics_csv, metrics_fields=metrics_fields
            )

        if (i + 1) < 10 or (i + 1) % save_every == 0 :
            avg_loss = running_loss / save_every
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                net.state_dict(),
                os.path.join(
                    save_dir,
                    f"retrain_lip_l_internal_1a_step{i+1}_inact{config.inactivation_n_lip_l}_seed{seed_val}.pt",
                ),
            )
            # net = models.MultiRegionRNN(lip_size, pfc_size, output_size=3, dt=env.dt)
            # net.load_state_dict(torch.load('/scratch/jt4994/rnns/retrain_lip_l_step1.pt'))
            # trial_infos, lip_l_dict, lip_r_dict, pfc_dict = evaluation.evaluate_model(net, env, 2000)

            running_loss = 0.0

    if os.path.exists(metrics_csv):
        plot_bias_sens_from_csv(metrics_csv, save_dir)
        print(f"[PLOT] saved bias/sensitivity plots to {save_dir}")

    return net

# version 1b
def retrain_lesion_lip_l_pathway(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None,
    save_dir="../rnns/", save_every=20
):
    net.train()
    device = next(net.parameters()).device
    env = task.time_delay_task(dt=config.dt, sigma=2.5)

    # Train LIP-l -> PFC projection pathway only
    train_keywords = ["W_pl."]
    train_params = _set_trainable_by_keywords(net, train_keywords=train_keywords)
    print_weight_structure(train_keywords)

    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    ### <<< ADDED >>> ###
    # (A) evaluation schedule + CSV output
    eval_steps_set = set(make_step_schedule(n_steps))
    seed_val = int(torch.initial_seed() % (2**32))
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_csv = os.path.join(
        save_dir, f"bias_sens_lip_l_only_inact{config.inactivation_n_lip_l}_seed{seed_val}_{run_ts}.csv"
    )
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials", "weight_norm_bilateral", "weight_norm_lip_l", "weight_norm_lip_r", "weight_norm_W_lr", "weight_norm_W_rl", "weight_norm_W_pl", "weight_norm_W_pr"]
    ### <<< ADDED >>> ###

    running_loss = 0.0
    start_time = time.time()
    print("Retraining: lesion ON, updating W_pl.*")
    eval_and_log_psychometric(net, env, step=0, metrics_csv=metrics_csv, metrics_fields=metrics_fields)

    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        specs = config.get_specs()
        optimizer.zero_grad()

        (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        loss = (loss_vec * mask).sum() / denom

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += loss.item()

        step = i + 1  ### <<< ADDED >>> ###

        ### <<< ADDED >>> ###
        
        if step in eval_steps_set:
            eval_and_log_psychometric(
                net, env, step=step, metrics_csv=metrics_csv, metrics_fields=metrics_fields
            )
        ### <<< ADDED >>> ###

        # if (i + 1) < 10 or (i + 1) % save_every == 0 :
        if (i+1) > 100 and (i + 1)% save_every == 0:
            avg_loss = running_loss / save_every
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                net.state_dict(),
                os.path.join(
                    save_dir,
                    f"retrain_lip_l_pathway_step{i+1}_inact{config.inactivation_n_lip_l}_seed{seed_val}.pt",
                ),
            )
            running_loss = 0.0

    # plot from csv
    if os.path.exists(metrics_csv):
        plot_bias_sens_from_csv(metrics_csv, save_dir)
        print(f"[PLOT] saved bias/sensitivity plots to {save_dir}")

    return net

# step2: updates weights in both lip_r and lip_l
def retrain_lesion_bilateral_lip_internal(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None,
    save_dir="../rnns/", save_every=20
):
    net.train()
    device = next(net.parameters()).device
    env = task.time_delay_task(dt=config.dt, sigma=2.5)

    train_keywords = ["lip_l.", "lip_r."]
    train_params = _set_trainable_by_keywords(net, train_keywords=train_keywords)
    print_weight_structure(train_keywords)

    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    ### <<< ADDED >>> ###
    # (A) evaluation schedule + CSV output
    eval_steps_set = set(make_step_schedule(n_steps))
    seed_val = int(torch.initial_seed() % (2**32))
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_csv = os.path.join(
        save_dir, f"bias_sens_bilip_internal_inact{config.inactivation_n_lip_l}_seed{seed_val}_{run_ts}.csv"
    )
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials", "weight_norm_bilateral", "weight_norm_lip_l", "weight_norm_lip_r", "weight_norm_W_lr", "weight_norm_W_rl", "weight_norm_W_pl", "weight_norm_W_pr"]
    ### <<< ADDED >>> ###

    running_loss = 0.0
    start_time = time.time()
    print("Retraining: lesion ON, updating lip_l.* + lip_r.* (internal only)")
    eval_and_log_psychometric(net, env, step=0, metrics_csv=metrics_csv, metrics_fields=metrics_fields)

    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        specs = config.get_specs()
        optimizer.zero_grad()

        (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        loss = (loss_vec * mask).sum() / denom

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += loss.item()

        step = i + 1  ### <<< ADDED >>> ###

        ### <<< ADDED >>> ###
        if step in eval_steps_set:
            eval_and_log_psychometric(
                net, env, step=step, metrics_csv=metrics_csv, metrics_fields=metrics_fields
            )
        ### <<< ADDED >>> ###
        # if (i + 1) < 10 or (i + 1) % save_every == 0 :
        if (i+1) > 100 and (i + 1)% save_every == 0:
            avg_loss = running_loss / save_every
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            os.makedirs(save_dir, exist_ok=True)
            # save every 10 steps
            torch.save(
                net.state_dict(),
                os.path.join(
                    save_dir,
                    f"retrain_bilip_internal_step{i+1}_inact{config.inactivation_n_lip_l}_seed{seed_val}.pt",
                ),
            )
            running_loss = 0.0
        # plot from csv

    if os.path.exists(metrics_csv):
        plot_bias_sens_from_csv(metrics_csv, save_dir)
        print(f"[PLOT] saved bias/sensitivity plots to {save_dir}")

    return net

# version 2b
def retrain_lesion_bilateral_lip_distributed(
    net, dataset, n_steps, lr=1e-3, output_size=3, grad_clip=None,
    save_dir="../rnns/", save_every=100
):
    net.train()
    device = next(net.parameters()).device
    env = task.time_delay_task(dt=config.dt, sigma=2.5)

    train_keywords = ["lip_l.", "lip_r.", "W_lr.", "W_rl.", "W_pl.", "W_pr."]
    train_params = _set_trainable_by_keywords(
        net,
        train_keywords=train_keywords
    )
    print_weight_structure(train_keywords)

    optimizer = optim.Adam(train_params, lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    eval_steps_set = set(make_step_schedule(n_steps))
    seed_val = int(torch.initial_seed() % (2**32))
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_csv = os.path.join(
        save_dir, f"bias_sens_bilip_distributed_2b_inact{config.inactivation_n_lip_l}_seed{seed_val}_{run_ts}.csv"
    )
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials", "weight_norm_bilateral", "weight_norm_lip_l", "weight_norm_lip_r", "weight_norm_W_lr", "weight_norm_W_rl", "weight_norm_W_pl", "weight_norm_W_pr"]

    running_loss = 0.0
    start_time = time.time()
    print("Retraining: lesion ON, updating bilateral LIP + couplings + LIP->PFC (distributed)")
    eval_and_log_psychometric(net, env, step=0, metrics_csv=metrics_csv, metrics_fields=metrics_fields)

    for i in range(n_steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float().to(device)
        labels = torch.from_numpy(labels.flatten()).long().to(device)
        mask = torch.from_numpy(mask).float().view(-1).to(device)

        specs = config.get_specs()
        optimizer.zero_grad()

        (_, _, out_pfc), _ = net(inputs, perturb_specs=specs)

        out = out_pfc.view(-1, output_size)
        loss_vec = criterion(out, labels)
        denom = mask.sum().clamp_min(1e-8)
        loss = (loss_vec * mask).sum() / denom

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
        optimizer.step()

        running_loss += loss.item()
        step = i + 1
        if step in eval_steps_set:
            eval_and_log_psychometric(
                net, env, step=step, metrics_csv=metrics_csv, metrics_fields=metrics_fields
            )

        if (i + 1) % save_every == 0:
            avg_loss = running_loss / save_every
            print(f"Step {i+1}, Loss {avg_loss:.4f}, Time {time.time()-start_time:.1f}s")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                net.state_dict(),
                os.path.join(
                    save_dir,
                    f"retrain_bilip_distributed_2b_step{i+1}_inact{config.inactivation_n_lip_l}_seed{seed_val}.pt",
                ),
            )
            running_loss = 0.0

    if os.path.exists(metrics_csv):
        plot_bias_sens_from_csv(metrics_csv, save_dir)
        print(f"[PLOT] saved bias/sensitivity plots to {save_dir}")

    return net

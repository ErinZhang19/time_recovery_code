
"""
Evaluate trained models SimpleRNN on the time-delay task and
generate 3 figures:
1) Single-trial computational simulation (inputs + target),
2) Psychometric curve,
3) 3D PCA projection of network state trajectories.

Usage examples:
    # Simple RNN checkpoint, hidden=64, outputs=3
    python run_eval_simple_vs_multi.py --ckpt rnns/SimpleRNN_time-delay_hidden64_lr0.001_steps50000_batch64_out3_seed0.pt --model simple --hidden 64 --out 3
"""
import os, sys, argparse, numpy as np, torch
import matplotlib.pyplot as plt

import task, models, config 
import evaluation as E       # reuse plotting/grouping helpers


def build_env():
    # mirrors main-simple.py
    return task.time_delay_task(dt=10)

@torch.no_grad()
def evaluate_simple_model(net, env, num_trials=500, device="cpu"):
    """
    Run num_trials and return:
      trial_infos, pfc_dict, lip_l_dict, lip_r_dict

    """
    net.eval(); env.reset()
    trial_infos = {}
    pfc_dict, lip_l_dict, lip_r_dict = {}, {}, {}

    for i in range(num_trials):
        trial = env.new_trial()
        ob, gt = env.ob, env.gt
        last_t = ob.shape[0] - 1
        x = torch.from_numpy(ob[:, None, :]).float().to(device)  # (S,1,2)

        try:
            yhat, rnn_act = net(x)  # preferred signature
        except TypeError:
            # Some models accept named args; try forgiving call
            yhat, rnn_act = net(x, hidden=None)

        # logits -> predicted class at final time
        choice = int(torch.argmax(yhat[last_t, 0]).item())
        correct = (choice == int(gt[last_t]))

        # rnn_act could be: (S,1,H)  OR  a tuple/list of (lip_l, lip_r, pfc) each (S,1,H)
        if isinstance(rnn_act, (tuple, list)) and len(rnn_act) == 3:
            lip_l, lip_r, pfc = rnn_act
            lip_l_dict[i] = lip_l[:, 0, :].cpu().numpy()
            lip_r_dict[i] = lip_r[:, 0, :].cpu().numpy()
            pfc_dict[i]   = pfc[:, 0, :].cpu().numpy()
        else:
            # Treat single-stream as "PFC"
            pfc_dict[i] = rnn_act[:, 0, :].cpu().numpy()

        trial_infos[i] = dict(trial)
        trial_infos[i].update(choice=choice, correct=correct, ground_truth=int(gt[last_t]))

    return trial_infos, pfc_dict, lip_l_dict, lip_r_dict


import neurogym as ngym

def plot_single_trial(env, net, device, title="Computational simulation"):
    from matplotlib.patches import Patch

    # Set global font size
    plt.rcParams.update({'font.size': 14})

    n = 4
    seq_len = 243 * n
    batch_size = 1

    dataset = ngym.Dataset(env, batch_size=batch_size, seq_len=seq_len)
    inputs, target = dataset()
    inputs = inputs.squeeze(1)
    target = target.squeeze(1)

    # inputs may be torch tensor or numpy; handle both
    if isinstance(inputs, torch.Tensor):
        x = inputs.to(device).float().unsqueeze(1)      # (T, 1, C)
    else:
        x = torch.from_numpy(inputs.astype(np.float32)).unsqueeze(1).to(device)

    with torch.no_grad():
        yhat, _ = net(x)                                # (T, 1, out)
    pred_class = torch.argmax(yhat, dim=-1).squeeze(1)  # (T,)
    pred_class = pred_class.cpu().numpy().astype(int)


    if inputs.ndim == 1:
        inputs = inputs[:, None]
    C = inputs.shape[1]
    left_idx, right_idx = (1, 2) if C >= 3 else (0, min(1, C-1))


    trial_periods = [
        (0, 60, "Fixation", 'lightgray'),
        (61, 103, "Stimulus", 'lightblue'),
        (104, 204, "Delay", 'lightgreen'),
        (205, 243, "Decision", 'lightpink')
    ]

    fig, ax = plt.subplots(2, figsize=(10, 6), sharex=True)

    # Shift Input 2 upward and plot
    offset = 3.0
    ax[0].plot(inputs[:, left_idx],            label="Input 1", color='C0', linewidth=2)
    ax[0].plot(inputs[:, right_idx] + offset,  label="Input 2", color='C1', linewidth=2)
    ax[0].set_yticks([0, 3])
    ax[0].set_yticklabels(['Left', 'Right'], fontsize=14)

    # Add grey horizontal line at y=2
    ax[0].axhline(y=2, color='gray', linestyle='--', alpha=0.6)
    ax[0].set_ylabel("Inputs", fontsize=16, labelpad=20)


    # Plot target
    mapping = np.array([0.5, 0.0, 1.0])
    t_int = np.clip(target.astype(int), 0, 2)
    target_mapped = mapping[t_int]

    pred_int = np.clip(pred_class, 0, 2)
    pred_mapped = mapping[pred_int]

    ax[1].plot(target_mapped, color='black', linewidth=3)
    ax[1].plot(pred_mapped,  color='C2', linestyle='--', linewidth=2, label='GRU output')

    ax[1].set_ylabel("Target", fontsize=16, labelpad=20)
    ax[1].set_xlabel("Time (samples)", fontsize=16)

    # ax[1].set_xticks(np.arange(0, 1001, 200))
    # ax[1].set_xticklabels(np.arange(0, 11, 2))

    ax[1].set_yticks([0, 0.5, 1])
    ax[1].set_yticklabels(['Left', 'Fixation', 'Right'], fontsize=14)
    ax[1].set_ylim(-0.1, 1.1)

    # Shaded trial periods for n trials
    cycle_len = 240
    for i in range(n):
        base = i * cycle_len  
        for start, end, label, color in trial_periods:
            for a in ax:
                a.axvspan(start + base, end + base, facecolor=color, alpha=0.3)

    # Legend
    period_patches = [Patch(color=color, alpha=0.3, label=label) for _, _, label, color in trial_periods]
    ax[0].legend(handles=period_patches, title="Periods", fontsize=12, title_fontsize=14,
                 loc='center left', bbox_to_anchor=(1.02, 0.5))

    for a in ax:
        a.tick_params(axis='both', labelsize=14)

    fig.align_ylabels(ax)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to .pt checkpoint")
    ap.add_argument("--model", choices= "simple")
    # ap.add_argument("--model", choices=["simple","multi"], default="simple")
    ap.add_argument("--hidden", type=int, default=64, help="(Simple) hidden size")
    ap.add_argument("--out", type=int, default=3, help="output size (classes)")
    ap.add_argument("--eval_trials", type=int, default=2000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = build_env()

    # Build model
    if args.model == "simple":
        # --- build env ---
        env = task.time_delay_task(dt=config.dt, sigma=config.sigma)

        net = models.SimpleRNNDecision(
        input_size=3,
        hidden_size=128,
        output_size=3
        ).to(device)

    net.load_state_dict(torch.load(args.ckpt, map_location=device))
    net.to(device).eval()

    # 1) Single-trial computational simulation
    plot_single_trial(env, net, device)

    # 2) Evaluate many trials
    trial_infos, pfc_dict, lip_l_dict, lip_r_dict = evaluate_simple_model(net, env, num_trials=args.eval_trials, device=device)

    # 3) Psychometric curve (choice=1 assumed contralateral; change if needed)
    E.plot_psychometric(trial_infos, choice_of_interest=1, title=f"Psychometric ({args.model})")
 
    # 4) PCA projection using PFC (or the only stream for simple)
    pca = E.apply_PCA(pfc_dict)
    groups, colors, labels = E.group_by_delta_t(pca, pfc_dict, trial_infos)
    E.plot_pca_trajectories_3d(groups, colors, labels,
                                title=f"PCA trajectories ({args.model})",
                                n_examples=3,
                                elev=20, azim=60)
    import matplotlib.pyplot as plt
    import os

    # Create output folder
    save_dir = os.path.join(os.getcwd(), "eval_outputs")
    os.makedirs(save_dir, exist_ok=True)

    # Save all open figures
    for i, fig_num in enumerate(plt.get_fignums(), 1):
        plt.figure(fig_num)
        plt.savefig(os.path.join(save_dir, f"figure_{i}.png"), dpi=200, bbox_inches="tight")

    print(f"\n✅ All evaluation figures saved to: {save_dir}\n")


if __name__ == "__main__":
    main()

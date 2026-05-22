import argparse
import glob
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
import evaluation
import models
import task
import training


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_pretrained_ckpt(seed, ckpt_dir):
    pattern = os.path.join(
        ckpt_dir,
        f"multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed{seed}_*.pt",
    )
    cands = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No checkpoint found for seed={seed}. Pattern: {pattern}")
    return cands[0]


def build_nested_order(selection_seed):
    generator = torch.Generator()
    generator.manual_seed(selection_seed)
    return torch.randperm(config.lip_size, generator=generator)


@torch.no_grad()
def evaluate_condition(net, inact, lip_l_order, num_trials, trial_seed):
    set_seed(trial_seed)
    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)

    config.inactivation_n_lip_l = inact
    config.inactivation_n_lip_r = 0
    config.inactivation_n_pfc = 0
    config.reset_fixed_lesion()
    if inact > 0:
        config._fixed_idx_lip_l = lip_l_order[:inact].clone()
    config.get_specs()

    trial_infos, _, _, _ = evaluation.evaluate_model(net, env, num_trials)
    x, y = training.extract_xy_from_trial_infos(trial_infos)
    beta0, beta1, pse = training.fit_psychometric_logistic(x, y)
    delta_t, p_choice = evaluation.plot_psychometric_single(trial_infos)

    return {
        "delta_t": delta_t,
        "p_choice": p_choice,
        "beta0_bias": beta0,
        "beta1_sensitivity": beta1,
        "pse": pse,
        "n_trials": int(len(y)),
        "indices": lip_l_order[:inact].tolist() if inact > 0 else [],
    }


def save_plot(seed, repeat_id, results, output_dir):
    plt.figure(figsize=(7, 5))
    colors = {0: "black", 6: "C0", 12: "C3"}

    for inact in (0, 6, 12):
        result = results[inact]
        label = (
            f"inact {inact}: bias={result['beta0_bias']:+.2f}, "
            f"sens={result['beta1_sensitivity']:+.4f}"
        )
        plt.plot(
            result["delta_t"],
            result["p_choice"],
            marker="o",
            color=colors[inact],
            label=label,
        )

    plt.axhline(0.5, linestyle="--", color="gray", linewidth=1)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.xlabel("delta_t (ms)")
    plt.ylabel("P(Contralateral choice)")
    plt.title(f"Seed {seed} baseline repeat {repeat_id}: 0 vs nested 6 vs 12")
    plt.legend(fontsize=9)
    plt.tight_layout()

    fig_path = os.path.join(output_dir, f"baseline_seed{seed}_repeat{repeat_id:02d}.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    return fig_path


def save_csvs(seed, repeat_id, selection_seed, trial_seed, ckpt, results, output_dir):
    metrics_path = os.path.join(output_dir, f"baseline_metrics_seed{seed}_repeat{repeat_id:02d}.csv")
    with open(metrics_path, "w") as f:
        f.write(
            "seed,repeat_id,inact,selection_seed,trial_seed,beta0_bias,"
            "beta1_sensitivity,pse,n_trials,indices,checkpoint\n"
        )
        for inact in (0, 6, 12):
            result = results[inact]
            idx_text = " ".join(str(x) for x in result["indices"])
            f.write(
                f"{seed},{repeat_id},{inact},{selection_seed},{trial_seed},"
                f"{result['beta0_bias']},{result['beta1_sensitivity']},{result['pse']},"
                f"{result['n_trials']},\"{idx_text}\",{ckpt}\n"
            )

    curve_path = os.path.join(output_dir, f"baseline_curve_seed{seed}_repeat{repeat_id:02d}.csv")
    with open(curve_path, "w") as f:
        f.write("seed,repeat_id,inact,delta_t,p_choice\n")
        for inact in (0, 6, 12):
            result = results[inact]
            for dt, pp in zip(result["delta_t"], result["p_choice"]):
                f.write(f"{seed},{repeat_id},{inact},{float(dt)},{float(pp)}\n")

    return metrics_path, curve_path


def run_repeat(seed, repeat_id, num_trials, ckpt_dir, output_dir):
    selection_seed = seed * 1000 + repeat_id
    trial_seed = seed * 10000 + repeat_id

    set_seed(seed)
    net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=config.dt)
    ckpt = find_pretrained_ckpt(seed, ckpt_dir)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.eval()

    lip_l_order = build_nested_order(selection_seed)
    results = {}
    for inact in (0, 6, 12):
        results[inact] = evaluate_condition(net, inact, lip_l_order, num_trials, trial_seed)

    fig_path = save_plot(seed, repeat_id, results, output_dir)
    metrics_path, curve_path = save_csvs(
        seed, repeat_id, selection_seed, trial_seed, ckpt, results, output_dir
    )

    print(
        f"[seed={seed} repeat={repeat_id}] "
        f"6_idx={results[6]['indices']} 12_idx={results[12]['indices']}"
    )
    print(
        f"[seed={seed} repeat={repeat_id}] "
        f"saved plot={fig_path} metrics={metrics_path} curves={curve_path}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repeat-id", type=int, required=True)
    parser.add_argument("--num-trials", type=int, default=2000)
    parser.add_argument("--ckpt-dir", type=str, default="../rnns")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        run_ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            args.ckpt_dir,
            f"baseline_nested_seed{args.seed}_{run_ts}",
        )
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    run_repeat(args.seed, args.repeat_id, args.num_trials, args.ckpt_dir, output_dir)


if __name__ == "__main__":
    main()

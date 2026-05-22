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


DEFAULT_SEEDS = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]
DEFAULT_INACTS = [0, 12, 18]


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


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


@torch.no_grad()
def evaluate_condition(net, env, inact, num_trials, lip_l_order):
    config.inactivation_n_lip_l = inact
    config.inactivation_n_lip_r = 0
    config.inactivation_n_pfc = 0
    config.reset_fixed_lesion()
    if inact > 0:
        config._fixed_idx_lip_l = lip_l_order[:inact].clone()
    config.get_specs()  # materialize fixed mask for this condition

    trial_infos, _, _, _ = evaluation.evaluate_model(net, env, num_trials)
    s, p = evaluation.plot_psychometric_single(trial_infos)

    x, y = training.extract_xy_from_trial_infos(trial_infos)
    beta0, beta1, pse = training.fit_psychometric_logistic(x, y)

    return {
        "delta_t": s,
        "p_choice": p,
        "beta0_bias": beta0,
        "beta1_sensitivity": beta1,
        "pse": pse,
        "n_trials": int(len(y)),
    }


def run_seed(seed, inacts, num_trials, ckpt_dir, output_dir):
    set_seed(seed)
    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
    net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt)
    lip_l_order = torch.randperm(config.lip_size)

    ckpt = find_pretrained_ckpt(seed, ckpt_dir)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.eval()

    results = {}
    for inact in inacts:
        results[inact] = evaluate_condition(net, env, inact, num_trials, lip_l_order)
        print(
            f"[SEED {seed}] inact={inact:2d} "
            f"bias={results[inact]['beta0_bias']:+.3f} "
            f"sens={results[inact]['beta1_sensitivity']:+.4f} "
            f"pse={results[inact]['pse']:+.2f} "
            f"n={results[inact]['n_trials']}"
        )

    colors = {0: "black", 12: "C1", 18: "C3"}
    plt.figure(figsize=(7, 5))
    for inact in inacts:
        r = results[inact]
        label = (
            f"inact {inact}: "
            f"bias={r['beta0_bias']:+.2f}, sens={r['beta1_sensitivity']:+.4f}"
        )
        plt.plot(r["delta_t"], r["p_choice"], marker="o", color=colors.get(inact), label=label)

    plt.axhline(0.5, linestyle="--", color="gray", linewidth=1)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Δt (ms)")
    plt.ylabel("P(Contralateral choice)")
    plt.title(f"Seed {seed}: Psychometric under LIP-L inactivation")
    plt.legend(fontsize=9)
    plt.tight_layout()

    fig_path = os.path.join(output_dir, f"psychometric_seed{seed}.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    metrics_csv = os.path.join(output_dir, f"psychometric_metrics_seed{seed}.csv")
    with open(metrics_csv, "w") as f:
        f.write("seed,inact,beta0_bias,beta1_sensitivity,pse,n_trials,checkpoint\n")
        for inact in inacts:
            r = results[inact]
            f.write(
                f"{seed},{inact},{r['beta0_bias']},{r['beta1_sensitivity']},"
                f"{r['pse']},{r['n_trials']},{ckpt}\n"
            )

    curve_csv = os.path.join(output_dir, f"psychometric_curve_seed{seed}.csv")
    with open(curve_csv, "w") as f:
        f.write("seed,inact,delta_t,p_choice,beta0_bias,beta1_sensitivity,pse\n")
        for inact in inacts:
            r = results[inact]
            for dt, pp in zip(r["delta_t"], r["p_choice"]):
                f.write(
                    f"{seed},{inact},{float(dt)},{float(pp)},"
                    f"{r['beta0_bias']},{r['beta1_sensitivity']},{r['pse']}\n"
                )

    print(f"[SEED {seed}] saved figure: {fig_path}")
    return fig_path, metrics_csv, curve_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="Run only one seed")
    ap.add_argument(
        "--seeds",
        type=str,
        default="0,2,3,4,5,6,7,8,9,10",
        help="Comma-separated seeds when --seed is not used",
    )
    ap.add_argument("--inacts", type=str, default="0,12,18", help="Comma-separated inactivation counts")
    ap.add_argument("--num_trials", type=int, default=2000)
    ap.add_argument("--ckpt_dir", type=str, default="../rnns")
    ap.add_argument("--output_dir", type=str, default=None)
    args = ap.parse_args()

    seeds = [args.seed] if args.seed is not None else parse_int_list(args.seeds)
    inacts = parse_int_list(args.inacts)

    if args.output_dir is None:
        run_ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(args.ckpt_dir, f"psychometric_eval_{run_ts}")
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"Output dir: {output_dir}")
    print(f"Seeds: {seeds}")
    print(f"Inacts: {inacts}")

    for seed in seeds:
        run_seed(seed, inacts, args.num_trials, args.ckpt_dir, output_dir)


if __name__ == "__main__":
    main()

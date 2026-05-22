import argparse
import os
import random
import time

import numpy as np
import torch

import config
import models
import task
import training
import utils


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tail_eval_steps(total_steps, tail_span, interval):
    start = max(interval, total_steps - tail_span)
    return list(range(start, total_steps + 1, interval))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tail-span", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--num-trials", type=int, default=2000)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)

    config.batch_size = args.batch_size
    config.lr = args.lr
    config.n_train_steps = args.steps
    config.inactivation_n_lip_l = 0
    config.inactivation_n_lip_r = 0
    config.inactivation_n_pfc = 0
    config.reset_fixed_lesion()

    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
    net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt)
    dataset = task.batched_dataset_fn(env, config.batch_size)

    run_ts = time.strftime("%Y%m%d_%H%M%S")
    if args.output_dir is None:
        output_dir = os.path.join(
            "../rnns/no_inactivation_tail_eval",
            f"seed{args.seed}_{run_ts}",
        )
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    eval_steps = set(tail_eval_steps(args.steps, args.tail_span, args.eval_every))
    metrics_csv = os.path.join(output_dir, f"tail_metrics_seed{args.seed}.csv")
    metrics_fields = ["step", "beta0_bias", "beta1_sensitivity", "pse", "n_trials"]

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss(reduction="none")

    running_loss = 0.0
    start_time = time.time()
    print(
        f"[RUN] seed={args.seed} steps={args.steps} batch={args.batch_size} "
        f"lr={args.lr} eval_steps={sorted(eval_steps)}"
    )

    for i in range(args.steps):
        inputs, labels, mask = dataset()
        inputs = torch.from_numpy(inputs).float()
        labels = torch.from_numpy(labels.flatten()).long()
        mask = torch.from_numpy(mask).float().view(-1)

        optimizer.zero_grad()
        (_, _, out_pfc), _ = net(inputs)

        logits = out_pfc.view(-1, config.output_size)
        loss_vec = criterion(logits, labels)
        loss = (loss_vec * mask).sum() / mask.sum().clamp_min(1e-8)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item())
        step = i + 1

        if step in eval_steps:
            training.eval_and_log_psychometric(
                net,
                env,
                step=step,
                metrics_csv=metrics_csv,
                metrics_fields=metrics_fields,
                num_trials=args.num_trials,
            )

        if step % 100 == 0:
            avg_loss = running_loss / 100.0
            print(f"[TRAIN] step={step:5d} loss={avg_loss:.4f} time={time.time()-start_time:.1f}s")
            running_loss = 0.0

    params = {
        "lip": config.lip_size,
        "pfc": config.pfc_size,
        "lr": args.lr,
        "steps": args.steps,
        "batch": args.batch_size,
        "tail": args.tail_span,
    }
    ckpt_name = utils.make_ckpt_name("multiRNN_tail_eval", "time-delay", params, seed=args.seed)
    ckpt_path = os.path.join(output_dir, ckpt_name)
    torch.save(net.state_dict(), ckpt_path)

    manifest_path = os.path.join(output_dir, "run_manifest.txt")
    with open(manifest_path, "w") as f:
        f.write(f"seed={args.seed}\n")
        f.write(f"steps={args.steps}\n")
        f.write(f"batch_size={args.batch_size}\n")
        f.write(f"lr={args.lr}\n")
        f.write(f"tail_span={args.tail_span}\n")
        f.write(f"eval_every={args.eval_every}\n")
        f.write(f"num_trials={args.num_trials}\n")
        f.write(f"metrics_csv={metrics_csv}\n")
        f.write(f"final_ckpt={ckpt_path}\n")
        f.write(f"eval_steps={','.join(str(x) for x in sorted(eval_steps))}\n")

    if os.path.exists(metrics_csv):
        training.plot_bias_sens_from_csv(metrics_csv, output_dir)
        print(f"[PLOT] saved bias/sensitivity plots to {output_dir}")
    print(f"[DONE] metrics={metrics_csv} ckpt={ckpt_path}")


if __name__ == "__main__":
    main()

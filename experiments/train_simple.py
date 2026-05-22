import os, sys, argparse, time, torch, numpy as np, random
sys.path.append('../')

import task, models, evaluation, config, utils
import training_simple_version2 as training

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = torch.device("cpu")
    print(f"Using device: {device}")

    set_seed(args.seed)

    # --- build env ---
    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
    net = models.SimpleRNNDecision(
        input_size=3,
        hidden_size=128,
        output_size=3
    ).to(device)
    print(net)

    # --- dataset: make sure it can yield tensors on the right device ---
    dataset = task.batched_dataset_fn(env, config.batch_size)

    # --- train ---
    net = training.train_model(
        net,
        dataset,
        10000,
        lr=config.lr
    )

    # --- save ---
    save_dir = '../rnns/'
    os.makedirs(save_dir, exist_ok=True)
    params = {
        "hidden": 128,
        "lr": config.lr,
        "steps": 10000,
        "batch": config.batch_size,
        "out": 3,
    }
    fname = utils.make_ckpt_name("SimpleRNN", "time-delay", params, seed=args.seed)
    torch.save(net.state_dict(), os.path.join(save_dir, fname))
    print(f"Saved to {os.path.join(save_dir, fname)}")

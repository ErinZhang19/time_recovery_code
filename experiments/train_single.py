import os, sys, argparse, time, torch, numpy as np, random
sys.path.append('../')

import task, models, training, evaluation, config, utils

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--pretrained-path",
        default=None,
        help="Optional checkpoint to load before retraining.",
    )
    args = p.parse_args()
    device = torch.device("cpu")
    print(f"Using device: {device}")

    set_seed(args.seed)

    # --- build env & model ---
    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
    net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt).to(device)
    if args.pretrained_path:
        net.load_state_dict(torch.load(args.pretrained_path, map_location=device, weights_only=True))

    # --- dataset: make sure it can yield tensors on the right device ---
    dataset = task.batched_dataset_fn(env, config.batch_size)

    # --- train ---
    net = training.train_model_inactivation(
        net,
        dataset,
        config.n_train_steps,
        lr=config.lr
    )

    # --- save ---
    save_dir = '../rnns/'
    os.makedirs(save_dir, exist_ok=True)
    params = {
        "lip": config.lip_size,
        "pfc": config.pfc_size,
        "lr": config.lr,
        "steps": config.n_train_steps,
        "batch": config.batch_size,
    }
    fname = utils.make_ckpt_name("multiRNN", "time-delay", params, seed=args.seed)
    torch.save(net.state_dict(), os.path.join(save_dir, fname))
    print(f"Saved to {os.path.join(save_dir, fname)}")





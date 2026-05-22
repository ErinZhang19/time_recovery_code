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
        default="../rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed3_2025-12-07_14-58-23.pt",
        help="Checkpoint to load before recovery training.",
    )
    args = p.parse_args()
    device = torch.device("cpu")
    print(f"Using device: {device}")

    set_seed(args.seed)

    # --- build env & model ---
    env = task.time_delay_task(dt=config.dt, sigma=config.sigma)
    net = models.MultiRegionRNN(config.lip_size, config.pfc_size, dt=env.dt).to(device)
    print(net)

### Uncomment below when see the recovery steps ###
    pretrained_path = args.pretrained_path
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed0_2025-12-06_12-09-31.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed2_2025-12-07_12-31-49.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed3_2025-12-07_14-58-23.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed4_2025-12-07_18-57-39.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed5_2026-02-23_12-10-19.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed6_2026-02-23_12-16-41.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed7_2026-02-23_12-16-53.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed7_2026-02-23_12-16-53.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed8_2026-02-23_12-17-28.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed9_2026-02-23_12-17-49.pt
    # /rnns/multiRNN_time-delay_batch100_lip60_lr0.001_pfc60_steps10000_seed10_2026-02-23_12-18-11.pt
    net.load_state_dict(torch.load(pretrained_path, map_location=device, weights_only=True))

    config.n_train_steps=300
    # 12:20%; 18:30%
    config.inactivation_n_lip_l = 12
    config.inactivation_n_lip_r = 0
    config.inactivation_n_pfc   = 0
    config.reset_fixed_lesion()
    fixed_specs = config.get_specs()  # materialize one lesion mask for the whole run
    for sp in fixed_specs:
        n_units = 0 if sp.unit_idx is None else int(sp.unit_idx.numel())
        print(f"[LESION] {sp.region}: n={n_units}")

### end ###

    # --- dataset: make sure it can yield tensors on the right device ---
    dataset = task.batched_dataset_fn(env, config.batch_size)


    # --- train ---
    # change functions here
    # net = training.retrain_lesion_lip_l_pathway(
    net = training.retrain_lesion_bilateral_lip_internal(
        net,
        dataset,
        config.n_train_steps,
        lr=config.lr
    )
    # # --- save ---
    # save_dir = '../rnns/'
    # os.makedirs(save_dir, exist_ok=True)
    # params = {
    #     "lip": config.lip_size,
    #     "pfc": config.pfc_size,
    #     "lr": config.lr,
    #     "steps": config.n_train_steps,
    #     "batch": config.batch_size,
    # }
    # fname = utils.make_ckpt_name("multiRNN", "time-delay", params, seed=args.seed)
    # torch.save(net.state_dict(), os.path.join(save_dir, fname))
    # print(f"Saved to {os.path.join(save_dir, fname)}")

    # # --- save adaption --- 
    save_dir = '../rnns/'
    os.makedirs(save_dir, exist_ok=True)
    params = {
        "lip": config.lip_size,
        "pfc": config.pfc_size,
        "lr": config.lr,
        "steps": config.n_train_steps,
        "batch": config.batch_size,
        "lipl": config.inactivation_n_lip_l
    }
    fname = utils.make_ckpt_name("multiRNN", "time-delay-adpat", params, seed=args.seed)
    torch.save(net.state_dict(), os.path.join(save_dir, fname))
    print(f"Saved to {os.path.join(save_dir, fname)}")

    # import matplotlib.pyplot as plt
    # plt.plot(steps, accs)
    # plt.xlabel("step")
    # plt.ylabel("eval accuracy (lesion ON)")
    # plt.grid(True)
    # plt.savefig(os.path.join(save_dir, fname.replace(".pt", "_curve.png")), dpi=150)

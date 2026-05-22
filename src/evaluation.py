import numpy as np
import torch
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
import perturbation
import pandas as pd
import config

@torch.no_grad()
def evaluate_model(net, env, num_trials):
    env.reset()

    # Initialize variables for logging
    lip_r_dict = {}  # recording activity
    lip_l_dict = {}
    pfc_dict = {}
    trial_infos = {}  # recording trial information

    num_trial = num_trials
    specs = config.get_specs()

    for i in range(num_trial):
        # Neurogym boiler plate
        # Sample a new trial
        trial_info = env.new_trial()
        # Observation and groud-truth of this trial
        ob, gt = env.ob, env.gt
        last_t = ob.shape[0] - 1 
        # Convert to numpy, add batch dimension to input
        inputs = torch.from_numpy(ob[:, np.newaxis, :]).type(torch.float)
        
        # Run the network for one trial
        # inputs (SeqLen, Batch, InputSize)
        # action_pred (SeqLen, Batch, OutputSize)
        action_pred, rnn_activity = net(inputs, perturb_specs=specs)
        action_pred = action_pred[2]
        
        # Compute performance
        # First convert back to numpy
        action_pred = action_pred.detach().numpy()[:, 0, :]
        # Read out final choice at last time step
        # choice = np.argmax(action_pred[last_t, 1:])+1
        choice = np.argmax(action_pred[last_t, :])
        # Compare to ground truth
        correct = choice == gt[last_t]
        # delta_ts.append(trial_info["delta_t"])
        # choices.append(choice)
        
        # Record activity, trial information, choice, correctness
        lip_l_activity = rnn_activity[0][:, 0, :].detach().numpy()
        lip_r_activity = rnn_activity[1][:, 0, :].detach().numpy()
        pfc_activity = rnn_activity[2][:, 0, :].detach().numpy()
        lip_r_dict[i] = lip_r_activity
        lip_l_dict[i] = lip_l_activity
        pfc_dict[i] = pfc_activity
        trial_infos[i] = trial_info  # trial_info is a dictionary
        trial_infos[i].update({'choice': choice})
        trial_infos[i].update({'correct': correct})
        trial_infos[i]['ground_truth'] = gt[last_t]

    return trial_infos, lip_l_dict, lip_r_dict, pfc_dict  

def apply_PCA(dict, n_components=3):
    activity = np.concatenate(list(dict[i] for i in range(len(dict))), axis=0)
    pca = PCA(n_components=n_components)
    pca.fit(activity)  # activity (Time points, Neurons)
    return pca

def project_PCA(dict, n_components):
    pca = apply_PCA(dict, n_components)

    all_data = np.concatenate([dict[i] for i in range(len(dict))], axis=0)
    pca = PCA(n_components=n_components)
    pca.fit(all_data)

    # Project each trial
    projected_data = {}
    for i in range(len(dict)):
        projected_data[i] = pca.transform(dict[i])

    return projected_data

def average_trajectories(traj_list, n_points=100):
    all_interp = []
    for traj in traj_list:
        T = traj.shape[0]
        x_old = np.linspace(0, 1, T)
        x_new = np.linspace(0, 1, n_points)
        interp_func = interp1d(x_old, traj, axis=0, kind='linear', fill_value='extrapolate')
        all_interp.append(interp_func(x_new))
    return np.mean(all_interp, axis=0), all_interp

def plot_pca_trajectories_3d(group_dict, group_colors, group_labels, title='PCA Trajectories', n_interp_points=100, n_examples=5, elev=30, azim=-60, dir=None):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    for group_key, traj_list in group_dict.items():
        color = group_colors.get(group_key, 'gray')
        label = group_labels.get(group_key) if 'p' in group_key else None

        avg, interp_list = average_trajectories(traj_list, n_points=n_interp_points)
        ax.plot(avg[:, 0], avg[:, 1], avg[:, 2], color=color, linewidth=3, label=label)

        example_indices = np.random.choice(len(interp_list), min(n_examples, len(interp_list)), replace=False)
        for idx in example_indices:
            traj = interp_list[idx]
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, alpha=0.4, linewidth=1)

    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
    ax.set_zlabel('PC 3')
    ax.set_title(title)
    ax.legend(fontsize=12)
    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    if dir is not None:
        plt.savefig(dir, dpi=300)
    plt.show()  

import numpy as np
import plotly.graph_objects as go

def plot_pca_trajectories_3d_plotly(group_dict, group_colors, group_labels, title='PCA Trajectories', n_interp_points=100, n_examples=5, dir=None):
    fig = go.Figure()

    for group_key, traj_list in group_dict.items():
        color = group_colors.get(group_key, 'gray')
        label = group_labels.get(group_key, group_key)

        avg, interp_list = average_trajectories(traj_list, n_points=n_interp_points)
        fig.add_trace(go.Scatter3d(
            x=avg[:, 0], y=avg[:, 1], z=avg[:, 2],
            mode='lines',
            line=dict(color=color, width=6),
            name=label
        ))

        example_indices = np.random.choice(len(interp_list), min(n_examples, len(interp_list)), replace=False)
        for idx in example_indices:
            traj = interp_list[idx]
            fig.add_trace(go.Scatter3d(
                x=traj[:, 0], y=traj[:, 1], z=traj[:, 2],
                mode='lines',
                line=dict(color=color, width=1),
                opacity=0.3,
                showlegend=False
            ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='PC 1',
            yaxis_title='PC 2',
            zaxis_title='PC 3',
        ),
        width=800,
        height=600,
        showlegend=True
    )

    if dir is not None:
        fig.write_html(dir)
    fig.show()


def plot_pca_trajectories_2d(group_dict, group_colors, group_labels, title='PCA Trajectories', n_interp_points=100, n_examples=5, elev=30, azim=-60):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot()

    for group_key, traj_list in group_dict.items():
        color = group_colors.get(group_key, 'gray')
        label = group_labels.get(group_key, group_key)

        avg, interp_list = average_trajectories(traj_list, n_points=n_interp_points)
        ax.plot(avg[:, 0], avg[:, 1], color=color, linewidth=3, label=label)

        example_indices = np.random.choice(len(interp_list), min(n_examples, len(interp_list)), replace=False)
        for idx in example_indices:
            traj = interp_list[idx]
            ax.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.4, linewidth=1)

    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()  

def group_by_decision(pca, dict, trial_infos):
    group_0 = []
    group_1 = []
    selected_trials = np.arange(0, 500)
    for j in selected_trials:
        activity_pc = pca.transform(dict[j])[0:-1]  # (Time points, PCs)
        trial = trial_infos[j]
        if trial['ground_truth'] == 1:
            group_0.append(activity_pc)
        elif trial['ground_truth'] == 0:
            group_1.append(activity_pc)

    group_dict = {
        'left': group_0,
        'right': group_1
    }

    group_colors = {
        'left': 'red',
        'right': 'blue'
    }

    group_labels = {
        'left': 'Left',
        'right': 'Right'
    }

    return group_dict, group_colors, group_labels

def group_by_delta_t(pca, dict, trial_infos):
    groups = {
        'dt_p0': [],
        'dt_p30': [], 'dt_n30': [],
        'dt_p50': [], 'dt_n50': [],
        'dt_p100': [], 'dt_n100': [],
        'dt_p160': [], 'dt_n160': [],
        'dt_p240': [], 'dt_n240': [],
    }

    selected_trials = np.arange(0, 500)

    for j in selected_trials:
        activity_pc = pca.transform(dict[j])[0:-1]
        delta_t = trial_infos[j]['delta_t']
        if delta_t == 0:
            groups['dt_p0'].append(activity_pc)
        if delta_t == 30:
            groups['dt_p30'].append(activity_pc)
        elif delta_t == -30:
            groups['dt_n30'].append(activity_pc)
        elif delta_t == 50:
            groups['dt_p50'].append(activity_pc)
        elif delta_t == -50:
            groups['dt_n50'].append(activity_pc)
        elif delta_t == 100:
            groups['dt_p100'].append(activity_pc)
        elif delta_t == -100:
            groups['dt_n100'].append(activity_pc)
        elif delta_t == 160:
            groups['dt_p160'].append(activity_pc)
        elif delta_t == -160:
            groups['dt_n160'].append(activity_pc)
        elif delta_t == 240:
            groups['dt_p240'].append(activity_pc)
        elif delta_t == -240:
            groups['dt_n240'].append(activity_pc)

    # Same color for positive and negative deltas
    group_colors = {
        'dt_p0': 'black',
        'dt_p30': 'purple', 'dt_n30': 'purple',
        'dt_p50': 'blue',   'dt_n50': 'blue',
        'dt_p100': 'green', 'dt_n100': 'green',
        'dt_p160': 'orange','dt_n160': 'orange',
        'dt_p240': 'red',   'dt_n240': 'red',
    }

    group_labels = {
        'dt_p0': 'Δt = 0',
        'dt_p30': 'Δt = ±30',
        'dt_p50': 'Δt = ±50',
        'dt_p100': 'Δt = ±100',
        'dt_p160': 'Δt = ±160',
        'dt_p240': 'Δt = ±240',
    }

    return groups, group_colors, group_labels

def plot_psychometric(trials, choice_of_interest=1, title='Psychometric curve', figsize=(6,4), dir=None):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # trials: dict from your evaluate() with keys:
    #   'delta_t' (int), 'choice' (0/1/2), 'correct' (bool), 'ground_truth' (0/1 index)
    df = pd.DataFrame.from_dict(trials, orient='index')

    # Clean types
    df['delta_t'] = df['delta_t'].astype(int)
    df['choice'] = df['choice'].astype(int)

    # Keep only real responses (1 or 2). If you want to keep non-responses, handle separately.
    df = df[df['choice'].isin([1, 2])].copy()

    # Probability of picking the chosen label (default=2)
    df['picked'] = (df['choice'] == choice_of_interest).astype(float)

    grp = (df.groupby('delta_t')['picked']
             .mean()
             .reset_index(name=f'P(choice={choice_of_interest})')
             .sort_values('delta_t'))

    # Plot
    plt.figure(figsize=figsize)
    plt.scatter(grp['delta_t'], grp[f'P(choice={choice_of_interest})'], s=60)
    plt.axhline(0.5, linestyle='--', linewidth=1)
    plt.xlabel('Δt (ms)')
    plt.ylabel('P(Contralateral choices)')
    plt.title(title)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    if dir is not None:
        plt.savefig(dir, dpi=300, bbox_inches='tight')
    plt.show()

    return grp['delta_t'], grp[f'P(choice={choice_of_interest})']

def plot_psychometric_single(trials, choice_of_interest=1):
    import numpy as np
    import pandas as pd

    df = pd.DataFrame.from_dict(trials, orient='index')
    df['delta_t'] = df['delta_t'].astype(int)
    df['choice'] = df['choice'].astype(int)

    # Only valid actions 1 or 2
    df = df[df['choice'].isin([1, 2])].copy()

    df['picked'] = (df['choice'] == choice_of_interest).astype(float)

    grp = (df.groupby('delta_t')['picked']
             .mean()
             .reset_index(name='p')
             .sort_values('delta_t'))

    return grp['delta_t'].values, grp['p'].values
import importlib
import matplotlib.pyplot as plt
import numpy as np

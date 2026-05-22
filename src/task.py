
import gymnasium as gym
import neurogym as ngym
import numpy as np 
from utils import *
import config 

### initial version
class time_delay_task(ngym.core.TrialEnv):
    def __init__(self, dt=10, rewards=None, timing=None,
                 sigma=config.sigma, dim_ring=2):
        super().__init__(dt=dt)
        # The strength of evidence, modulated by stim_scale
        self.delta_t = 0
        self.delta_ts = np.array([0, 30, 50, 100, 160, 240])
        # self.sigma = sigma / np.sqrt(self.dt)  # Input noise
        self.sigma_bg = (0.01 * sigma) / np.sqrt(self.dt)  # Input noise
        self.sigma_sti =  sigma / np.sqrt(self.dt)

        # Rewards
        self.rewards = {'abort': -0.1, 'correct': +1., 'fail': 0.}
        if rewards:
            self.rewards.update(rewards)

        self.timing = {
            'fixation': 400,
            'stimulus': 730, # 300ms buffer added for jittering
            'delay': 1000,
            'decision': 200}
        if timing:
            self.timing.update(timing)

        self.abort = False

        self.choices = np.arange(dim_ring)

        name = {'fixation': 0, 'stimulus': range(1, dim_ring+1)}
        self.observation_space = ngym.spaces.Box(
            -np.inf, np.inf, shape=(1+dim_ring,), dtype=np.float32, name=name)
        name = {'fixation': 0, 'choice': range(1, dim_ring+1)}
        self.action_space = ngym.spaces.Discrete(1+dim_ring, name=name)

    def set_stimulus(self, stimulus, value=1):
        base_index = 30 + int(abs(self.delta_t) / self.dt)
        jitter = int(np.clip(self.rng.normal(loc=0, scale=3), -30, 30))
        jitter = 0
        delay_index = base_index + jitter

        if self.delta_t > 0:
            stimulus[30:, 0] += value
            stimulus[delay_index:, 1] += value
        elif self.delta_t < 0:
            stimulus[delay_index:, 0] += value
            stimulus[30:, 1] += value
        else:
            stimulus[30:, 0] += value
            stimulus[30:, 1] += value

        return stimulus

    def _new_trial(self, **kwargs):
        # Trial info

        self.timing['fixation'] = np.random.uniform(low=300, high=700)
        self.timing['delay'] = float(sample_truncated_exponential(t_min=1000, t_max=2000, lam=1.4))

        self.delta_t = self.rng.choice(self.delta_ts) * np.random.choice([-1,1])
        if self.delta_t > 0: ground_truth = 0
        elif self.delta_t < 0: ground_truth = 1
        elif self.delta_t == 0: ground_truth = np.random.choice([0,1])
    
        # Periods
        self.add_period(['fixation', 'stimulus', 'delay', 'decision'])

        # Observations
        self.add_ob(1, period=['fixation', 'stimulus', 'delay'], where='fixation')
        self.add_ob(self.set_stimulus, 'stimulus', where='stimulus')
        # self.add_randn(0, self.sigma, ['stimulus'], where='stimulus')
        self.add_randn(0, self.sigma_bg, ['fixation', 'delay', 'decision'])
        self.add_randn(0, self.sigma_sti, ['stimulus'], where='stimulus')

        # Ground truth
        self.set_groundtruth(ground_truth, period='decision', where='choice')

        trial = dict()
        trial['ground_truth'] = ground_truth
        trial['delta_t'] = self.delta_t 

        return trial

    def _step(self, action):
        new_trial = False
        reward = 0
        gt = self.gt_now
        # observations
        if self.in_period('fixation'):
            if action != 0:  # action = 0 means fixating
                new_trial = self.abort
                reward += self.rewards['abort']
        elif self.in_period('decision'):
            if action != 0:
                new_trial = True
                if action == gt:
                    reward += self.rewards['correct']
                    self.performance = 1
                else:
                    reward += self.rewards['fail']

        done = False 
        info = {'new_trial': new_trial, 'gt': gt}
        return self.ob_now, reward, done, info

### used to train simple rnn
# class time_delay_task(ngym.core.TrialEnv):
#     def __init__(self, dt=10, rewards=None, timing=None,
#                  sigma=0.05, dim_ring=2):
#         super().__init__(dt=dt)
#         # The strength of evidence, modulated by stim_scale
#         self.delta_t = 0
#         self.delta_ts = np.array([0, 30, 50, 100, 160, 240])
#         # simplify
#         # self.delta_ts = np.array([0, 30])
#         self.sigma_bg = (0.3 * sigma) / np.sqrt(self.dt)  # Input noise
#         self.sigma_sti =  sigma / np.sqrt(self.dt)


#         # Rewards
#         self.rewards = {'abort': -0.1, 'correct': +1., 'fail': 0.}
#         if rewards:
#             self.rewards.update(rewards)

#         self.timing = {
#             'fixation': 400,
#             'stimulus': 730, # 300ms buffer added for jittering
#             'delay': 1000,
#             'decision': 200}
#         if timing:
#             self.timing.update(timing)

#         self.abort = False

#         self.choices = np.arange(dim_ring)

#         name = {'fixation': 0, 'stimulus': range(1, dim_ring+1)}
#         self.observation_space = ngym.spaces.Box(
#             -np.inf, np.inf, shape=(1+dim_ring,), dtype=np.float32, name=name)
#         name = {'fixation': 0, 'choice': range(1, dim_ring+1)}
#         self.action_space = ngym.spaces.Discrete(1+dim_ring, name=name)

#     # def set_stimulus(self, stimulus, value=1):
#     #     base_index = 30 + int(abs(self.delta_t) / self.dt)
#     #     jitter = int(np.clip(self.rng.normal(loc=0, scale=3), -30, 30))
#     #     jitter = 0
#     #     delay_index = base_index + jitter

#     #     if self.delta_t > 0:
#     #         stimulus[30:, 0] += value
#     #         stimulus[delay_index:, 1] += value
#     #     elif self.delta_t < 0:
#     #         stimulus[delay_index:, 0] += value
#     #         stimulus[30:, 1] += value
#     #     else:
#     #         stimulus[30:, 0] += value
#     #         stimulus[30:, 1] += value

#     #     return stimulus
#     def set_stimulus(self, stimulus, value=1):
#         # Compute base index (always positive)
#         base_index = int(abs(self.delta_t) / self.dt)

#         # Add small jitter (Gaussian noise on timing)
#         jitter = int(self.rng.normal(loc=0, scale=3))
#         delay_index = max(0, min(stimulus.shape[0] - 1, base_index + jitter))

#         # Same logic as set_delay: shift which side activates first
#         if self.delta_t > 0:
#             # Positive delay: Left first, then Right
#             stimulus[:, 0] += value
#             stimulus[delay_index:, 1] += value
#         else:
#             # Negative delay: Right first, then Left
#             stimulus[delay_index:, 0] += value
#             stimulus[:, 1] += value

#         return stimulus

#     def _new_trial(self, **kwargs):
#         # Trial info

#         self.timing['fixation'] = np.random.uniform(low=300, high=700)
#         self.timing['delay'] = float(sample_truncated_exponential(t_min=1000, t_max=2000, lam=1.4))

#         # self.timing['delay'] = 0.0

#         self.delta_t = self.rng.choice(self.delta_ts) * np.random.choice([-1,1])
#         if self.delta_t > 0: ground_truth = 0
#         elif self.delta_t < 0: ground_truth = 1
#         elif self.delta_t == 0: ground_truth = np.random.choice([0,1])
    
#         # Periods
#         self.add_period(['fixation', 'stimulus', 'delay', 'decision'])

#         # Observations
#         self.add_ob(1, period=['fixation', 'stimulus', 'delay'], where='fixation')
#         self.add_ob(self.set_stimulus, 'stimulus', where='stimulus')
#         self.add_randn(0, self.sigma_bg, ['fixation', 'delay', 'decision'])
#         self.add_randn(0, self.sigma_sti, ['stimulus'], where='stimulus')

#         # Ground truth
#         self.set_groundtruth(ground_truth, period='decision', where='choice')

#         trial = dict()
#         trial['ground_truth'] = ground_truth
#         trial['delta_t'] = self.delta_t 

#         return trial

#     def _step(self, action):
#         new_trial = False
#         reward = 0
#         gt = self.gt_now
#         # observations
#         if self.in_period('fixation'):
#             if action != 0:  # action = 0 means fixating
#                 new_trial = self.abort
#                 reward += self.rewards['abort']
#         elif self.in_period('decision'):
#             if action != 0:
#                 new_trial = True
#                 if action == gt:
#                     reward += self.rewards['correct']
#                     self.performance = 1
#                 else:
#                     reward += self.rewards['fail']

#         done = False 
#         info = {'new_trial': new_trial, 'gt': gt}
#         return self.ob_now, reward, done, info
    

## class random_dot_motion_task(ngym.core.TrialEnv):
#     def __init__(self, dt=10, rewards=None, timing=None,
#                  sigma=config.sigma, dim_ring=2):
#         super().__init__(dt=dt)
#         self.sigma = sigma / np.sqrt(self.dt)  # Input noise
#         self.cohs = np.array([0, 6.4, 12.8, 25.6, 51.2])

#         # Rewards
#         self.rewards = {'abort': -0.1, 'correct': +1., 'fail': 0.}
#         if rewards:
#             self.rewards.update(rewards)

#         self.timing = {
#             'fixation': 700,
#             'stimulus': 2000, # 300ms buffer added for jittering
#             'delay': 0,
#             'decision': 100}
#         if timing:
#             self.timing.update(timing)

#         self.abort = False

#         self.theta = np.linspace(0, 2*np.pi, dim_ring+1)[:-1]
#         self.choices = np.arange(dim_ring)

#         name = {'fixation': 0, 'stimulus': range(1, dim_ring+1)}
#         self.observation_space = ngym.spaces.Box(
#             -np.inf, np.inf, shape=(1+dim_ring,), dtype=np.float32, name=name)
#         name = {'fixation': 0, 'choice': range(1, dim_ring+1)}
#         self.action_space = ngym.spaces.Discrete(1+dim_ring, name=name)

#     def _new_trial(self, **kwargs):
#         # self.timing['fixation'] = np.random.uniform(low=300, high=700)
#         # self.timing['delay'] = float(sample_truncated_exponential(t_min=1000, t_max=2000, lam=1.4))
#         # Trial info
#         trial = {
#             'ground_truth': self.rng.choice(self.choices),
#             'coh': self.rng.choice(self.cohs)
#         }
#         trial.update(kwargs)

#         coh = trial['coh']
#         ground_truth = trial['ground_truth']
#         stim_theta = self.theta[ground_truth]

#         # Periods
#         self.add_period(['fixation', 'stimulus', 'delay', 'decision'])

#         # Observations
#         self.add_ob(1, period=['fixation', 'stimulus', 'delay'], where='fixation')
#         stim = np.cos(self.theta - stim_theta) * (coh/200) + 0.5
#         self.add_ob(stim, 'stimulus', where='stimulus')
#         self.add_randn(0, self.sigma, ['stimulus'], where='stimulus')

#         # Ground truth
#         self.set_groundtruth(ground_truth, period='decision', where='choice')

#         return trial

#     def _step(self, action):
#         new_trial = False
#         reward = 0
#         gt = self.gt_now
#         # observations
#         if self.in_period('fixation'):
#             if action != 0:  # action = 0 means fixating
#                 new_trial = self.abort
#                 reward += self.rewards['abort']
#         elif self.in_period('decision'):
#             if action != 0:
#                 new_trial = True
#                 if action == gt:
#                     reward += self.rewards['correct']
#                     self.performance = 1
#                 else:
#                     reward += self.rewards['fail']

#         done = False 
#         info = {'new_trial': new_trial, 'gt': gt}
#         return self.ob_now, reward, done, info
    
from neurogym import spaces

class PerceptualDecisionMaking(ngym.core.TrialEnv):
    """Two-alternative forced choice task in which the subject has to
    integrate two stimuli to decide which one is higher on average.
    A noisy stimulus is shown during the stimulus period. The strength (
    coherence) of the stimulus is randomly sampled every trial. Because the
    stimulus is noisy, the agent is encouraged to integrate the stimulus
    over time.
    Args:
        cohs: list of float, coherence levels controlling the difficulty of
            the task
        sigma: float, input noise level
        dim_ring: int, dimension of ring input and output
    """
    metadata = {
        'paper_link': 'https://www.jneurosci.org/content/12/12/4745',
        'paper_name': '''The analysis of visual motion: a comparison of
        neuronal and psychophysical performance''',
        'tags': ['perceptual', 'two-alternative', 'supervised']
    }

    def __init__(self, dt=100, rewards=None, timing=None, cohs=None,
                 sigma=1.0, dim_ring=2):
        super().__init__(dt=dt)
        if cohs is None:
            self.cohs = np.array([0, 6.4, 12.8, 25.6, 51.2])
        else:
            self.cohs = cohs
        self.sigma = sigma / np.sqrt(self.dt)  # Input noise

        # Rewards
        self.rewards = {'abort': -0.1, 'correct': +1., 'fail': 0.}
        if rewards:
            self.rewards.update(rewards)

        self.timing = {
            'fixation': 1000,
            'stimulus': 1000,
            'delay': 0,
            'decision': 100}
        if timing:
            self.timing.update(timing)

        self.abort = False

        self.theta = np.linspace(0, 2*np.pi, dim_ring+1)[:-1]
        self.choices = np.arange(dim_ring)

        name = {'fixation': 0, 'stimulus': range(1, dim_ring+1)}
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(1+dim_ring,), dtype=np.float32, name=name)
        name = {'fixation': 0, 'choice': range(1, dim_ring+1)}
        self.action_space = spaces.Discrete(1+dim_ring, name=name)

    def _new_trial(self, **kwargs):
        """
        new_trial() is called when a trial ends to generate the next trial.
        The following variables are created:
            durations, which stores the duration of the different periods (in
            the case of perceptualDecisionMaking: fixation, stimulus and
            decision periods)
            ground truth: correct response for the trial
            coh: stimulus coherence (evidence) for the trial
            obs: observation
        """
        # Trial info
        trial = {
            'ground_truth': self.rng.choice(self.choices),
            'coh': self.rng.choice(self.cohs),
        }
        trial.update(kwargs)

        coh = trial['coh']
        ground_truth = trial['ground_truth']
        stim_theta = self.theta[ground_truth]

        # Periods
        self.add_period(['fixation', 'stimulus', 'delay', 'decision'])

        # Observations
        self.add_ob(1, period=['fixation', 'stimulus', 'delay'], where='fixation')
        stim = np.cos(self.theta - stim_theta) * (coh/200) + 0.5
        self.add_ob(stim, 'stimulus', where='stimulus')
        self.add_randn(0, self.sigma, 'stimulus', where='stimulus')

        # Ground truth
        self.set_groundtruth(ground_truth, period='decision', where='choice')

        return trial

    def _step(self, action):
        """
        _step receives an action and returns:
            a new observation, obs
            reward associated with the action, reward
            a boolean variable indicating whether the experiment has end, done
            a dictionary with extra information:
                ground truth correct response, info['gt']
                boolean indicating the end of the trial, info['new_trial']
        """
        new_trial = False
        # rewards
        reward = 0
        gt = self.gt_now
        # observations
        if self.in_period('fixation'):
            if action != 0:  # action = 0 means fixating
                new_trial = self.abort
                reward += self.rewards['abort']
        elif self.in_period('decision'):
            if action != 0:
                new_trial = True
                if action == gt:
                    reward += self.rewards['correct']
                    self.performance = 1
                else:
                    reward += self.rewards['fail']

        done = False 
        info = {'new_trial': new_trial, 'gt': gt}
        return self.ob_now, reward, done, info
    
def batched_dataset_fn(env, batch_size):
    def sample():
        obs_batch = []
        gt_batch = []
        lengths = []

        for _ in range(batch_size):
            env.new_trial()
            obs = env.ob  # (T, input_size)
            gt = env.gt   # (T,)
            obs_batch.append(obs)
            gt_batch.append(gt)
            lengths.append(len(obs))
        max_len = max(lengths)
        input_size = obs_batch[0].shape[1]

        obs_padded = np.zeros((max_len, batch_size, input_size), dtype=np.float32)
        gt_padded = np.zeros((max_len, batch_size), dtype=np.int64)
        mask = np.zeros((max_len, batch_size), dtype=np.float32)

        for i in range(batch_size):
            T = lengths[i]
            obs_padded[:T, i, :] = obs_batch[i]
            gt_padded[:T, i] = gt_batch[i]

            mask[:T, i] = 1.0  # Mark real time steps

            # mask only decision period
            # dec_idx = (gt_batch[i][:T] > 0)              # CHANGED
            # mask[:T, i] = dec_idx.astype(np.float32)     # CHANGED

        return obs_padded, gt_padded, mask
    return sample


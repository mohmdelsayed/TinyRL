import os, pickle, argparse
import numpy as np
import stream_x
import autograd as ag  # For building the network architecture
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import (
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)

class SampleMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, "float64")
        self.var = np.ones(shape, "float64")
        self.p = np.ones(shape, "float64")
        self.count = 0

    def update(self, x):
        if self.count == 0:
            self.mean = x
            self.p = np.zeros_like(x)
        self.mean, self.var, self.p, self.count = self.update_mean_var_count_from_moments(self.mean, self.p, self.count, x*1.0)

    def update_mean_var_count_from_moments(self, mean, p, count, sample):
        new_count = count + 1
        new_mean = mean + (sample - mean) / new_count
        p = p + (sample - mean) * (sample - new_mean)
        new_var = 1 if new_count < 2 else p / (new_count - 1)
        return new_mean, new_var, p, new_count

class NormalizeObservation(gym.Wrapper, gym.utils.RecordConstructorArgs):
    def __init__(self, env: gym.Env, epsilon: float = 1e-8):
        gym.utils.RecordConstructorArgs.__init__(self, epsilon=epsilon)
        gym.Wrapper.__init__(self, env)
        try:
            self.num_envs = self.get_wrapper_attr("num_envs")
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.num_envs = 1
            self.is_vector_env = False

        if self.is_vector_env:
            self.obs_stats = SampleMeanStd(shape=self.single_observation_space.shape)
        else:
            self.obs_stats = SampleMeanStd(shape=self.observation_space.shape)
        self.epsilon = epsilon

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        if self.is_vector_env:
            obs = self.normalize(obs)
        else:
            obs = self.normalize(np.array([obs]))[0]
        return obs, rews, terminateds, truncateds, infos

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.is_vector_env:
            return self.normalize(obs), info
        else:
            return self.normalize(np.array([obs]))[0], info

    def normalize(self, obs):
        self.obs_stats.update(obs)
        return (obs - self.obs_stats.mean) / np.sqrt(self.obs_stats.var + self.epsilon)

class ScaleReward(gym.core.Wrapper, gym.utils.RecordConstructorArgs):
    def __init__(self, env: gym.Env, gamma: float = 0.99, epsilon: float = 1e-8):
        gym.utils.RecordConstructorArgs.__init__(self, gamma=gamma, epsilon=epsilon)
        gym.Wrapper.__init__(self, env)
        try:
            self.num_envs = self.get_wrapper_attr("num_envs")
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.num_envs = 1
            self.is_vector_env = False
        self.reward_stats = SampleMeanStd(shape=())
        self.reward_trace = np.zeros(self.num_envs)
        self.gamma = gamma
        self.epsilon = epsilon

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        if not self.is_vector_env:
            rews = np.array([rews])
        term = terminateds or truncateds
        self.reward_trace = self.reward_trace * self.gamma * (1 - term) + rews
        rews = self.normalize(rews)
        if not self.is_vector_env:
            rews = rews[0]
        return obs, rews, terminateds, truncateds, infos

    def normalize(self, rews):
        self.reward_stats.update(self.reward_trace)
        return rews / np.sqrt(self.reward_stats.var + self.epsilon)

def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / max(1, duration)
    return max(slope * t + start_e, end_e)

def make_atari_env(env_name: str, render: bool, H: int, W: int, gamma: float):
    env = gym.make(env_name, render_mode='human') if render else gym.make(env_name)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    env = EpisodicLifeEnv(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = gym.wrappers.ResizeObservation(env, (H, W))
    env = gym.wrappers.GrayScaleObservation(env)
    env = NormalizeObservation(env)
    env = gym.wrappers.FrameStack(env, 2)
    env = ScaleReward(env, gamma=gamma)
    return env

def build_cnn_qnet(in_channels: int, in_h: int, in_w: int, n_actions: int, hidden_size: int = 64):
    """
    Build a CNN Q-network for Atari-style environments.
    
    Architecture:
    - Conv2D(2, 16, kernel=8, stride=5) -> LayerNorm -> LeakyReLU
    - Conv2D(16, 32, kernel=4, stride=3) -> LayerNorm -> LeakyReLU
    - Conv2D(32, 32, kernel=3, stride=2) -> LayerNorm -> LeakyReLU
    - Flatten
    - Linear(128, hidden_size) -> LayerNorm -> LeakyReLU
    - Linear(hidden_size, n_actions)
    
    Args:
        in_channels: Number of input channels (e.g., 2 for stacked frames)
        in_h: Input height
        in_w: Input width
        n_actions: Number of output actions
        hidden_size: Size of hidden layer (default 64)
        
    Returns:
        ag.Sequential: The Q-network
    """
    # Calculate spatial sizes after each convolution for 84x84 input:
    # After conv1 (8x8, stride=5): (84 - 8) / 5 + 1 = 16
    # After conv2 (4x4, stride=3): (16 - 4) / 3 + 1 = 5
    # After conv3 (3x3, stride=2): (5 - 3) / 2 + 1 = 2
    h1 = (in_h - 8) // 5 + 1
    w1 = (in_w - 8) // 5 + 1
    h2 = (h1 - 4) // 3 + 1
    w2 = (w1 - 4) // 3 + 1
    h3 = (h2 - 3) // 2 + 1
    w3 = (w2 - 3) // 2 + 1
    flat_size = 32 * h3 * w3  # 32 * 2 * 2 = 128
    
    qnet = ag.Sequential()
    # Conv block 1
    qnet.add(ag.Conv2D(in_channels, 16, 8, 5, 0))  # (B, 2, 84, 84) -> (B, 16, 16, 16)
    qnet.add(ag.LayerNorm())
    qnet.add(ag.LeakyReLU())
    # Conv block 2
    qnet.add(ag.Conv2D(16, 32, 4, 3, 0))           # (B, 16, 16, 16) -> (B, 32, 5, 5)
    qnet.add(ag.LayerNorm())
    qnet.add(ag.LeakyReLU())
    # Conv block 3
    qnet.add(ag.Conv2D(32, 32, 3, 2, 0))           # (B, 32, 5, 5) -> (B, 32, 2, 2)
    qnet.add(ag.LayerNorm())
    qnet.add(ag.LeakyReLU())
    # Flatten and FC layers
    qnet.add(ag.Flatten())                          # (B, 32, 2, 2) -> (B, 128)
    qnet.add(ag.Linear(flat_size, hidden_size))
    qnet.add(ag.LayerNorm())
    qnet.add(ag.LeakyReLU())
    qnet.add(ag.Linear(hidden_size, n_actions))
    
    return qnet

def main(env_name: str, seed: int, lr: float, gamma: float, lambda_: float, total_steps: int,
         epsilon_target: float, epsilon_start: float, exploration_fraction: float,
         kappa_value: float, debug: bool, overshooting_info: bool, render: bool = False,
         input_size: int = 84, hidden_size: int = 64):
    np.random.seed(seed)
    ag.manual_seed(seed)

    H, W = input_size, input_size
    env = make_atari_env(env_name, render, H, W, gamma)
    n_actions = env.action_space.n

    # Build network architecture in Python
    in_channels = 2  # 2 stacked frames
    qnet = build_cnn_qnet(in_channels, H, W, n_actions, hidden_size)

    # Create StreamQ agent with the network
    # n_obs is used for observation normalization - for CNN we pass flattened obs size
    # but since we normalize in the env wrapper, we just pass a dummy value
    agent = stream_x.StreamQ(
        n_obs=1,  # Not used when env does normalization
        n_actions=n_actions,
        lr=lr,
        gamma=gamma,
        lambda_=lambda_,
        kappa=kappa_value,
        epsilon_start=epsilon_start,
        epsilon_target=epsilon_target,
        exploration_fraction=exploration_fraction,
        total_steps=total_steps,
        overshooting_info=overshooting_info,
    )
    agent.set_model(qnet)

    if debug:
        print(f"seed: {seed} env: {env.spec.id}")

    returns, term_time_steps = [], []
    s, _ = env.reset(seed=seed)
    s = np.expand_dims(s, axis=0).astype(np.float32)

    episode_num = 1
    for t in range(1, total_steps + 1):
        # sample_action now returns (action, is_nongreedy) tuple
        a, is_nongreedy = agent.sample_action(s)
        s_prime, r, terminated, truncated, info = env.step(a)
        s_prime = np.expand_dims(s_prime, axis=0).astype(np.float32)
        done = terminated or truncated
        agent.update(s, int(a), float(r), s_prime, done, is_nongreedy)
        s = s_prime
        if done:
            if info and "episode" in info:
                if debug:
                    ep_ret = float(info['episode']['r'].item() if hasattr(info['episode']['r'], 'item') else info['episode']['r'])
                    epsilon = agent.get_epsilon()
                    print(f"Episodic Return: {ep_ret}, Time Step {t}, Episode Number {episode_num}, Epsilon {epsilon:.3f}")
                returns.append(float(info['episode']['r'].item() if hasattr(info['episode']['r'], 'item') else info['episode']['r']))
                term_time_steps.append(t)
            s, _ = env.reset()
            s = np.expand_dims(s, axis=0).astype(np.float32)
            episode_num += 1
    env.close()

    save_dir = f"data_stream_q_{env.spec.id}_lr{lr}_gamma{gamma}_lambda{lambda_}"
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f"seed_{seed}.pkl"), "wb") as f:
        pickle.dump((returns, term_time_steps, env_name), f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stream Q(λ) Atari via C++ bindings')
    parser.add_argument('--env_name', type=str, default='PongNoFrameskip-v4')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lambda', dest='lambda_', type=float, default=0.8)
    parser.add_argument('--epsilon_target', type=float, default=0.01)
    parser.add_argument('--epsilon_start', type=float, default=1.0)
    parser.add_argument('--exploration_fraction', type=float, default=0.2)
    parser.add_argument('--kappa_value', type=float, default=2.0)
    parser.add_argument('--total_steps', type=int, default=5_000_000)
    parser.add_argument('--input_size', type=int, default=84, help='Resize Atari frames to NxN (suggest 64 for speed)')
    parser.add_argument('--hidden_size', type=int, default=64, help='MLP hidden size after CNN')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--overshooting_info', action='store_true')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()

    main(args.env_name, args.seed, args.lr, args.gamma, args.lambda_, args.total_steps,
         args.epsilon_target, args.epsilon_start, args.exploration_fraction,
         args.kappa_value, args.debug, args.overshooting_info, args.render,
         input_size=args.input_size, hidden_size=args.hidden_size)
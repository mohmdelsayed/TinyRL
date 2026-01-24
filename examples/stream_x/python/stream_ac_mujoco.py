import os, pickle, argparse
import numpy as np
import autograd as ag
import stream_x
import gymnasium as gym

class AddTimeInfo(gym.core.Wrapper):
    """Append normalized time information to observation (style-aligned)."""
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.epi_time = -0.5
        # Fallback if spec or max episode steps missing
        if env.spec is not None and env.spec.max_episode_steps is not None:
            self.time_limit = env.spec.max_episode_steps
        else:  # reasonable default
            self.time_limit = 1000
        self.obs_space_size = self.observation_space.shape[0] + 1
        low = np.concatenate((self.observation_space.low, np.array([-np.inf]))) if isinstance(self.observation_space, gym.spaces.Box) else -np.inf * np.ones(self.obs_space_size)
        high = np.concatenate((self.observation_space.high, np.array([np.inf]))) if isinstance(self.observation_space, gym.spaces.Box) else np.inf * np.ones(self.obs_space_size)
        self.observation_space = gym.spaces.Box(low=low, high=high, shape=(self.obs_space_size,), dtype=np.float32)
        if not isinstance(self.action_space, (gym.spaces.Box, gym.spaces.Discrete)):
            raise ValueError("Unsupported action space")

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = np.concatenate((obs, np.array([self.epi_time])))
        self.epi_time += 1.0 / float(self.time_limit)
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.epi_time = -0.5
        obs = np.concatenate((obs, np.array([self.epi_time])))
        return obs, info


def main(env_name: str, seed: int, lr: float, gamma: float, lambda_: float, total_steps: int,
         entropy_coeff: float, kappa_policy: float, kappa_value: float, hidden_size: int,
         debug: bool, render: bool, overshooting_info: bool):
    # Seeding
    np.random.seed(seed)
    ag.manual_seed(seed)

    # Environment construction (style similar to reference)
    env = gym.make(env_name, render_mode='human') if render else gym.make(env_name)
    env = gym.wrappers.ClipAction(env)
    env = AddTimeInfo(env)

    n_obs, n_actions = env.observation_space.shape[0], env.action_space.shape[0]

    # Create agent
    agent = stream_x.ContinuousStreamAC(n_obs, lr, gamma, lambda_, kappa_policy, kappa_value, overshooting_info)
    
    # Define actor backbone: Linear -> LayerNorm -> LeakyReLU -> Linear -> LayerNorm -> LeakyReLU
    actor_backbone = ag.Sequential()
    actor_backbone.add(ag.Linear(n_obs, hidden_size, 0.9))
    actor_backbone.add(ag.LayerNorm())
    actor_backbone.add(ag.LeakyReLU())
    actor_backbone.add(ag.Linear(hidden_size, hidden_size, 0.9))
    actor_backbone.add(ag.LayerNorm())
    actor_backbone.add(ag.LeakyReLU())
    
    # Define mu head: Linear (outputs mean actions)
    mu_head = ag.Sequential()
    mu_head.add(ag.Linear(hidden_size, n_actions, 0.9))
    
    # Define std head: Linear -> Softplus (ensures positive std)
    std_head = ag.Sequential()
    std_head.add(ag.Linear(hidden_size, n_actions, 0.9))
    std_head.add(ag.Softplus())
    
    # Define critic network: Linear -> LayerNorm -> LeakyReLU -> Linear -> LayerNorm -> LeakyReLU -> Linear
    critic = ag.Sequential()
    critic.add(ag.Linear(n_obs, hidden_size, 0.9))
    critic.add(ag.LayerNorm())
    critic.add(ag.LeakyReLU())
    critic.add(ag.Linear(hidden_size, hidden_size, 0.9))
    critic.add(ag.LayerNorm())
    critic.add(ag.LeakyReLU())
    critic.add(ag.Linear(hidden_size, 1, 0.9))
    
    # Set the model
    agent.set_model(actor_backbone, mu_head, std_head, critic)

    # Rollout loop
    returns, term_time_steps = [], []
    episodic_return = 0.0
    state, _ = env.reset(seed=seed)
    state = state.reshape(1, -1)
    state = agent.normalize_observation(state)

    for t in range(1, total_steps + 1):
        state = state.reshape(1, -1)
        action = agent.sample_action(ag.Tensor(state, False, "state"))
        next_state, reward, terminated, truncated, info = env.step(action.data.flatten())
        next_state = next_state.reshape(1, -1)
        next_state = agent.normalize_observation(next_state)
        scaled_reward = agent.scale_reward(reward, terminated or truncated)
        agent.update(
            ag.Tensor(state, False, "state"),
            action,
            ag.Tensor(np.array([[scaled_reward]]), False, "reward"),
            ag.Tensor(next_state, False, "next_state"),
            terminated or truncated,
            entropy_coeff,
        )
        state = next_state.squeeze()
        episodic_return += reward

        if terminated or truncated:
            if debug:
                print("Episodic Return: {}, Time Step {}".format(episodic_return, t))
            returns.append(episodic_return)
            term_time_steps.append(t)
            episodic_return = 0.0
            terminated, truncated = False, False
            state, _ = env.reset()
            state = state.reshape(1, -1)
            state = agent.normalize_observation(state)

    env.close()

    # Persist results (style aligned with reference naming)
    save_dir = f"data_stream_ac_{env_name}_lr{lr}_gamma{gamma}_lambda{lambda_}_entropy_coeff{entropy_coeff}"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    with open(os.path.join(save_dir, f"seed_{seed}.pkl"), "wb") as f:
        pickle.dump((returns, term_time_steps, env_name), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Minimal Stream AC(λ) Mujoco style-aligned example')
    parser.add_argument('--env_name', type=str, default='HalfCheetah-v4')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lambda', dest='lambda_', type=float, default=0.8)
    parser.add_argument('--total_steps', type=int, default=2_000_000)
    parser.add_argument('--entropy_coeff', type=float, default=0.01)
    parser.add_argument('--kappa_policy', type=float, default=3.0)
    parser.add_argument('--kappa_value', type=float, default=2.0)
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--overshooting_info', action='store_true')
    args = parser.parse_args()

    main(args.env_name, args.seed, args.lr, args.gamma, args.lambda_, args.total_steps,
         args.entropy_coeff, args.kappa_policy, args.kappa_value, args.hidden_size,
         args.debug, args.render, args.overshooting_info)

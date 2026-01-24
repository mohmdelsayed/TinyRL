#include "src/stream_ac_discrete.h"
#include "src/cartpole.h"
#include <matrix.h>
#include <iostream>

int main() {
    ag::manual_seed(42);
    std::cout << "Initializing Discrete CartPole Environment..." << std::endl;
    CartPoleEnvDiscrete env;
    
    // Environment dimensions
    int n_obs = 4;
    int n_actions = 2;
    int hidden_size = 128;
    
    // Create agent
    DiscreteStreamAC ac(n_obs, n_actions);
    
    // Define actor network: Linear -> LayerNorm -> LeakyReLU -> Linear -> Softmax
    nn::Sequential actor;
    actor.add(nn::Linear(n_obs, hidden_size, 0.9f));
    actor.add(nn::LayerNorm());
    actor.add(nn::LeakyReLU());
    actor.add(nn::Linear(hidden_size, n_actions, 0.9f));
    actor.add(nn::Softmax());
    
    // Define critic network: Linear -> LayerNorm -> LeakyReLU -> Linear
    nn::Sequential critic;
    critic.add(nn::Linear(n_obs, hidden_size, 0.9f));
    critic.add(nn::LayerNorm());
    critic.add(nn::LeakyReLU());
    critic.add(nn::Linear(hidden_size, 1, 0.9f));
    
    // Set the model
    ac.set_model(actor, critic);

    ag::Matrix state = env.reset();
    state = ac.normalize_observation(state);
    int total_steps = 100000;

    ag::Float episodic_return = 0.0;
    for (int step = 0; step < total_steps; step++) {
        ag::Tensor state_tensor(state, false);
        ag::Tensor action_idx = ac.sample_action(state_tensor);
        int a = static_cast<int>(action_idx.item());

        auto [next_state, reward, terminated, truncated] = env.step(a);

        next_state = ac.normalize_observation(next_state);
        auto scaled_reward = ac.scale_reward(reward, terminated || truncated);
        ag::Tensor reward_tensor(ag::Matrix::Constant(1, 1, scaled_reward), false);
        ag::Tensor next_state_tensor(next_state, false);

        ac.update(state_tensor, action_idx, reward_tensor, next_state_tensor, terminated || truncated);

        state = next_state;
        episodic_return += reward;

        if (terminated || truncated) {
            std::cout << "Episodic return of " << episodic_return << " at step " << step << std::endl;
            state = env.reset();
            state = ac.normalize_observation(state);
            episodic_return = 0.0;
        }
    }

    return 0;
}

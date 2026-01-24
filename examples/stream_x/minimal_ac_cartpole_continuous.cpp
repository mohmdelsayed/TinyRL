#include "src/stream_ac_continuous.h"
#include "src/cartpole.h"
#include <matrix.h>
#include <iostream>
#include <cassert>

int main() {      

    ag::manual_seed(42);
    std::cout << "Initializing CartPole Environment..." << std::endl;
    CartPoleEnvContinuous env;
    
    // Environment dimensions
    int n_obs = 4;
    int n_actions = 1;
    int hidden_size = 128;
    
    // Create agent
    ContinuousStreamAC ac(n_obs);
    
    // Define actor backbone: Linear -> LayerNorm -> LeakyReLU
    nn::Sequential actor_backbone;
    actor_backbone.add(nn::Linear(n_obs, hidden_size, 0.9f));
    actor_backbone.add(nn::LayerNorm());
    actor_backbone.add(nn::LeakyReLU());
    
    // Define mu head: Linear (outputs mean actions)
    nn::Sequential mu_head;
    mu_head.add(nn::Linear(hidden_size, n_actions, 0.9f));
    
    // Define std head: Linear -> Softplus (ensures positive std)
    nn::Sequential std_head;
    std_head.add(nn::Linear(hidden_size, n_actions, 0.9f));
    std_head.add(nn::Softplus());
    
    // Define critic network: Linear -> LayerNorm -> LeakyReLU -> Linear
    nn::Sequential critic;
    critic.add(nn::Linear(n_obs, hidden_size, 0.9f));
    critic.add(nn::LayerNorm());
    critic.add(nn::LeakyReLU());
    critic.add(nn::Linear(hidden_size, 1, 0.9f));
    
    // Set the model
    ac.set_model(actor_backbone, mu_head, std_head, critic);

    ag::Matrix state = env.reset();
    state = ac.normalize_observation(state);
    int total_steps = 100000;

    ag::Float episodic_return = 0.0;
    for (int step = 0; step < total_steps; step++) {
        ag::Tensor state_tensor(state, false);
    ag::Tensor action = ac.sample_action(state_tensor);

    auto [next_state, reward, terminated, truncated] = env.step(action.item());

        next_state = ac.normalize_observation(next_state);

        auto scaled_reward = ac.scale_reward(reward, terminated || truncated);
        ag::Tensor reward_tensor(ag::Matrix::Constant(1, 1, scaled_reward), false);
        ag::Tensor next_state_tensor(next_state, false);
        
        ac.update(state_tensor, action, reward_tensor, next_state_tensor, terminated || truncated);

        state = next_state;
        episodic_return += reward;

        if (terminated || truncated) {
            std::cout << "Episodic return of " << episodic_return << " at step " << step << std::endl;
            state = env.reset(); // Reset the environment for the next episode
            state = ac.normalize_observation(state);
            episodic_return = 0.0;
        }
    }

    return 0;
}

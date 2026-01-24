#include "src/stream_sarsa.h"
#include "src/cartpole.h"
#include <matrix.h>
#include <iostream>

int main() {
    ag::manual_seed(123);
    std::cout << "Initializing CartPole (discrete) with StreamSARSA..." << std::endl;
    CartPoleEnvDiscrete env;

    nn::Sequential qnet;
    qnet.add(nn::Linear(4, 128, 0.9f));
    qnet.add(nn::LayerNorm());
    qnet.add(nn::LeakyReLU());
    qnet.add(nn::Linear(128, 128, 0.9f));
    qnet.add(nn::LayerNorm());
    qnet.add(nn::LeakyReLU());
    qnet.add(nn::Linear(128, 2, 0.9f));

    const int total_steps = 100000;
    // n_obs=4, n_actions=2, lr=1.0, gamma=0.99, lambda=0.8, kappa=2.0,
    // epsilon_start=1.0, epsilon_target=0.01, exploration_fraction=0.05
    StreamSARSA agent(4, 2, 1.0f, 0.99f, 0.8f, 2.0f,
                              1.0f, 0.01f, 0.05f, total_steps);
    agent.set_model(qnet);

    ag::Matrix state = env.reset();
    state = agent.normalize_observation(state);
    ag::Float episodic_return = 0.0;

    // SARSA needs to track the current action for the update
    ag::Tensor s(state, false);
    int action = agent.sample_action(s);  // Uses internal epsilon schedule

    for (int step = 0; step < total_steps; ++step) {
        auto [next_state, reward, terminated, truncated] = env.step(action);

        next_state = agent.normalize_observation(next_state);
        ag::Tensor sn(next_state, false);
        
        // Select next action (SARSA on-policy) - uses internal epsilon schedule
        int next_action = agent.sample_action(sn);
        
        auto scaled_reward = agent.scale_reward(reward, terminated || truncated);
        
        // SARSA update: uses the actual next action, resets traces only on done
        agent.update(s, action, static_cast<float>(scaled_reward), sn, next_action, 
                     terminated || truncated);

        // Transition to next step
        s = sn;
        state = next_state;
        action = next_action;
        
        episodic_return += reward;
        if (terminated || truncated) {
            std::cout << "Episode return: " << episodic_return 
                      << " at step " << step 
                      << " (epsilon=" << agent.get_epsilon() << ")" << std::endl;
            state = env.reset();
            state = agent.normalize_observation(state);
            s = ag::Tensor(state, false);
            action = agent.sample_action(s);
            episodic_return = 0.0;
        }
    }

    return 0;
}

#include "src/pong.h"
#include "src/stream_q.h"
#include "src/data_normalizer.h"
#include <module.h>
#include <layers.h>
#include <matrix.h>
#include <iostream>
#include <iomanip>
#include <deque>

/**
 * Minimal Visual Pong using StreamQ agent
 * 
 * Uses PongEnv with 42x42 grayscale frames stacked 2-deep.
 * Good for testing visual RL with CNNs.
 */

// Frame stacker with running normalization using NormalizeObservation
class FrameStack {
public:
    FrameStack(int n = 2, int h = 42, int w = 42, float eps = 1e-8f) 
        : n_(n), h_(h), w_(w), normalizer_(h, w, eps) { reset(); }
    
    void reset() {
        frames_.clear();
        for (int i = 0; i < n_; ++i)
            frames_.push_back(ag::Matrix::Zeros(h_, w_));
        // Don't reset normalizer stats - keep learning across episodes
    }
    
    // Add frame, normalize using running stats, return stacked frames
    ag::Matrix add(const ag::Matrix& frame) {
        // Reshape from (1, 1, h, w) to (h, w, 1, 1) for NormalizeObservation
        ag::Matrix frame_hw(h_, w_);
        for (int r = 0; r < h_; ++r)
            for (int c = 0; c < w_; ++c)
                frame_hw(r, c, 0, 0) = frame(0, 0, r, c);
        
        // Normalize (updates running stats) and store
        frames_.pop_front();
        frames_.push_back(normalizer_.normalize(frame_hw));
        
        // Stack into output (1, n, h, w)
        ag::Matrix out({1, n_, h_, w_});
        for (int i = 0; i < n_; ++i)
            for (int r = 0; r < h_; ++r)
                for (int c = 0; c < w_; ++c)
                    out(0, i, r, c) = frames_[i](r, c, 0, 0);
        return out;
    }
    
private:
    int n_, h_, w_;
    NormalizeObservation normalizer_;
    std::deque<ag::Matrix> frames_;
};

int main() {
    std::cout << "=== Minimal Visual Pong Test (42x42) ===\n" << std::endl;
    
    // Training parameters
    constexpr int total_steps = 1000000;
    constexpr int frame_h = 42, frame_w = 42, num_frames = 2;
    constexpr int n_actions = PongEnv::num_actions();
    constexpr int hidden_size = 64;
    
    // Environment
    PongEnv env(/*max_score=*/21, /*frame_skip=*/4, /*sticky_prob=*/0.0f, 
                /*resolution=*/frame_h, /*difficulty=*/Difficulty::Easy);
    FrameStack frames(num_frames, frame_h, frame_w);
    
    // StreamQ agent with Q(λ) learning
    // Note: state_dim not used for CNNs, just for eligibility trace sizing
    constexpr int state_dim = num_frames * frame_h * frame_w;
    StreamQ agent(state_dim, n_actions,
                  /*lr=*/1.0f, /*gamma=*/0.99f,
                  /*lambda=*/0.8f, /*kappa=*/2.0f,
                  /*eps_start=*/1.0f, /*eps_target=*/0.01f,
                  /*exploration_fraction=*/0.5f, total_steps);
    
    // Network architecture for 42x42 input:
    // Conv2d(2, 8, 5, stride=3)   -> 13x13x8
    // Conv2d(8, 16, 3, stride=2)  -> 6x6x16
    // Conv2d(16, 16, 3, stride=2) -> 2x2x16 = 64
    // Linear(64, 64) -> Linear(64, n_actions)
    nn::Sequential model;
    model.add(nn::Conv2D(num_frames, 8, 5, 3, 0, 0.9f));   // -> 13x13x8
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Conv2D(8, 16, 3, 2, 0, 0.9f));           // -> 6x6x16
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Conv2D(16, 16, 3, 2, 0, 0.9f));          // -> 2x2x16 = 64
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Flatten());
    model.add(nn::Linear(64, hidden_size, 0.9f));
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Linear(hidden_size, n_actions, 0.9f));
    agent.set_model(model);
    
    // Training state
    std::deque<float> returns;
    float ep_ret = 0, best_avg = -21.0f, best_return = -21.0f;
    int ep = 0, win_count = 0;
    
    // Initialize
    frames.reset();
    ag::Matrix state = frames.add(env.reset());
    
    std::cout << "Training visual agent (84x84 x " << num_frames << " frames)..." << std::endl;
    std::cout << "Target: Win a game (return > 0)" << std::endl;
    std::cout << std::string(60, '-') << std::endl;
    
    for (int step = 0; step < total_steps; ++step) {
        ag::Tensor state_t(state, false);
        auto [action, is_nongreedy] = agent.sample_action(state_t);
        
        auto [next_frame, reward, done, truncated] = env.step(action);
        ag::Matrix next_state = frames.add(next_frame);
        ag::Tensor next_state_t(next_state, false);
        
        float scaled_r = agent.scale_reward(reward, done);
        agent.update(state_t, action, scaled_r, next_state_t, done, is_nongreedy);
        
        state = next_state;
        ep_ret += reward;
        
        if (done) {
            ep++;
            returns.push_back(ep_ret);
            if (returns.size() > 100) returns.pop_front();
            
            float avg = 0;
            for (float r : returns) avg += r;
            avg /= returns.size();
            
            if (ep_ret > best_return) best_return = ep_ret;
            if (avg > best_avg) best_avg = avg;
            if (ep_ret > 0) win_count++;
            
            // Log milestones
            bool milestone = (ep % 5 == 0);
            if (milestone) {
                std::cout << "Ep " << std::setw(5) << ep 
                          << " | step=" << std::setw(7) << step
                          << " | ret=" << std::setw(3) << (int)ep_ret 
                          << " | avg100=" << std::fixed << std::setprecision(1) << std::setw(6) << avg
                          << " | best=" << (int)best_return
                          << " | wins=" << win_count
                          << " | eps=" << std::setprecision(3) << agent.get_epsilon();
                if (ep_ret >= 15) std::cout << " 🔥";
                if (ep_ret == 21) std::cout << " 🏆 PERFECT GAME!";
                std::cout << std::endl;
            }
            
            // Reset for next episode
            frames.reset();
            state = frames.add(env.reset());
            ep_ret = 0;
        }
    }
    
    std::cout << "\n=== Final Stats ===" << std::endl;
    std::cout << "Episodes: " << ep << std::endl;
    std::cout << "Best Return: " << (int)best_return << std::endl;
    std::cout << "Best Avg(100): " << best_avg << std::endl;
    std::cout << "Total Wins: " << win_count << std::endl;
    return 0;
}

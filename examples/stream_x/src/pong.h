#pragma once

#include <random>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <matrix.h>

/**
 * Pong Environment
 * 
 * A simple Pong game environment for reinforcement learning.
 * 
 * Actions (Discrete 3):
 *   0 = NOOP - No movement
 *   1 = UP   - Move paddle up
 *   2 = DOWN - Move paddle down
 * 
 * Rewards:
 *   +1 when opponent misses (player scores)
 *   -1 when player misses (opponent scores)
 *    0 otherwise
 * 
 * Termination:
 *   Episode ends when either player reaches max_score (default 21)
 *   or max steps reached (truncation)
 */

// Difficulty levels affecting opponent AI
enum class Difficulty {
    Easy,    // Very slow, inaccurate opponent - good for initial learning
    Medium,  // Moderate speed and accuracy
    Hard,    // Fast, accurate opponent
    Atari    // Matches original Atari Pong difficulty
};

class PongEnv {
public:
    //=========================================================================
    // Constants - Native 42x42 game arena
    //=========================================================================
    
    // Screen dimensions (native 42x42)
    static constexpr int SCREEN_WIDTH = 42;
    static constexpr int SCREEN_HEIGHT = 42;
    
    // Output resolution options for visual observations
    static constexpr int RES_42x42 = 42;
    static constexpr int RES_21x21 = 21;
    
    // Game physics (scaled for 42x42)
    static constexpr float PADDLE_HEIGHT = 6.0f;
    static constexpr float PADDLE_WIDTH = 2.0f;
    static constexpr float BALL_SIZE = 1.0f;
    static constexpr float PADDLE_SPEED = 1.0f;
    static constexpr float BALL_SPEED_X = 0.75f;
    static constexpr float BALL_SPEED_Y = 0.6f;
    
    // Paddle X positions (centered so paddles touch edges)
    static constexpr float PLAYER_X = 1.0f;
    
    // Episode limits
    static constexpr int MAX_STEPS_PER_EPISODE = 10000;
    
    // Action space
    static constexpr int NUM_ACTIONS = 3;

    //=========================================================================
    // Constructor
    //=========================================================================
    
    PongEnv(int max_score = 21, int frame_skip = 1, 
            float sticky_action_prob = 0.0f, int output_resolution = RES_42x42,
            Difficulty difficulty = Difficulty::Easy)
        : width_(SCREEN_WIDTH), height_(SCREEN_HEIGHT), 
          max_score_(max_score), frame_skip_(frame_skip),
          sticky_action_prob_(sticky_action_prob), output_resolution_(output_resolution),
          difficulty_(difficulty), opponent_x_(SCREEN_WIDTH - 1.0f - PADDLE_WIDTH/2),
          noise_dist_(-0.02f, 0.02f), uniform_dist_(0.0f, 1.0f), 
          last_action_(0) {
        reset();
    }

    //=========================================================================
    // Core API
    //=========================================================================
    
    // Reset environment and return initial observation
    ag::Matrix reset() {
        reset_physics();
        return get_observation();
    }
    
    // Lightweight reset - just state, no observation (for RAM mode)
    void reset_physics() {
        player_y_ = height_ / 2.0f;
        opponent_y_ = height_ / 2.0f;
        player_score_ = 0;
        opponent_score_ = 0;
        step_count_ = 0;
        last_action_ = 0;
        reset_ball();
    }
    
    // Take action and return (observation, reward, terminated, truncated)
    std::tuple<ag::Matrix, float, bool, bool> step(int action) {
        auto [reward, terminated, truncated] = step_physics(action);
        return {get_observation(), reward, terminated, truncated};
    }
    
    // Lightweight step - just physics, no observation (for RAM mode)
    std::tuple<float, bool, bool> step_physics(int action) {
        // Sticky actions (for ALE v5 compatibility)
        if (sticky_action_prob_ > 0.0f && uniform_dist_(rng_) < sticky_action_prob_) {
            action = last_action_;
        }
        last_action_ = action;
        
        // Frame skipping
        float total_reward = 0.0f;
        bool terminated = false;
        bool truncated = false;
        
        for (int i = 0; i < frame_skip_; ++i) {
            auto [reward, term, trunc] = step_single_frame(action);
            total_reward += reward;
            terminated = term;
            truncated = trunc;
            if (terminated || truncated) break;
        }
        
        return {total_reward, terminated, truncated};
    }
    
    // Get current visual observation
    ag::Matrix get_observation() const {
        return (output_resolution_ == RES_42x42) ? 
               get_observation_42x42() : get_observation_21x21();
    }

    //=========================================================================
    // State Accessors (for RAM observations and visualization)
    //=========================================================================
    
    float get_ball_x() const { return ball_x_; }
    float get_ball_y() const { return ball_y_; }
    float get_ball_vx() const { return ball_vx_; }
    float get_ball_vy() const { return ball_vy_; }
    float get_player_y() const { return player_y_; }
    float get_opponent_y() const { return opponent_y_; }
    
    int get_player_score() const { return player_score_; }
    int get_opponent_score() const { return opponent_score_; }
    int get_step_count() const { return step_count_; }
    
    int get_width() const { return width_; }
    int get_height() const { return height_; }
    
    static constexpr int num_actions() { return NUM_ACTIONS; }

    //=========================================================================
    // Opponent Control (for AI vs AI or human play)
    //=========================================================================
    
    // Set opponent action manually (disables AI for this step)
    void set_opponent_action(int action) {
        int dir = map_action(action);
        if (dir == 1) opponent_y_ -= PADDLE_SPEED;      // UP
        else if (dir == 2) opponent_y_ += PADDLE_SPEED; // DOWN
        clamp_paddle(opponent_y_);
    }

    //=========================================================================
    // Debug
    //=========================================================================
    
    void render() const {
        std::cout << "Pong | Score: " << player_score_ << "-" << opponent_score_ 
                  << " | Ball: (" << ball_x_ << "," << ball_y_ << ")"
                  << " | Player Y: " << player_y_ << std::endl;
    }

private:
    //=========================================================================
    // Internal Methods
    //=========================================================================
    
    // Map action: 0=NOOP, 1=UP, 2=DOWN
    int map_action(int action) const {
        return (action >= 0 && action <= 2) ? action : 0;
    }
    
    void clamp_paddle(float& y) const {
        y = std::max(PADDLE_HEIGHT / 2.0f, std::min(y, height_ - PADDLE_HEIGHT / 2.0f));
    }
    
    void reset_ball() {
        ball_x_ = width_ / 2.0f;
        ball_y_ = height_ / 2.0f;
        ball_vx_ = (uniform_dist_(rng_) < 0.5f) ? BALL_SPEED_X : -BALL_SPEED_X;
        ball_vy_ = BALL_SPEED_Y * (uniform_dist_(rng_) * 3.0f - 1.5f);
    }
    
    void update_opponent_ai() {
        // Difficulty-based AI parameters
        float speed_toward, speed_away, deadzone, noise_scale;
        
        switch (difficulty_) {
            case Difficulty::Easy:
                speed_toward = 0.5f;   speed_away = 0.2f;
                deadzone = 8.0f;       noise_scale = 30.0f;
                break;
            case Difficulty::Medium:
                speed_toward = 0.7f;   speed_away = 0.4f;
                deadzone = 5.0f;       noise_scale = 15.0f;
                break;
            case Difficulty::Hard:
                speed_toward = 0.9f;   speed_away = 0.6f;
                deadzone = 3.0f;       noise_scale = 8.0f;
                break;
            case Difficulty::Atari:
            default:
                speed_toward = 1.0f;   speed_away = 0.85f;
                deadzone = 2.0f;       noise_scale = 3.0f;
                break;
        }
        
        float target_y = ball_y_ + noise_dist_(rng_) * noise_scale;
        float speed_mult = (ball_vx_ > 0) ? speed_toward : speed_away;
        
        if (opponent_y_ < target_y - deadzone) {
            opponent_y_ += PADDLE_SPEED * speed_mult;
        } else if (opponent_y_ > target_y + deadzone) {
            opponent_y_ -= PADDLE_SPEED * speed_mult;
        }
        clamp_paddle(opponent_y_);
    }
    
    std::tuple<float, bool, bool> step_single_frame(int action) {
        step_count_++;
        
        // Player movement
        int dir = map_action(action);
        if (dir == 1) player_y_ -= PADDLE_SPEED;
        else if (dir == 2) player_y_ += PADDLE_SPEED;
        clamp_paddle(player_y_);
        
        // Opponent AI
        update_opponent_ai();
        
        // Ball physics
        ball_x_ += ball_vx_;
        ball_y_ += ball_vy_;
        
        // Wall bounces (top/bottom)
        if (ball_y_ <= BALL_SIZE || ball_y_ >= height_ - BALL_SIZE) {
            ball_vy_ = -ball_vy_;
            ball_y_ = std::clamp(ball_y_, BALL_SIZE, height_ - BALL_SIZE);
        }
        
        float reward = 0.0f;
        
        // Player paddle collision
        if (ball_x_ <= PLAYER_X + PADDLE_WIDTH/2 + BALL_SIZE &&
            ball_x_ >= PLAYER_X - PADDLE_WIDTH/2 &&
            std::abs(ball_y_ - player_y_) <= PADDLE_HEIGHT/2) {
            
            ball_vx_ = std::abs(ball_vx_);
            ball_x_ = PLAYER_X + PADDLE_WIDTH/2 + BALL_SIZE;
            ball_vy_ += (ball_y_ - player_y_) / (PADDLE_HEIGHT/2) * 1.5f;
        }
        
        // Opponent paddle collision
        if (ball_x_ >= opponent_x_ - PADDLE_WIDTH/2 - BALL_SIZE &&
            ball_x_ <= opponent_x_ + PADDLE_WIDTH/2 &&
            std::abs(ball_y_ - opponent_y_) <= PADDLE_HEIGHT/2) {
            
            ball_vx_ = -std::abs(ball_vx_);
            ball_x_ = opponent_x_ - PADDLE_WIDTH/2 - BALL_SIZE;
            ball_vy_ += (ball_y_ - opponent_y_) / (PADDLE_HEIGHT/2) * 1.5f;
        }
        
        // Scoring
        if (ball_x_ < 0) {
            reward = -1.0f;
            opponent_score_++;
            reset_ball();
        } else if (ball_x_ > width_) {
            reward = 1.0f;
            player_score_++;
            reset_ball();
        }
        
        bool terminated = (player_score_ >= max_score_) || (opponent_score_ >= max_score_);
        bool truncated = (step_count_ >= MAX_STEPS_PER_EPISODE);
        
        return {reward, terminated, truncated};
    }
    
    //=========================================================================
    // Visual Rendering - Direct to target resolution (no intermediate frame)
    //=========================================================================
    
    // Render directly at target resolution - maps full game to full output
    ag::Matrix render_direct(int out_h, int out_w) const {
        ag::Matrix out = ag::Matrix::Zeros({1, 1, out_h, out_w});
        
        const float sx = (float)out_w / width_;   // 84/160
        const float sy = (float)out_h / height_;  // 84/210
        
        // Draw rectangle in output coordinates
        auto draw_rect = [&](float cx, float cy, float hw, float hh) {
            int x0 = std::max(0, (int)((cx - hw) * sx));
            int x1 = std::min(out_w, (int)((cx + hw) * sx) + 1);
            int y0 = std::max(0, (int)((cy - hh) * sy));
            int y1 = std::min(out_h, (int)((cy + hh) * sy) + 1);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    out(0, 0, y, x) = 1.0f;
        };
        
        // Draw paddles and ball
        draw_rect(PLAYER_X, player_y_, PADDLE_WIDTH/2, PADDLE_HEIGHT/2);
        draw_rect(opponent_x_, opponent_y_, PADDLE_WIDTH/2, PADDLE_HEIGHT/2);
        draw_rect(ball_x_, ball_y_, BALL_SIZE, BALL_SIZE);
        
        return out;
    }
    
    ag::Matrix get_observation_42x42() const {
        return render_direct(42, 42);
    }
    
    ag::Matrix get_observation_21x21() const {
        return render_direct(21, 21);
    }
    
    //=========================================================================
    // State
    //=========================================================================
    
    const int width_, height_;
    const int max_score_;
    const int frame_skip_;
    const float sticky_action_prob_;
    const int output_resolution_;
    const Difficulty difficulty_;
    const float opponent_x_;
    
    float ball_x_, ball_y_;
    float ball_vx_, ball_vy_;
    float player_y_, opponent_y_;
    int player_score_, opponent_score_;
    int step_count_;
    int last_action_;
    
    mutable std::mt19937 rng_{std::random_device{}()};
    mutable std::uniform_real_distribution<float> noise_dist_;
    mutable std::uniform_real_distribution<float> uniform_dist_;
};


/**
 * PongRAM - RAM-based Pong environment
 * 
 * Wraps PongEnv to provide a compact 8-dimensional state vector instead of
 * pixel observations. Useful for testing RL algorithms without visual processing.
 * 
 * State vector (normalized to ~[-1, 1] or [0, 1]):
 *   [0] ball_y     - Ball Y position (0-1)
 *   [1] paddle_y   - Player paddle Y position (0-1)
 *   [2] relative_y - ball_y - paddle_y (for tracking)
 *   [3] ball_x     - Ball X position (0-1)
 *   [4] ball_vx    - Ball X velocity (normalized)
 *   [5] ball_vy    - Ball Y velocity (normalized)
 *   [6] opponent_y - Opponent paddle Y position (0-1)
 *   [7] ball_side  - 1.0 if ball on player's side, 0.0 otherwise
 */
class PongRAM {
public:
    static constexpr int STATE_DIM = 8;
    
    PongRAM(int max_score = 21, int frame_skip = 1, Difficulty difficulty = Difficulty::Easy)
        : env_(max_score, 1, 0.0f, PongEnv::RES_42x42, difficulty),  // Internal frame_skip=1
          frame_skip_(frame_skip) {}
    
    ag::Matrix reset() {
        env_.reset_physics();  // Just reset state, no observation
        return get_state();
    }
    
    std::tuple<ag::Matrix, float, bool, bool> step(int action) {
        float total_reward = 0;
        bool terminated = false, truncated = false;
        
        for (int i = 0; i < frame_skip_ && !terminated && !truncated; ++i) {
            auto [r, term, trunc] = env_.step_physics(action);  // Physics only, no rendering
            total_reward += r;
            terminated = term;
            truncated = trunc;
        }
        
        return {get_state(), total_reward, terminated, truncated};
    }
    
    ag::Matrix get_state() const {
        ag::Matrix s(1, STATE_DIM);
        
        const float H = PongEnv::SCREEN_HEIGHT;
        const float W = PongEnv::SCREEN_WIDTH;
        
        float by = env_.get_ball_y() / H;
        float bx = env_.get_ball_x() / W;
        float py = env_.get_player_y() / H;
        float oy = env_.get_opponent_y() / H;
        float vx = env_.get_ball_vx() / PongEnv::BALL_SPEED_X;  // Normalize to ~[-1, 1]
        float vy = env_.get_ball_vy() / PongEnv::BALL_SPEED_Y;
        
        s(0, 0, 0, 0) = by;           // ball y
        s(0, 1, 0, 0) = py;           // paddle y
        s(0, 2, 0, 0) = by - py;      // relative y
        s(0, 3, 0, 0) = bx;           // ball x
        s(0, 4, 0, 0) = vx;           // velocity x (normalized)
        s(0, 5, 0, 0) = vy;           // velocity y (normalized)
        s(0, 6, 0, 0) = oy;           // opponent y
        s(0, 7, 0, 0) = (bx > 0.5f) ? 1.0f : 0.0f;  // ball on player's side
        
        return s;
    }
    
    // Accessors
    static constexpr int state_dim() { return STATE_DIM; }
    static constexpr int num_actions() { return PongEnv::num_actions(); }
    
    const PongEnv& env() const { return env_; }
    PongEnv& env() { return env_; }

private:
    PongEnv env_;
    int frame_skip_;
};


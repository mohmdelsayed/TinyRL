/**
 * Minimal Visual Pong using StreamQ agent (ESP32-S3)
 * 
 * Uses PongEnv with 42x42 grayscale frames stacked 2-deep.
 * Optimized for ESP32-S3 memory and performance constraints.
 * 
 * ESP32-S3 Optimizations:
 * - Pre-allocated frame buffers to avoid heap fragmentation
 * - Fixed-size arrays instead of std::deque
 * - Proper frame reshaping (1,1,h,w) -> (h,w,1,1)
 * - Periodic watchdog yields and memory monitoring
 */

#include <Arduino.h>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include "../../stream_x/src/stream_q.h"
#include "../../stream_x/src/data_normalizer.h"
#include "../../stream_x/src/pong.h"

// Training parameters
constexpr int total_steps = 1000000;
constexpr int frame_h = 42, frame_w = 42, num_frames = 2;
constexpr int n_actions = PongEnv::num_actions();
constexpr int hidden_size = 64;
constexpr int state_dim = num_frames * frame_h * frame_w;

// Frame stacker with running normalization using NormalizeObservation
class FrameStack {
public:
    FrameStack(int n = 2, int h = 42, int w = 42, float eps = 1e-8f) 
        : n_(n), h_(h), w_(w), frame_size_(h * w), head_(0), normalizer_(h, w, eps),
          frame_hw_(h, w), out_({1, n, h, w}) {
        // Pre-allocate frame storage
        for (int i = 0; i < MAX_FRAMES; ++i) {
            frames_[i] = ag::Matrix::Zeros(h, w);
        }
    }
    
    void reset() {
        head_ = 0;
        for (int i = 0; i < n_; ++i) {
            frames_[i].zero();
        }
        // Don't reset normalizer stats - keep learning across episodes
    }
    
    // Add frame, normalize using running stats, return stacked frames
    // Fixed: Properly reshape from (1, 1, h, w) to (h, w, 1, 1)
    ag::Matrix add(const ag::Matrix& frame) {
        // Correctly reshape from (1, 1, h, w) to (h, w, 1, 1)
        // Memory layout is different - must copy element by element
        float* dst = frame_hw_.data();
        for (int r = 0; r < h_; ++r) {
            for (int c = 0; c < w_; ++c) {
                dst[r * w_ + c] = frame(0, 0, r, c);
            }
        }
        
        // Normalize (updates running stats) and store in circular buffer
        frames_[head_] = normalizer_.normalize(frame_hw_);
        head_ = (head_ + 1) % n_;
        
        // Stack into output (1, n, h, w) - read in correct order from circular buffer
        float* out_ptr = out_.data();
        for (int i = 0; i < n_; ++i) {
            int idx = (head_ + i) % n_;  // Oldest to newest
            const float* src = frames_[idx].data();
            // Copy frame (h,w,1,1) to channel i of output (1,n,h,w)
            for (int r = 0; r < h_; ++r) {
                for (int c = 0; c < w_; ++c) {
                    out_ptr[i * frame_size_ + r * w_ + c] = src[r * w_ + c];
                }
            }
        }
        return out_;
    }
    
private:
    static constexpr int MAX_FRAMES = 4;  // Max supported frame stack
    int n_, h_, w_, frame_size_;
    int head_;  // Circular buffer head
    NormalizeObservation normalizer_;
    ag::Matrix frames_[MAX_FRAMES];  // Fixed-size array instead of deque
    ag::Matrix frame_hw_;  // Reusable buffer for reshape
    ag::Matrix out_;       // Reusable output buffer
};

// Global state (avoid heap fragmentation on ESP32)
static PongEnv* env = nullptr;
static StreamQ* agent = nullptr;
static nn::Sequential* model = nullptr;
static FrameStack* frames = nullptr;
static ag::Matrix state;
static float returns_buffer[100];  // Fixed-size ring buffer instead of deque
static int returns_head = 0;
static int returns_count = 0;
static float ep_ret = 0, best_avg = -21.0f, best_return = -21.0f;
static int ep = 0, win_count = 0, step = 0;
static bool initialized = false;

// Helper to compute average return
static float compute_avg_return() {
    if (returns_count == 0) return 0.0f;
    float sum = 0;
    for (int i = 0; i < returns_count; ++i) {
        sum += returns_buffer[i];
    }
    return sum / returns_count;
}

// Helper to add return to ring buffer
static void add_return(float ret) {
    returns_buffer[returns_head] = ret;
    returns_head = (returns_head + 1) % 100;
    if (returns_count < 100) returns_count++;
}

void setup() {
    Serial.begin(115200);
    while (!Serial) { delay(10); }
    
    Serial.printf("\n=== Minimal Visual Pong (ESP32-S3) ===\n\n");
    ag::manual_seed(123);
    
    // Environment
    env = new PongEnv(/*max_score=*/21, /*frame_skip=*/4, /*sticky_prob=*/0.0f, 
                      /*resolution=*/frame_h, /*difficulty=*/Difficulty::Easy);
    frames = new FrameStack(num_frames, frame_h, frame_w);
    
    // StreamQ agent with Q(λ) learning
    agent = new StreamQ(state_dim, n_actions,
                        /*lr=*/1.0f, /*gamma=*/0.99f,
                        /*lambda=*/0.8f, /*kappa=*/2.0f,
                        /*eps_start=*/1.0f, /*eps_target=*/0.01f,
                        /*exploration_fraction=*/0.5f, total_steps);
    
    // Network architecture for 42x42 input:
    // Conv2d(2, 8, 5, stride=3)   -> 13x13x8
    // Conv2d(8, 16, 3, stride=2)  -> 6x6x16
    // Conv2d(16, 16, 3, stride=2) -> 2x2x16 = 64
    // Linear(64, 64) -> Linear(64, n_actions)
    model = new nn::Sequential();
    model->add(nn::Conv2D(num_frames, 8, 5, 3, 0, 0.9f));   // -> 13x13x8
    model->add(nn::LayerNorm());
    model->add(nn::LeakyReLU());
    model->add(nn::Conv2D(8, 16, 3, 2, 0, 0.9f));           // -> 6x6x16
    model->add(nn::LayerNorm());
    model->add(nn::LeakyReLU());
    model->add(nn::Conv2D(16, 16, 3, 2, 0, 0.9f));          // -> 2x2x16 = 64
    model->add(nn::LayerNorm());
    model->add(nn::LeakyReLU());
    model->add(nn::Flatten());
    model->add(nn::Linear(64, hidden_size, 0.9f));
    model->add(nn::LayerNorm());
    model->add(nn::LeakyReLU());
    model->add(nn::Linear(hidden_size, n_actions, 0.9f));
    agent->set_model(*model);
    
    // Initialize
    frames->reset();
    state = frames->add(env->reset());
    
    Serial.printf("Training visual agent (%dx%d x %d frames)...\n", frame_h, frame_w, num_frames);
    Serial.printf("Target: Win a game (return > 0)\n");
    Serial.printf("------------------------------------------------------------\n");
    
    initialized = true;
}

void loop() {
    if (!initialized) return;
    
    ag::Tensor state_t(state, false);
    auto [action, is_nongreedy] = agent->sample_action(state_t);
    
    auto [next_frame, reward, done, truncated] = env->step(action);
    ag::Matrix next_state = frames->add(next_frame);
    ag::Tensor next_state_t(next_state, false);
    
    float scaled_r = agent->scale_reward(reward, done);
    agent->update(state_t, action, scaled_r, next_state_t, done, is_nongreedy);
    
    state = next_state;
    ep_ret += reward;
    
    if (done) {
        ep++;
        add_return(ep_ret);
        float avg = compute_avg_return();
        
        if (ep_ret > best_return) best_return = ep_ret;
        if (avg > best_avg) best_avg = avg;
        if (ep_ret > 0) win_count++;
        
        // Log every episode
        Serial.printf("Ep %5d | step=%7d | ret=%3d | avg100=%5.1f | best=%d | wins=%d | eps=%.3f",
                      ep, step, (int)ep_ret, avg, (int)best_return, win_count, agent->get_epsilon());
        if (ep_ret >= 15) Serial.printf(" 🔥");
        if (ep_ret == 21) Serial.printf(" 🏆");
        Serial.printf("\n");
        
        // Reset for next episode
        frames->reset();
        state = frames->add(env->reset());
        ep_ret = 0;
        
        // Yield to prevent watchdog timer issues after episode
        yield();
    }
    
    step++;
    
    if (step >= total_steps) {
        Serial.printf("\n=== Final Stats ===\n");
        Serial.printf("Episodes: %d\n", ep);
        Serial.printf("Best Return: %d\n", (int)best_return);
        Serial.printf("Best Avg(100): %.1f\n", best_avg);
        Serial.printf("Total Wins: %d\n", win_count);
        while (1) { delay(1000); }
    }
}

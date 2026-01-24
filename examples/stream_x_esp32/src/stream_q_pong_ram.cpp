/**
 * Pong RAM on ESP32 using Stream Q-Learning
 * 
 * This example matches minimal_q_pong_ram.cpp exactly:
 * - Uses 8-dimensional state vector (not pixels)
 * - Same network architecture and training parameters
 * - Much faster and lighter than visual version
 */

#include <Arduino.h>
#include <random>
#include <deque>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include "stream_q.h"

// Include ESP32-S3 DSP optimizations if available
#if AG_ESP32_DSP
#include "esp32_dsp.h"
#endif

#include "../../stream_x/src/pong.h"

// Game constants (matching minimal_q_pong_ram.cpp)
static const int STATE_DIM = PongRAM::STATE_DIM;  // 8
static const int N_ACTIONS = PongRAM::num_actions();  // 3 actions
static const char* GAME_NAME = "Pong RAM";

// Network architecture (matching minimal_q_pong_ram.cpp)
static const int HIDDEN_SIZE = 32;

// Training parameters (matching minimal_q_pong_ram.cpp)
static const int TOTAL_STEPS = 1000000;
static const float EPSILON_START = 1.0f;
static const float EPSILON_TARGET = 0.01f;
static const float EXPLORATION_FRACTION = 0.2f;

static int g_step = 0;
static int g_episode = 1;

/**
 * Stream Q agent with MLP for RAM inputs
 * (Matching minimal_q_pong_ram.cpp architecture exactly)
 */
class PongRAMStreamQ {
public:
    PongRAMStreamQ()
        : q_helper_(STATE_DIM, N_ACTIONS, 
                    /*lr=*/1.0f, /*gamma=*/0.99f,
                    /*lambda=*/0.8f, /*kappa=*/2.0f,
                    EPSILON_START, EPSILON_TARGET, EXPLORATION_FRACTION, TOTAL_STEPS) {
        
        // Network: state_dim -> hidden -> hidden -> n_actions
        model_.add(nn::Linear(STATE_DIM, HIDDEN_SIZE, 0.9f));
        model_.add(nn::LayerNorm());
        model_.add(nn::LeakyReLU());
        model_.add(nn::Linear(HIDDEN_SIZE, HIDDEN_SIZE, 0.9f));
        model_.add(nn::LayerNorm());
        model_.add(nn::LeakyReLU());
        model_.add(nn::Linear(HIDDEN_SIZE, N_ACTIONS, 0.9f));
        
        q_helper_.set_model(model_);
    }
    
    std::pair<int, bool> sample_action(const ag::Tensor& state) {
        return q_helper_.sample_action(state);
    }
    
    void update(const ag::Tensor& s, int a, float r, const ag::Tensor& sn, 
                bool done, bool is_nongreedy = false) {
        q_helper_.update(s, a, r, sn, done, is_nongreedy);
    }
    
    float scale_reward(float reward, bool done) { 
        return q_helper_.scale_reward(reward, done); 
    }
    
    ag::Matrix normalize_observation(const ag::Matrix& obs) {
        return q_helper_.normalize_observation(obs);
    }
    
    float get_epsilon() const { return q_helper_.get_epsilon(); }
    
private:
    nn::Sequential model_;
    StreamQ q_helper_;
};

void setup() {
    Serial.begin(115200);
    while (!Serial) { delay(10); }

    Serial.printf("\n=====================================\n");
    Serial.printf("TinyRL on ESP32: %s\n", GAME_NAME);
    Serial.printf("State dim: %d, Actions: %d\n", STATE_DIM, N_ACTIONS);
    Serial.printf("Hidden size: %d\n", HIDDEN_SIZE);
    Serial.printf("=====================================\n\n");    
    ag::manual_seed(123);
    
    // Print memory info
    Serial.printf("Free heap: %d bytes\n", ESP.getFreeHeap());
    Serial.printf("Free PSRAM: %d bytes\n\n", ESP.getFreePsram());
}

void loop() {
    static bool init = false;
    static PongRAM* env = nullptr;
    static PongRAMStreamQ* agent = nullptr;
    static ag::Matrix state;
    static float episodic_return = 0.0f;
    static float best_avg = -21.0f;
    static float best_return = -21.0f;
    static int win_count = 0;
    static std::deque<float> returns;
    
    if (!init) {
        Serial.printf("Creating environment...\n");
        Serial.printf("  Free heap: %d bytes\n", ESP.getFreeHeap());
        // Match minimal_q_pong_ram.cpp: PongRAM(max_score=21, frame_skip=4, difficulty=Easy)
        env = new PongRAM(/*max_score=*/21, /*frame_skip=*/4, /*difficulty=*/Difficulty::Easy);
        
        Serial.printf("Creating agent (MLP + optimizer)...\n");
        Serial.printf("  Free heap: %d bytes\n", ESP.getFreeHeap());
        agent = new PongRAMStreamQ();
        Serial.printf("Agent created!\n");
        Serial.printf("  Free heap: %d bytes\n", ESP.getFreeHeap());
        
        Serial.printf("Initializing %s environment...\n", GAME_NAME);
        state = env->reset();
        Serial.printf("Initialization done!\n");
        Serial.printf("  Free heap: %d bytes\n", ESP.getFreeHeap());
        init = true;
        Serial.printf("\nTraining until maximum score (+21)...\n");
        Serial.printf("Target: Win a game 21-0 (return = +21)\n");
        Serial.printf("------------------------------------------------------------\n\n");
    }
    
    ag::Matrix norm_state = agent->normalize_observation(state);
    ag::Tensor s(norm_state, false);
    auto [action, is_nongreedy] = agent->sample_action(s);
    
    auto [next_state, reward, done, truncated] = env->step(action);
    ag::Matrix norm_next = agent->normalize_observation(next_state);
    
    float scaled_reward = agent->scale_reward(reward, done);
    
    ag::Tensor sn(norm_next, false);
    agent->update(s, action, scaled_reward, sn, done, is_nongreedy);
    
    state = next_state;
    episodic_return += reward;
    
    if (done) {
        returns.push_back(episodic_return);
        if (returns.size() > 100) returns.pop_front();
        
        float avg = 0;
        for (float r : returns) avg += r;
        avg /= returns.size();
        
        if (episodic_return > best_return) best_return = episodic_return;
        if (avg > best_avg) best_avg = avg;
        if (episodic_return > 0) win_count++;
        
        // Log milestones (every 5 episodes, matching minimal_q_pong_ram.cpp)
        bool milestone = (g_episode % 5 == 0);
        if (milestone) {
            Serial.printf("Ep %5d | step=%7d | ret=%3d | avg100=%6.1f | best=%d | wins=%d | eps=%.3f",
                          g_episode, g_step, (int)episodic_return, avg, (int)best_return, 
                          win_count, agent->get_epsilon());
            if (episodic_return >= 15) Serial.printf(" 🔥");
            if (episodic_return == 21) Serial.printf(" 🏆 PERFECT GAME!");
            Serial.printf("\n");
        }
        
        episodic_return = 0.0f;
        state = env->reset();
        ++g_episode;
        
        // Periodic memory report
        if (g_episode % 100 == 0) {
            Serial.printf("  [Memory] Free heap: %d bytes\n", ESP.getFreeHeap());
        }
    }
    
    ++g_step;
    
    // Periodic step logging to show progress
    if (g_step % 10000 == 0) {
        Serial.printf("Step %d | Episode %d | eps=%.3f\n", 
                      g_step, g_episode, agent->get_epsilon());
    }
    
    // Stop after total steps
    if (g_step >= TOTAL_STEPS) {
        Serial.printf("\n=== Final Stats ===\n");
        Serial.printf("Episodes: %d\n", g_episode);
        Serial.printf("Best Return: %d\n", (int)best_return);
        Serial.printf("Best Avg(100): %.1f\n", best_avg);
        Serial.printf("Total Wins: %d\n", win_count);
        while (1) { delay(1000); }
    }
}

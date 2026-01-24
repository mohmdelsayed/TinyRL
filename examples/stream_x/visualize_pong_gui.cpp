#define GL_SILENCE_DEPRECATION
#include "src/pong.h"
#include <matrix.h>
#include <iostream>
#include <thread>
#include <chrono>
#include <vector>
#include <GLFW/glfw3.h>

// AI Agent for Pong
class PongAI {
public:
    PongAI(float skill_level = 0.85f, float reaction_delay = 0.1f)
        : skill_level_(skill_level), reaction_delay_(reaction_delay),
          last_ball_x_(0.0f), last_ball_y_(0.0f), ball_vx_(0.0f), ball_vy_(0.0f) {}

    // Returns action: 0=NOOP, 1=UP, 2=DOWN (matches PongEnv)
    int get_action(const PongEnv& env, bool is_player) {
        float ball_x = env.get_ball_x();
        float ball_y = env.get_ball_y();
        float paddle_y = is_player ? env.get_player_y() : env.get_opponent_y();

        // Estimate ball velocity
        ball_vx_ = ball_x - last_ball_x_;
        ball_vy_ = ball_y - last_ball_y_;
        last_ball_x_ = ball_x;
        last_ball_y_ = ball_y;

        // Check if ball is moving towards this paddle
        bool ball_approaching = is_player ? (ball_vx_ < 0) : (ball_vx_ > 0);

        // Predict where ball will be
        float target_y = ball_y;
        if (ball_approaching && std::abs(ball_vx_) > 0.1f) {
            // Predict Y position when ball reaches paddle
            float paddle_x = is_player ? PongEnv::PLAYER_X : (PongEnv::SCREEN_WIDTH - 2.0f);
            float time_to_paddle = std::abs((paddle_x - ball_x) / ball_vx_);
            target_y = ball_y + ball_vy_ * time_to_paddle;
        }

        // Add some imperfection based on skill level
        float error = (1.0f - skill_level_) * 10.0f;  // Scaled for 42x42
        target_y += (rand() % 100 / 50.0f - 1.0f) * error;

        // Move paddle toward target: 0=NOOP, 1=UP, 2=DOWN
        const float THRESHOLD = 2.5f;  // Scaled for 42x42
        if (target_y < paddle_y - THRESHOLD) {
            return 1;  // UP (decrease Y)
        } else if (target_y > paddle_y + THRESHOLD) {
            return 2;  // DOWN (increase Y)
        }

        return 0;  // NOOP
    }

private:
    float skill_level_;  // 0.0 = terrible, 1.0 = perfect
    float reaction_delay_;
    float last_ball_x_, last_ball_y_;
    float ball_vx_, ball_vy_;
};

// Window dimensions - 42x42 scaled up for visibility
const int WINDOW_WIDTH = 504;   // 42 * 12
const int WINDOW_HEIGHT = 504;  // 42 * 12

// Render the exact frame that the RL agent sees as a texture
void renderAgentFrame(const ag::Matrix& frame) {
    auto shape = frame.shape();
    int height = shape[2];
    int width = shape[3];
    
    // Convert frame to RGB texture data
    std::vector<unsigned char> texture_data(width * height * 3);
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float pixel = frame(0, 0, y, x);
            unsigned char value = static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, pixel * 255.0f)));
            int idx = (y * width + x) * 3;
            texture_data[idx] = value;
            texture_data[idx + 1] = value;
            texture_data[idx + 2] = value;
        }
    }
    
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);  // Fix alignment for non-power-of-2 widths
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, texture_data.data());
    
    glEnable(GL_TEXTURE_2D);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, 1.0f);
    glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 1.0f);
    glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, -1.0f);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, -1.0f);
    glEnd();
    
    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &texture);
}

int main() {
    // Initialize GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }

    // Create window with Atari aspect ratio
    GLFWwindow* window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, 
                                          "Atari Pong Visualization", NULL, NULL);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // Enable vsync

    // Initialize Pong environment
    ag::manual_seed(42);
    PongEnv env;
    ag::Matrix frame = env.reset();  // This is what the RL agent sees

    // Create two AI agents with different skill levels
    PongAI player_ai(0.85f, 0.1f);    // Player: 85% skill
    PongAI opponent_ai(0.90f, 0.08f); // Opponent: 90% skill (slightly better)

    int player_score = 0;
    int opponent_score = 0;
    int step = 0;
    ag::Float episodic_return = 0.0;

    std::cout << "Pong AI vs AI Visualization started!" << std::endl;
    std::cout << "Two AI agents are playing against each other" << std::endl;
    std::cout << "Player (Left): 85% skill | Opponent (Right): 90% skill" << std::endl;
    std::cout << "Close the window to exit." << std::endl;

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // Clear screen
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        // Render game directly (no matrix texture)
        renderAgentFrame(frame);  // Shows exactly what RL agent sees

        // Swap buffers
        glfwSwapBuffers(window);
        glfwPollEvents();

        // Get actions from both AI agents
        int player_action = player_ai.get_action(env, true);     // Player (left paddle)
        int opponent_action = opponent_ai.get_action(env, false); // Opponent (right paddle)
        
        // Set opponent action before stepping (bypasses built-in AI)
        env.set_opponent_action(opponent_action);
        
        // Step the game with player action
        auto [next_frame, reward, terminated, truncated] = env.step(player_action);
        frame = next_frame;  // This is what the RL agent sees
        episodic_return += reward;
        step++;
        
        if (reward > 0) {
            player_score++;
        } else if (reward < 0) {
            opponent_score++;
        }
        
        if (terminated || truncated) {
            std::cout << "Game Over! Player: " << player_score 
                      << " | Opponent: " << opponent_score 
                      << " | Return: " << episodic_return << std::endl;
            
            // Reset
            frame = env.reset();
            player_score = 0;
            opponent_score = 0;
            step = 0;
            episodic_return = 0.0;
            
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }

        // Control frame rate (30 FPS)
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

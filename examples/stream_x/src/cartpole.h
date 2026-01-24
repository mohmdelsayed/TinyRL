#pragma once

#include <random>
#include <tuple>
#include <cmath>
#include <iostream>
#include <algorithm> // for std::min/std::max
#include <matrix.h>

// Discrete version of CartPole where action is {0: push left, 1: push right}
class CartPoleEnvDiscrete {
public:
    CartPoleEnvDiscrete() :
        gravity(9.8), masscart(1.0), masspole(0.1), total_mass(masscart + masspole),
        length(0.5), polemass_length(masspole * length), force_mag(10.0), tau(0.02),
        theta_threshold_radians(12 * 2 * M_PI / 360), x_threshold(2.4),
        x(0.0), x_dot(0.0), theta(0.0), theta_dot(0.0),
        distribution(-0.05, 0.05), step_count(0), max_steps(200) {}

    ~CartPoleEnvDiscrete() {}

    ag::Matrix reset();

    // action: 0 or 1
    std::tuple<ag::Matrix, ag::Float, bool, bool> step(int action_idx);

    void render() {
        std::cout << "CartPole state:" << std::endl;
        std::cout << "x: " << x << ", x_dot: " << x_dot 
                  << ", theta: " << theta << ", theta_dot: " << theta_dot << std::endl;
    }

private:
    const ag::Float gravity;
    const ag::Float masscart;
    const ag::Float masspole;
    const ag::Float total_mass;
    const ag::Float length; // half pole's length
    const ag::Float polemass_length;
    const ag::Float force_mag;
    const ag::Float tau;
    const ag::Float theta_threshold_radians;
    const ag::Float x_threshold;

    ag::Float x;
    ag::Float x_dot;
    ag::Float theta;
    ag::Float theta_dot;

    std::mt19937 generator = ag::get_default_generator();
    std::uniform_real_distribution<ag::Float> distribution;

    int step_count;
    const int max_steps;
};

inline ag::Matrix CartPoleEnvDiscrete::reset() {
    x = distribution(generator);
    x_dot = distribution(generator);
    theta = distribution(generator);
    theta_dot = distribution(generator);
    step_count = 0;
    ag::Matrix state(1, 4);
    state[0] = x; state[1] = x_dot; state[2] = theta; state[3] = theta_dot;
    return state;
}

inline std::tuple<ag::Matrix, ag::Float, bool, bool> CartPoleEnvDiscrete::step(int action_idx) {
    // Map discrete action to force {-1, +1}
    ag::Float action = (action_idx == 0) ? ag::Float(-1.0) : ag::Float(1.0);

    ag::Float force = force_mag * action;

    ag::Float costheta = std::cos(theta);
    ag::Float sintheta = std::sin(theta);

    ag::Float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    ag::Float thetaacc = (gravity * sintheta - costheta * temp) / (length * (ag::Float(4.0)/ag::Float(3.0) - masspole * costheta * costheta / total_mass));
    ag::Float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

    x += tau * x_dot;
    x_dot += tau * xacc;
    theta += tau * theta_dot;
    theta_dot += tau * thetaacc;

    step_count++;

    bool terminated = x < -x_threshold || x > x_threshold || theta < -theta_threshold_radians || theta > theta_threshold_radians;
    bool truncated = false;

    ag::Float reward = 1.0;
    if (terminated) {
        reward = 0.0;
    } else if (step_count >= max_steps) {
        reward = 1.0;
        truncated = true;
    }

    ag::Matrix next_state(1, 4);
    next_state[0] = x; next_state[1] = x_dot; next_state[2] = theta; next_state[3] = theta_dot;
    return std::make_tuple(next_state, reward, terminated, truncated);
}

class CartPoleEnvContinuous {
public:
    CartPoleEnvContinuous() : 
        gravity(9.8), masscart(1.0), masspole(0.1), total_mass(masscart + masspole),
        length(0.5), polemass_length(masspole * length), force_mag(5.0), tau(0.02),
        theta_threshold_radians(12 * 2 * M_PI / 360), x_threshold(2.4),
        x(0.0), x_dot(0.0), theta(0.0), theta_dot(0.0),
        distribution(-0.05, 0.05), step_count(0), max_steps(200) {}

    ~CartPoleEnvContinuous() {}

    ag::Matrix reset();

    // action in [-1,1]
    std::tuple<ag::Matrix, ag::Float, bool, bool> step(ag::Float action);

    void render() {
        std::cout << "CartPole state:" << std::endl;
        std::cout << "x: " << x << ", x_dot: " << x_dot 
                  << ", theta: " << theta << ", theta_dot: " << theta_dot << std::endl;
    }

private:
    // Environment parameters
    const ag::Float gravity;
    const ag::Float masscart;
    const ag::Float masspole;
    const ag::Float total_mass;
    const ag::Float length; // half the pole's length
    const ag::Float polemass_length;
    const ag::Float force_mag;
    const ag::Float tau; // time step
    const ag::Float theta_threshold_radians;
    const ag::Float x_threshold;

    // State variables
    ag::Float x;
    ag::Float x_dot;
    ag::Float theta;
    ag::Float theta_dot;

    // Random number generator for initialization
    std::mt19937 generator = ag::get_default_generator();
    std::uniform_real_distribution<ag::Float> distribution;

    int step_count;      // Tracks the number of steps in the current episode
    const int max_steps; // Maximum steps per episode to achieve the goal
};

// Reset the environment and return the initial state
inline ag::Matrix CartPoleEnvContinuous::reset() {
    x = distribution(generator);
    x_dot = distribution(generator);
    theta = distribution(generator);
    theta_dot = distribution(generator);
    step_count = 0; // Reset step count
    ag::Matrix state(1, 4);
    state[0] = x; state[1] = x_dot; state[2] = theta; state[3] = theta_dot;
    return state;
}

// Take a step in the environment with a continuous action
// action: force to apply
// Returns next_state, reward, terminated, truncated
inline std::tuple<ag::Matrix, ag::Float, bool, bool> CartPoleEnvContinuous::step(ag::Float action) {
    // Clamp action to [-1,1]
    action = std::min(std::max(action, ag::Float(-1.0)), ag::Float(1.0));

    // scale the force based on the action
    ag::Float force = force_mag * action;

    // Physics calculations
    ag::Float costheta = std::cos(theta);
    ag::Float sintheta = std::sin(theta);

    ag::Float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    ag::Float thetaacc = (gravity * sintheta - costheta * temp) / (length * (ag::Float(4.0)/ag::Float(3.0) - masspole * costheta * costheta / total_mass));
    ag::Float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

    // Update the four state variables using Euler's method
    x += tau * x_dot;
    x_dot += tau * xacc;
    theta += tau * theta_dot;
    theta_dot += tau * thetaacc;

    // Increment step count
    step_count++;

    // Check if the episode is done
    bool terminated = x < -x_threshold || x > x_threshold || theta < -theta_threshold_radians || theta > theta_threshold_radians;
    bool truncated = false;

    // Assign reward
    ag::Float reward = 1.0; // Default reward for each step
    if (terminated) {
        reward = 0.0; // Failure
    } else if (step_count >= max_steps) {
        reward = 1.0; // Goal achieved
        truncated = true;
    }

    ag::Matrix next_state(1, 4);
    next_state[0] = x; next_state[1] = x_dot; next_state[2] = theta; next_state[3] = theta_dot;
    return std::make_tuple(next_state, reward, terminated, truncated);
}

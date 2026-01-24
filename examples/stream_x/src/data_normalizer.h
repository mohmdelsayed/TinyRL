#pragma once

#include <vector>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <matrix.h>

// SampleMeanStd class to track mean and variance
class SampleMeanStd {
private:
    ag::Matrix mean;
    ag::Matrix var;
    ag::Matrix p;
    ag::Float count;

public:
    explicit SampleMeanStd(int rows, int cols) 
                : mean(ag::Matrix::Zeros(rows, cols)),
                    var(ag::Matrix::Ones(rows, cols)),
                    p(ag::Matrix::Ones(rows, cols)),
          count(0) {
        if (rows <= 0 || cols <= 0) throw std::invalid_argument("Dimensions must be positive");
    }

    void update(const ag::Matrix& x) {
        if (x.dim(0) != mean.dim(0) || x.dim(1) != mean.dim(1)) {
            throw std::invalid_argument("Input size mismatch");
        }
        ag::Float new_count = count + 1;
        if (count == 0) {
            mean = x;
            p.zero();  // Reuse existing matrix instead of allocating new
            var.fill(1);
        } else {
            // Welford's algorithm - compute delta once and reuse
            ag::Matrix delta = x - mean;  // Compute (x - mean) once
            mean += delta / new_count;     // mean = mean + delta/n (in-place)
            p += delta.cwiseProduct(x - mean);  // p += delta * (x - new_mean)
            var = p / (new_count - 1);     // Only compute when count >= 2
        }
        count = new_count;
    }

    // Const getters for internal state
    const ag::Matrix& getMean() const { return mean; }
    const ag::Matrix& getVar() const { return var; }
};

// NormalizeObservation class
class NormalizeObservation {
private:
    std::shared_ptr<SampleMeanStd> mean_std;
    const ag::Float epsilon;

public:
    explicit NormalizeObservation(int rows, int cols, ag::Float epsilon = 1e-8)
        : mean_std(std::make_shared<SampleMeanStd>(rows, cols)), 
          epsilon(epsilon) {
        if (epsilon <= 0) throw std::invalid_argument("Epsilon must be positive");
        if (rows <= 0 || cols <= 0) throw std::invalid_argument("Dimensions must be positive");
    }

    ag::Matrix normalize(const ag::Matrix& obs) {
        mean_std->update(obs);
        // Compute variance + epsilon once, then sqrt, then divide
        return (obs - mean_std->getMean()) / 
            (mean_std->getVar() + epsilon).sqrt();
    }
};

// ScaleReward wrapper
class ScaleReward {
private:
    const ag::Float gamma;
    const ag::Float epsilon;
    ag::Float reward_trace;
    SampleMeanStd reward_stats;
    ag::Matrix reward_buffer_;  // Cached buffer to avoid allocation per call

public:
    explicit ScaleReward(ag::Float gamma = 0.99, ag::Float epsilon = 1e-8)
        : gamma(gamma), epsilon(epsilon), reward_trace(0.0),
          reward_stats(1, 1), reward_buffer_(ag::Matrix::Zeros(1, 1)) {
        if (gamma <= 0 || gamma >= 1) throw std::invalid_argument("Gamma must be in (0,1)");
        if (epsilon <= 0) throw std::invalid_argument("Epsilon must be positive");
    }

    ag::Float scale(ag::Float reward, bool done) {
        reward_trace = reward_trace * gamma * (done ? 0.0 : 1.0) + reward;
        reward_buffer_(0, 0) = reward_trace;  // Reuse buffer instead of allocating
        reward_stats.update(reward_buffer_);
        return reward / std::sqrt(reward_stats.getVar()(0, 0) + epsilon);
    }
};

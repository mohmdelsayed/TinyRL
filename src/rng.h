/**
 * @file rng.h
 * @brief Random number generation for TinyRL.
 * 
 * Provides a singleton RNG for reproducible experiments.
 * 
 * @note NOT thread-safe. For multi-threaded training, use separate
 *       RNG instances per thread.
 * 
 * @example
 *   ag::manual_seed(42);  // Set seed for reproducibility
 *   auto& gen = ag::get_default_generator();
 *   std::uniform_real_distribution<float> dist(0, 1);
 *   float x = dist(gen);
 */

#pragma once
#include <random>

namespace ag {

/// Singleton RNG manager. Use manual_seed() and get_default_generator().
class RNGManager {
public:
    RNGManager(const RNGManager&) = delete;
    RNGManager& operator=(const RNGManager&) = delete;
    
    static RNGManager& getInstance() {
        static RNGManager instance;
        return instance;
    }

    void setSeed(unsigned int seed) { gen_.seed(seed); }
    std::mt19937& generator() { return gen_; }

private:
    RNGManager() : gen_(std::random_device{}()) {}
    std::mt19937 gen_;
};

/// Set global RNG seed for reproducibility
inline void manual_seed(unsigned int seed) {
    RNGManager::getInstance().setSeed(seed);
}

/// Get reference to global RNG
inline std::mt19937& get_default_generator() {
    return RNGManager::getInstance().generator();
}

} // namespace ag
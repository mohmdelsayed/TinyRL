/**
 * @file benchmark.cpp
 * @brief Comprehensive performance benchmark for TinyRL autograd operations
 * 
 * This benchmark suite measures performance of core operations critical for
 * real-time reinforcement learning on microcontrollers and embedded systems.
 * 
 * Features:
 * - Statistical analysis (mean, std, min, max, percentiles)
 * - Throughput metrics (GFLOPS, GB/s, ops/sec)
 * - Memory bandwidth estimation
 * - RL-specific workload benchmarks
 */

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include "../src/autograd.h"
#include "../src/matrix.h"
#include "../src/layers.h"
#include "../src/module.h"

using namespace std::chrono;

// ============================================================================
// Benchmark Configuration
// ============================================================================

namespace config {
    constexpr int WARMUP_ITERATIONS = 50;
    constexpr int BENCHMARK_ITERATIONS = 200;
    constexpr int MIN_ITERATIONS = 100;
    constexpr double TARGET_TIME_MS = 100.0;  // Target time for auto-calibration
    
    // Matrix sizes relevant for embedded RL
    constexpr int TINY_SIZE = 8;      // Minimal networks
    constexpr int SMALL_SIZE = 32;    // Small policy networks
    constexpr int MEDIUM_SIZE = 128;  // Standard hidden layers
    constexpr int LARGE_SIZE = 256;   // Larger networks
}

// ============================================================================
// Benchmark Result Structure
// ============================================================================

struct BenchmarkResult {
    std::string name;
    std::string category;
    int iterations;
    
    // Timing statistics (microseconds)
    double mean_us;
    double std_us;
    double min_us;
    double max_us;
    double p50_us;  // median
    double p95_us;
    double p99_us;
    
    // Throughput metrics
    double ops_per_sec;
    double gflops;
    double bandwidth_gbps;
    
    // Problem size
    size_t problem_size;
    size_t flops;
    size_t bytes_accessed;
};

// ============================================================================
// Statistical Analysis
// ============================================================================

struct Statistics {
    double mean;
    double std_dev;
    double min_val;
    double max_val;
    double p50;
    double p95;
    double p99;
};

Statistics compute_statistics(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    
    size_t n = times.size();
    double sum = std::accumulate(times.begin(), times.end(), 0.0);
    double mean = sum / n;
    
    double sq_sum = 0;
    for (double t : times) {
        sq_sum += (t - mean) * (t - mean);
    }
    double std_dev = std::sqrt(sq_sum / n);
    
    return {
        mean,
        std_dev,
        times[0],
        times[n - 1],
        times[n / 2],
        times[static_cast<size_t>(n * 0.95)],
        times[static_cast<size_t>(n * 0.99)]
    };
}

// ============================================================================
// Core Benchmark Runner
// ============================================================================

template<typename Func>
BenchmarkResult run_benchmark(
    const std::string& name,
    const std::string& category,
    Func&& func,
    size_t flops = 0,
    size_t bytes = 0,
    int iterations = config::BENCHMARK_ITERATIONS
) {
    // Warmup phase
    for (int i = 0; i < config::WARMUP_ITERATIONS; ++i) {
        func();
    }
    
    // Collect timing samples
    std::vector<double> times;
    times.reserve(iterations);
    
    for (int i = 0; i < iterations; ++i) {
        auto start = high_resolution_clock::now();
        func();
        auto end = high_resolution_clock::now();
        times.push_back(duration_cast<nanoseconds>(end - start).count() / 1000.0);
    }
    
    Statistics stats = compute_statistics(times);
    
    BenchmarkResult result;
    result.name = name;
    result.category = category;
    result.iterations = iterations;
    result.mean_us = stats.mean;
    result.std_us = stats.std_dev;
    result.min_us = stats.min_val;
    result.max_us = stats.max_val;
    result.p50_us = stats.p50;
    result.p95_us = stats.p95;
    result.p99_us = stats.p99;
    
    // Calculate throughput
    result.ops_per_sec = 1e6 / stats.mean;
    result.flops = flops;
    result.bytes_accessed = bytes;
    result.gflops = (flops > 0) ? (flops / (stats.mean * 1000.0)) : 0;
    result.bandwidth_gbps = (bytes > 0) ? (bytes / (stats.mean * 1000.0)) : 0;
    
    return result;
}

// ============================================================================
// Output Formatting
// ============================================================================

void print_header(const std::string& section) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "  " << section << std::endl;
    std::cout << std::string(80, '=') << std::endl;
}

void print_subheader(const std::string& subsection) {
    std::cout << "\n  " << std::string(76, '-') << std::endl;
    std::cout << "  " << subsection << std::endl;
    std::cout << "  " << std::string(76, '-') << std::endl;
}

void print_result(const BenchmarkResult& r) {
    std::cout << std::left << std::setw(38) << ("  " + r.name)
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(10) << r.mean_us << " µs"
              << " ± " << std::setw(7) << r.std_us
              << "  [p50: " << std::setw(7) << r.p50_us
              << ", p99: " << std::setw(7) << r.p99_us << "]";
    
    if (r.gflops > 0.01) {
        std::cout << "  " << std::setw(6) << r.gflops << " GFLOPS";
    }
    if (r.bandwidth_gbps > 0.01) {
        std::cout << "  " << std::setw(6) << r.bandwidth_gbps << " GB/s";
    }
    std::cout << std::endl;
}

void print_result_simple(const BenchmarkResult& r) {
    std::cout << std::left << std::setw(45) << ("  " + r.name)
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(10) << r.mean_us << " µs"
              << "  (" << std::setw(10) << static_cast<int>(r.ops_per_sec) << " ops/s)"
              << std::endl;
}

// ============================================================================
// Matrix Operation Benchmarks
// ============================================================================

void benchmark_matrix_creation() {
    print_subheader("Matrix Creation & Initialization");
    
    for (int size : {config::SMALL_SIZE, config::MEDIUM_SIZE, config::LARGE_SIZE}) {
        size_t bytes = size * size * sizeof(ag::Float);
        
        print_result(run_benchmark(
            "Zeros(" + std::to_string(size) + "x" + std::to_string(size) + ")",
            "creation",
            [size]() { volatile auto m = ag::Matrix::Zeros(size, size); },
            0, bytes
        ));
        
        print_result(run_benchmark(
            "Random(" + std::to_string(size) + "x" + std::to_string(size) + ")",
            "creation",
            [size]() { volatile auto m = ag::Matrix::Random(size, size); },
            0, bytes
        ));
    }
}

void benchmark_matrix_scalar_ops(int size) {
    ag::Matrix a = ag::Matrix::Random(size, size);
    ag::Float scalar = 2.5f;
    size_t n = size * size;
    size_t bytes = n * sizeof(ag::Float) * 2;  // read + write
    
    print_subheader("Scalar Operations (" + std::to_string(size) + "x" + std::to_string(size) + ")");
    
    print_result(run_benchmark("add scalar", "scalar_ops", [&]() { volatile auto r = a + scalar; }, n, bytes));
    print_result(run_benchmark("sub scalar", "scalar_ops", [&]() { volatile auto r = a - scalar; }, n, bytes));
    print_result(run_benchmark("mul scalar", "scalar_ops", [&]() { volatile auto r = a * scalar; }, n, bytes));
    print_result(run_benchmark("div scalar", "scalar_ops", [&]() { volatile auto r = a / scalar; }, n, bytes));
}

void benchmark_matrix_elementwise_ops(int size) {
    ag::Matrix a = ag::Matrix::Random(size, size).abs() + 0.1f;
    ag::Matrix b = ag::Matrix::Random(size, size);
    size_t n = size * size;
    size_t bytes_unary = n * sizeof(ag::Float) * 2;
    size_t bytes_binary = n * sizeof(ag::Float) * 3;
    
    print_subheader("Element-wise Operations (" + std::to_string(size) + "x" + std::to_string(size) + ")");
    
    // Binary operations
    print_result(run_benchmark("add (A + B)", "elementwise", [&]() { volatile auto r = a + b; }, n, bytes_binary));
    print_result(run_benchmark("mul (A * B)", "elementwise", [&]() { volatile auto r = a.cwiseProduct(b); }, n, bytes_binary));
    
    // Unary operations
    print_result(run_benchmark("exp", "elementwise", [&]() { volatile auto r = a.exp(); }, n * 10, bytes_unary));  // exp ~10 ops
    print_result(run_benchmark("log", "elementwise", [&]() { volatile auto r = a.log(); }, n * 10, bytes_unary));
    print_result(run_benchmark("sqrt", "elementwise", [&]() { volatile auto r = a.sqrt(); }, n * 5, bytes_unary));
    print_result(run_benchmark("square", "elementwise", [&]() { volatile auto r = a.square(); }, n, bytes_unary));
    print_result(run_benchmark("abs", "elementwise", [&]() { volatile auto r = a.abs(); }, n, bytes_unary));
}

void benchmark_matrix_reductions(int size) {
    ag::Matrix a = ag::Matrix::Random(size, size);
    size_t n = size * size;
    size_t bytes = n * sizeof(ag::Float);
    
    print_subheader("Reductions (" + std::to_string(size) + "x" + std::to_string(size) + ")");
    
    print_result(run_benchmark("sum (all)", "reduction", [&]() { volatile auto r = a.sum(); }, n, bytes));
    print_result(run_benchmark("rowwiseSum", "reduction", [&]() { volatile auto r = a.rowwiseSum(); }, n, bytes));
    print_result(run_benchmark("colwiseSum", "reduction", [&]() { volatile auto r = a.colwiseSum(); }, n, bytes));
}

void benchmark_matmul() {
    print_subheader("Matrix Multiplication (GEMM)");
    
    // Various sizes relevant for RL
    std::vector<std::tuple<int, int, int, std::string>> configs = {
        {1, 4, 64, "obs->hidden (tiny)"},
        {1, 64, 64, "hidden->hidden"},
        {1, 64, 2, "hidden->action"},
        {1, 128, 128, "larger hidden"},
        {32, 64, 64, "batch=32"},
        {config::MEDIUM_SIZE, config::MEDIUM_SIZE, config::MEDIUM_SIZE, "square " + std::to_string(config::MEDIUM_SIZE)},
    };
    
    for (auto& [M, K, N, desc] : configs) {
        ag::Matrix A = ag::Matrix::Random(M, K);
        ag::Matrix B = ag::Matrix::Random(K, N);
        
        // GEMM FLOPs: 2*M*N*K (multiply-add)
        size_t flops = 2ULL * M * N * K;
        size_t bytes = (M * K + K * N + M * N) * sizeof(ag::Float);
        
        auto result = run_benchmark(
            "[" + std::to_string(M) + "x" + std::to_string(K) + "] @ [" + std::to_string(K) + "x" + std::to_string(N) + "] " + desc,
            "matmul",
            [&]() { volatile auto C = A.matmul(B); },
            flops, bytes, 500
        );
        print_result(result);
    }
}

// ============================================================================
// Autograd Benchmarks
// ============================================================================

void benchmark_tensor_operations(int size) {
    print_subheader("Tensor Operations with Autograd (" + std::to_string(size) + "x" + std::to_string(size) + ")");
    
    size_t n = size * size;
    
    // Forward only
    print_result(run_benchmark("Tensor add (fwd only)", "autograd", [size]() {
        ag::Tensor a(ag::Matrix::Random(size, size), false);
        ag::Tensor b(ag::Matrix::Random(size, size), false);
        volatile auto c = a + b;
    }, n));
    
    // Forward + backward
    print_result(run_benchmark("Tensor add (fwd+bwd)", "autograd", [size]() {
        ag::Tensor a(ag::Matrix::Random(size, size), true);
        ag::Tensor b(ag::Matrix::Random(size, size), true);
        auto c = a + b;
        auto s = ag::sum(c);
        s.backward();
    }, n * 3));  // fwd + grad_a + grad_b
    
    print_result(run_benchmark("Tensor matmul (fwd+bwd)", "autograd", [size]() {
        ag::Tensor a(ag::Matrix::Random(size, size), true);
        ag::Tensor b(ag::Matrix::Random(size, size), true);
        auto c = a.matmul(b);
        auto s = ag::sum(c);
        s.backward();
    }, 2ULL * size * size * size * 3));  // fwd + 2 backward matmuls
    
    print_result(run_benchmark("Chain: A*B + C (fwd+bwd)", "autograd", [size]() {
        ag::Tensor a(ag::Matrix::Random(size, size), true);
        ag::Tensor b(ag::Matrix::Random(size, size), true);
        ag::Tensor c(ag::Matrix::Random(size, size), true);
        auto d = a.matmul(b) + c;
        auto s = ag::sum(d);
        s.backward();
    }));
}

void benchmark_activations() {
    print_subheader("Activation Functions");
    
    for (int size : {64, 256, 1024}) {
        ag::Matrix data = ag::Matrix::Random(1, size);
        size_t n = size;
        
        std::cout << "\n  Size: " << size << std::endl;
        
        // ReLU - very fast, branch-based
        print_result(run_benchmark("ReLU (fwd)", "activation", [&]() {
            ag::Tensor x(data, false);
            volatile auto y = ag::relu(x);
        }, n, n * sizeof(ag::Float) * 2, 1000));
        
        print_result(run_benchmark("ReLU (fwd+bwd)", "activation", [&]() {
            ag::Tensor x(data, true);
            auto y = ag::relu(x);
            auto s = ag::sum(y);
            s.backward();
        }, n * 2, 0, 500));
        
        // LeakyReLU
        print_result(run_benchmark("LeakyReLU (fwd+bwd)", "activation", [&]() {
            ag::Tensor x(data, true);
            auto y = ag::leaky_relu(x);
            auto s = ag::sum(y);
            s.backward();
        }, n * 2));
        
        // Tanh - more expensive
        nn::Tanh tanh_layer;
        print_result(run_benchmark("Tanh (fwd+bwd)", "activation", [&]() {
            ag::Tensor x(data, true);
            auto y = tanh_layer.forward(x);
            auto s = ag::sum(y);
            s.backward();
        }, n * 15));  // tanh uses exp, more ops
        
        // Sigmoid
        print_result(run_benchmark("Sigmoid (fwd+bwd)", "activation", [&]() {
            ag::Tensor x(data, true);
            auto y = ag::sigmoid(x);
            auto s = ag::sum(y);
            s.backward();
        }, n * 10));
        
        // Softmax (common in policy networks)
        print_result(run_benchmark("Softmax (fwd)", "activation", [&]() {
            ag::Tensor x(data, false);
            auto e = ag::exp(x);
            volatile auto y = e / ag::sum(e);
        }, n * 12));
    }
}

// ============================================================================
// Neural Network Layer Benchmarks
// ============================================================================

void benchmark_linear_layer() {
    print_subheader("Linear Layer (Dense/Fully Connected)");
    
    std::vector<std::tuple<int, int, int, std::string>> configs = {
        {1, 4, 64, "obs->hidden"},
        {1, 64, 64, "hidden->hidden"},
        {1, 64, 2, "hidden->action"},
        {1, 128, 128, "larger"},
        {32, 64, 64, "batch=32"},
    };
    
    for (auto& [batch, in, out, desc] : configs) {
        nn::Linear layer(in, out);
        ag::Matrix input_data = ag::Matrix::Random(batch, in);
        
        size_t flops_fwd = 2ULL * batch * in * out;
        size_t flops_bwd = flops_fwd * 3;  // grad_input + grad_weight + grad_bias
        
        std::cout << "\n  " << desc << " [" << batch << "x" << in << "] -> [" << batch << "x" << out << "]" << std::endl;
        
        print_result(run_benchmark("forward", "linear", [&]() {
            ag::Tensor input(input_data, false);
            volatile auto out = layer.forward(input);
        }, flops_fwd));
        
        print_result(run_benchmark("fwd+bwd", "linear", [&]() {
            ag::Tensor input(input_data, true);
            auto output = layer.forward(input);
            auto loss = ag::sum(output);
            loss.backward();
        }, flops_bwd));
    }
}

void benchmark_normalization_layers() {
    print_subheader("Normalization Layers");
    
    for (int size : {64, 128, 256}) {
        ag::Matrix data = ag::Matrix::Random(1, size);
        
        std::cout << "\n  Hidden size: " << size << std::endl;
        
        nn::LayerNorm ln(size);
        print_result(run_benchmark("LayerNorm (fwd)", "norm", [&]() {
            ag::Tensor x(data, false);
            volatile auto y = ln.forward(x);
        }, size * 5));
        
        print_result(run_benchmark("LayerNorm (fwd+bwd)", "norm", [&]() {
            ag::Tensor x(data, true);
            auto y = ln.forward(x);
            auto s = ag::sum(y);
            s.backward();
        }, size * 15));
    }
}

// ============================================================================
// MLP Network Benchmarks (Realistic RL Use Cases)
// ============================================================================

void benchmark_mlp_networks() {
    print_subheader("Complete MLP Networks");
    
    // Small RL policy: CartPole-like (4 obs -> 2 actions)
    {
        nn::Sequential model;
        model.add(nn::Linear(4, 64));
        model.add(nn::ReLU());
        model.add(nn::Linear(64, 64));
        model.add(nn::ReLU());
        model.add(nn::Linear(64, 2));
        
        ag::Matrix input = ag::Matrix::Random(1, 4);
        
        std::cout << "\n  Small Policy (4->64->64->2) - CartPole-like" << std::endl;
        
        print_result(run_benchmark("forward", "mlp", [&]() {
            ag::Tensor x(input, false);
            volatile auto out = model.forward(x);
        }, 2 * (4*64 + 64*64 + 64*2) + 64 + 64));
        
        print_result(run_benchmark("fwd+bwd+zero_grad", "mlp", [&]() {
            ag::Tensor x(input, true);
            auto out = model.forward(x);
            auto loss = ag::sum(out);
            loss.backward();
            model.zero_grad();
        }));
    }
    
    // Medium network: Atari-like (larger hidden)
    {
        nn::Sequential model;
        model.add(nn::Linear(128, 256));
        model.add(nn::ReLU());
        model.add(nn::Linear(256, 256));
        model.add(nn::ReLU());
        model.add(nn::Linear(256, 18));  // Atari action space
        
        ag::Matrix input = ag::Matrix::Random(1, 128);
        
        std::cout << "\n  Medium Policy (128->256->256->18) - Atari-like" << std::endl;
        
        print_result(run_benchmark("forward", "mlp", [&]() {
            ag::Tensor x(input, false);
            volatile auto out = model.forward(x);
        }));
        
        print_result(run_benchmark("fwd+bwd+zero_grad", "mlp", [&]() {
            ag::Tensor x(input, true);
            auto out = model.forward(x);
            auto loss = ag::sum(out);
            loss.backward();
            model.zero_grad();
        }));
    }
    
    // Continuous control: output mean + std
    {
        nn::Sequential actor;
        actor.add(nn::Linear(32, 128));
        actor.add(nn::ReLU());
        actor.add(nn::Linear(128, 128));
        actor.add(nn::ReLU());
        actor.add(nn::Linear(128, 8));  // 4 mean + 4 log_std
        
        ag::Matrix input = ag::Matrix::Random(1, 32);
        
        std::cout << "\n  Continuous Actor (32->128->128->8) - Robotics-like" << std::endl;
        
        print_result(run_benchmark("forward", "mlp", [&]() {
            ag::Tensor x(input, false);
            volatile auto out = actor.forward(x);
        }));
        
        print_result(run_benchmark("fwd+bwd+zero_grad", "mlp", [&]() {
            ag::Tensor x(input, true);
            auto out = actor.forward(x);
            auto loss = ag::sum(out);
            loss.backward();
            actor.zero_grad();
        }));
    }
}

// ============================================================================
// CNN Benchmarks (Atari-style)
// ============================================================================

void benchmark_cnn_networks() {
    print_subheader("CNN Networks (Atari-style)");
    
    // Atari-style CNN: 4-frame stack, 42x42 input (downscaled from 84x84)
    {
        nn::Sequential model;
        model.add(nn::Conv2D(4, 16, 8, 4, 0));    // 4x42x42 -> 16x9x9
        model.add(nn::ReLU());
        model.add(nn::Conv2D(16, 32, 4, 2, 0));   // 16x9x9 -> 32x3x3
        model.add(nn::ReLU());
        model.add(nn::Flatten());                  // -> 288
        model.add(nn::Linear(288, 256));
        model.add(nn::ReLU());
        model.add(nn::Linear(256, 18));            // Atari action space
        
        ag::Matrix input = ag::Matrix::Random({1, 4, 42, 42});
        
        std::cout << "\n  Atari DQN (4x42x42 -> 18 actions)" << std::endl;
        
        // Forward pass timing (FPS calculation)
        auto result_fwd = run_benchmark("forward", "cnn", [&]() {
            ag::Tensor x(input, false);
            volatile auto out = model.forward(x);
        });
        print_result(result_fwd);
        double fps_fwd = 1000000.0 / result_fwd.mean_us;
        std::cout << "    => " << std::fixed << std::setprecision(0) << fps_fwd << " fps (forward only)" << std::endl;
        
        // Full training step
        auto result_full = run_benchmark("fwd+bwd+zero_grad", "cnn", [&]() {
            ag::Tensor x(input, true);
            auto out = model.forward(x);
            auto loss = ag::sum(out);
            loss.backward();
            model.zero_grad();
        });
        print_result(result_full);
        double fps_full = 1000000.0 / result_full.mean_us;
        std::cout << "    => " << std::fixed << std::setprecision(0) << fps_full << " fps (full training)" << std::endl;
    }
    
    // Smaller CNN for microcontrollers
    {
        nn::Sequential model;
        model.add(nn::Conv2D(1, 8, 3, 2, 0));     // 1x28x28 -> 8x13x13
        model.add(nn::ReLU());
        model.add(nn::Conv2D(8, 16, 3, 2, 0));    // 8x13x13 -> 16x6x6
        model.add(nn::ReLU());
        model.add(nn::Flatten());                  // -> 576
        model.add(nn::Linear(576, 64));
        model.add(nn::ReLU());
        model.add(nn::Linear(64, 10));
        
        ag::Matrix input = ag::Matrix::Random({1, 1, 28, 28});
        
        std::cout << "\n  Small CNN (1x28x28 -> 10 classes, MNIST-like)" << std::endl;
        
        auto result_fwd = run_benchmark("forward", "cnn", [&]() {
            ag::Tensor x(input, false);
            volatile auto out = model.forward(x);
        });
        print_result(result_fwd);
        double fps_fwd = 1000000.0 / result_fwd.mean_us;
        std::cout << "    => " << std::fixed << std::setprecision(0) << fps_fwd << " fps (forward only)" << std::endl;
        
        auto result_full = run_benchmark("fwd+bwd+zero_grad", "cnn", [&]() {
            ag::Tensor x(input, true);
            auto out = model.forward(x);
            auto loss = ag::sum(out);
            loss.backward();
            model.zero_grad();
        });
        print_result(result_full);
        double fps_full = 1000000.0 / result_full.mean_us;
        std::cout << "    => " << std::fixed << std::setprecision(0) << fps_full << " fps (full training)" << std::endl;
    }
}

// ============================================================================
// Streaming RL Specific Benchmarks
// ============================================================================

void benchmark_streaming_rl() {
    print_subheader("Streaming RL Step Simulation");
    
    // Actor-Critic architecture (common in streaming RL)
    nn::Sequential actor;
    actor.add(nn::Linear(4, 64));
    actor.add(nn::ReLU());
    actor.add(nn::Linear(64, 2));
    
    nn::Sequential critic;
    critic.add(nn::Linear(4, 64));
    critic.add(nn::ReLU());
    critic.add(nn::Linear(64, 1));
    
    ag::Matrix state = ag::Matrix::Random(1, 4);
    
    std::cout << "\n  Actor-Critic (4->64->2 + 4->64->1)" << std::endl;
    
    print_result(run_benchmark("Actor forward", "streaming_rl", [&]() {
        ag::Tensor s(state, false);
        volatile auto action_logits = actor.forward(s);
    }));
    
    print_result(run_benchmark("Critic forward", "streaming_rl", [&]() {
        ag::Tensor s(state, false);
        volatile auto value = critic.forward(s);
    }));
    
    print_result(run_benchmark("Actor+Critic forward", "streaming_rl", [&]() {
        ag::Tensor s(state, false);
        volatile auto action_logits = actor.forward(s);
        volatile auto value = critic.forward(s);
    }));
    
    print_result(run_benchmark("Full AC step (fwd+bwd)", "streaming_rl", [&]() {
        ag::Tensor s(state, true);
        auto action_logits = actor.forward(s);
        auto value = critic.forward(s);
        auto loss = ag::sum(action_logits) + ag::sum(value);
        loss.backward();
        actor.zero_grad();
        critic.zero_grad();
    }));
    
    // Simulate multiple steps (typical RL loop)
    std::cout << "\n  Simulated RL Loop (100 steps)" << std::endl;
    
    auto loop_start = high_resolution_clock::now();
    for (int step = 0; step < 100; ++step) {
        ag::Tensor s(state, true);
        auto action_logits = actor.forward(s);
        auto value = critic.forward(s);
        auto loss = ag::sum(action_logits) + ag::sum(value);
        loss.backward();
        actor.zero_grad();
        critic.zero_grad();
    }
    auto loop_end = high_resolution_clock::now();
    double loop_time_ms = duration_cast<microseconds>(loop_end - loop_start).count() / 1000.0;
    double steps_per_sec = 100.0 / (loop_time_ms / 1000.0);
    
    std::cout << "  100 steps completed in " << std::fixed << std::setprecision(2) 
              << loop_time_ms << " ms (" << static_cast<int>(steps_per_sec) << " steps/sec)" << std::endl;
}

// ============================================================================
// Memory Bandwidth Benchmarks
// ============================================================================

void benchmark_memory_bandwidth() {
    print_subheader("Memory Bandwidth (Copy Operations)");
    
    for (int size : {1024, 4096, 16384, 65536}) {
        ag::Matrix src = ag::Matrix::Random(1, size);
        size_t bytes = size * sizeof(ag::Float) * 2;  // read + write
        
        print_result(run_benchmark(
            "Copy " + std::to_string(size) + " elements",
            "memory",
            [&]() {
                volatile auto dst = src;  // Copy
            },
            0, bytes, 1000
        ));
    }
}

// ============================================================================
// Main
// ============================================================================

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    
    std::cout << "\n";
    std::cout << "╔════════════════════════════════════════════════════════════════════════════╗\n";
    std::cout << "║                     TinyRL Performance Benchmark Suite                     ║\n";
    std::cout << "║                                                                            ║\n";
    std::cout << "║  Comprehensive benchmarks for real-time RL on embedded systems             ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════════════════════╝\n";
    
    // Print configuration
    std::cout << "\n  Configuration:" << std::endl;
    std::cout << "    Warmup iterations:    " << config::WARMUP_ITERATIONS << std::endl;
    std::cout << "    Benchmark iterations: " << config::BENCHMARK_ITERATIONS << std::endl;
    
    std::cout << "    Precision:            float32" << std::endl;

#ifdef AG_ENABLE_SIMD
    std::cout << "    SIMD:                 enabled" << std::endl;
    #if defined(__ARM_NEON) || defined(__ARM_NEON__)
    std::cout << "    SIMD type:            NEON (ARM)" << std::endl;
    #elif defined(__AVX2__)
    std::cout << "    SIMD type:            AVX2 (x86-64)" << std::endl;
    #elif defined(__SSE2__)
    std::cout << "    SIMD type:            SSE2 (x86)" << std::endl;
    #else
    std::cout << "    SIMD type:            scalar fallback" << std::endl;
    #endif
#else
    std::cout << "    SIMD:                 disabled" << std::endl;
#endif

    // Run benchmarks
    print_header("MATRIX OPERATIONS");
    benchmark_matrix_creation();
    benchmark_matrix_scalar_ops(config::SMALL_SIZE);
    benchmark_matrix_scalar_ops(config::MEDIUM_SIZE);
    benchmark_matrix_elementwise_ops(config::SMALL_SIZE);
    benchmark_matrix_elementwise_ops(config::MEDIUM_SIZE);
    benchmark_matrix_reductions(config::SMALL_SIZE);
    benchmark_matrix_reductions(config::MEDIUM_SIZE);
    benchmark_matmul();
    
    print_header("AUTOGRAD OPERATIONS");
    benchmark_tensor_operations(config::SMALL_SIZE);
    benchmark_tensor_operations(config::MEDIUM_SIZE);
    benchmark_activations();
    
    print_header("NEURAL NETWORK LAYERS");
    benchmark_linear_layer();
    benchmark_normalization_layers();
    
    print_header("COMPLETE NETWORKS");
    benchmark_mlp_networks();
    benchmark_cnn_networks();
    
    print_header("STREAMING RL WORKLOADS");
    benchmark_streaming_rl();
    
    print_header("MEMORY BANDWIDTH");
    benchmark_memory_bandwidth();
    
    // Summary
    std::cout << "\n";
    std::cout << "╔════════════════════════════════════════════════════════════════════════════╗\n";
    std::cout << "║                           Benchmark Complete                               ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════════════════════╝\n";
    
    return 0;
}

# C++ Examples

This directory contains C++ examples demonstrating TinyRL's core features.

## Table of Contents

- [Available Examples](#available-examples)
- [Building Examples](#building-examples)
- [Running Examples](#running-examples)
- [Troubleshooting](#troubleshooting)

## Available Examples

| Example | Description | Complexity |
|---------|-------------|------------|
| `minimal_operations.cpp` | Basic tensor operations and autograd | Beginner |
| `minimal_network_mlp.cpp` | Multi-layer perceptron training | Intermediate |
| `minimal_network_cnn.cpp` | Convolutional neural network | Advanced |

## Building Examples

### Prerequisites

- C++17 compatible compiler (GCC 13+, Clang 16+, or recent MSVC)
- CMake 3.14+
- TinyRL built and installed

### Build Instructions

```bash
# Navigate to examples directory
cd examples/cpp

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build all examples
make -j$(nproc)

# Or build specific example
make minimal_operations
make minimal_network_mlp
make minimal_network_cnn
```

### Build Options

```bash
# Debug build with verbose output
cmake -DCMAKE_BUILD_TYPE=Debug -DCMAKE_VERBOSE_MAKEFILE=ON ..

# Release build with optimizations
cmake -DCMAKE_BUILD_TYPE=Release ..
```

## Running Examples

### Basic Operations Example

```bash
# Run basic tensor operations
./minimal_operations

# Expected output:
# Creating tensors...
# Performing operations...
# Computing gradients...
# x gradients:
# [matrix output]
# y gradients:
# [matrix output]
```

### Neural Network Examples

```bash
# Run MLP training
./minimal_network_mlp

# Expected output:
# Training multi-layer perceptron...
# Epoch 0, Loss: [value]
# Epoch 10, Loss: [value]
# ...
# Training completed!

# Run CNN training
./minimal_network_cnn

# Expected output:
# Training convolutional neural network...
# Epoch 0, Loss: [value]
# Epoch 5, Loss: [value]
# ...
# Training completed!
```

### Reinforcement Learning Example

```bash
# Run Actor-Critic training
Refer to the StreamAC examples in `../stream_x/` for RL demos.

# Expected output:
# Training Actor-Critic agent...
# Episodic return of [value] at step [value]
# Episodic return of [value] at step [value]
# ...
# Training completed!
```

## Example Descriptions

### minimal_operations.cpp

**Purpose**: Demonstrates basic tensor operations and automatic differentiation.

**Key Features**:
- Tensor creation and manipulation
- Basic arithmetic operations
- Matrix multiplication
- Automatic gradient computation
- Broadcasting operations

**Learning Objectives**:
- Understand tensor data structures
- Learn automatic differentiation workflow
- Practice basic mathematical operations
- See gradient computation in action

**Code Highlights**:
```cpp
// Create tensors with automatic differentiation
ag::Tensor x(ag::Matrix::Random(2, 3), true, "x");
ag::Tensor y(ag::Matrix::Random(3, 2), true, "y");

// Perform operations
auto z = x.matmul(y);
auto loss = ag::sum(z);

// Compute gradients
loss.backward();
std::cout << "Gradients:\n" << x.grad() << std::endl;
```

### minimal_network_mlp.cpp

**Purpose**: Shows how to build and train a multi-layer perceptron.

**Key Features**:
- Sequential model construction
- Linear layers and activation functions
- SGD optimizer usage
- Training loop implementation
- Loss computation and backpropagation

**Learning Objectives**:
- Build neural network architectures
- Implement training loops
- Use optimizers effectively
- Monitor training progress

**Code Highlights**:
```cpp
// Create sequential model
nn::Sequential model;
model.add(nn::Linear(784, 128));
model.add(nn::ReLU());
model.add(nn::Linear(128, 10));

// Training loop
for (int epoch = 0; epoch < epochs; ++epoch) {
    auto output = model.forward(input);
    auto loss = compute_loss(output, target);
    
    optimizer.zero_grad();
    loss.backward();
    optimizer.step();
}
```

### minimal_network_cnn.cpp

**Purpose**: Demonstrates convolutional neural network training.

**Key Features**:
- Convolutional layer usage
- 4D tensor operations
- CNN architecture design
- Image data processing
- Advanced training techniques

**Learning Objectives**:
- Work with 4D tensors (batch, channels, height, width)
- Design CNN architectures
- Handle image data
- Optimize convolutional operations

**Code Highlights**:
```cpp
// Create CNN model
nn::Sequential model;
model.add(nn::Conv2D(3, 16, 3, 1, 1));
model.add(nn::ReLU());
model.add(nn::Conv2D(16, 32, 3, 1, 1));
model.add(nn::ReLU());

// Process 4D input (batch, channels, height, width)
ag::Tensor input(ag::Matrix::Random(4, 3, 32, 32), false);
auto output = model.forward(input);
```

### minimal_ac.cpp

**Purpose**: Implements Actor-Critic reinforcement learning.

**Key Features**:
- Policy gradient methods
- Value function approximation
- Environment interaction
- Reward processing
- Online learning algorithms

**Learning Objectives**:
- Understand RL fundamentals
- Implement policy gradients
- Work with continuous action spaces
- Handle sequential decision making

**Code Highlights**:
```cpp
// Create actor and critic networks
nn::Sequential actor, critic;
actor.add(nn::Linear(state_dim, 64));
actor.add(nn::ReLU());
actor.add(nn::Linear(64, action_dim));

// Training loop
for (int episode = 0; episode < episodes; ++episode) {
    auto action = sample_action(state);
    auto [reward, done] = environment.step(action);
    
    // Update networks
    update_networks(state, action, reward, next_state, done);
}
```

## Customizing Examples

### Modifying Network Architectures

```cpp
// Change layer sizes
model.add(nn::Linear(784, 256));  // Larger hidden layer
model.add(nn::ReLU());
model.add(nn::Linear(256, 128));  // Additional layer
model.add(nn::ReLU());
model.add(nn::Linear(128, 10));
```

### Adjusting Training Parameters

```cpp
// Modify learning rate
ag::SGD optimizer(0.001);  // Lower learning rate

// Change number of epochs
int epochs = 200;  // More training epochs

// Adjust batch size
int batch_size = 64;  // Larger batches
```

### Adding New Features

```cpp
// Add learning rate scheduling
double lr = 0.01 * std::pow(0.95, epoch);
SGD optimizer(lr);

// Add early stopping
if (loss.item() < 0.001) {
    std::cout << "Converged early at epoch " << epoch << std::endl;
    break;
}
```

## Troubleshooting

### Common Issues

#### Build Errors

**Error**: `fatal error: 'autograd/autograd.h' file not found`
**Solution**: Ensure TinyRL is properly installed or set include paths:
```bash
cmake -DCMAKE_PREFIX_PATH=/path/to/tinyrl/install ..
```

**Error**: `error: 'std::expected' is not a member of 'std'`
**Solution**: Use C++17 compatible compiler:
```bash
cmake -DCMAKE_CXX_STANDARD=17 ..
```

#### Runtime Errors

**Error**: `terminate called after throwing an instance of 'std::bad_alloc'`
**Solution**: Reduce model size or batch size:
```cpp
// Use smaller network
model.add(nn::Linear(784, 64));  // Smaller hidden layer

// Use smaller batch
int batch_size = 16;  // Reduce batch size
```

**Error**: `NaN values in gradients`
**Solution**: Check for numerical instability:
```cpp
// Gradient clipping (manual)
ag::Float grad_norm = 0.0f;
for (const auto& layer : model.layers()) {
    if (!layer || !layer->has_parameters()) continue;
    for (auto* p : layer->get_parameters()) {
        grad_norm += p->grad().dot(p->grad());
    }
}
grad_norm = std::sqrt(grad_norm);

if (grad_norm > 1.0f) {
    ag::Float scale = 1.0f / grad_norm;
    for (const auto& layer : model.layers()) {
        if (!layer || !layer->has_parameters()) continue;
        for (auto* p : layer->get_parameters()) {
            p->grad() *= scale;
        }
    }
}
```

### Debugging Tips

#### Enable Debug Output

```bash
# Run with debug information
./minimal_operations 2>&1 | tee output.log

# Use GDB for debugging
gdb --args ./minimal_network_mlp
```

#### Memory Profiling

```bash
# Check for memory leaks (macOS)
leaks -atExit -- ./minimal_operations

# Use valgrind (Linux)
valgrind --leak-check=full ./minimal_operations
```

#### Performance Profiling

```bash
# Profile with perf (Linux)
perf record ./minimal_network_cnn
perf report

# Use gprof
gprof ./minimal_network_cnn gmon.out > profile.txt
```

## Next Steps

After running these examples:

1. **Experiment with parameters**: Try different learning rates, network sizes, and training epochs
2. **Add new layers**: Implement custom layers or activation functions
3. **Try different datasets**: Apply the examples to your own data
4. **Explore advanced features**: Check out the Python examples for more complex scenarios
5. **Read the documentation**: Visit the [API Reference](../../docs/api.md) for detailed information

## Additional Resources

- [API Reference](../../docs/api.md) - Complete API documentation
- [Examples Guide](../../docs/examples.md) - More detailed examples
- [Neural Networks Guide](../../docs/nn.md) - Neural network concepts
- [Python Examples](../python/) - Python equivalent examples
- [Main Documentation](../../docs/) - Comprehensive guides

---

For questions or issues with the examples, please check the [troubleshooting section](#troubleshooting) or open an issue on GitHub.

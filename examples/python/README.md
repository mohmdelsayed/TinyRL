# Python Examples

This directory contains Python examples demonstrating TinyRL's features using the Python bindings.

## Table of Contents

- [Available Examples](#available-examples)
- [Setup and Installation](#setup-and-installation)
- [Running Examples](#running-examples)
- [Troubleshooting](#troubleshooting)

## Available Examples

| Example | Description | Dependencies |
|---------|-------------|--------------|
| `minimal_operations.py` | Basic tensor operations and autograd | numpy |
| `minimal_network_mlp.py` | Multi-layer perceptron training | numpy |
| `minimal_network_cnn.py` | Convolutional neural network | numpy |
| `full_training_mnist.py` | Complete MNIST pipeline | numpy, matplotlib |
| `full_training_cifar10.py` | Complete CIFAR-10 pipeline | numpy, matplotlib |
| `full_training_spiral.py` | Spiral dataset classification | numpy |
| `minimal_ac_mujoco.py` | Actor-Critic with MuJoCo | numpy, gymnasium, mujoco |

## Setup and Installation

### Prerequisites

- Python 3.8+
- TinyRL Python bindings built and installed
- NumPy (required for all examples)
- Optional: Matplotlib, Gymnasium, MuJoCo (for advanced examples)

### Building Python Bindings

```bash
# From the project root
./install.sh --with-bindings

# Or manual build
cd bindings && mkdir build && cd build
cmake .. && make -j$(nproc)
```

### Installing Dependencies

```bash
# Install required packages
pip install numpy

# For visualization examples
pip install matplotlib

# For reinforcement learning examples
pip install gymnasium
pip install mujoco  # If using MuJoCo environments
```

### Verifying Installation

```python
# Test import
import autograd
import numpy as np

print(f"TinyRL module: {autograd}")
print(f"NumPy version: {np.__version__}")

# Test basic functionality
x = autograd.Tensor(np.random.rand(2, 3), requires_grad=True)
y = autograd.Tensor(np.random.rand(3, 2), requires_grad=True)
z = x.matmul(y)
print("Matrix multiplication successful!")
```

## Running Examples

### Basic Operations Example

```bash
# Run basic tensor operations
python minimal_operations.py

# Expected output:
# Creating tensors...
# Performing operations...
# Computing gradients...
# x gradients:
# [[ 0.123  0.456  0.789]
#  [ 0.234  0.567  0.890]]
# y gradients:
# [[ 0.345  0.678]
#  [ 0.456  0.789]
#  [ 0.567  0.890]]
```

### Neural Network Examples

```bash
# Run MLP training
python minimal_network_mlp.py

# Expected output:
# Training multi-layer perceptron...
# Epoch 0, Loss: 2.345
# Epoch 10, Loss: 1.234
# Epoch 20, Loss: 0.567
# ...
# Training completed!

# Run CNN training
python minimal_network_cnn.py

# Expected output:
# Training convolutional neural network...
# Epoch 0, Loss: 2.123
# Epoch 5, Loss: 1.456
# Epoch 10, Loss: 0.789
# ...
# Training completed!
```

### Full Training Examples

```bash
# Run MNIST training
python full_training_mnist.py

# Expected output:
# Loading MNIST data...
# Training on 60000 samples, testing on 10000 samples
# Epoch 1/10, Loss: 2.345, Accuracy: 0.123
# Epoch 2/10, Loss: 1.234, Accuracy: 0.456
# ...
# Final test accuracy: 0.987

# Run CIFAR-10 training
python full_training_cifar10.py

# Expected output:
# Loading CIFAR-10 data...
# Training on 50000 samples, testing on 10000 samples
# Epoch 1/50, Loss: 2.123, Accuracy: 0.234
# Epoch 2/50, Loss: 1.567, Accuracy: 0.345
# ...
# Final test accuracy: 0.876
```

### Reinforcement Learning Example

```bash
# Run Actor-Critic training (requires MuJoCo)
python minimal_ac_mujoco.py

# Expected output:
# Training Actor-Critic agent on HalfCheetah-v4...
# Episode 0, Total Reward: -123.45
# Episode 10, Total Reward: -89.67
# Episode 20, Total Reward: -45.23
# ...
# Training completed!
```

## Example Descriptions

### minimal_operations.py

**Purpose**: Demonstrates basic tensor operations and automatic differentiation using Python bindings.

**Key Features**:
- Tensor creation from NumPy arrays
- Basic arithmetic operations
- Matrix multiplication
- Automatic gradient computation
- Broadcasting operations

**Learning Objectives**:
- Understand Python API for TinyRL
- Learn automatic differentiation workflow
- Practice basic mathematical operations
- See gradient computation in action

**Code Highlights**:
```python
import autograd
import numpy as np

# Create tensors from NumPy arrays
x = autograd.Tensor(np.random.rand(2, 3), requires_grad=True)
y = autograd.Tensor(np.random.rand(3, 2), requires_grad=True)

# Perform operations
z = x.matmul(y)
loss = autograd.sum(z)

# Compute gradients
loss.backward()
print("x gradients:", x.grad())
print("y gradients:", y.grad())
```

### minimal_network_mlp.py

**Purpose**: Shows how to build and train a multi-layer perceptron using Python bindings.

**Key Features**:
- Sequential model construction
- Linear layers and activation functions
- SGD optimizer usage
- Training loop implementation
- Loss computation and backpropagation

**Learning Objectives**:
- Build neural network architectures in Python
- Implement training loops
- Use optimizers effectively
- Monitor training progress

**Code Highlights**:
```python
import autograd
import numpy as np

# Create sequential model
model = autograd.Sequential()
model.add(autograd.Linear(784, 128))
model.add(autograd.ReLU())
model.add(autograd.Linear(128, 10))

# Training loop
for epoch in range(epochs):
    output = model.forward(input)
    loss = compute_loss(output, target)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### minimal_network_cnn.py

**Purpose**: Demonstrates convolutional neural network training using Python bindings.

**Key Features**:
- Convolutional layer usage
- 4D tensor operations
- CNN architecture design
- Image data processing
- Advanced training techniques

**Learning Objectives**:
- Work with 4D tensors in Python
- Design CNN architectures
- Handle image data
- Optimize convolutional operations

**Code Highlights**:
```python
import autograd
import numpy as np

# Create CNN model
model = autograd.Sequential()
model.add(autograd.Conv2D(3, 16, 3, 1, 1))
model.add(autograd.ReLU())
model.add(autograd.Conv2D(16, 32, 3, 1, 1))
model.add(autograd.ReLU())

# Process 4D input (batch, channels, height, width)
input_data = np.random.rand(4, 3, 32, 32)
input_tensor = autograd.Tensor(input_data, requires_grad=False)
output = model.forward(input_tensor)
```

### full_training_mnist.py

**Purpose**: Complete MNIST training pipeline with data loading, training, and evaluation.

**Key Features**:
- MNIST dataset loading and preprocessing
- Complete training pipeline
- Validation and testing
- Performance metrics
- Visualization of results

**Learning Objectives**:
- Implement complete training workflows
- Handle real datasets
- Evaluate model performance
- Visualize training progress

**Code Highlights**:
```python
import autograd
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST data
train_data, train_labels = load_mnist_data('train')
test_data, test_labels = load_mnist_data('test')

# Create model and optimizer
model = create_mnist_model()
optimizer = autograd.SGD(0.01)
optimizer.add_parameters(model.layers())

# Training loop with validation
for epoch in range(epochs):
    train_loss, train_acc = train_epoch(model, optimizer, train_data, train_labels)
    val_loss, val_acc = validate_epoch(model, test_data, test_labels)
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss:.3f}, Accuracy: {train_acc:.3f}")

# Plot training curves
plot_training_curves(train_losses, train_accuracies, val_losses, val_accuracies)
```

### full_training_cifar10.py

**Purpose**: Complete CIFAR-10 training pipeline with advanced CNN architecture.

**Key Features**:
- CIFAR-10 dataset handling
- Advanced CNN architecture
- Data augmentation
- Learning rate scheduling
- Model checkpointing

**Learning Objectives**:
- Work with complex image datasets
- Design advanced CNN architectures
- Implement data augmentation
- Use learning rate scheduling

**Code Highlights**:
```python
import autograd
import numpy as np

# Create advanced CNN model
model = create_cifar10_model()
model.add(autograd.Conv2D(3, 64, 3, 1, 1))
model.add(autograd.ReLU())
model.add(autograd.Conv2D(64, 128, 3, 2, 1))  # Downsample
model.add(autograd.ReLU())
model.add(autograd.Conv2D(128, 256, 3, 2, 1))  # Downsample
model.add(autograd.ReLU())

# Learning rate scheduling
scheduler = LearningRateScheduler(0.1, 0.1, 30)

# Training with data augmentation
for epoch in range(epochs):
    lr = scheduler.get_lr(epoch)
    optimizer = autograd.SGD(lr)
    
    # Apply data augmentation
    augmented_data = augment_data(train_data)
    
    train_loss, train_acc = train_epoch(model, optimizer, augmented_data, train_labels)
```

### minimal_ac_mujoco.py

**Purpose**: Implements Actor-Critic reinforcement learning with MuJoCo environments.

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
```python
import autograd
import numpy as np
import gymnasium as gym

# Create environment
env = gym.make('HalfCheetah-v4')

# Create actor and critic networks
actor = create_actor_network(state_dim, action_dim)
critic = create_critic_network(state_dim)

# Training loop
for episode in range(episodes):
    state = env.reset()
    total_reward = 0
    
    while True:
        # Sample action
        action = sample_action(actor, state)
        
        # Take action
        next_state, reward, done, _ = env.step(action)
        
        # Update networks
        update_networks(actor, critic, state, action, reward, next_state, done)
        
        state = next_state
        total_reward += reward
        
        if done:
            break
    
    print(f"Episode {episode}, Total Reward: {total_reward:.2f}")
```

## Customizing Examples

### Modifying Network Architectures

```python
# Change layer sizes
model = autograd.Sequential()
model.add(autograd.Linear(784, 256))  # Larger hidden layer
model.add(autograd.ReLU())
model.add(autograd.Linear(256, 128))  # Additional layer
model.add(autograd.ReLU())
model.add(autograd.Linear(128, 10))
```

### Adjusting Training Parameters

```python
# Modify learning rate
optimizer = autograd.SGD(0.001)  # Lower learning rate

# Change number of epochs
epochs = 200  # More training epochs

# Adjust batch size
batch_size = 64  # Larger batches
```

### Adding New Features

```python
# Add learning rate scheduling
def get_lr(epoch):
    return 0.01 * (0.95 ** epoch)

# Add early stopping
if loss.item() < 0.001:
    print(f"Converged early at epoch {epoch}")
    break

# Gradient norm monitoring (Python bindings return gradient copies)
def grad_norm(model):
    import numpy as np
    total_norm = 0.0
    for layer in model.layers():
        if hasattr(layer, "weights"):
            total_norm += np.linalg.norm(layer.weights.grad()) ** 2
        if hasattr(layer, "bias"):
            total_norm += np.linalg.norm(layer.bias.grad()) ** 2
    return total_norm ** 0.5
```

## Troubleshooting

### Common Issues

#### Import Errors

**Error**: `ModuleNotFoundError: No module named 'autograd'`
**Solution**: Ensure Python bindings are built and in Python path:
```bash
# Rebuild bindings
cd bindings && mkdir build && cd build
cmake .. && make -j$(nproc)

# Add to Python path
export PYTHONPATH=$PYTHONPATH:/path/to/tinyrl/examples/python
```

**Error**: `ImportError: cannot import name 'Tensor' from 'autograd'`
**Solution**: Check if bindings are compatible with your Python version:
```python
import autograd
print(autograd)
```

#### Runtime Errors

**Error**: `ValueError: operands could not be broadcast together`
**Solution**: Check tensor shapes before operations:
```python
# Debug tensor shapes
print("x shape:", x.shape())
print("y shape:", y.shape())

# Ensure compatible shapes
if x.shape()[1] != y.shape()[0]:
    raise ValueError(f"Shape mismatch: {x.shape()} vs {y.shape()}")
```

**Error**: `RuntimeError: CUDA out of memory`
**Solution**: Reduce batch size or model size:
```python
# Use smaller batch
batch_size = 16  # Reduce from 32

# Use smaller model
model.add(autograd.Linear(784, 64))  # Reduce hidden layer size
```

### Debugging Tips

#### Enable Debug Output

```python
# Add debug prints
print(f"Input shape: {input.shape()}")
print(f"Output shape: {output.shape()}")
print(f"Loss value: {loss.item()}")

# Use Python debugger
import pdb; pdb.set_trace()
```

#### Memory Profiling

```python
# Monitor memory usage
import psutil
import os

def print_memory_usage():
    process = psutil.Process(os.getpid())
    print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")

# Call at key points
print_memory_usage()
```

#### Performance Profiling

```python
# Profile execution time
import time

start_time = time.time()
# Your code here
end_time = time.time()
print(f"Execution time: {end_time - start_time:.4f} seconds")

# Use cProfile for detailed profiling
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()
# Your code here
profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

## Next Steps

After running these examples:

1. **Experiment with parameters**: Try different learning rates, network sizes, and training epochs
2. **Add new layers**: Implement custom layers or activation functions
3. **Try different datasets**: Apply the examples to your own data
4. **Explore advanced features**: Check out the C++ examples for more complex scenarios
5. **Read the documentation**: Visit the [API Reference](../../docs/api.md) for detailed information

## Additional Resources

- [API Reference](../../docs/api.md) - Complete API documentation
- [Examples Guide](../../docs/examples.md) - More detailed examples
- [Python Bindings Guide](../../docs/python_bindings.md) - Python-specific documentation
- [C++ Examples](../cpp/) - C++ equivalent examples
- [Main Documentation](../../docs/) - Comprehensive guides

---

For questions or issues with the examples, please check the [troubleshooting section](#troubleshooting) or open an issue on GitHub.
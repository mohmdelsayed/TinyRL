# Stream-X: Streaming Deep Reinforcement Learning

This directory contains the Stream-X module—streaming deep RL algorithms that learn from experience in real-time without replay buffers.

## Overview

| Algorithm | Description | Action Space |
|-----------|-------------|--------------|
| **StreamAC** | Streaming Actor-Critic | Continuous & Discrete |
| **StreamQ** | Streaming Q-learning | Discrete |
| **StreamSARSA** | Streaming SARSA | Discrete |

### Key Features

- **ObGD Optimizer**: Overshooting-bounded Gradient Descent for online updates
- **Observation Normalization**: Running statistics for stable training
- **Reward Scaling**: Automatic reward normalization
- **Memory Efficient**: No replay buffer required

## Building

```bash
./install.sh --with-stream-x
```

Or via CMake:

```bash
cmake .. -DAUTOGRAD_BUILD_STREAM_X=ON
```

## Examples

### CartPole

```bash
./minimal_ac_cartpole_continuous   # StreamAC continuous
./minimal_ac_cartpole_discrete     # StreamAC discrete
./minimal_q_cartpole      # StreamQ
./minimal_sarsa_cartpole  # StreamSARSA
```

### Atari Environments

```bash
./minimal_q_pong      # Pong with StreamQ
./minimal_q_pong_ram  # Pong (RAM) with StreamQ
```

### Python

```bash
cd python
python stream_ac_mujoco.py
python stream_q_atari.py
```

## Architecture

### Atari Environments

| Environment | Resolution | Actions | Notes |
|-------------|------------|---------|-------|
| **Pong** | 42×42 | 3 (STAY, UP, DOWN) | Max score: 21 |

The Pong environment includes frame skipping (4 frames) with max pooling.

For detailed API documentation, see the [RL Guide](../../docs/rl.md).

## Architecture

Stream-X demonstrates several key concepts for building on the TinyRL Autograd core:

### 1. **Atari Environments**

The framework includes an Atari-accurate Pong environment for StreamQ training:

#### Pong Environment
```cpp
#include "src/pong.h"

// Create environment with frame skipping
PongEnv env(21, 4);  // max_score, frame_skip

// Reset and get initial observation
auto [obs, info] = env.reset();  // 42x42 grayscale frame

// Take action (0=STAY, 1=UP, 2=DOWN)
auto [next_obs, reward, terminated, truncated] = env.step(action);

// Rewards: +1 (opponent miss), -1 (player miss), 0 (otherwise)
// Game ends when either player reaches max_score (21)
```

**Key Features:**
- **Resolution**: 160×210 internal, downsampled to 42×42
- **Actions**: 3 (STAY, UP, DOWN)
- **Frame skip**: 4 frames with max pooling over last 2
- **Physics**: Atari-accurate ball/paddle sizes and speeds
- **Visualization**: GUI available with `visualize_pong_gui`

#### Training with StreamQ

The Pong environment is designed for StreamQ (online Q-learning):

```cpp
#include "src/pong.h"
#include "src/stream_q.h"

// Create network (Conv2D → Linear with 90% sparsity)
nn::Sequential network;
network.add(nn::Conv2D(/*in_ch=*/2, /*out_ch=*/8, /*kernel=*/5, /*stride=*/3, /*pad=*/0, /*sparsity=*/0.9f));
network.add(nn::LayerNorm());
network.add(nn::LeakyReLU());
network.add(nn::Conv2D(8, 16, 3, 2, 0, 0.9f));
network.add(nn::LayerNorm());
network.add(nn::LeakyReLU());
network.add(nn::Conv2D(16, 16, 3, 2, 0, 0.9f));
network.add(nn::LayerNorm());
network.add(nn::LeakyReLU());
network.add(nn::Flatten());
network.add(nn::Linear(64, 64, 0.9f));
network.add(nn::LayerNorm());
network.add(nn::LeakyReLU());
network.add(nn::Linear(64, num_actions, 0.9f));

// Create StreamQ agent
StreamQ agent(/*n_obs=*/num_obs, /*n_actions=*/num_actions, /*lr=*/1e-4f, /*gamma=*/0.99f,
              /*lambda=*/0.8f, /*kappa=*/2.0f);
agent.set_model(network);

// Training loop
for (int step = 0; step < total_steps; step++) {
    ag::Matrix norm_s = agent.normalize_observation(obs);
    ag::Tensor s(norm_s, false);
    auto [action, is_nongreedy] = agent.sample_action(s);
    auto [next_obs, reward, done, truncated] = env.step(action);
    ag::Float scaled_r = agent.scale_reward(reward, done || truncated);
    ag::Matrix norm_sn = agent.normalize_observation(next_obs);
    ag::Tensor sn(norm_sn, false);
    agent.update(s, action, scaled_r, sn, done || truncated, is_nongreedy);
    
    if (done || truncated) env.reset();
}
```

**Network Architecture:**
- Conv2D: 2 channels → 8 filters (5×5 kernel, stride 3)
- Conv2D: 8 channels → 16 filters (3×3 kernel, stride 2)
- Conv2D: 16 channels → 16 filters (3×3 kernel, stride 2)
- Flatten → Linear(64 → 64) → LeakyReLU → Linear(64 → actions)
- 90% sparse initialization for efficient learning

### 2. **Header-Only Extension**
```cpp
// All Stream-X functionality is header-only
#include "stream_x/stream_ac_continuous.h"
#include "stream_x/stream_ac_discrete.h"
#include "stream_x/stream_q.h"
#include "stream_x/obgd.h"
```

### 3. **AutoGrad Integration**
```cpp
// Uses AutoGrad tensors and operations
ag::Tensor policy_output = policy_network.forward(state);
ag::Tensor loss = ag::sum(ag::pow(advantage * log_probs, 2.0));
loss.backward();
```

### 4. **Independent Python Bindings**
```cpp
// Stream-X has its own Python module
PYBIND11_MODULE(stream_x, m) {
    py::class_<ContinuousStreamAC>(m, "ContinuousStreamAC")...
}
```

### 5. **CMake Integration**
```cmake
# Can be built standalone or as part of a larger project
find_package(AutoGrad REQUIRED)
target_link_libraries(stream_x INTERFACE AutoGrad::autograd)
```

## Running the Examples

### Build All Examples
```bash
cmake -S . -B build -DAUTOGRAD_BUILD_STREAM_X=ON
cmake --build build --config Release
```

### Run Atari Examples
```bash
# Train Pong agent
./build/examples/stream_x/minimal_q_pong

# Train Pong agent (RAM variant)
./build/examples/stream_x/minimal_q_pong_ram

# Visualize Pong environment (interactive)
./build/examples/stream_x/visualize_pong_gui
```

### Controls for GUI Visualization
- **Pong**: Arrow keys (↑/↓) to control player paddle
- **ESC**: Quit

## Building Your Own Extension

Use Stream-X as a template for building your own AutoGrad extensions:

### 1. **Directory Structure**
```
your_extension/
├── src/                    # Header files
├── bindings/              # Python bindings
├── python/                # Python examples
├── CMakeLists.txt         # Build configuration
└── README.md              # Documentation
```

### 2. **CMake Template**
```cmake
find_package(AutoGrad REQUIRED)
add_library(your_extension INTERFACE)
target_link_libraries(your_extension INTERFACE AutoGrad::autograd)
```

### 3. **Python Bindings Template**
```cpp
#include <pybind11/pybind11.h>
// Include AutoGrad Matrix type caster
// Define your classes...

PYBIND11_MODULE(your_extension, m) {
    // Your bindings here
}
```

## Performance

Stream-X demonstrates advanced optimization techniques:

- **Eligibility Traces**: Efficient temporal credit assignment
- **Running Statistics**: O(1) normalization updates
- **Streaming Updates**: No batch storage required
- **Gradient Accumulation**: Stable learning in non-stationary environments

## Contributing

Stream-X serves as both a useful RL library and a reference implementation. Contributions welcome:

- Additional optimizers (Adam, momentum SGD)
- More normalization techniques
- Advanced actor-critic variants
- Performance optimizations

## License

Stream-X inherits AutoGrad's MIT license. Free to use in academic and commercial projects.

---

**Stream-X** — Streaming Deep RL for TinyRL

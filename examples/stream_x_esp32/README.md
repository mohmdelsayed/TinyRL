# ESP32 StreamAC Example

Run streaming reinforcement learning directly on ESP32-S3 microcontrollers using PlatformIO.

## Overview

StreamAC enables real-time learning on microcontrollers without replay buffers or batch updates. This example demonstrates:

| Feature | Description |
|---------|-------------|
| **Real-time Learning** | Continuous policy updates |
| **Minimal Footprint** | Header-only, optimized memory |
| **Low Latency** | No host PC required |
| **Power Efficient** | Designed for battery operation |
| **ESP32-S3 DSP** | Hardware-accelerated operations |

## ESP32-S3 DSP Optimizations

This example includes specialized optimizations for ESP32-S3 using the ESP-DSP library:

| Operation | Speedup | Notes |
|-----------|---------|-------|
| Matrix multiply | 2-3x | `dspm_mult_f32` |
| Dot product | 3-4x | `dsps_dotprod_f32` |
| Element-wise ops | 2x | Vectorized implementations |

The optimizations are **auto-enabled** when building for ESP32-S3.

## Hardware Requirements

### Recommended

| Component | Specification |
|-----------|--------------|
| Board | ESP32-S3 WROOM |
| PSRAM | 8MB (for larger models) |
| Flash | 4MB+ |

### Minimum

- RAM: 512KB
- Flash: 2MB
- CPU: 240MHz dual-core

## Quick Start

```bash
# Install PlatformIO
pip install platformio

# Build and upload
cd examples/stream_x_esp32
pio run --target upload

# Monitor output
pio device monitor
```

## Project Structure

```
stream_x_esp32/
├── platformio.ini        # PlatformIO configuration
├── boards/               # Custom board definitions
└── src/
    ├── stream_ac_continuous.cpp   # Continuous actions
    ├── stream_ac_discrete.cpp     # Discrete actions
    ├── stream_q.cpp                # Q-learning example
    ├── stream_q_atari.cpp          # Atari (Pong) example
    └── stream_q_pong_ram.cpp       # Pong (RAM) example
```

## Configuration

Edit `platformio.ini` to select the main file:
```ini
build_src_filter = +<stream_ac_continuous.cpp>
```

### ESP-DSP Library

The ESP-DSP library is automatically included via `platformio.ini`:
```ini
lib_deps =
    espressif/esp-dsp@^1.4.0
```

## See Also

- [ESP32 Guide](../../docs/esp32.md)
- [Stream-X Documentation](../../docs/rl.md)
- **Sensors**: IMU, temperature sensors for environment interaction
- **Actuators**: Servos, motors, relays for action execution

## Quick Start

### 1. Prerequisites

Install PlatformIO IDE:
```bash
# Install PlatformIO Core
pip install platformio

# Or use VS Code extension
# Install "PlatformIO IDE" extension
```

### 2. Setup Project

```bash
# Navigate to the ESP32 example
cd examples/stream_x_esp32

# Verify project structure
ls -la
# Should show: platformio.ini, src/, boards/
```

### 3. Connect Hardware

1. **Connect your ESP32 board** via USB
2. **Identify the port**:
   ```bash
   # Linux/macOS
   ls /dev/ttyUSB*  # or /dev/ttyACM* or /dev/tty.wchusbserial* or /dev/cu*
   
   # Windows
   # Check Device Manager for COM port
   ```

### 4. Build and Upload

```bash
# Build the project
pio run

# Upload to device
pio run --target upload

# Monitor serial output
pio device monitor
```

### 5. Expected Output
```
Starting training loop...
Episode: 1 Episodic return: 15.000000 Time Step: 15
Episode: 2 Episodic return: 16.000000 Time Step: 31
Episode: 3 Episodic return: 20.000000 Time Step: 51
Episode: 4 Episodic return: 16.000000 Time Step: 67
Episode: 5 Episodic return: 21.000000 Time Step: 88
...
Episode: 40 Episodic return: 200.000000 Time Step: 2161
Episode: 41 Episodic return: 200.000000 Time Step: 2360
Episode: 42 Episodic return: 200.000000 Time Step: 2559
Episode: 43 Episodic return: 189.000000 Time Step: 2748
Episode: 44 Episodic return: 108.000000 Time Step: 2856
Episode: 45 Episodic return: 200.000000 Time Step: 3055
```

## Project Structure

```
examples/stream_x_esp32/
├── platformio.ini                    # Build configuration
├── src/
│   ├── stream_ac_continuous.cpp     # Main application code (default)
│   └── getentropy_dummy.c           # Entropy source for embedded
├── boards/
│   └── freenove_esp32_s3_wroom.json # Board-specific configuration
└── README.md                        # This file
```

### Key Files

#### `platformio.ini`
Build configuration with TinyRL-specific settings:
```ini
[env:freenove_esp32_s3_wroom]
platform = espressif32
board = freenove_esp32_s3_wroom
framework = arduino

; TinyRL build flags
build_flags = 
    -DAG_EMBEDDED                    ; Enable embedded mode
    -DAG_ENABLE_SIMD=OFF            ; Disable SIMD for compatibility
    -I../../src                     ; Include TinyRL headers
    -I../../examples/stream_x/src  ; Include StreamAC headers

; Memory configuration
board_build.psram_type = opi        ; Enable PSRAM
board_build.partitions = huge_app.csv
```

#### `src/stream_ac_continuous.cpp`
Main application implementing the StreamAC training loop:
```cpp
#include <Arduino.h>
#include "matrix.h"
#include "layers.h"
#include "stream_ac_continuous.h"

// Configuration
#define OBSERVATION_DIM 4
#define ACTION_DIM 1
#define HIDDEN_SIZE 32

// Create StreamAC agent (model is provided via set_model)
ContinuousStreamAC agent(OBSERVATION_DIM, 1.0f, 0.99f, 0.8f, 3.0f, 2.0f);
nn::Sequential actor_backbone, mu_head, std_head, critic;

void setup() {
    Serial.begin(115200);
    Serial.println("TinyRL StreamAC ESP32 Example");
    
    // Build actor/critic networks, then:
    // agent.set_model(actor_backbone, mu_head, std_head, critic);
}

void loop() {
    // Training loop implementation
    // ... see stream_ac_continuous.cpp for details
}
```

## Customization

### Network Architecture

Modify the network size in `src/stream_ac_continuous.cpp`:

```cpp
// Reduce for lower memory usage
#define HIDDEN_SIZE 32    // Smaller hidden layer
#define NUM_LAYERS 2      // Fewer layers

// Increase for better performance (requires more memory)
#define HIDDEN_SIZE 128   // Larger hidden layer
#define NUM_LAYERS 3      // More layers
```

### Learning Parameters

Adjust learning hyperparameters:

```cpp
// Create agent with custom parameters
ContinuousStreamAC agent(
    OBSERVATION_DIM,  // Observation dimension
    0.005f,           // Learning rate (lower = slower learning)
    0.99f,            // Discount factor (0.9-0.999)
    0.8f,             // Eligibility trace (0.5-0.9)
    2.0f,             // Policy overshooting bound
    1.5f              // Value overshooting bound
);
```

### Environment Customization

Modify the environment in `src/stream_ac_continuous.cpp`:

```cpp
// Custom environment class
class CustomEnvironment {
public:
    ag::Matrix get_observation() {
        // Read sensors, process data
        ag::Matrix obs(1, OBSERVATION_DIM);
        
        // Example: read analog sensors
        obs(0, 0) = analogRead(A0) / 4095.0;  // Normalize to [0,1]
        obs(0, 1) = analogRead(A1) / 4095.0;
        // ... add more sensors
        
        return obs;
    }
    
    void take_action(const ag::Matrix& action) {
        // Execute action
        int action_idx = static_cast<int>(action(0, 0) * ACTION_DIM);
        
        switch(action_idx) {
            case 0: digitalWrite(LED_PIN, HIGH); break;
            case 1: digitalWrite(LED_PIN, LOW); break;
            case 2: analogWrite(MOTOR_PIN, 128); break;
        }
    }
    
    double get_reward() {
        // Calculate reward based on current state
        // Example: reward based on sensor readings
        double sensor_value = analogRead(A0) / 4095.0;
        return sensor_value;  // Simple reward function
    }
};
```

### Memory Optimization

For memory-constrained devices:

```cpp
// Disable features to save memory
#define ENABLE_NORMALIZATION false
#define ENABLE_LOGGING false
#define ENABLE_DEBUG false

// Use smaller data types
typedef float scalar_t;  // Use float instead of double

// Reuse tensor objects
static ag::Tensor workspace(ag::Matrix::Zeros(1, HIDDEN_SIZE), false);
```

## Troubleshooting

### Build Issues

#### Header Not Found
**Error**: `fatal error: 'autograd/autograd.h' file not found`

**Solution**: Check include paths in `platformio.ini`:
```ini
build_flags = 
    -I../../src
    -I../../examples/stream_x/src
```

#### C++17 Not Supported
**Error**: `error: 'std::expected' is not a member of 'std'`

**Solution**: Add C++17 flag:
```ini
build_flags = 
    -std=c++17
    -DAG_EMBEDDED
```

#### Memory Issues
**Error**: `Guru Meditation Error: Core 1 panic'ed (LoadProhibited)`

**Solution**: Reduce model size and enable PSRAM:
```ini
; platformio.ini
board_build.psram_type = opi
board_build.partitions = huge_app.csv
```

```cpp
// In stream_ac_continuous.cpp
#define HIDDEN_SIZE 32  // Reduce from 64 or 128
```

### Runtime Issues

#### Serial Output Problems
**Issue**: Garbled or no serial output

**Solution**: Check baud rate and connection:
```bash
# Use correct baud rate
pio device monitor --baud 115200

# Check USB connection
ls /dev/ttyUSB*  # or /dev/ttyACM*
```

#### Memory Leaks
**Issue**: Gradually decreasing free memory

**Solution**: Clear computational graphs:
```cpp
// In training loop
loss.backward();
loss.clear_graph();  // Clear graph to free memory

// Monitor memory usage
size_t free_heap = esp_get_free_heap_size();
Serial.printf("Free heap: %d bytes\n", free_heap);
```

#### Performance Issues
**Issue**: Slow inference or training

**Solution**: Optimize compiler settings:
```ini
; platformio.ini
build_flags = 
    -O2
    -ffast-math
    -DAG_ENABLE_SIMD=OFF
```

### Debugging Tools

#### Serial Debugging
```cpp
// Add debug prints
#define DEBUG_PRINT(x) Serial.print(x)
#define DEBUG_PRINTLN(x) Serial.println(x)

// Conditional debugging
#ifdef DEBUG_MODE
    DEBUG_PRINTLN("Processing observation...");
    DEBUG_PRINT("Observation: ");
    for (int i = 0; i < OBSERVATION_DIM; i++) {
        DEBUG_PRINT(obs(0, i));
        DEBUG_PRINT(" ");
    }
    DEBUG_PRINTLN();
#endif
```

#### Memory Monitoring
```cpp
// Monitor memory usage
void print_memory_info() {
    Serial.printf("Free heap: %d bytes\n", esp_get_free_heap_size());
    Serial.printf("Largest free block: %d bytes\n", esp_get_max_alloc_heap());
    Serial.printf("Minimum free heap: %d bytes\n", esp_get_minimum_free_heap_size());
}

// Call periodically in main loop
if (step_count % 100 == 0) {
    print_memory_info();
}
```

#### Performance Profiling
```cpp
// Profile execution time
#include "esp_timer.h"

int64_t start_time = esp_timer_get_time();
// ... your code ...
int64_t end_time = esp_timer_get_time();
Serial.printf("Execution time: %lld us\n", end_time - start_time);
```

## Advanced Usage

### Custom Sensors

Integrate custom sensors for environment interaction:

```cpp
// IMU integration example
#include "MPU6050.h"

MPU6050 mpu;

void setup_sensors() {
    Wire.begin();
    mpu.initialize();
    if (!mpu.testConnection()) {
        Serial.println("MPU6050 connection failed");
    }
}

ag::Matrix read_imu_data() {
    int16_t ax, ay, az, gx, gy, gz;
    mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
    
    ag::Matrix obs(1, 6);
    obs(0, 0) = ax / 16384.0;  // Normalize accelerometer
    obs(0, 1) = ay / 16384.0;
    obs(0, 2) = az / 16384.0;
    obs(0, 3) = gx / 131.0;    // Normalize gyroscope
    obs(0, 4) = gy / 131.0;
    obs(0, 5) = gz / 131.0;
    
    return obs;
}
```

### Wireless Communication

Add WiFi for remote monitoring:

```cpp
#include "WiFi.h"

const char* ssid = "your_wifi_ssid";
const char* password = "your_wifi_password";

void setup_wifi() {
    WiFi.begin(ssid, password);
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.println("WiFi connected");
}

void send_telemetry(const ag::Matrix& obs, double reward) {
    if (WiFi.status() == WL_CONNECTED) {
        // Send data to server or cloud
        String data = String(obs(0, 0)) + "," + String(reward);
        // HTTP POST or WebSocket implementation
    }
}
```

### Display Integration

Add OLED display for real-time visualization:

```cpp
#include "U8g2lib.h"

U8G2_SSD1306_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, U8X8_PIN_NONE);

void setup_display() {
    u8g2.begin();
    u8g2.setFont(u8g2_font_6x10_tr);
}

void update_display(double reward, int action) {
    u8g2.clearBuffer();
    u8g2.drawStr(0, 10, "TinyRL StreamAC");
    u8g2.drawStr(0, 25, "Reward:");
    u8g2.drawStr(50, 25, String(reward, 3).c_str());
    u8g2.drawStr(0, 40, "Action:");
    u8g2.drawStr(50, 40, String(action).c_str());
    u8g2.sendBuffer();
}
```

### OTA Updates

Enable over-the-air firmware updates:

```cpp
#include "ArduinoOTA.h"

void setup_ota() {
    ArduinoOTA.setHostname("tinyrl-esp32");
    ArduinoOTA.setPassword("admin");
    ArduinoOTA.begin();
}

void loop() {
    ArduinoOTA.handle();  // Handle OTA updates
    // ... main training loop ...
}
```

## Performance Optimization

### Memory Optimization

1. **Reduce model size**: Use smaller hidden layers
2. **Disable features**: Turn off normalization and logging
3. **Reuse objects**: Avoid creating new tensors in loops
4. **Clear graphs**: Call `clear_graph()` after backward passes

### Speed Optimization

1. **Compiler flags**: Use `-O2` and `-ffast-math`
2. **Disable SIMD**: Use `-DAG_ENABLE_SIMD=OFF`
3. **Reduce logging**: Minimize serial output
4. **Optimize loops**: Avoid unnecessary computations

### Power Optimization

1. **Reduce CPU frequency**: Set to 80MHz for battery operation
2. **Enable sleep**: Use light sleep between iterations
3. **Optimize peripherals**: Turn off unused hardware
4. **Efficient algorithms**: Use optimized math operations

---

For more detailed information, see the [ESP32 Development Guide](../../docs/esp32.md) and [Build & Configuration Guide](../../docs/build.md).

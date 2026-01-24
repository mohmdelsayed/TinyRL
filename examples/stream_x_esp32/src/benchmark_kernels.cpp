#include <Arduino.h>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include <vector>

// Include ESP32-S3 DSP optimizations if available
#if AG_ESP32_DSP
#include "esp32_dsp.h"
#endif

// Benchmark Configuration
const int NUM_ITERATIONS = 1000;
const int HIDDEN_DIM = 16;
const int INPUT_DIM = 4;

void benchmark_matmul() {
    Serial.println("--- Benchmarking Matrix Multiplication ---");
    
    // Case 1: Vector-Matrix (1xNi) * (Ni*Nj) -> Typical for inference
    ag::Matrix A = ag::Matrix::Random(1, INPUT_DIM);
    ag::Matrix B = ag::Matrix::Random(INPUT_DIM, HIDDEN_DIM);
    
    unsigned long start = micros();
    for(int i=0; i<NUM_ITERATIONS; i++) {
        ag::Matrix C = A.matmul(B);
        volatile float x = C(0, 0); // Prevent optimization
    }
    unsigned long end = micros();
    Serial.printf("MatMul (1x%d) * (%dx%d): %lu us per op\n", INPUT_DIM, INPUT_DIM, HIDDEN_DIM, (end - start) / NUM_ITERATIONS);

    // Case 2: Hidden Layer (1xH) * (HxH)
    A = ag::Matrix::Random(1, HIDDEN_DIM);
    B = ag::Matrix::Random(HIDDEN_DIM, HIDDEN_DIM);
    
    start = micros();
    for(int i=0; i<NUM_ITERATIONS; i++) {
        ag::Matrix C = A.matmul(B);
        volatile float x = C(0, 0);
    }
    end = micros();
    Serial.printf("MatMul (1x%d) * (%dx%d): %lu us per op\n", HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM, (end - start) / NUM_ITERATIONS);
}

void benchmark_layernorm() {
    Serial.println("--- Benchmarking LayerNorm ---");
    
    ag::Matrix A = ag::Matrix::Random(1, HIDDEN_DIM);
    
    unsigned long start = micros();
    for(int i=0; i<NUM_ITERATIONS; i++) {
        // Benchmark layernorm forward pass (no gamma/beta)
        ag::Tensor tA(A, false);
        ag::Tensor out = ag::layernorm(tA);
        volatile float x = out.value()(0, 0);
    }
    unsigned long end = micros();
    Serial.printf("LayerNorm (1x%d): %lu us per op\n", HIDDEN_DIM, (end - start) / NUM_ITERATIONS);
}

void setup() {
    Serial.begin(115200);
    delay(2000);
    Serial.println("========================================");
    Serial.println("      ESP32-S3 TinyRL Benchmark         ");
    Serial.println("========================================");
    Serial.printf("CPU Freq: %lu MHz\n", ESP.getCpuFreqMHz());
    Serial.printf("Free Heap: %u bytes\n", ESP.getFreeHeap());

    #if AG_ESP32_DSP
    Serial.println("DSP Acceleration: ENABLED");
    #else
    Serial.println("DSP Acceleration: DISABLED");
    #endif
    
    benchmark_matmul();
    benchmark_layernorm();
    
    Serial.println("========================================");
    Serial.println("Benchmark Complete.");
}

void loop() {
    delay(1000);
}

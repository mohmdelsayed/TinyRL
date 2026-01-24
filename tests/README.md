# Testing Guide

This directory contains the comprehensive test suite for TinyRL using Google Test.

## Table of Contents

- [Test Structure](#test-structure)
- [Running Tests](#running-tests)
- [Test Categories](#test-categories)
- [Writing Tests](#writing-tests)
- [Debugging Tests](#debugging-tests)

## Test Structure

| Test File | Purpose |
|-----------|---------|
| `test_operations.cpp` | Basic tensor operations and autograd |
| `test_mlps.cpp` | Multi-layer perceptron networks |
| `test_cnns.cpp` | Convolutional neural networks |
| `test_error_handling.cpp` | Error conditions and validation |

## Running Tests

### Quick Test

```bash
cd tests
sh compile_tests.sh && sh run_tests.sh
```

### Via CMake

```bash
./install.sh --build-type Debug
cd build && ctest --output-on-failure
```

### Individual Tests

```bash
./test_operations
./test_mlps
./test_cnns
./test_error_handling
```

### Test Options

```bash
# Verbose output
ctest -V

# Specific test filter
./test_operations --gtest_filter="TensorTest.*"

# Debug with GDB
gdb --args ./test_operations

# Memory checking
valgrind --leak-check=full ./test_operations
```

## Test Categories

### Core Tensor Operations (`test_operations.cpp`)

Tests basic tensor functionality and automatic differentiation:

- **Tensor Creation**: Constructors, factory methods, shape validation
- **Basic Operations**: Arithmetic, matrix multiplication, element-wise operations
- **Automatic Differentiation**: Gradient computation, backpropagation
- **Broadcasting**: Shape compatibility, automatic broadcasting
- **Memory Management**: RAII, graph cleanup, memory leaks

**Example Test**:
```cpp
TEST(TensorTest, CreationAndBasicOperations) {
    ag::manual_seed(42);
    
    // Test tensor creation
    ag::Tensor x(ag::Matrix::Random(2, 3), true, "x");
    EXPECT_EQ(x.shape()[0], 2);
    EXPECT_EQ(x.shape()[1], 3);
    EXPECT_TRUE(x.requires_grad());
    
    // Test basic operations
    ag::Tensor y(ag::Matrix::Random(2, 3), true, "y");
    auto z = x + y;
    EXPECT_EQ(z.shape()[0], 2);
    EXPECT_EQ(z.shape()[1], 3);
    
    // Test gradient computation
    auto loss = ag::sum(z);
    loss.backward();
    EXPECT_FALSE(std::isnan(x.grad().sum()));
    EXPECT_FALSE(std::isnan(y.grad().sum()));
}
```

### Neural Network Tests (`test_mlps.cpp`)

Tests neural network layers and training:

- **Layer Construction**: Linear layers, activation functions, sequential models
- **Forward Pass**: Correct output shapes, numerical stability
- **Backward Pass**: Gradient computation, parameter updates
- **Training**: SGD optimizer, loss computation, convergence
- **Edge Cases**: Zero gradients, NaN handling, shape mismatches

**Example Test**:
```cpp
TEST(LinearLayerTest, ForwardAndBackwardPass) {
    ag::manual_seed(42);
    
    // Create layer
    nn::Linear layer(10, 5);
    ag::Tensor input(ag::Matrix::Random(32, 10), true);
    
    // Forward pass
    auto output = layer.forward(input);
    EXPECT_EQ(output.shape()[0], 32);
    EXPECT_EQ(output.shape()[1], 5);
    
    // Backward pass
    auto loss = ag::sum(output);
    loss.backward();
    
    // Check gradients
    EXPECT_EQ(layer.weights.grad().rows(), 5);
    EXPECT_EQ(layer.weights.grad().cols(), 10);
    EXPECT_FALSE(std::isnan(layer.weights.grad().sum()));
}
```

### Convolutional Network Tests (`test_cnns.cpp`)

Tests convolutional operations and networks:

- **Convolution Operations**: 2D convolution, padding, stride
- **4D Tensors**: Batch processing, channel operations
- **CNN Architectures**: Multi-layer CNNs, pooling operations
- **Gradient Flow**: Convolution gradients, backpropagation
- **Performance**: Memory efficiency, computational complexity

**Example Test**:
```cpp
TEST(Conv2DTest, LayerOperations) {
    ag::manual_seed(42);
    
    // Create conv layer
    nn::Conv2D conv(3, 16, 3, 1, 1);
    ag::Tensor input(ag::Matrix::Random(4, 3, 32, 32), true);
    
    // Forward pass
    auto output = conv.forward(input);
    EXPECT_EQ(output.shape()[0], 4);   // batch
    EXPECT_EQ(output.shape()[1], 16);  // channels
    EXPECT_EQ(output.shape()[2], 32);  // height
    EXPECT_EQ(output.shape()[3], 32);  // width
    
    // Backward pass
    auto loss = ag::sum(output);
    loss.backward();
    
    // Check gradients
    EXPECT_EQ(conv.weights.grad().shape()[0], 16);
    EXPECT_EQ(conv.weights.grad().shape()[1], 3);
    EXPECT_EQ(conv.weights.grad().shape()[2], 3);
    EXPECT_EQ(conv.weights.grad().shape()[3], 3);
}
```

## Writing Tests

### Test Guidelines

1. **Test Structure**: Use descriptive test names and organize tests logically
2. **Coverage**: Test both normal operation and edge cases
3. **Gradient Checking**: Include numerical gradient verification for new operations
4. **Memory Management**: Test for memory leaks and proper cleanup
5. **Performance**: Include basic performance benchmarks for critical operations

### Test Template

```cpp
#include <gtest/gtest.h>
#include "autograd.h"
#include "layers.h"

TEST(FeatureCategory, FeatureDescription) {
    ag::manual_seed(42);  // Set random seed for reproducibility
    
    // Setup
    // Create test data and objects
    
    // Test normal operation
    // Test the main functionality
    // Verify expected behavior
    EXPECT_TRUE(true);
}
```

### Gradient Checking

For new operations, include numerical gradient checking:

```cpp
TEST(GradientCheckTest, CustomOperation) {
    ag::manual_seed(42);
    
    // Create test tensor
    ag::Tensor x(ag::Matrix::Random(2, 2), true);
    double epsilon = 1e-7;
    
    // Compute analytical gradient
    auto y = custom_operation(x);
    auto loss = ag::sum(y);
    loss.backward();
    auto analytical_grad = x.grad();
    
    // Compute numerical gradient
    ag::Matrix numerical_grad(2, 2);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            // Forward pass with x[i,j] + epsilon
            x.value()(i, j) += epsilon;
            auto y_plus = custom_operation(x);
            auto loss_plus = ag::sum(y_plus);
            
            // Forward pass with x[i,j] - epsilon
            x.value()(i, j) -= 2 * epsilon;
            auto y_minus = custom_operation(x);
            auto loss_minus = ag::sum(y_minus);
            
            // Reset x
            x.value()(i, j) += epsilon;
            
            // Compute numerical gradient
            numerical_grad(i, j) = (loss_plus.item() - loss_minus.item()) / (2 * epsilon);
        }
    }
    
    // Compare gradients
    double max_diff = 0.0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            max_diff = std::max(max_diff, std::abs(analytical_grad(i, j) - numerical_grad(i, j)));
        }
    }
    
    EXPECT_LT(max_diff, 1e-5);
}
```

### Performance Tests

Include basic performance benchmarks:

```cpp
TEST(PerformanceTest, Benchmark) {
    ag::manual_seed(42);
    
    // Create large tensors
    ag::Tensor x(ag::Matrix::Random(1000, 1000), true);
    ag::Tensor y(ag::Matrix::Random(1000, 1000), true);
    
    // Time the operation
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < 100; ++i) {
        auto z = x.matmul(y);
        auto loss = ag::sum(z);
        loss.backward();
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    // Ensure reasonable performance (adjust threshold as needed)
    EXPECT_LT(duration.count(), 5000);  // Less than 5 seconds for 100 iterations
}
```

## Debugging Tests

### Common Test Issues

#### Test Failures

**Issue**: Tests fail intermittently
**Solution**: Ensure deterministic behavior:
```cpp
// Set random seed at the beginning of each test
ag::manual_seed(42);

// Use fixed test data instead of random data
ag::Matrix test_data = {{1.0, 2.0}, {3.0, 4.0}};
```

**Issue**: NaN values in gradients
**Solution**: Check for numerical instability:
```cpp
// Add NaN checks
EXPECT_FALSE(std::isnan(tensor.grad().sum()));

// Check gradient magnitudes
double grad_norm = std::sqrt(tensor.grad().dot(tensor.grad()));
EXPECT_LT(grad_norm, 1e6);  // Reasonable gradient magnitude
```

#### Memory Issues

**Issue**: Memory leaks in tests
**Solution**: Ensure proper cleanup:
```cpp
// Clear computational graphs
loss.backward();
loss.clear_graph();

// Use RAII for automatic cleanup
{
    ag::Tensor temp = heavy_computation();
    // temp is automatically cleaned up when scope ends
}
```

### Debugging Tools

#### GDB Debugging

```bash
# Debug specific test
gdb --args ./test_operations

# Set breakpoints
(gdb) break test_operations.cpp:42
(gdb) run

# Inspect variables
(gdb) print tensor.value()
(gdb) print tensor.grad()
```

#### Valgrind Memory Checking

```bash
# Check for memory leaks
valgrind --leak-check=full --show-leak-kinds=all ./test_operations

# Check for memory errors
valgrind --tool=memcheck ./test_operations
```

#### AddressSanitizer

```bash
# Compile with AddressSanitizer
g++ -std=c++17 -fsanitize=address -g test_operations.cpp -o test_operations

# Run tests
./test_operations
```

### Test Output Analysis

#### Verbose Output

```bash
# Enable verbose test output
./test_operations --verbose

# Redirect output to file
./test_operations > test_output.log 2>&1
```

#### Test Coverage

```bash
# Generate coverage report (if using gcov)
g++ -std=c++17 -fprofile-arcs -ftest-coverage test_operations.cpp -o test_operations
./test_operations
gcov test_operations.cpp
```

## Continuous Integration

### CI Configuration

The test suite is integrated into the CI pipeline:

```yaml
# Example GitHub Actions configuration
name: Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Install dependencies
        run: |
          sudo apt update
          sudo apt install build-essential cmake
      - name: Build and test
        run: |
          ./install.sh --build-type Debug
          cd build && ctest --output-on-failure
```

### Pre-commit Hooks

Set up pre-commit hooks to run tests automatically:

```bash
# Create pre-commit hook
cat > .git/hooks/pre-commit << 'EOF'
#!/bin/bash
cd tests
if ! sh compile_tests.sh && sh run_tests.sh; then
    echo "Tests failed. Commit aborted."
    exit 1
fi
EOF

chmod +x .git/hooks/pre-commit
```

### Test Automation

Automate test execution:

```bash
# Run all tests
./run_all_tests.sh

# Run specific test categories
./run_tests.sh --category=operations
./run_tests.sh --category=networks
./run_tests.sh --category=performance
```

## Best Practices

### Test Organization

1. **Group related tests**: Organize tests by functionality
2. **Use descriptive names**: Test names should clearly describe what is being tested
3. **Keep tests independent**: Each test should be self-contained
4. **Test both success and failure cases**: Include positive and negative test cases

### Test Data

1. **Use deterministic data**: Avoid random data that can cause flaky tests
2. **Include edge cases**: Test boundary conditions and error conditions
3. **Use realistic data**: Test with data that resembles real usage
4. **Vary data sizes**: Test with different input sizes

### Test Maintenance

1. **Keep tests up to date**: Update tests when APIs change
2. **Remove obsolete tests**: Delete tests for removed functionality
3. **Add tests for new features**: Write tests for all new functionality
4. **Review test coverage**: Ensure adequate coverage of codebase

---

For more detailed testing information, see the [Testing Guide](../../docs/tests.md) in the main documentation.

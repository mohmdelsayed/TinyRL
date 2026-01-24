# Contributing to TinyRL

Thank you for your interest in contributing to TinyRL! We welcome contributions of all kinds—bug fixes, new features, documentation improvements, and more.

## Project Philosophy

TinyRL is designed to be **minimal, educational, and efficient**. When contributing, please keep these core principles in mind:

| Principle | Description |
|-----------|-------------|
| **Simplicity** | Clean, understandable code over extensive functionality |
| **Header-only** | Keep the library easy to integrate |
| **Educational** | Readable and well-documented for learning |
| **Performance** | Maintain efficiency without sacrificing clarity |
| **Safety** | Use modern C++ features for type safety |

## Getting Started

### Development Setup

1. **Fork and clone the repository**

   ```bash
   git clone https://github.com/your-username/TinyRL.git
   cd TinyRL
   ```

2. **Build and test the project**

   ```bash
   ./install.sh --build-type Debug --with-bindings
   ```

3. **Run tests to ensure everything works**

   ```bash
   cd build && ctest
   ```

4. **Set up your development environment**
   - Use a C++17 compatible compiler (GCC 13+, Clang 16+, or recent MSVC)
   - Install CMake 3.14+
   - For Python bindings: Python 3.8+ and pybind11

### Development Workflow

1. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**
   - Follow the coding style guidelines
   - Add tests for new functionality
   - Update documentation as needed

3. **Test thoroughly**
   ```bash
   cd tests && sh compile_tests.sh && sh run_tests.sh
   cd build && ctest
   ```

4. **Submit a pull request**
   - Provide a clear description of the changes
   - Reference any related issues
   - Ensure CI passes

## 📝 Code Style Guidelines

### C++ Standards and Practices

- **C++ Standard**: Use C++17 features appropriately
- **Naming Conventions**:
  - `snake_case` for functions and variables
  - `PascalCase` for classes and structs
  - `UPPER_CASE` for constants and macros
- **Headers**: Use `#pragma once` instead of include guards
- **Namespaces**: All core functionality should be in the `ag` namespace
- **Comments**: Write clear, concise comments explaining the "why", not the "what"

### Code Organization

```cpp
// Good example
class Linear : public Layer {
public:
    Linear(int input_features, int output_features, bool bias = true);
    
    ag::Tensor forward(const ag::Tensor& input) override;
    std::vector<ag::Tensor*> get_parameters() override;
    
private:
    ag::Tensor weights, bias;
    bool use_bias;
};

// Implementation
Linear::Linear(int input_features, int output_features, bool bias) 
    : weights(ag::Matrix::Random(output_features, input_features), true, "weights"),
      bias(ag::Matrix::Zeros(output_features, 1), bias, "bias"),
      use_bias(bias) {
    // Initialize weights with proper scaling
    double scale = std::sqrt(2.0 / input_features);
    weights.value() = weights.value() * scale;
}
```

### Error Handling

- Use exceptions for exceptional cases, not control flow
- Provide meaningful error messages
- Validate inputs early and fail fast

```cpp
// Good error handling
void validate_dimensions(const ag::Matrix& matrix, int expected_rows, int expected_cols) {
    if (matrix.rows() != expected_rows || matrix.cols() != expected_cols) {
        throw std::invalid_argument(
            "Matrix dimensions mismatch: expected " + 
            std::to_string(expected_rows) + "x" + std::to_string(expected_cols) + 
            ", got " + std::to_string(matrix.rows()) + "x" + std::to_string(matrix.cols())
        );
    }
}
```

## 🧪 Testing Guidelines

### Test Requirements

- **All new features must include comprehensive tests**
- **Run the full test suite before submitting PRs**
- **Include gradient checking tests for new operations**
- **Test both 2D and 4D tensor operations where applicable**

### Test Structure

```cpp
// Example test structure
TEST(LinearLayerTest, ForwardPass) {
    ag::manual_seed(42);
    
    // Setup
    nn::Linear layer(10, 5);
    ag::Tensor input(ag::Matrix::Random(32, 10), false);
    
    // Test
    auto output = layer.forward(input);
    
    // Assertions
    EXPECT_EQ(output.shape()[0], 32);
    EXPECT_EQ(output.shape()[1], 5);
    EXPECT_FALSE(std::isnan(output.value().sum()));
}

TEST(LinearLayerTest, Gradients) {
    ag::manual_seed(42);
    
    // Setup
    nn::Linear layer(10, 5);
    ag::Tensor input(ag::Matrix::Random(32, 10), true);
    
    // Forward pass
    auto output = layer.forward(input);
    auto loss = ag::sum(output);
    
    // Backward pass
    loss.backward();
    
    // Check gradients
    EXPECT_EQ(layer.weights.grad().rows(), 5);
    EXPECT_EQ(layer.weights.grad().cols(), 10);
    EXPECT_FALSE(std::isnan(layer.weights.grad().sum()));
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

## 📚 Documentation Guidelines

### Code Documentation

- **Document all public APIs** with clear descriptions
- **Include usage examples** for complex functions
- **Explain design decisions** in comments
- **Keep documentation up to date** with code changes

### Documentation Structure

```cpp
/**
 * @brief Performs matrix multiplication between two tensors
 * 
 * This function computes the matrix product of two tensors. The operation
 * supports broadcasting for compatible shapes.
 * 
 * @param a First tensor (left operand)
 * @param b Second tensor (right operand)
 * @return Tensor containing the matrix product
 * 
 * @note The number of columns in 'a' must equal the number of rows in 'b'
 * @note Gradients are automatically computed if either tensor requires gradients
 * 
 * @example
 * ag::Tensor x(ag::Matrix::Random(2, 3), true);
 * ag::Tensor y(ag::Matrix::Random(3, 2), true);
 * auto result = ag::matmul(x, y);  // Result is 2x2
 */
ag::Tensor matmul(const ag::Tensor& a, const ag::Tensor& b);
```

### README and Documentation Updates

- Update relevant documentation when adding new features
- Include examples in the documentation
- Update the API reference for new classes/functions
- Add migration guides for breaking changes

## 🔧 Types of Contributions

### 🐛 Bug Reports

When filing bug reports, please include:

- **Minimal code example** that reproduces the issue
- **Expected vs actual behavior** with specific outputs
- **System information** (OS, compiler version, build configuration)
- **Steps to reproduce** the issue
- **Error messages** and stack traces if applicable

**Example bug report:**

```
**Bug Description**: Matrix multiplication produces incorrect results for 4D tensors

**Steps to Reproduce**:
1. Create 4D tensors with shapes [2, 3, 4, 5] and [2, 3, 5, 6]
2. Perform matrix multiplication
3. Result has incorrect shape

**Expected Behavior**: Result should have shape [2, 3, 4, 6]
**Actual Behavior**: Result has shape [2, 3, 4, 5]

**System Information**:
- OS: Ubuntu 22.04
- Compiler: GCC 13.2
- Build: Release mode, float32

**Code Example**:
```cpp
ag::Tensor a(ag::Matrix::Random(2, 3, 4, 5), true);
ag::Tensor b(ag::Matrix::Random(2, 3, 5, 6), true);
auto result = a.matmul(b);
std::cout << "Result shape: " << result.shape()[0] << "x" << result.shape()[1] 
          << "x" << result.shape()[2] << "x" << result.shape()[3] << std::endl;
```

### ✨ Feature Requests

Before proposing new features:

- **Check if it aligns with the minimal philosophy**
- **Discuss the feature in an issue first**
- **Consider if it can be implemented as a header-only addition**
- **Ensure it doesn't break existing APIs**
- **Provide use cases and examples**

### 🔧 Code Contributions

#### Pull Request Process

1. **Create a feature branch** from the main branch
2. **Make atomic commits** with clear messages
3. **Follow the existing code style**
4. **Add tests for new functionality**
5. **Update documentation** as needed
6. **Ensure all tests pass**
7. **Submit a pull request** with a clear description

#### Commit Message Format

```
type(scope): brief description

Detailed description of changes and rationale.

Fixes #123
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Examples**:

```
feat(layers): add LayerNorm implementation

Add layer normalization with learnable parameters and efficient
fused operations. Supports both 2D and 4D tensors.

- Add LayerNorm class with forward pass
- Implement gradient computation
- Add comprehensive tests
- Update documentation

Fixes #45
```

```
fix(matrix): correct broadcasting in element-wise operations

Fix broadcasting logic to handle edge cases with 1D tensors.
Add validation for incompatible shapes.

Fixes #67
```

## 🎨 Code Review Process

### Review Guidelines

- **All submissions require review** from maintainers
- **Reviews focus on**:
  - Code quality and correctness
  - Performance implications
  - Test coverage
  - Documentation completeness
  - Alignment with project goals
- **Be patient and responsive** to feedback
- **Small, focused PRs** are preferred over large changes

### Review Checklist

- [ ] Code follows style guidelines
- [ ] Tests are comprehensive and pass
- [ ] Documentation is updated
- [ ] No breaking changes (or properly documented)
- [ ] Performance impact is acceptable
- [ ] Error handling is appropriate
- [ ] Memory management is correct

## 📚 Areas for Contribution

### 🚀 High Priority

- **Performance optimizations**:
  - SIMD vectorization improvements
  - Memory layout optimizations
  - Cache-friendly algorithms
- **Additional optimizers**:
  - Adam optimizer
  - Learning rate schedulers
- **More activation functions**:
  - GELU, Swish, Mish
  - Parametric activations
- **Better error messages** and debugging tools

### 🔧 Medium Priority

- **CUDA support** (if it can remain header-only)
- **Serialization/deserialization** for model saving
- **More comprehensive examples** and tutorials
- **Documentation improvements** and guides
- **Benchmarking suite** for performance testing

### 📖 Documentation and Examples

- **Tutorial improvements** with step-by-step guides
- **Advanced usage examples** for complex scenarios
- **Performance optimization guides**
- **Best practices documentation**
- **Troubleshooting guides**

### 🧪 Testing and Quality

- **Additional test cases** for edge cases
- **Performance benchmarks** and regression tests
- **Memory leak detection** and fixes
- **Cross-platform compatibility** testing

### 🛠️ Developer Experience

- **IDE integration** improvements
- **Build system enhancements**
- **Development tools** and utilities
- **CI/CD pipeline** improvements

## 🚫 What We Don't Accept

- **Changes that add external dependencies** (keep it minimal!)
- **Features that significantly increase complexity** without clear benefits
- **Breaking changes to existing APIs** (without strong justification)
- **Code that doesn't compile with C++17**
- **Submissions without tests**
- **Complex framework features** that go against the minimal philosophy
- **GUI components** or visualization tools (unless essential)
- **Large architectural changes** without thorough discussion

## 🏗️ Project Structure

### Core Components

```
src/
├── autograd.h      # Main autograd system
├── matrix.h        # Tensor operations
├── layers.h        # Neural network layers
├── optimizer.h     # Optimization algorithms
├── rng.h          # Random number generation
├── simd.h         # SIMD optimizations
└── draw_graph.h   # Graph visualization
```

### Optional Modules

```
examples/stream_x/src/   # Reinforcement learning module
├── stream_ac_continuous.h  # Actor-Critic (continuous)
├── stream_ac_discrete.h    # Actor-Critic (discrete)
├── stream_q.h              # Q-learning
├── stream_sarsa.h          # SARSA
├── obgd.h                  # ObGD optimizer
├── data_normalizer.h       # Data normalization utilities
├── cartpole.h              # CartPole environment
└── pong.h                  # Pong environment
```

### Testing Structure

```
tests/
├── test_operations.cpp  # Basic tensor operations
├── test_mlps.cpp       # Neural network tests
├── test_cnns.cpp       # Convolutional network tests
└── compile_tests.sh    # Test compilation script
```

## 🚀 Development Setup

### Environment Setup

```bash
# Clone and setup
git clone https://github.com/your-username/TinyRL.git
cd TinyRL

# Build for development
./install.sh --build-type Debug --with-bindings

# Run tests
cd build && ctest

# Run specific tests
./test_operations
./test_mlps
./test_cnns
```

### Debugging Tips

- **Use GDB for debugging**: `gdb --args ./test_operations`
- **Enable verbose output**: `make VERBOSE=1`
- **Check memory leaks**: `leaks -atExit -- ./test_operations`
- **Profile performance**: Use `perf` or `valgrind`

### Common Development Tasks

```bash
# Clean build
rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)

# Run specific test
cd tests && sh compile_tests.sh
./test_operations

# Check code style (if clang-format is available)
find src/ -name "*.h" -exec clang-format -i {} \;

# Update documentation
cd docs && mkdocs serve
```

## 📞 Getting Help

### Communication Channels

- **GitHub Issues**: For bug reports and feature requests
- **GitHub Discussions**: For general questions and discussions
- **Pull Requests**: For code contributions

### Before Asking for Help

1. **Check existing issues** and discussions
2. **Search the documentation** thoroughly
3. **Try to reproduce** the issue in a minimal example
4. **Provide all relevant information** (system, compiler, etc.)

### Code of Conduct

- **Be respectful** and inclusive
- **Help others** learn and contribute
- **Provide constructive feedback**
- **Follow the project's coding standards**

## 📄 License

By contributing to TinyRL, you agree that your contributions will be licensed under the MIT License.

## 🙏 Acknowledgments

Thank you for helping make TinyRL better! Your contributions help create a more robust, efficient, and educational deep learning framework.

---

**Remember**: The goal is to maintain TinyRL as a minimal, educational, and efficient framework. Every contribution should align with these principles while improving the overall quality and usability of the project.
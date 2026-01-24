#include "../../src/autograd.h"
#include "../../src/matrix.h"
#include "../../src/rng.h"
#include <iostream>
#include <cassert>

class LinearLayer {
public:
    ag::Tensor weights;
    ag::Tensor bias;

    LinearLayer(int input_dim, int output_dim)
        : weights(ag::Tensor(ag::Matrix::Random(input_dim, output_dim), true, "weights")),
          bias(ag::Tensor(ag::Matrix::Random(1, output_dim), true, "bias")) {}

    ag::Tensor operator()(const ag::Tensor& X) {
        return X.matmul(weights) + bias;
    }

    void zero_grad() {
        weights.zero_grad();
        bias.zero_grad();
    }
};

int main() {
    // Random data
    // set seed for reproducibility
    ag::manual_seed(0);
    ag::Matrix X_data = ag::Matrix::Random(1, 3);
    ag::Matrix y_data = ag::Matrix::Random(1, 2);
    ag::Tensor X(X_data, false, "x");
    ag::Tensor y(y_data, false, "y");

    LinearLayer model(3, 2);
    model.zero_grad();

    // Forward pass
    ag::Tensor output = model(X);    
    ag::Tensor loss = ag::sum(ag::pow(output - y, 2.0));

    // Backward pass
    loss.backward();
    loss.clear_graph();

    // Print gradients
    std::cout << "Autograd weights gradient:\n" << model.weights.grad() << std::endl;
    std::cout << "Autograd bias gradient:\n" << model.bias.grad() << std::endl;
    std::cout << std::endl;

    // Verify the gradients mathematically
    ag::Matrix dLdW = 2.0 * X_data.transpose().matmul(output.value() - y.value());
    ag::Matrix dLdb = 2.0 * (output.value() - y.value());
    std::cout << "Analytical weights gradient:\n" << dLdW << std::endl;
    std::cout << "Analytical bias gradient:\n" << dLdb << std::endl;
    std::cout << std::endl;

    [[maybe_unused]] auto matrices_are_approx = [](const ag::Matrix& a, const ag::Matrix& b, ag::Float tol) -> bool {
        if (a.shape() != b.shape()) return false;
        for (int i = 0; i < a.shape()[0]; ++i) {
            for (int j = 0; j < a.shape()[1]; ++j) {
                if (std::abs(a(i, j) - b(i, j)) > tol) return false;
            }
        }
        return true;
    };

    assert(matrices_are_approx(model.weights.grad(), dLdW, 1e-5) && "Weight gradients are not correct");
    assert(matrices_are_approx(model.bias.grad(), dLdb, 1e-5) && "Bias gradients are not correct");
    std::cout << "Gradients are correct!" << std::endl;

    return 0;
}
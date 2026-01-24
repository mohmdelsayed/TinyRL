#include "../../src/autograd.h"
#include "../../src/module.h"
#include "../../src/layers.h"
#include "../../src/optimizer.h"
#include "../../src/draw_graph.h"
#include <iostream>
#include <vector>

int main() {
    // Create a simple network
    nn::Sequential model; // Changed from ag::Sequential to nn::Sequential
    model.add(nn::Linear(1, 5)); // Changed to nn::Linear
    model.add(nn::LayerNorm());
    model.add(nn::ReLU()); // Changed to nn::ReLU
    model.add(nn::Linear(5, 1)); // Changed to nn::Linear

    // Create optimizer
    ag::SGD optimizer(0.01);
    optimizer.add_parameters(model.layers());

    // Create input tensor and target tensor
    ag::Matrix input_data(1, 1, 1.0f);
    ag::Matrix target_data(1, 1, 2.0f);
    ag::Tensor x(input_data, false, "x");      // 1x1 input tensor
    ag::Tensor y_true(target_data, false, "y"); // 1x1 target tensor

    // Training loop
    int n_steps = 100;
    for (int step = 0; step < n_steps; ++step) {
        ag::Tensor output = model.forward(x);
        ag::Tensor se = ag::pow(output - y_true, 2.0);
        optimizer.zero_grad();
        se.backward();
        ag::draw_graph(se, "graph.dot");
        se.clear_graph();
        optimizer.step();
        std::cout << "Step " << (step + 1) << "/" << n_steps << ", squared error: " << se.item() << std::endl;
    }

    return 0;
}

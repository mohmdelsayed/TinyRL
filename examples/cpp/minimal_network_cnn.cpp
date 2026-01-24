#include "../../src/autograd.h"
#include "../../src/module.h"
#include "../../src/layers.h"
#include "../../src/optimizer.h"
#include "../../src/draw_graph.h"
#include <iostream>
#include <vector>

int main() {
    // Create a convolutional network
    nn::Sequential model;
    model.add(nn::Conv2D(1, 16, 3, 1, 1));
    model.add(nn::ReLU());
    model.add(nn::Conv2D(16, 32, 3, 1, 1));
    model.add(nn::ReLU());
    model.add(nn::Flatten());
    model.add(nn::Linear(32 * 8 * 8, 1));

    // Create optimizer
    ag::SGD optimizer(0.01);
    optimizer.add_parameters(model.layers());

    // Create input tensor (batch_size=1, channels=1, height=8, width=8)
    ag::Matrix input_data(ag::Matrix::Shape{1, 1, 8, 8});
    ag::Tensor x(input_data, false, "x");
    ag::Matrix target_data(1, 1, 5.0f);
    ag::Tensor y_true(target_data, false, "y");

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

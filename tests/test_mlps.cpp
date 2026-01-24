/**
 * @file test_mlps.cpp
 * @brief Tests for MLP layers
 */

#include "gtest/gtest.h"
#include "../src/autograd.h"
#include "../src/matrix.h"
#include "../src/layers.h"
#include "../src/module.h"
#include "../src/rng.h"

// ============================================================================
// Helper functions
// ============================================================================

// Create 2D matrix helper
inline ag::Matrix Mat2D(int rows, int cols, ag::Float val = 0.0f) {
    return ag::Matrix(rows, cols, val);
}

// Numerical gradient parameters
static const ag::Float MLP_EPSILON = 1e-4f;
static const ag::Float MLP_ABS_TOL = 5e-3f;
static const ag::Float MLP_REL_TOL = 5e-2f;

// Numerical gradient check for MLP models
void mlp_numerical_gradient_check(nn::Sequential& model, const ag::Tensor& x, const ag::Tensor& y, 
                                   ag::Float epsilon = MLP_EPSILON, ag::Float tolerance = MLP_ABS_TOL) {
    bool passed = true;
    
    for (auto& layer : model.layers()) {
        for (auto& param : layer->get_parameters()) {
            int rows = param->value().shape()[0];
            int cols = param->value().shape()[1];
            
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < cols; ++j) {
                    ag::Float original = param->value()(i, j);

                    // +epsilon
                    ag::Matrix param_plus = param->value();
                    param_plus(i, j) = original + epsilon;
                    param->set_value(param_plus);

                    model.zero_grad();
                    ag::Tensor output_plus = model.forward(x);
                    ag::Tensor loss_plus = ag::sum(ag::pow(output_plus - y, 2.0));
                    loss_plus.backward();
                    ag::Float loss_plus_value = loss_plus.value()(0, 0);

                    // -epsilon
                    ag::Matrix param_minus = param->value();
                    param_minus(i, j) = original - epsilon;
                    param->set_value(param_minus);

                    model.zero_grad();
                    ag::Tensor output_minus = model.forward(x);
                    ag::Tensor loss_minus = ag::sum(ag::pow(output_minus - y, 2.0));
                    loss_minus.backward();
                    ag::Float loss_minus_value = loss_minus.value()(0, 0);

                    // Restore
                    ag::Matrix param_restored = param->value();
                    param_restored(i, j) = original;
                    param->set_value(param_restored);

                    ag::Float numerical_grad = (loss_plus_value - loss_minus_value) / (2 * epsilon);

                    // Get analytical gradient
                    model.zero_grad();
                    ag::Tensor output = model.forward(x);
                    ag::Tensor loss = ag::sum(ag::pow(output - y, 2.0));
                    loss.backward();
                    ag::Float analytical_grad = param->grad()(i, j);

                    ag::Float abs_diff = std::abs(numerical_grad - analytical_grad);
                    ag::Float denom = std::abs(numerical_grad) + std::abs(analytical_grad) + 1e-9f;
                    ag::Float rel_diff = abs_diff / denom;
                    
                    if (abs_diff > tolerance && rel_diff > MLP_REL_TOL) {
                        std::cerr << "Gradient check failed at [" << i << "][" << j << "]: "
                                  << "numerical=" << numerical_grad << ", analytical=" << analytical_grad << std::endl;
                        passed = false;
                    }
                }
            }
        }
    }
    EXPECT_TRUE(passed);
}

// ============================================================================
// Basic MLP Tests
// ============================================================================

TEST(MLPsTest, NetworkSize) {
    nn::Sequential model;
    model.add(nn::Linear(2, 128));
    model.add(nn::ReLU());
    model.add(nn::Linear(128, 3));
    
    EXPECT_EQ(model.layers().size(), 3);
}

TEST(MLPsTest, OutputDimensionality) {
    nn::Sequential model;
    model.add(nn::Linear(2, 32));
    model.add(nn::ReLU());
    model.add(nn::Linear(32, 3));

    ag::Matrix x_data = Mat2D(1, 2);
    x_data(0, 0) = 0.5f;
    x_data(0, 1) = -0.5f;
    ag::Tensor x(x_data, false, "X");

    ag::Tensor output = model.forward(x);
    EXPECT_EQ(output.value().shape()[0], 1);
    EXPECT_EQ(output.value().shape()[1], 3);
}

TEST(MLPsTest, GradientsDimensionality) {
    nn::Sequential model;
    model.add(nn::Linear(2, 32));
    model.add(nn::ReLU());
    model.add(nn::Linear(32, 3));

    ag::Matrix x_data = Mat2D(1, 2);
    x_data(0, 0) = 0.5f;
    x_data(0, 1) = -0.5f;
    ag::Tensor x(x_data, false, "X");

    ag::Matrix y_data = Mat2D(1, 3);
    y_data(0, 0) = 1.0f;
    y_data(0, 1) = 0.0f;
    y_data(0, 2) = 0.0f;
    ag::Tensor y(y_data, false, "y");

    ag::Tensor output = model.forward(x);
    ag::Tensor loss = ag::sum(ag::pow(output - y, 2.0));
    loss.backward();

    for (auto& layer : model.layers()) {
        if (layer->has_parameters()) {
            for (auto param : layer->get_parameters()) {
                EXPECT_EQ(param->grad().shape(), param->value().shape());
            }
        }
    }
}

TEST(MLPsTest, GradientCheck) {
    nn::Sequential model;
    model.add(nn::Linear(2, 32));
    model.add(nn::ReLU());
    model.add(nn::Linear(32, 3));

    ag::Matrix x_data = Mat2D(1, 2);
    x_data(0, 0) = 0.5f;
    x_data(0, 1) = -0.5f;
    ag::Tensor x(x_data, false, "X");

    ag::Matrix y_data = Mat2D(1, 3);
    y_data(0, 0) = 1.0f;
    y_data(0, 1) = 0.0f;
    y_data(0, 2) = 0.0f;
    ag::Tensor y(y_data, false, "y");

    mlp_numerical_gradient_check(model, x, y);
}

int main(int argc, char** argv) {
    ag::manual_seed(42);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

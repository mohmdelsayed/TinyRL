#include <gtest/gtest.h>
#include "../src/autograd.h"
#include "../src/layers.h"
#include "../src/optimizer.h"
#include "../src/module.h"
#include "../src/initialize.h"

TEST(ErrorHandling, InvalidMatrixDimensions) {
    // Test negative dimensions - throws std::length_error from vector allocation
    EXPECT_THROW(ag::Matrix(ag::Matrix::Shape{-1, 2, 1, 1}), std::length_error);
    EXPECT_THROW(ag::Matrix(ag::Matrix::Shape{2, -1, 1, 1}), std::length_error);
    EXPECT_THROW(ag::Matrix(ag::Matrix::Shape{-1, 2, 3, 4}), std::length_error);
}

TEST(ErrorHandling, InvalidLayerDimensions) {
    // Test Linear layer with invalid dimensions
    EXPECT_THROW(nn::Linear(-1, 2), std::invalid_argument);
    EXPECT_THROW(nn::Linear(2, -1), std::invalid_argument);
    EXPECT_THROW(nn::Linear(2, 3, static_cast<ag::Float>(-0.5)), std::invalid_argument);
    EXPECT_THROW(nn::Linear(2, 3, static_cast<ag::Float>(1.5)), std::invalid_argument);
    
    // Test Conv2D layer with invalid parameters - throws length_error from matrix allocation
    EXPECT_THROW(nn::Conv2D(-1, 2, 3), std::length_error);
    EXPECT_THROW(nn::Conv2D(2, -1, 3), std::length_error);
    EXPECT_THROW(nn::Conv2D(2, 3, -1), std::invalid_argument);
    EXPECT_THROW(nn::Conv2D(2, 3, 3, -1), std::invalid_argument);
    EXPECT_THROW(nn::Conv2D(2, 3, 3, 1, -1), std::invalid_argument);
}

TEST(ErrorHandling, InvalidOptimizerParameters) {
    // Test SGD with invalid learning rate
    EXPECT_THROW(ag::SGD(-0.1), std::invalid_argument);
    EXPECT_THROW(ag::SGD(0.0), std::invalid_argument);
}

TEST(ErrorHandling, InvalidInitialization) {
    // Test initialization functions with invalid parameters
    EXPECT_THROW(ag::lecun_init(-1, 2), std::invalid_argument);
    EXPECT_THROW(ag::lecun_init(2, -1), std::invalid_argument);
    EXPECT_THROW(ag::sparse_init(-1, 2, 0.5), std::invalid_argument);
    EXPECT_THROW(ag::sparse_init(2, -1, 0.5), std::invalid_argument);
    EXPECT_THROW(ag::sparse_init(2, 3, -0.1), std::invalid_argument);
    EXPECT_THROW(ag::sparse_init(2, 3, 1.1), std::invalid_argument);
}

TEST(ErrorHandling, SequentialModule) {
    nn::Sequential model;
    
    // Test forward pass with empty model
    ag::Tensor input(ag::Matrix::Random(2, 3), false, "input");
    EXPECT_THROW(model.forward(input), std::runtime_error);
        
    // Test valid usage
    model.add(nn::Linear(3, 2));
    EXPECT_NO_THROW(model.forward(input));
}

TEST(ErrorHandling, OptimizerLearningRate) {
    // Test setting invalid learning rates
    EXPECT_THROW(ag::SGD sgd(-0.1), std::invalid_argument);

}

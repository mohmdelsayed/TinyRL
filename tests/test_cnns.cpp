#include "gtest/gtest.h"
#include "../src/autograd.h"
#include "../src/matrix.h"
#include "../src/layers.h"
#include "../src/module.h"
#include "../src/rng.h"

static const ag::Float CNN_TOLERANCE = ag::Float(1e-4);

// Test CNN forward pass
TEST(CNNTest, Conv2DForward) {
    ag::manual_seed(42);
    
    // Create input: batch=1, channels=3, height=8, width=8
    ag::Matrix input_data({1, 3, 8, 8});
    for (size_t i = 0; i < input_data.size(); ++i) input_data[i] = ag::Float(i % 10) * 0.1f;
    ag::Tensor input(input_data, false, "input");
    
    // Create Conv2D layer
    nn::Conv2D conv(3, 16, 3, 1, 1);  // in=3, out=16, kernel=3, stride=1, pad=1
    
    // Forward
    ag::Tensor output = conv.forward(input);
    
    // Check output shape
    EXPECT_EQ(output.shape()[0], 1);   // batch
    EXPECT_EQ(output.shape()[1], 16);  // channels
    EXPECT_EQ(output.shape()[2], 8);   // height (same with pad=1)
    EXPECT_EQ(output.shape()[3], 8);   // width
}

// Test CNN backward pass
TEST(CNNTest, Conv2DBackward) {
    ag::manual_seed(42);
    
    ag::Matrix input_data({1, 3, 4, 4}, 1.0f);
    ag::Tensor input(input_data, true, "input");
    
    nn::Conv2D conv(3, 8, 3, 1, 1);
    ag::Tensor output = conv.forward(input);
    
    // Compute loss and backward
    auto loss = ag::sum(output);
    loss.backward();
    
    // Check gradients exist
    EXPECT_GT(input.grad().size(), 0);
    
    // Check that gradient has correct shape
    EXPECT_EQ(input.grad().shape(), input_data.shape());
    
    // Check gradient is non-zero
    bool has_nonzero = false;
    for (size_t i = 0; i < input.grad().size(); ++i) {
        if (std::abs(input.grad()[i]) > 1e-8f) has_nonzero = true;
    }
    EXPECT_TRUE(has_nonzero);
}

// Test Sequential CNN
TEST(CNNTest, SequentialCNN) {
    ag::manual_seed(42);
    
    nn::Sequential model;
    model.add(nn::Conv2D(1, 8, 3, 1, 1));   // 1->8 channels
    model.add(nn::ReLU());
    model.add(nn::Conv2D(8, 16, 3, 1, 1));  // 8->16 channels
    model.add(nn::ReLU());
    model.add(nn::Flatten());
    model.add(nn::Linear(16 * 4 * 4, 10));  // For 4x4 input
    
    // Create input
    ag::Matrix input_data({1, 1, 4, 4}, 0.5f);
    ag::Tensor input(input_data, true, "input");
    
    // Forward
    ag::Tensor output = model.forward(input);
    
    // Check output shape
    EXPECT_EQ(output.shape()[0], 1);
    EXPECT_EQ(output.shape()[1], 10);
}

// Test ReLU
TEST(CNNTest, ReLUActivation) {
    ag::Matrix input_data(1, 4);
    input_data[0] = -2.0f;
    input_data[1] = -1.0f;
    input_data[2] = 1.0f;
    input_data[3] = 2.0f;
    ag::Tensor input(input_data, true, "input");
    
    nn::ReLU relu;
    ag::Tensor output = relu.forward(input);
    
    EXPECT_NEAR(output.value()[0], 0.0f, CNN_TOLERANCE);
    EXPECT_NEAR(output.value()[1], 0.0f, CNN_TOLERANCE);
    EXPECT_NEAR(output.value()[2], 1.0f, CNN_TOLERANCE);
    EXPECT_NEAR(output.value()[3], 2.0f, CNN_TOLERANCE);
}

// Test Flatten
TEST(CNNTest, FlattenLayer) {
    ag::Matrix input_data({2, 3, 4, 5}, 1.0f);
    ag::Tensor input(input_data, true, "input");
    
    nn::Flatten flatten;
    ag::Tensor output = flatten.forward(input);
    
    // Flattened shape: batch=2, features=3*4*5=60
    EXPECT_EQ(output.shape()[0], 2);
    EXPECT_EQ(output.shape()[1], 60);
}

// Test Linear
TEST(CNNTest, LinearLayer) {
    ag::manual_seed(42);
    
    ag::Matrix input_data(2, 10, 0.5f);
    ag::Tensor input(input_data, true, "input");
    
    nn::Linear linear(10, 5);
    ag::Tensor output = linear.forward(input);
    
    EXPECT_EQ(output.shape()[0], 2);
    EXPECT_EQ(output.shape()[1], 5);
    
    // Test backward
    auto loss = ag::sum(output);
    loss.backward();
    
    EXPECT_EQ(input.grad().shape(), input_data.shape());
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

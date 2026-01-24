#include <gtest/gtest.h>
#include "../src/autograd.h"
#include "../src/matrix.h"

const ag::Float TOLERANCE = 1e-5f;

// Helper to create 2D matrix
inline ag::Matrix Mat2D(int rows, int cols, ag::Float val = 0) {
    return ag::Matrix(rows, cols, val);
}

TEST(AutogradOperations, BasicAddition) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 2.2f; a_value(0, 1) = 3.512f;
    a_value(1, 0) = 4.94f; a_value(1, 1) = 5.8f;
    ag::Tensor a(a_value, true, "a");

    auto b_value = Mat2D(2, 2);
    b_value(0, 0) = 4.12f; b_value(0, 1) = 1.2322f;
    b_value(1, 0) = 3.7f; b_value(1, 1) = 4.1f;
    ag::Tensor b(b_value, true, "b");

    auto c = a + b;
    auto e = ag::sum(c);
    e.backward();
    
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(c.value()(i, j), a_value(i, j) + b_value(i, j), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), 1.0f, TOLERANCE);
            EXPECT_NEAR(b.grad()(i, j), 1.0f, TOLERANCE);
        }
    }
}

TEST(AutogradOperations, BasicSubtraction) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 2.2f; a_value(0, 1) = 3.512f;
    a_value(1, 0) = 4.94f; a_value(1, 1) = 5.8f;
    ag::Tensor a(a_value, true, "a");

    auto b_value = Mat2D(2, 2);
    b_value(0, 0) = 4.12f; b_value(0, 1) = 1.2322f;
    b_value(1, 0) = 3.7f; b_value(1, 1) = 4.1f;
    ag::Tensor b(b_value, true, "b");

    auto c = a - b;
    auto e = ag::sum(c);
    e.backward();
    
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(c.value()(i, j), a_value(i, j) - b_value(i, j), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), 1.0f, TOLERANCE);
            EXPECT_NEAR(b.grad()(i, j), -1.0f, TOLERANCE);
        }
    }
}

TEST(AutogradOperations, BasicMultiplication) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 2.2f; a_value(0, 1) = 3.512f;
    a_value(1, 0) = 4.94f; a_value(1, 1) = 5.8f;
    ag::Tensor a(a_value, true, "a");

    auto b_value = Mat2D(2, 2);
    b_value(0, 0) = 4.12f; b_value(0, 1) = 1.2322f;
    b_value(1, 0) = 3.7f; b_value(1, 1) = 4.1f;
    ag::Tensor b(b_value, true, "b");

    auto c = a * b;
    auto e = ag::sum(c);
    e.backward();
    
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(c.value()(i, j), a_value(i, j) * b_value(i, j), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), b_value(i, j), TOLERANCE);
            EXPECT_NEAR(b.grad()(i, j), a_value(i, j), TOLERANCE);
        }
    }
}

TEST(AutogradOperations, BasicDivision) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 2.2f; a_value(0, 1) = 3.512f;
    a_value(1, 0) = 4.94f; a_value(1, 1) = 5.8f;
    ag::Tensor a(a_value, true, "a");

    auto b_value = Mat2D(2, 2);
    b_value(0, 0) = 4.12f; b_value(0, 1) = 1.2322f;
    b_value(1, 0) = 3.7f; b_value(1, 1) = 4.1f;
    ag::Tensor b(b_value, true, "b");

    auto c = a / b;
    auto e = ag::sum(c);
    e.backward();
    
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(c.value()(i, j), a_value(i, j) / b_value(i, j), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), 1.0f / b_value(i, j), TOLERANCE);
            EXPECT_NEAR(b.grad()(i, j), -a_value(i, j) / (b_value(i, j) * b_value(i, j)), TOLERANCE);
        }
    }
}

TEST(AutogradOperations, MathFunctions) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 1.0f; a_value(0, 1) = 2.0f;
    a_value(1, 0) = 3.0f; a_value(1, 1) = 4.0f;
    ag::Tensor a(a_value, true, "a");

    // Test exp
    auto exp_a = ag::exp(a);
    auto sum_exp = ag::sum(exp_a);
    sum_exp.backward();
    
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(exp_a.value()(i, j), std::exp(a_value(i, j)), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), std::exp(a_value(i, j)), TOLERANCE);
        }
    }

    // Test log
    a.zero_grad();
    auto log_a = ag::log(a);
    auto sum_log = ag::sum(log_a);
    sum_log.backward();
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(log_a.value()(i, j), std::log(a_value(i, j)), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), 1.0f / a_value(i, j), TOLERANCE);
        }
    }

    // Test pow
    a.zero_grad();
    ag::Float exponent = 2.0f;
    auto pow_a = ag::pow(a, exponent);
    auto sum_pow = ag::sum(pow_a);
    sum_pow.backward();
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            EXPECT_NEAR(pow_a.value()(i, j), std::pow(a_value(i, j), exponent), TOLERANCE);
            EXPECT_NEAR(a.grad()(i, j), exponent * std::pow(a_value(i, j), exponent - 1), TOLERANCE);
        }
    }
}

TEST(AutogradOperations, Sigmoid) {
    ag::Matrix a_value(1, 1, -1.234f);
    ag::Tensor A(a_value, true, "A");

    auto sigmoid_A = 1.0f / (ag::exp(-A) + 1.0f);
    auto sum_sigmoid = ag::sum(sigmoid_A);
    sum_sigmoid.backward();

    ag::Float expected_sigmoid = 1.0f / (1.0f + std::exp(1.234f));
    EXPECT_NEAR(sigmoid_A.value()[0], expected_sigmoid, TOLERANCE);
}

TEST(AutogradOperations, MatrixMultiplication) {
    auto a_value = Mat2D(2, 3);
    a_value(0, 0) = 1; a_value(0, 1) = 2; a_value(0, 2) = 3;
    a_value(1, 0) = 4; a_value(1, 1) = 5; a_value(1, 2) = 6;
    ag::Tensor a(a_value, true, "a");

    auto b_value = Mat2D(3, 2);
    b_value(0, 0) = 7; b_value(0, 1) = 8;
    b_value(1, 0) = 9; b_value(1, 1) = 10;
    b_value(2, 0) = 11; b_value(2, 1) = 12;
    ag::Tensor b(b_value, true, "b");

    auto c = a.matmul(b);
    auto sum_c = ag::sum(c);
    sum_c.backward();

    EXPECT_EQ(c.shape()[0], 2);
    EXPECT_EQ(c.shape()[1], 2);

    // Expected: C = A @ B
    EXPECT_NEAR(c.value()(0, 0), 1*7 + 2*9 + 3*11, TOLERANCE);  // 58
    EXPECT_NEAR(c.value()(0, 1), 1*8 + 2*10 + 3*12, TOLERANCE); // 64
    EXPECT_NEAR(c.value()(1, 0), 4*7 + 5*9 + 6*11, TOLERANCE);  // 139
    EXPECT_NEAR(c.value()(1, 1), 4*8 + 5*10 + 6*12, TOLERANCE); // 154
    
    // Gradient checks
    EXPECT_NEAR(a.grad()(0, 0), b_value(0, 0) + b_value(0, 1), TOLERANCE);
    EXPECT_NEAR(a.grad()(0, 1), b_value(1, 0) + b_value(1, 1), TOLERANCE);
    EXPECT_NEAR(b.grad()(0, 0), a_value(0, 0) + a_value(1, 0), TOLERANCE);
    EXPECT_NEAR(b.grad()(1, 1), a_value(0, 1) + a_value(1, 1), TOLERANCE);
}

TEST(AutogradOperations, FourDimensionalAddition) {
    ag::Matrix a_value({2, 3, 4, 5}, 1.0f);
    ag::Matrix b_value({2, 3, 4, 5}, 2.0f);
    ag::Tensor a(a_value, true, "a");
    ag::Tensor b(b_value, true, "b");

    auto c = a + b;
    auto sum_c = ag::sum(c);
    sum_c.backward();
    
    for (size_t i = 0; i < a_value.size(); i++) {
        EXPECT_NEAR(c.value()[i], 3.0f, TOLERANCE);
        EXPECT_NEAR(a.grad()[i], 1.0f, TOLERANCE);
        EXPECT_NEAR(b.grad()[i], 1.0f, TOLERANCE);
    }
}

TEST(AutogradOperations, FourDimensionalSubtraction) {
    ag::Matrix a_value({2, 3, 4, 5}, 1.0f);
    ag::Matrix b_value({2, 3, 4, 5}, 2.0f);
    ag::Tensor a(a_value, true, "a");
    ag::Tensor b(b_value, true, "b");

    auto c = a - b;
    auto sum_c = ag::sum(c);
    sum_c.backward();

    for (size_t i = 0; i < a_value.size(); i++) {
        EXPECT_NEAR(c.value()[i], -1.0f, TOLERANCE);
        EXPECT_NEAR(a.grad()[i], 1.0f, TOLERANCE);
        EXPECT_NEAR(b.grad()[i], -1.0f, TOLERANCE);
    }
}

TEST(AutogradOperations, FourDimensionalMultiplication) {
    ag::Matrix a_value({2, 3, 4, 5}, 1.0f);
    ag::Matrix b_value({2, 3, 4, 5}, 2.0f);
    ag::Tensor a(a_value, true, "a");
    ag::Tensor b(b_value, true, "b");

    auto c = a * b;
    auto sum_c = ag::sum(c);
    sum_c.backward();

    for (size_t i = 0; i < a_value.size(); i++) {
        EXPECT_NEAR(c.value()[i], 2.0f, TOLERANCE);
        EXPECT_NEAR(a.grad()[i], 2.0f, TOLERANCE);
        EXPECT_NEAR(b.grad()[i], 1.0f, TOLERANCE);
    }
}

TEST(AutogradOperations, FourDimensionalDivision) {
    ag::Matrix a_value({2, 3, 4, 5}, 1.0f);
    ag::Matrix b_value({2, 3, 4, 5}, 2.0f);
    ag::Tensor a(a_value, true, "a");
    ag::Tensor b(b_value, true, "b");

    auto c = a / b;
    auto sum_c = ag::sum(c);
    sum_c.backward();

    for (size_t i = 0; i < a_value.size(); i++) {
        EXPECT_NEAR(c.value()[i], 0.5f, TOLERANCE);
        EXPECT_NEAR(a.grad()[i], 0.5f, TOLERANCE);
        EXPECT_NEAR(b.grad()[i], -0.25f, TOLERANCE);
    }
}

TEST(AutogradOperations, Flatten) {
    ag::Matrix::Shape shape = {2, 3, 4, 5};
    ag::Matrix mat(shape, 2.0f);
    ag::Tensor tensor(mat, true, "tensor");

    auto flattened = tensor.flatten();
    
    // Flattened shape should be {numel, 1, 1, 1}
    EXPECT_EQ(flattened.shape()[0], 120);
    EXPECT_EQ(flattened.shape()[1], 1);
    
    auto s = ag::sum(flattened);
    s.backward();
    
    // Gradient should propagate back
    EXPECT_EQ(tensor.grad().shape(), shape);
    for (size_t i = 0; i < tensor.size(); ++i) {
        EXPECT_NEAR(tensor.grad()[i], 1.0f, TOLERANCE);
    }
}

TEST(AutogradOperations, ReLU) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = -1.0f; a_value(0, 1) = 2.0f;
    a_value(1, 0) = -3.0f; a_value(1, 1) = 4.0f;
    ag::Tensor a(a_value, true, "a");

    auto relu_a = ag::relu(a);
    auto s = ag::sum(relu_a);
    s.backward();

    EXPECT_NEAR(relu_a.value()(0, 0), 0.0f, TOLERANCE);
    EXPECT_NEAR(relu_a.value()(0, 1), 2.0f, TOLERANCE);
    EXPECT_NEAR(relu_a.value()(1, 0), 0.0f, TOLERANCE);
    EXPECT_NEAR(relu_a.value()(1, 1), 4.0f, TOLERANCE);
    
    EXPECT_NEAR(a.grad()(0, 0), 0.0f, TOLERANCE);  // x < 0
    EXPECT_NEAR(a.grad()(0, 1), 1.0f, TOLERANCE);  // x > 0
    EXPECT_NEAR(a.grad()(1, 0), 0.0f, TOLERANCE);
    EXPECT_NEAR(a.grad()(1, 1), 1.0f, TOLERANCE);
}

TEST(AutogradOperations, Tanh) {
    auto a_value = Mat2D(2, 2);
    a_value(0, 0) = 0.0f; a_value(0, 1) = 1.0f;
    a_value(1, 0) = -1.0f; a_value(1, 1) = 2.0f;
    ag::Tensor a(a_value, true, "a");

    auto tanh_a = ag::tanh(a);
    auto s = ag::sum(tanh_a);
    s.backward();

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            ag::Float expected = std::tanh(a_value(i, j));
            EXPECT_NEAR(tanh_a.value()(i, j), expected, TOLERANCE);
            // Gradient: 1 - tanh^2
            EXPECT_NEAR(a.grad()(i, j), 1.0f - expected * expected, TOLERANCE);
        }
    }
}

TEST(AutogradOperations, Softmax) {
    ag::Matrix a_value(1, 4);
    a_value[0] = 1.0f; a_value[1] = 2.0f;
    a_value[2] = 3.0f; a_value[3] = 4.0f;
    ag::Tensor a(a_value, true, "a");

    auto softmax_a = ag::softmax(a);
    
    // Check sum is 1
    ag::Float total = 0;
    for (int i = 0; i < 4; i++) total += softmax_a.value()[i];
    EXPECT_NEAR(total, 1.0f, TOLERANCE);
    
    // Check values are positive
    for (int i = 0; i < 4; i++) {
        EXPECT_GT(softmax_a.value()[i], 0.0f);
    }
}

TEST(AutogradOperations, ScalarOps) {
    auto a_value = Mat2D(2, 2, 3.0f);
    ag::Tensor a(a_value, true, "a");
    
    // Test scalar multiply
    auto b = a * 2.0f;
    for (size_t i = 0; i < b.size(); i++) {
        EXPECT_NEAR(b.value()[i], 6.0f, TOLERANCE);
    }
    
    // Test scalar add
    auto c = a + 1.0f;
    for (size_t i = 0; i < c.size(); i++) {
        EXPECT_NEAR(c.value()[i], 4.0f, TOLERANCE);
    }
    
    // Test scalar divide
    auto d = a / 2.0f;
    for (size_t i = 0; i < d.size(); i++) {
        EXPECT_NEAR(d.value()[i], 1.5f, TOLERANCE);
    }
}

TEST(AutogradOperations, CrossEntropy) {
    auto pred = Mat2D(1, 4);
    pred(0, 0) = 0.1f; pred(0, 1) = 0.2f;
    pred(0, 2) = 0.3f; pred(0, 3) = 0.4f;
    ag::Tensor p(pred, true, "p");
    
    auto target = Mat2D(1, 4);
    target(0, 0) = 0.0f; target(0, 1) = 0.0f;
    target(0, 2) = 0.0f; target(0, 3) = 1.0f;
    ag::Tensor t(target, false, "t");
    
    auto loss = -(t * ag::log(p + 1e-7f)).sum();
    loss.backward();
    
    // Cross entropy for one-hot target is -log(p[correct])
    ag::Float expected = -std::log(0.4f + ag::kEpsilon);
    EXPECT_NEAR(loss.item(), expected, 1e-4f);
}

TEST(AutogradOperations, MSELoss) {
    auto pred = Mat2D(1, 4);
    pred(0, 0) = 1.0f; pred(0, 1) = 2.0f;
    pred(0, 2) = 3.0f; pred(0, 3) = 4.0f;
    ag::Tensor p(pred, true, "p");
    
    auto target = Mat2D(1, 4);
    target(0, 0) = 1.1f; target(0, 1) = 1.9f;
    target(0, 2) = 3.2f; target(0, 3) = 3.8f;
    ag::Tensor t(target, false, "t");
    
    auto loss = (p - t).square().mean();
    loss.backward();
    
    // MSE = mean((p - t)^2)
    ag::Float expected = (0.01f + 0.01f + 0.04f + 0.04f) / 4.0f;
    EXPECT_NEAR(loss.item(), expected, 1e-4f);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

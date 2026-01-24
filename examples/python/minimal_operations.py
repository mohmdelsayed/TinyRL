import autograd
import numpy as np

class LinearLayer:
    def __init__(self, input_dim, output_dim):
        self.weights = autograd.Tensor(np.random.rand(input_dim, output_dim), True, "weights")
        self.bias = autograd.Tensor(np.random.rand(1, output_dim), True, "bias")

    def __call__(self, X):
        return X.matmul(self.weights) + self.bias

    def zero_grad(self):
        self.weights.zero_grad()
        self.bias.zero_grad()

# Random data
np.random.seed(0)
X_data = np.random.rand(1, 3)
y_data = np.random.rand(1, 2)
X = autograd.Tensor(X_data, requires_grad=False, name="x")
y = autograd.Tensor(y_data, requires_grad=False, name="y")

model = LinearLayer(3, 2)
model.zero_grad()

# Forward pass
predictions = model(X)
loss = autograd.sum(autograd.pow(predictions - y, 2.0))

# Backward pass
loss.backward()
loss.clear_graph()

# Print gradients
print("Autograd weights gradient:", model.weights.grad())
print("Autograd bias gradient:", model.bias.grad())
print("")

# verify the gradients mathematically
# Note: autograd Tensors are stored as 4D (N, C, H, W) format
# We need to squeeze the 4D tensors to 2D for analytical comparison
X_2d = X.data.squeeze()  # (3,)
pred_2d = predictions.data.squeeze()  # (2,)
y_2d = y.data.squeeze()  # (2,)

dLdW = 2 * np.outer(X_2d, (pred_2d - y_2d))  # (3, 2)
dLdb = 2 * (pred_2d - y_2d)  # (2,)

print("Analytical weights gradient:", dLdW)
print("Analytical bias gradient:", dLdb)
print("")

# Compare by squeezing the autograd gradients
assert np.allclose(model.weights.grad().squeeze(), dLdW), "Weight gradients are not correct"
assert np.allclose(model.bias.grad().squeeze(), dLdb), "Bias gradients are not correct"
print("Gradients are correct!")
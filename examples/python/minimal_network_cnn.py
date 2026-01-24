import autograd as ag
import numpy as np

# Create a convolutional network
model = ag.Sequential()
model.add(ag.Conv2D(in_channels=1, out_channels=16, kernel_size=3, padding=1))  # Output: 16x8x8
model.add(ag.ReLU())
model.add(ag.Conv2D(in_channels=16, out_channels=32, kernel_size=3, padding=1))  # Output: 32x8x8
model.add(ag.ReLU())
model.add(ag.Flatten())  # Flatten for final output
model.add(ag.Linear(32 * 8 * 8, 1))  # Final output layer

# Create optimizer
optimizer = ag.SGD(learning_rate=0.01)
optimizer.add_parameters(model.layers())

# Create input tensor (batch_size=1, channels=1, height=8, width=8)
x = ag.Tensor(np.random.randn(1, 1, 8, 8), requires_grad=False, name="x")
y_true = ag.Tensor(np.array([[5.0]]), requires_grad=False, name="y")

# Training loop
n_steps = 100
for step in range(n_steps):
    output = model.forward(x)
    se = ag.pow(output - y_true, 2.0)
    optimizer.zero_grad()
    se.backward()
    ag.draw_graph(se, "graph.dot")
    se.clear_graph()
    optimizer.step()
    print(f"Step {step+1}/{n_steps}, squared error: {se.item()}")
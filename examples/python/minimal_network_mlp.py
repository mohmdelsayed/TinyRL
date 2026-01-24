import autograd as ag
import numpy as np

# Create a simple network
model = ag.Sequential()
model.add(ag.Linear(input_dim=1, output_dim=5))
model.add(ag.LayerNorm())
model.add(ag.ReLU())
model.add(ag.Linear(5, 1))

# Create optimizer
optimizer = ag.SGD(learning_rate=0.01)
optimizer.add_parameters(model.layers())

# Create input tensor and target tensor
x = ag.Tensor(np.array([[1.0]]), requires_grad=False, name="x")  # 1x1 input tensor
y_true = ag.Tensor(np.array([[2.0]]), requires_grad=False, name="y")  # 1x1 target tensor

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
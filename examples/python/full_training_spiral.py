import autograd as ag
import numpy as np

# Create synthetic dataset
def generate_spiral_data(points_per_class, num_classes):
    X = np.zeros((points_per_class * num_classes, 2))
    y = np.zeros((points_per_class * num_classes, num_classes))
    
    for class_idx in range(num_classes):
        ix = range(points_per_class * class_idx, points_per_class * (class_idx + 1))
        r = np.linspace(0.0, 1, points_per_class)
        t = np.linspace(class_idx * 4, (class_idx + 1) * 4, points_per_class) + np.random.randn(points_per_class) * 0.2
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix, class_idx] = 1
    
    return X, y

# Generate spiral dataset
X, y = generate_spiral_data(100, 3)  # 3 classes, 100 points each

# Create a more complex model
class SpiralNet:
    def __init__(self):
        self.model = ag.Sequential()
        # First layer: 2 -> 64
        self.model.add(ag.Linear(2, 64))
        self.model.add(ag.LayerNorm())
        self.model.add(ag.ReLU())
        # Second layer: 64 -> 32
        self.model.add(ag.Linear(64, 32))
        self.model.add(ag.LayerNorm())
        self.model.add(ag.ReLU())
        # Output layer: 32 -> 3
        self.model.add(ag.Linear(32, 3))
        self.model.add(ag.Softmax())
        
        # Initialize optimizer
        self.optimizer = ag.SGD(learning_rate=0.001)
        self.optimizer.add_parameters(self.model.layers())
    
    def forward(self, x):
        return self.model.forward(x)
    
    def cross_entropy_loss(self, pred, target):
        # pred is softmax output, target is one-hot encoded
        # Cross entropy: -sum(target * log(pred))
        # Add small epsilon for numerical stability
        epsilon = 1e-7
        
        # Compute log of predictions (using autograd for gradient tracking)
        log_pred = ag.log(pred + ag.Tensor(np.full_like(pred.data, epsilon), requires_grad=False))
        
        # Element-wise multiply with target and sum all
        # Since target is one-hot, this selects only the correct class log probability
        loss = -ag.sum(target * log_pred)
        
        # Return mean loss (divide by batch size)
        batch_size = pred.data.shape[0]
        return loss / batch_size

# Create and train the model
net = SpiralNet()

# Training loop
steps = 10000
batch_size = 1

for step in range(steps):
    total_loss = 0
    correct_predictions = 0
    total_samples = len(X)
    
    permutation = np.random.permutation(total_samples)
    X_shuffled = X[permutation]
    y_shuffled = y[permutation]

    for i in range(0, total_samples, batch_size):
        # Get batch of samples
        X_batch = X_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        
        # Convert to tensors
        X_tensor = ag.Tensor(X_batch, requires_grad=False)
        y_tensor = ag.Tensor(y_batch, requires_grad=False)
        
        # Forward pass
        pred = net.forward(X_tensor)
        
        # Compute loss (already returns mean loss)
        loss = net.cross_entropy_loss(pred, y_tensor)
        
        # Track accuracy
        pred_class = np.argmax(pred.data, axis=1)
        true_class = np.argmax(y_batch, axis=1)
        correct_predictions += (pred_class == true_class).sum()
        
        # Backward pass
        loss.backward()
        loss.clear_graph()
        
        # Update parameters
        net.optimizer.step()
        net.optimizer.zero_grad()
        
        total_loss += loss.item() * batch_size
    
    # Print progress
    if (step + 1) % 10 == 0:
        avg_loss = total_loss / total_samples
        accuracy = correct_predictions / total_samples * 100
        print(f"step {step+1}/{steps}, Loss: {avg_loss:.4f}, Training Accuracy: {accuracy:.2f}%")


# Visualize decision boundary
import matplotlib.pyplot as plt

# Define true_labels before using it
true_labels = np.argmax(y, axis=1)

h = 0.02  # step size in the mesh
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                    np.arange(y_min, y_max, h))

# Predict for each point in mesh
mesh_points = np.c_[xx.ravel(), yy.ravel()]
# Process mesh points in chunks to avoid memory issues
chunk_size = 1
Z = np.zeros(mesh_points.shape[0])

for i in range(0, len(mesh_points), chunk_size):
    chunk = mesh_points[i:i+chunk_size]
    pred = net.forward(ag.Tensor(chunk))
    Z[i:i+chunk_size] = np.argmax(pred.data, axis=1)

Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.contourf(xx, yy, Z, levels=3, cmap='viridis', alpha=0.4)
plt.scatter(X[:, 0], X[:, 1], c=true_labels, alpha=0.8)
plt.show()

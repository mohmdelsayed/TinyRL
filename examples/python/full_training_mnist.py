import autograd as ag
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Load MNIST dataset from scikit-learn
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
data = mnist.data / 255.0
labels = mnist.target.astype(int)

# Split into training and test sets
train_images, test_images, train_labels, test_labels = train_test_split(data, labels, test_size=0.2, random_state=42)

# One-hot encode labels
train_labels = np.eye(10)[train_labels]
test_labels = np.eye(10)[test_labels]

# Create a more complex model
class MNISTNet:
    def __init__(self):
        self.model = ag.Sequential()
        # First layer: 784 -> 128
        self.model.add(ag.Linear(784, 128))
        self.model.add(ag.LayerNorm())
        self.model.add(ag.ReLU())
        # Second layer: 128 -> 64
        self.model.add(ag.Linear(128, 64))
        self.model.add(ag.LayerNorm())
        self.model.add(ag.ReLU())
        # Output layer: 64 -> 10
        self.model.add(ag.Linear(64, 10))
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
net = MNISTNet()

# Training loop
steps = 1000
batch_size = 1

for step in range(steps):
    total_loss = 0
    correct_predictions = 0
    total_samples = len(train_images)
    
    for i in range(0, total_samples, batch_size):
        # Get batch
        X_batch = train_images[i:i+batch_size]
        y_batch = train_labels[i:i+batch_size]
        
        # Convert to tensors
        X_tensor = ag.Tensor(X_batch, False)
        y_tensor = ag.Tensor(y_batch, False)
        
        # Forward pass
        pred = net.forward(X_tensor)
        
        # Compute loss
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
        
        total_loss += loss.item()
        
        # Print training accuracy so far every 1000 samples
        if (i + 1) % 1000 == 0:
            accuracy_so_far = correct_predictions / (i + 1) * 100
            print(f"Processed {i + 1} samples, Training Accuracy so far: {accuracy_so_far:.2f}%")
        
        # Print test accuracy every 10000 samples
        if (i + 1) % 10000 == 0:

            # Evaluate on test set
            test_correct_predictions = 0
            test_total_samples = len(test_images)

            for k in range(test_total_samples):
                X_test_sample = test_images[k:k+1]  # Shape: (1, 784)
                y_test_sample = test_labels[k:k+1]  # Shape: (1, 10)

                # Convert to tensors
                X_test_tensor = ag.Tensor(X_test_sample, False)

                # Forward pass
                pred = net.forward(X_test_tensor)

                # Prediction and true class
                pred_class = np.argmax(pred.data)
                true_class = np.argmax(y_test_sample)

                if pred_class == true_class:
                    test_correct_predictions += 1

            test_accuracy = test_correct_predictions / test_total_samples * 100
            print(f"Test Accuracy: {test_accuracy:.2f}%")
    
    # Print progress
    avg_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples * 100
    print(f"step {step+1}/{steps}, Loss: {avg_loss:.4f}, Training Accuracy: {accuracy:.2f}%")

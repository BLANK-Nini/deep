import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Load and preprocess Iris
iris = load_iris()
X = iris.data / iris.data.max()  # Normalize
y = np.eye(3)[iris.target]  # One-hot encode (3 classes)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Network: 4 input -> 6 hidden -> 3 output
np.random.seed(42)
W1 = np.random.randn(4, 6) * 0.1  # Input to hidden
b1 = np.zeros((1, 6))
W2 = np.random.randn(6, 3) * 0.1  # Hidden to output
b2 = np.zeros((1, 3))

# 3. Sigmoid and loss
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 4-6. Train
lr = 0.1
epochs = 499
losses = []
for _ in range(epochs):
    # Forward
    a1 = sigmoid(np.dot(X_train, W1) + b1)
    a2 = sigmoid(np.dot(a1, W2) + b2)
    
    # Loss (MSE)
    loss = np.mean((a2 - y_train) ** 2)
    losses.append(loss)
    
    # Backward
    d2 = (a2 - y_train) * a2 * (1 - a2)
    d1 = np.dot(d2, W2.T) * a1 * (1 - a1)
    
    # Update
    W2 -= lr * np.dot(a1.T, d2)
    b2 -= lr * np.sum(d2, axis=0, keepdims=True)
    W1 -= lr * np.dot(X_train.T, d1)
    b1 -= lr * np.sum(d1, axis=0, keepdims=True)

# 7. Evaluate
a1 = sigmoid(np.dot(X_test, W1) + b1)
a2 = sigmoid(np.dot(a1, W2) + b2)
accuracy = np.mean(np.argmax(a2, axis=1) == np.argmax(y_test, axis=1)) * 100
print(f"Test Accuracy: {accuracy:.2f}%")

# Plot loss
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.show()
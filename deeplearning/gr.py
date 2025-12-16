import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic linear data: y = 2x + 1 + noise
np.random.seed(42)
X = np.linspace(0, 10, 50)
y_true = 2 * X + 1 + np.random.normal(0, 1, X.shape)

# Function to train perceptron
def train_perceptron(X, y, lr=0.01, epochs=100):
    # Initialize weights and bias
    w = np.random.randn()
    b = np.random.randn()
    m = len(X)
    loss_history = []

    for epoch in range(epochs):
        # Forward pass
        y_pred = w * X + b
        error = y_pred - y
        loss = np.mean(error ** 2)
        loss_history.append(loss)

        # Compute gradients
        dw = (2 / m) * np.dot(error, X)
        db = (2 / m) * np.sum(error)

        # Update parameters
        w -= lr * dw
        b -= lr * db

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss = {loss:.4f}, w = {w:.4f}, b = {b:.4f}")

    print(f"\nTrained model: y = {w:.2f}x + {b:.2f}")
    return w, b, loss_history

# Train the perceptron
w, b, losses = train_perceptron(X, y_true, lr=0.01, epochs=100)

# Plot Loss vs Epochs
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.title("Loss Curve")
plt.grid(True)
plt.show()

# Plot Actual vs Predicted
plt.scatter(X, y_true, label="Actual", color="blue")
plt.plot(X, w * X + b, label="Predicted", color="red")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.show()

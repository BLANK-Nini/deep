import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

# 1. Dataset (2D, linearly separable)
X, y = make_classification(
    n_samples=500, n_features=2,
    n_informative=2, n_redundant=0,
    class_sep=2.0, random_state=42
)
"""
# Visualize dataset
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolors='k')
plt.title("Synthetic Binary Data")
plt.show()
"""
# Convert to torch tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1,1)

# 2. Model = single-layer perceptron
model = nn.Sequential(
    nn.Linear(2, 1),
    nn.Sigmoid()
)

# 3. Training setup
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

print("\nTraining started...")
for epoch in range(50):
    y_pred = model(X)
    loss = criterion(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
print("Training finished!")

# 4. Accuracy
with torch.no_grad():
    preds = (model(X) > 0.5).float()
    acc = (preds.eq(y).sum() / len(y)).item()
print(f"\nFinal Accuracy: {acc*100:.2f}%")

# 5. Decision Boundary
x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
xx, yy = torch.meshgrid(
    torch.arange(x_min, x_max, 0.1),
    torch.arange(y_min, y_max, 0.1),
    indexing="ij"
)
grid = torch.cat([xx.reshape(-1,1), yy.reshape(-1,1)], dim=1)
with torch.no_grad():
    probs = model(grid).reshape(xx.shape)

plt.contourf(xx, yy, probs, levels=[0,0.5,1], cmap="bwr", alpha=0.3)
plt.scatter(X[:,0], X[:,1], c=y.squeeze(), cmap="bwr", edgecolors="k")
plt.title("Decision Boundary")
plt.show()

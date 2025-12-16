import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense

# 1. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images (0–255 → 0–1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

print("x_train:", x_train.shape, "y_train:", y_train.shape)
print("x_test:", x_test.shape, "y_test:", y_test.shape)

# Show first 100 digits
fig, ax = plt.subplots(10, 10, figsize=(10,10))
k = 0
for i in range(10):
    for j in range(10):
        ax[i][j].imshow(x_train[k], cmap="gray")
        ax[i][j].axis("off")
        k += 1
plt.show()

# 2. Define MLP model
model = Sequential([
    Flatten(input_shape=(28, 28)),   # flatten 28x28 → 784
    Dense(256, activation='relu'),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# 3. Compile
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=2000,
                    validation_split=0.2)

# 5. Evaluate
results = model.evaluate(x_test, y_test, verbose=0)

print('Test loss, Test accuracy:', results)

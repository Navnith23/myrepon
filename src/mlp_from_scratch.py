
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/WineQT.csv")

X = df.drop(columns=["quality", "Id"], errors="ignore").values.astype(float)
y = df["quality"].values

# Encode target labels into integers
classes = np.unique(y)
y = np.searchsorted(classes, y)

num_classes = len(classes)


# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

np.random.seed(42)

indices = np.random.permutation(len(X))

split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

x_train = X[train_idx]
x_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]


# ==========================================
# 3. FEATURE SCALING
# ==========================================

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)

x_train = (x_train - mean) / (std + 1e-8)
x_test = (x_test - mean) / (std + 1e-8)


# ==========================================
# 4. DEFINE NETWORK ARCHITECTURE
# ==========================================

# Input layer, hidden layers, output layer
# Change this list to add/remove hidden layers

layers = [x_train.shape[1], 100, 50, num_classes]

# Example with more hidden layers:
# layers = [x_train.shape[1], 100, 80, 50, 30, 20, num_classes]


# ==========================================
# 5. INITIALIZE WEIGHTS AND BIASES
# ==========================================

weights = []
biases = []

for i in range(len(layers) - 1):

    W = np.random.randn(layers[i], layers[i + 1]) * np.sqrt(2 / layers[i])

    b = np.zeros((1, layers[i + 1]))

    weights.append(W)
    biases.append(b)


# ==========================================
# 6. ACTIVATION FUNCTIONS
# ==========================================

def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):

    exp = np.exp(Z - np.max(Z, axis=1, keepdims=True))

    return exp / np.sum(exp, axis=1, keepdims=True)


# ==========================================
# 7. FORWARD PROPAGATION
# ==========================================

def forward(X):

    activations = [X]
    Z_values = []

    for i in range(len(weights)):

        Z = activations[-1] @ weights[i] + biases[i]

        Z_values.append(Z)

        # Softmax for output layer
        if i == len(weights) - 1:
            A = softmax(Z)

        # ReLU for hidden layers
        else:
            A = relu(Z)

        activations.append(A)

    return activations, Z_values


# ==========================================
# 8. LOSS FUNCTION
# ==========================================

def loss_function(y, probabilities):

    m = len(y)

    log_probs = -np.log(
        probabilities[np.arange(m), y] + 1e-8
    )

    return np.mean(log_probs)


# ==========================================
# 9. BACKPROPAGATION
# ==========================================

def backward(y, activations, Z_values):

    m = len(y)
    L = len(weights)

    dW = [None] * L
    db = [None] * L

    # Output layer gradient
    dZ = activations[-1].copy()

    dZ[np.arange(m), y] -= 1

    dZ /= m

    # Move backwards through all layers
    for i in range(L - 1, -1, -1):

        dW[i] = activations[i].T @ dZ

        db[i] = np.sum(dZ, axis=0, keepdims=True)

        # Calculate gradient for previous hidden layer
        if i > 0:

            dA = dZ @ weights[i].T

            # Derivative of ReLU
            dZ = dA * (Z_values[i - 1] > 0)

    return dW, db


# ==========================================
# 10. UPDATE WEIGHTS AND BIASES
# ==========================================

def update_weights(dW, db, learning_rate):

    for i in range(len(weights)):

        weights[i] -= learning_rate * dW[i]

        biases[i] -= learning_rate * db[i]


# ==========================================
# 11. TRAINING
# ==========================================

epochs = 1000
learning_rate = 0.01

for epoch in range(epochs):

    # Forward propagation
    activations, Z_values = forward(x_train)

    probabilities = activations[-1]

    # Calculate loss
    loss = loss_function(y_train, probabilities)

    # Backpropagation
    dW, db = backward(y_train, activations, Z_values)

    # Update parameters
    update_weights(dW, db, learning_rate)

    if epoch % 100 == 0:

        print("Epoch:", epoch, "Loss:", loss)


# ==========================================
# 12. PREDICTION
# ==========================================

activations, Z_values = forward(x_test)

probabilities = activations[-1]

y_pred = np.argmax(probabilities, axis=1)


# Convert encoded labels back to original quality values
y_pred = classes[y_pred]
y_test = classes[y_test]


# ==========================================
# 13. EVALUATION
# ==========================================

accuracy = np.mean(y_pred == y_test) * 100

print("\nAccuracy:", accuracy, "%")

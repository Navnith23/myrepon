
import pandas as pd
import numpy as np

df = pd.read_csv("data/breast-cancer.csv")

# Separate features and target
X = df.drop(columns=["diagnosis"]).values.astype(float)
y = np.where(df["diagnosis"].values == 'M', 1, 0)

# Split dataset
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = indices[:split]
test = indices[split:]

x_train, x_test = X[train], X[test]
y_train, y_test = y[train], y[test]

# Feature scaling
mean = x_train.mean(axis=0)
std = x_train.std(axis=0) + 1e-8

x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# Add bias column
x_train = np.column_stack((np.ones(len(x_train)), x_train))
x_test = np.column_stack((np.ones(len(x_test)), x_test))

# Sigmoid function
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# Training function
def train_model(X, y, lam=0, map_mode=False):

    weights = np.zeros(X.shape[1])
    learning_rate = 0.01
    epoch = 1000

    for i in range(epoch):

        z = X @ weights
        pred = sigmoid(z)

        error = pred - y

        gradient = X.T @ error / len(y)

        # MAP regularization
        if map_mode:
            gradient[1:] += (lam / len(y)) * weights[1:]

        weights -= learning_rate * gradient

    return weights

# MLE
mle_weights = train_model(x_train, y_train)

# MAP
map_weights = train_model(
    x_train, y_train,
    lam=0.1,
    map_mode=True
)

# MLE prediction
mle_prob = sigmoid(x_test @ mle_weights)
mle_pred = (mle_prob >= 0.5).astype(int)

# MAP prediction
map_prob = sigmoid(x_test @ map_weights)
map_pred = (map_prob >= 0.5).astype(int)

# Accuracy
print("MLE Accuracy:", np.mean(mle_pred == y_test) * 100)
print("MAP Accuracy:", np.mean(map_pred == y_test) * 100)

# Estimated parameters
print("\nMLE Parameters:\n", mle_weights)
print("\nMAP Parameters:\n", map_weights)

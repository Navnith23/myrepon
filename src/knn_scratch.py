
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load Dataset
fashion_mnist = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
X = fashion_mnist.data
y = fashion_mnist.target.astype(int)
X_train, y_train = X[:60000], y[:60000]
X_test, y_test = X[60000:], y[60000:]

# 2. Preprocessing
X_train = X_train.reshape(60000, 784).astype(float) / 255.0
X_test = X_test.reshape(10000, 784).astype(float) / 255.0

# 3. Select Smaller Dataset (for faster execution)
X_train = X_train[:10000]
y_train = y_train[:10000]

X_test = X_test[:1000]
y_test = y_test[:1000]

# 4. KNN Algorithm
def knn_predict(X_train, y_train, X_test, k):

    predictions = []

    for test_sample in X_test:

        # Calculate Euclidean Distance
        distances = np.sqrt(
            np.sum((X_train - test_sample) ** 2, axis=1)
        )

        # Find K Nearest Neighbors
        k_indices = np.argsort(distances)[:k]

        # Get Labels of Nearest Neighbors
        k_labels = y_train[k_indices]

        # Majority Voting
        prediction = np.bincount(k_labels).argmax()

        predictions.append(prediction)

    return np.array(predictions)


# 5. Prediction
k = 3

y_pred = knn_predict(
    X_train,
    y_train,
    X_test,
    k
)

# 6. Accuracy
accuracy = np.mean(y_pred == y_test)

print("KNN Accuracy:", accuracy * 100, "%")

# 7. Classification Report
class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names
))

# 8. Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Visualize Predictions
plt.figure(figsize=(12, 6))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(X_test[i].reshape(28, 28), cmap='gray')

    plt.title(
        f"Actual: {class_names[y_test[i]]}\n"
        f"Predicted: {class_names[y_pred[i]]}"
    )

    plt.axis('off')

plt.tight_layout()
plt.show()

'''train_df = pd.read_csv("data/fashion-mnist_train.csv")
test_df = pd.read_csv("data/fashion-mnist_test.csv")

# 2. Separate Features and Target
X_train = train_df.drop(columns=['label']).values.astype(float)
y_train = train_df['label'].values

X_test = test_df.drop(columns=['label']).values.astype(float)
y_test = test_df['label'].values

# 3. Normalize Data
X_train = X_train / 255.0
X_test = X_test / 255.0'''

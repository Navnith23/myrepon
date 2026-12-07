import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("data/breast-cancer.csv")

# Separate features and target
X = df.drop(columns=["diagnosis"]).values.astype(float)
y = np.where(df["diagnosis"].values == "M", 1, 0)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------
# 1. WITHOUT FEATURE SCALING
# --------------------------------

model1 = LogisticRegression(max_iter=5000)

model1.fit(X_train, y_train)

y_pred1 = model1.predict(X_test)

accuracy1 = accuracy_score(y_test, y_pred1)

print("Without Feature Scaling")
print("Accuracy:", accuracy1)


# --------------------------------
# 2. WITH STANDARDIZATION
# --------------------------------

scaler1 = StandardScaler()

X_train_std = scaler1.fit_transform(X_train)
X_test_std = scaler1.transform(X_test)

model2 = LogisticRegression(max_iter=5000)

model2.fit(X_train_std, y_train)

y_pred2 = model2.predict(X_test_std)

accuracy2 = accuracy_score(y_test, y_pred2)

print("\nWith Standardization")
print("Accuracy:", accuracy2)


# --------------------------------
# 3. WITH MIN-MAX SCALING
# --------------------------------

scaler2 = MinMaxScaler()

X_train_minmax = scaler2.fit_transform(X_train)
X_test_minmax = scaler2.transform(X_test)

model3 = LogisticRegression(max_iter=5000)

model3.fit(X_train_minmax, y_train)

y_pred3 = model3.predict(X_test_minmax)

accuracy3 = accuracy_score(y_test, y_pred3)

print("\nWith Min-Max Scaling")
print("Accuracy:", accuracy3)


# --------------------------------
# COMPARISON
# --------------------------------

print("\nAccuracy Comparison")

print("Without Scaling:", accuracy1)
print("Standardization:", accuracy2)
print("Min-Max Scaling:", accuracy3)
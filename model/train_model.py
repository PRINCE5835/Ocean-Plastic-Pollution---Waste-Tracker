import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("dataset/plastic_waste_data.csv")

print("Dataset shape:", df.shape)
print(df.head(), "\n")

# Features and target
features = ["coastal_population", "gdp_per_capita", "mismanaged_waste_rate", "plastic_waste_kg_per_day"]
X = df[features]
y = df["high_risk"]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Train a Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Feature importance visualization
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
plt.title("Feature Importance (Decision Tree)")
plt.bar(range(len(importances)), importances[indices], align="center")
plt.xticks(range(len(importances)), [features[i] for i in indices], rotation=20)
plt.tight_layout()
plt.savefig("model/feature_importance.png")
print("Feature importance plot saved to model/feature_importance.png")

# Save the model
model_path = "model/plastic_risk_model.pkl"
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")

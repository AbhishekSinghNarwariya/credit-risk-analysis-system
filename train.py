import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier         # ML model

from xgboost import XGBClassifier

from sklearn.metrics import (            
    accuracy_score,             # Overall accuracy 
    confusion_matrix,           # detailed prediction analysis
    classification_report       # precision, recall, F1
)        
import pickle

df = pd.read_csv("UCI_Credit_Card.csv")         # Load Dataset

df = df.drop("ID", axis=1)          #Remove Unnecessary Column


# Separate Features and Target
X = df.drop("default.payment.next.month", axis=1)
y = df["default.payment.next.month"]


# Understand Shape
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# Train_Test Spilt
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

# Start training
print("🚀 Training started...")

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Show results
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print(f"🎯 Accuracy: {accuracy:.3f}")
# ---------------- CONFUSION MATRIX ---------------- #
cm = confusion_matrix(y_test, y_pred)

print("\n📊 Confusion Matrix:")
print(cm)

# ---------------- CLASSIFICATION REPORT ---------------- #
report = classification_report(y_test, y_pred)

print("\n📄 Classification Report:")
print(report)


# Check Split Shapesprint("Training Data:", X_train.shape)
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


pickle.dump(model, open("model.pkl", "wb"))
print("Model saved as model.pkl")


# ---------------- FEATURE IMPORTANCE ---------------- #

importance = model.feature_importances_

feature_names = X.columns

feature_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort values
feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n📊 Feature Importance:")
print(feature_df)


# ---------------- FEATURE IMPORTANCE GRAPH ---------------- #

plt.figure(figsize=(12,6))

plt.bar(
    feature_df["Feature"],
    feature_df["Importance"]
)

plt.xticks(rotation=90)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()
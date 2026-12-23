
import pandas as pd
import numpy as np
import joblib

# Load dataset
data = pd.read_csv("data/chennai_housing_small.csv")

# Remove missing values
data = data.dropna()

# Group locations with fewer than 5 properties
location_counts = data["Location"].value_counts()

common_locations = location_counts[
    location_counts >= 3
].index

data["Location"] = data["Location"].apply(
    lambda x: x if x in common_locations else "Other"
)

print("Grouped Location Distribution:")
print(data["Location"].value_counts())

# Convert text columns into numbers
data = pd.get_dummies(
    data,
    columns=["Location", "Balcony"],
    dtype=int
)

# Separate features and target
X = data.drop("Price_INR", axis=1).values.astype(float)
y = data["Price_INR"].values.astype(float)

# Shuffle and split dataset
np.random.seed(42)
indices = np.random.permutation(len(X))

split_index = int(0.8 * len(X))

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

# Add intercept
X_train = np.column_stack((np.ones(len(X_train)), X_train))
X_test = np.column_stack((np.ones(len(X_test)), X_test))

# Log transformation
y_train_log = np.log1p(y_train)

# Train model
coefficients = np.linalg.lstsq(
    X_train,
    y_train_log,
    rcond=None
)[0]

# Predict test prices
predictions_log = X_test @ coefficients
predictions = np.expm1(predictions_log)

# Evaluation
mae = np.mean(np.abs(y_test - predictions))

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_residual = np.sum((y_test - predictions) ** 2)

r2 = 1 - (ss_residual / ss_total)

# Save model
joblib.dump(
    {
        "coefficients": coefficients,
        "columns": data.drop("Price_INR", axis=1).columns.tolist()
    },
    "models/house_price_model.pkl"
)

print("\nModel training completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Test MAE:", round(mae, 2))
print("Test R2 Score:", round(r2, 4))
print("Model saved successfully!")
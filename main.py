import pandas as pd
from sklearn.datasets import fetch_california_housing

# Load dataset
housing = fetch_california_housing(as_frame=True)

df = housing.frame

# Display first five rows
print(df.head())

# Display dimensions
print("\nDataset shape:", df.shape)

# Display column names
print("\nColumns:")
print(df.columns)

# Dataset information
print("\nDataset information:")
df.info()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

print("\nTraining dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)
print("\nStatistical Summary:")
print(train_df.describe())
import matplotlib.pyplot as plt
import seaborn as sns

train_df.hist(
    figsize=(15, 10),
    bins=30,
    edgecolor="black"
)

plt.tight_layout()
plt.show()
plt.figure(figsize=(12, 8))

sns.heatmap(
    train_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))

plt.scatter(
    train_df["MedInc"],
    train_df["MedHouseVal"],
    alpha=0.2,
    color="blue"
)

plt.xlabel("Median Income ($10,000)")
plt.ylabel("Median House Value ($100,000)")
plt.title("Income vs House Value")
plt.grid(True)
plt.show()
plt.figure(figsize=(10, 5))

sns.boxplot(x=train_df["MedInc"])

plt.title("Median Income Outlier Analysis")
plt.show()
# Prepare input and target variables

X_train = train_df[["MedInc"]]
y_train = train_df["MedHouseVal"]

X_test = test_df[["MedInc"]]
y_test = test_df["MedHouseVal"]

print("\nX_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
from sklearn.dummy import DummyRegressor

baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

print("\nBaseline model trained successfully")
from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Display learned parameters
print("\nModel trained successfully!")

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)
# Predict house values
y_pred = model.predict(X_test)

# Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual Price": y_test.to_numpy() * 100000,
    "Predicted Price": y_pred * 100000
})

print("\nActual vs Predicted Prices:")
print(comparison.head(10).round(2))
import numpy as np

# Generate values for regression line
x_line = pd.DataFrame({
    "MedInc": np.linspace(
        X_train["MedInc"].min(),
        X_train["MedInc"].max(),
        200
    )
})

# Plot training data
plt.figure(figsize=(10, 6))

plt.scatter(
    X_train["MedInc"],
    y_train,
    color="blue",
    alpha=0.15,
    label="Training Data"
)

# Plot regression line
plt.plot(
    x_line["MedInc"],
    model.predict(x_line),
    color="red",
    linewidth=3,
    label="Regression Line"
)

plt.xlabel("Median Income ($10,000)")
plt.ylabel("Median House Value ($100,000)")
plt.title("House Price Prediction - Linear Regression")

plt.legend()
plt.grid(True)
plt.show()
# Model Evaluation

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("-" * 40)

    print(f"MAE:  ${mae * 100000:,.2f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: ${rmse * 100000:,.2f}")
    print(f"R2 Score: {r2:.4f}")


# Evaluate baseline model
evaluate_model(
    "Baseline Model",
    y_test,
    baseline_predictions
)

# Evaluate Linear Regression
evaluate_model(
    "Linear Regression Model",
    y_test,
    y_pred
)
# Training predictions
train_predictions = model.predict(X_train)

train_r2 = r2_score(y_train, train_predictions)
test_r2 = r2_score(y_test, y_pred)

print("\nTraining vs Testing Performance")

print("Training R2:", train_r2)
print("Testing R2:", test_r2)
plt.figure(figsize=(9, 6))

plt.scatter(
    y_test * 100000,
    y_pred * 100000,
    alpha=0.3
)

lower = min(y_test.min(), y_pred.min()) * 100000
upper = max(y_test.max(), y_pred.max()) * 100000

plt.plot(
    [lower, upper],
    [lower, upper],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual House Value ($)")
plt.ylabel("Predicted House Value ($)")
plt.title("Actual vs Predicted House Values")

plt.grid(True)
plt.tight_layout()
plt.show()
# Calculate residuals

residuals = y_test - y_pred

plt.figure(figsize=(10, 6))

plt.scatter(
    y_pred * 100000,
    residuals * 100000,
    alpha=0.3
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted House Value ($)")
plt.ylabel("Residual ($)")
plt.title("Residual Analysis")

plt.grid(True)
plt.tight_layout()
plt.show()
# Calculate residuals

residuals = y_test - y_pred

plt.figure(figsize=(10, 6))

plt.scatter(
    y_pred * 100000,
    residuals * 100000,
    alpha=0.3
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted House Value ($)")
plt.ylabel("Residual ($)")
plt.title("Residual Analysis")

plt.grid(True)
plt.tight_layout()
plt.show()
plt.figure(figsize=(9, 5))

sns.histplot(
    residuals * 100000,
    bins=50,
    kde=True
)

plt.axvline(
    0,
    color="red",
    linestyle="--"
)

plt.xlabel("Prediction Error ($)")
plt.title("Residual Distribution")
plt.tight_layout()
plt.show()
error_analysis = test_df.copy()

error_analysis["PredictedValue"] = y_pred

error_analysis["AbsoluteError_USD"] = (
    np.abs(y_test - y_pred) * 100000
)

print("\nTop 10 Largest Prediction Errors:")

print(
    error_analysis.sort_values(
        "AbsoluteError_USD",
        ascending=False
    ).head(10).to_string()
)
import joblib
from pathlib import Path

# Create model directory
Path("models").mkdir(exist_ok=True)

# Save trained model
joblib.dump(
    model,
    "models/house_price_model.pkl"
)

print("\nModel saved successfully!")
import json

Path("outputs").mkdir(exist_ok=True)

metrics = {
    "model": "Simple Linear Regression",
    "feature": "MedInc",
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "MAE_USD": float(
        mean_absolute_error(y_test, y_pred) * 100000
    ),
    "RMSE_USD": float(
        np.sqrt(mean_squared_error(y_test, y_pred)) * 100000
    ),
    "Training_R2": float(train_r2),
    "Testing_R2": float(test_r2)
}

with open("outputs/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Evaluation metrics saved successfully!")

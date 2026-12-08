
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load merged dataset
df = pd.read_csv("data/processed_shipments.csv")

# Convert traffic levels into numeric values
df["Traffic_Level"] = df["Traffic_Level"].map({
    "Low": 0,
    "Medium": 1,
    "High": 2
})

# Select input features
features = [
    "Distance_km",
    "Traffic_Level",
    "Temperature_C",
    "Humidity_pct",
    "Rainfall_mm",
    "Weather_Temperature_C",
    "Weather_Humidity_pct",
    "Weather_Rainfall_mm"
]

target = "Delivery_Delay_hr"

X = df[features]
y = df[target]

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("MODEL TRAINING COMPLETED")
print("-----------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", round(mae, 2), "hours")
print("RMSE:", round(rmse, 2), "hours")
print("R2 Score:", round(r2, 3))

# Save model and feature configuration
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/delivery_delay_model.pkl"
)

print("\nModel saved successfully!")
print("Path: models/delivery_delay_model.pkl")

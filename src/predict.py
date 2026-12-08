
import joblib
import pandas as pd

# Load trained model
saved_data = joblib.load(
    "models/delivery_delay_model.pkl"
)

model = saved_data["model"]
features = saved_data["features"]

# New shipment details
shipment = {
    "Distance_km": 450,
    "Traffic_Level": 2,
    "Temperature_C": 32,
    "Humidity_pct": 75,
    "Rainfall_mm": 10,
    "Weather_Temperature_C": 30,
    "Weather_Humidity_pct": 70,
    "Weather_Rainfall_mm": 5
}

# Convert input into DataFrame
input_data = pd.DataFrame(
    [shipment],
    columns=features
)

# Predict delivery delay
prediction = model.predict(input_data)

print("DELIVERY DELAY PREDICTION")
print("------------------------")
print("Distance:", shipment["Distance_km"], "km")
print("Traffic Level: High")
print("Predicted Delay:", round(prediction[0], 2), "hours")

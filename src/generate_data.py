
import pandas as pd
import numpy as np

np.random.seed(42)

n = 500

regions = ["Hyderabad", "Mumbai", "Delhi", "Bangalore", "Chennai"]

data = {
    "Shipment_ID": [f"SHP{i:04d}" for i in range(1, n + 1)],
    "Region": np.random.choice(regions, n),
    "Distance_km": np.random.randint(20, 1000, n),
    "Traffic_Level": np.random.choice(
        ["Low", "Medium", "High"], n
    ),
    "Temperature_C": np.random.uniform(20, 40, n).round(1),
    "Humidity_pct": np.random.randint(30, 95, n),
    "Rainfall_mm": np.random.exponential(5, n).round(1)
}

df = pd.DataFrame(data)

traffic_delay = df["Traffic_Level"].map({
    "Low": 0.5,
    "Medium": 2,
    "High": 5
})

weather_delay = (
    df["Rainfall_mm"] * 0.15
    + df["Humidity_pct"] * 0.01
)

base_time = df["Distance_km"] / 50

df["Delivery_Time_hr"] = (
    base_time
    + traffic_delay
    + weather_delay
    + np.random.normal(0, 1, n)
).clip(lower=0.5).round(2)

df["Delivery_Delay_hr"] = (
    traffic_delay
    + df["Rainfall_mm"] * 0.12
    + np.random.normal(1, 2, n)
).clip(lower=0).round(2)

df.to_csv("data/shipments.csv", index=False)

print("Shipment dataset generated successfully!")
print("Total records:", len(df))
print(df.head())
print("\nDataset saved to data/shipments.csv")


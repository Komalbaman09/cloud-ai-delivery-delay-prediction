
import requests
import pandas as pd

# Coordinates for shipment regions
regions = {
    "Hyderabad": (17.3850, 78.4867),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707)
}

weather_records = []

for region, (lat, lon) in regions.items():

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation"
        )
    }

    response = requests.get(
        url, params=params, timeout=30
    )

    response.raise_for_status()

    weather = response.json()["current"]

    weather_records.append({
        "Region": region,
        "Weather_Temperature_C":
            weather["temperature_2m"],
        "Weather_Humidity_pct":
            weather["relative_humidity_2m"],
        "Weather_Rainfall_mm":
            weather["precipitation"]
    })

weather_df = pd.DataFrame(weather_records)

weather_df.to_csv(
    "data/weather.csv", index=False
)

print("Weather API data collected successfully!")
print(weather_df)
print("\nSaved to data/weather.csv")

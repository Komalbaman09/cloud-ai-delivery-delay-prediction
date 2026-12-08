
import pandas as pd

# Load shipment dataset
shipments = pd.read_csv("data/shipments.csv")

# Load real weather API dataset
weather = pd.read_csv("data/weather.csv")

# Merge datasets using Region
merged_data = pd.merge(
    shipments,
    weather,
    on="Region",
    how="left",
    validate="many_to_one"
)

# Check missing values
print("Missing values:")
print(merged_data.isnull().sum())

# Save final dataset
merged_data.to_csv(
    "data/processed_shipments.csv",
    index=False
)

print("\nDatasets merged successfully!")
print("Total records:", len(merged_data))
print("Total columns:", len(merged_data.columns))

print("\nFinal dataset preview:")
print(merged_data.head())

print("\nSaved to data/processed_shipments.csv")

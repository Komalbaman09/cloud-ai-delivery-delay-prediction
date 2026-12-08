# 🚚 Cloud-Based AI/ML Delivery Delay Prediction System

## Project Overview
This project predicts shipment delivery delays using Machine Learning, shipment data, and real-time weather information. It helps logistics companies estimate delays and improve delivery planning.

## Objectives
- Predict shipment delivery delays using ML.
- Integrate shipment data with weather API data.
- Perform data preprocessing and feature engineering.
- Train and evaluate a Random Forest Regression model.
- Provide an interactive dashboard for predictions and analytics.

## Architecture
Shipment Dataset + Weather API → Data Integration → Preprocessing → ML Model Training → Delay Prediction → Streamlit Dashboard

## Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Random Forest Regression
- Streamlit
- Plotly
- REST API (Open-Meteo)
- Joblib
- AWS (planned cloud deployment)

## Dataset
The project uses 500 simulated shipment records containing:
- Shipment region
- Distance
- Traffic level
- Temperature
- Humidity
- Rainfall
- Delivery time
- Delivery delay

Weather data is fetched from the Open-Meteo API for selected regional locations.

## Machine Learning Model
**Algorithm:** Random Forest Regressor

**Evaluation Results:**
- MAE: 1.54 hours
- RMSE: 1.86 hours
- R² Score: 0.52

The model is trained using an 80/20 train-test split.

## Project Structure
```text
delivery-delay-prediction/
├── data/
├── src/
│   ├── generate_data.py
│   ├── weather_api.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
├── models/
│   └── delivery_delay_model.pkl
├── reports/
├── screenshots/
├── app.py
├── requirements.txt
└── README.md
```

## Dashboard Features
- Shipment delay prediction
- Regional shipment analytics
- Model performance visualization
- Traffic and delay analysis
- Interactive dashboard

## Limitations
The shipment dataset is simulated. Current weather API data is used as a prototype integration and does not represent historical weather conditions at the exact time of each past shipment. Model results should not be interpreted as production logistics performance.

## Future Improvements
- Deploy the model using AWS SageMaker.
- Store datasets in Amazon S3.
- Add historical weather data.
- Improve model accuracy using real logistics datasets.
- Integrate cloud monitoring and secure access controls.

## Author
Cloud AI/ML Assignment Project

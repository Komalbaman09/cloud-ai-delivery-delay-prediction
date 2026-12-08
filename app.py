

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Logistics AI | Delay Prediction",
    page_icon="🚚",
    layout="wide"
)

# Load model and dataset
saved_data = joblib.load(
    "models/delivery_delay_model.pkl"
)

model = saved_data["model"]
features = saved_data["features"]

df = pd.read_csv("data/processed_shipments.csv")

# Convert traffic values for analytics
traffic_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

df["Traffic_Level"] = df["Traffic_Level"].map(traffic_map)

# Professional styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #142b4a;
}
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
div.stButton > button {
    background-color: #087f8c;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.6rem 1.5rem;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #056570;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🚚 Logistics AI")
st.sidebar.caption("Cloud ML Delivery Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Predict Delay", "Shipment Analytics", "Model Performance"]
)

st.sidebar.divider()
st.sidebar.success("ML Model: Random Forest")
st.sidebar.caption("Prototype | AWS Cloud Deployment Planned")

# Overview page
if page == "Overview":

    st.title("Delivery Intelligence Dashboard")
    st.caption(
        "Machine learning-powered shipment delay prediction "
        "and logistics analytics"
    )

    total = len(df)
    avg_delay = df["Delivery_Delay_hr"].mean()
    on_time = (
        df["Delivery_Delay_hr"] <= 2
    ).mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Shipments", f"{total:,}")
    c2.metric("Average Delay", f"{avg_delay:.2f} hrs")
    c3.metric("On-Time Delivery", f"{on_time:.1f}%")
    c4.metric("Model R²", "0.52")

    st.subheader("Shipment Delay Overview")

    left, right = st.columns(2)

    with left:
        region_data = df.groupby("Region")[
            "Delivery_Delay_hr"
        ].mean().reset_index()

        fig = px.bar(
            region_data,
            x="Region",
            y="Delivery_Delay_hr",
            title="Average Delay by Region",
            color="Delivery_Delay_hr",
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.histogram(
            df,
            x="Delivery_Delay_hr",
            nbins=25,
            title="Shipment Delay Distribution",
            color_discrete_sequence=["#087f8c"]
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Shipment Records")
    st.dataframe(df.head(10), use_container_width=True)

# Prediction page
elif page == "Predict Delay":

    st.title("Shipment Delay Prediction")
    st.caption("Enter shipment and weather conditions")

    left, right = st.columns(2)

    with left:
        st.subheader("Shipment Information")

        distance = st.number_input(
            "Distance (km)", 1, 5000, 450
        )

        traffic = st.selectbox(
            "Traffic Level",
            ["Low", "Medium", "High"]
        )

        temperature = st.number_input(
            "Shipment Temperature (°C)",
            -10.0, 60.0, 32.0
        )

        humidity = st.slider(
            "Shipment Humidity (%)", 0, 100, 75
        )

        rainfall = st.number_input(
            "Shipment Rainfall (mm)",
            0.0, 500.0, 10.0
        )

    with right:
        st.subheader("Regional Weather Conditions")

        weather_temp = st.number_input(
            "Weather Temperature (°C)", value=30.0
        )

        weather_humidity = st.slider(
            "Weather Humidity (%)", 0, 100, 70
        )

        weather_rainfall = st.number_input(
            "Weather Rainfall (mm)",
            0.0, 500.0, 5.0
        )

        st.info(
            "Weather inputs can be taken from "
            "the regional weather API."
        )

    if st.button("Generate Delay Prediction"):

        input_data = pd.DataFrame([{
            "Distance_km": distance,
            "Traffic_Level": traffic_map[traffic],
            "Temperature_C": temperature,
            "Humidity_pct": humidity,
            "Rainfall_mm": rainfall,
            "Weather_Temperature_C": weather_temp,
            "Weather_Humidity_pct": weather_humidity,
            "Weather_Rainfall_mm": weather_rainfall
        }], columns=features)

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        c1.metric(
            "Predicted Delivery Delay",
            f"{prediction:.2f} hours"
        )

        if prediction <= 2:
            c2.success("LOW DELAY RISK")
        elif prediction <= 5:
            c2.warning("MEDIUM DELAY RISK")
        else:
            c2.error("HIGH DELAY RISK")

        st.caption(
            "Prediction generated using Random Forest ML. "
            "Risk thresholds are illustrative."
        )

# Analytics page
elif page == "Shipment Analytics":

    st.title("Shipment Analytics")

    fig = px.scatter(
        df,
        x="Distance_km",
        y="Delivery_Delay_hr",
        color="Traffic_Level",
        size="Rainfall_mm",
        hover_data=["Region"],
        title="Distance vs Delivery Delay",
        color_continuous_scale="Teal"
    )

    st.plotly_chart(fig, use_container_width=True)

    traffic_data = df.groupby("Traffic_Level")[
        "Delivery_Delay_hr"
    ].mean().reset_index()

    fig = px.bar(
        traffic_data,
        x="Traffic_Level",
        y="Delivery_Delay_hr",
        title="Traffic Impact on Delivery Delay",
        color="Traffic_Level"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Shipment Dataset")
    st.dataframe(df, use_container_width=True)

# Model performance page
elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Algorithm", "Random Forest")
    c2.metric("MAE", "1.54 hrs")
    c3.metric("RMSE", "1.86 hrs")

    st.metric("R² Score", "0.52")

    st.info(
        "The model was trained on 400 records "
        "and evaluated on 100 test records."
    )

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Factors Influencing Delivery Delay",
        color="Importance",
        color_continuous_scale="Teal"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Evaluation metrics are based on synthetic data. "
        "They do not represent real-world delivery accuracy."
    )

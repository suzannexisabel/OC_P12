import os

import pandas as pd
import requests
import streamlit as st


# API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")


# Page configuration
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Crop Yield Prediction & Recommendation")

st.markdown(
    "Predict crop yields and identify the most productive crops "
    "based on agricultural and climatic conditions."
)


# API health check
try:
    response = requests.get(f"{API_URL}/health", timeout=5)
    response.raise_for_status()
    st.success("API connected successfully.")

except requests.RequestException:
    st.error("Unable to connect to the API.")
    st.stop()


# Retrieve API metadata
@st.cache_data(ttl=3600)
def get_metadata():
    response = requests.get(f"{API_URL}/metadata", timeout=5)
    response.raise_for_status()
    return response.json()


try:
    metadata = get_metadata()

except requests.RequestException:
    st.error("Unable to retrieve API metadata.")
    st.stop()


# User inputs
st.header("Prediction settings")

mode = st.radio(
    "Select a mode",
    options=["Prediction", "Recommendation"],
    horizontal=True
)

area = st.selectbox(
    "Country",
    options=metadata["areas"],
    index=metadata["areas"].index("France")
)

if mode == "Prediction":
    item = st.selectbox(
        "Crop",
        options=metadata["items"]
    )

# Training statistics retrieved from the API
training_stats = metadata["training_stats"]

temp_stats = training_stats["avg_temp"]
rain_stats = training_stats["average_rain_fall_mm_per_year"]
pesticide_stats = training_stats["pesticides_tonnes"]


# Agricultural and climatic conditions
st.subheader("Agricultural and climatic conditions")

avg_temp = st.slider(
    "Average temperature (°C)",
    min_value=-20.0,
    max_value=50.0,
    value=float(temp_stats["median"]),
    step=0.01
)

rainfall = st.slider(
    "Annual rainfall (mm/year)",
    min_value=0,
    max_value=4000,
    value=int(rain_stats["median"]),
    step=1
)

pesticides = st.number_input(
    "Pesticide use (tonnes)",
    min_value=0.0,
    max_value=500000.0,
    value=float(pesticide_stats["median"]),
    step=1.0,
    format="%.2f"
)

# Check whether inputs are within the training range
def check_training_range(label, value, stats, unit):
    if not stats["min"] <= value <= stats["max"]:
        st.warning(
            f"{label} is outside the training range "
            f"({stats['min']:,.2f} – {stats['max']:,.2f} {unit}). "
            "Prediction reliability may be reduced."
        )


check_training_range(
    "Average temperature", avg_temp, temp_stats, "°C"
)

check_training_range(
    "Annual rainfall", rainfall, rain_stats, "mm/year"
)

check_training_range(
    "Pesticide use", pesticides, pesticide_stats, "tonnes"
)

# Prepare API input
payload = {
    "Area": area,
    "avg_temp": avg_temp,
    "average_rain_fall_mm_per_year": rainfall,
    "pesticides_tonnes": pesticides
}

if mode == "Prediction":
    payload["Item"] = item

# Submit button
if st.button("Predict yield" if mode == "Prediction" else "Recommend crops"):

    endpoint = "/predict" if mode == "Prediction" else "/recommend"

    try:
        with st.spinner("Processing request..."):
            response = requests.post(
                f"{API_URL}{endpoint}",
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()

        st.divider()

        if mode == "Prediction":

            st.header("Prediction results")
            st.caption(f"{item} · {area}")

            st.metric(
                label="Predicted yield",
                value=f"{result['Yield_tons_per_hectare']:.2f} t/ha"
            )

        else:

            st.header("Recommendation results")
            st.caption(area)

            recommendations = pd.DataFrame(result["recommendations"])

            # Sort crops by predicted yield
            recommendations = recommendations.sort_values(
                "Yield_tons_per_hectare",
                ascending=False
            ).reset_index(drop=True)

            # Best crop
            best_crop = recommendations.iloc[0]

            st.metric(
                label="Most productive crop",
                value=best_crop["Item"]
            )

            st.metric(
                label="Predicted yield",
                value=f"{best_crop['Yield_tons_per_hectare']:.2f} t/ha"
            )

            # Bar chart
            st.subheader("Predicted yield by crop")

            st.bar_chart(
                recommendations,
                x="Item",
                y="Yield_tons_per_hectare",
                horizontal=True,
                sort=False,
                color="#4CAF50"
            )

            # Detailed results
            st.subheader("Detailed ranking")

            st.dataframe(
                recommendations.rename(columns={
                    "Item": "Crop",
                    "Yield_tons_per_hectare": "Predicted yield (t/ha)"
                }).round(2),
                hide_index=True
            )

    except requests.RequestException as e:
        st.error(f"API request failed: {e}")
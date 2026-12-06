
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Dataset location
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "gabbygab1233/Crop-Recommender/main/"
    "Crop_recommendation.csv"
)

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

# Page settings
st.set_page_config(
    page_title="IntelliCrop",
    page_icon="🌱",
    layout="wide"
)

# Styling
st.markdown("""
<style>
.stApp {
    background-color: #f5faf5;
}
h1, h2, h3 {
    color: #176b38;
}
.stButton > button {
    background-color: #238447;
    color: white;
    border-radius: 10px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    data = pd.read_csv(DATA_URL)

    X = data[FEATURES]
    y = data["label"]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    return model


# Header
st.title("🌱 IntelliCrop")
st.subheader("AI-Based Crop Recommendation System")

st.write(
    "Find suitable crops for your agricultural land "
    "using soil and weather information."
)

st.divider()

# Farmer information
st.header("🌾 Enter Your Farm Details")

with st.form("crop_details"):

    st.subheader("Soil Information")

    c1, c2 = st.columns(2)

    with c1:
        n = st.number_input(
            "Nitrogen (N)",
            0.0, 140.0, 50.0
        )

        p = st.number_input(
            "Phosphorus (P)",
            0.0, 145.0, 40.0
        )

        k = st.number_input(
            "Potassium (K)",
            0.0, 205.0, 40.0
        )

    with c2:
        ph = st.number_input(
            "Soil pH",
            0.0, 14.0, 6.5,
            step=0.1
        )

    st.divider()

    st.subheader("Weather Information")

    c3, c4 = st.columns(2)

    with c3:
        temperature = st.number_input(
            "Temperature (°C)",
            0.0, 50.0, 25.0
        )

        humidity = st.number_input(
            "Humidity (%)",
            0.0, 100.0, 70.0
        )

    with c4:
        rainfall = st.number_input(
            "Rainfall (mm)",
            0.0, 300.0, 100.0
        )

    submit = st.form_submit_button(
        "🌱 Recommend Suitable Crops"
    )

# Recommendation
if submit:

    try:
        model = get_model()

        farmer_data = pd.DataFrame(
            [[n, p, k, temperature,
              humidity, ph, rainfall]],
            columns=FEATURES
        )

        scores = model.predict_proba(farmer_data)[0]

        ranking = scores.argsort()[::-1][:3]
        crops = model.classes_[ranking]

        st.divider()
        st.header("🌾 Your Crop Recommendations")

        st.success(
            f"Top recommended crop: {crops[0].title()}"
        )

        st.write("Other matching crop suggestions:")

        for i, index in enumerate(ranking):
            crop = crops[i]
            score = float(scores[index])

            st.write(f"**{i+1}. {crop.title()}**")
            st.progress(score)
            st.caption(
                f"Model ranking score: {score*100:.1f}%"
            )

        st.info(
            "These are model-based recommendations "
            "from the training dataset. They are not "
            "guarantees of crop yield or profitability. "
            "Check local season, water availability, "
            "soil-test results and agricultural advice "
            "before making planting decisions."
        )

    except Exception as e:
        st.error(
            "Unable to generate recommendations. "
            "Please check your internet connection "
            "and try again."
        )

st.divider()

st.caption(
    "IntelliCrop | Smart Farming Through AI"
)

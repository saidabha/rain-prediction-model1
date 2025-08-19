import streamlit as st
from deep_translator import GoogleTranslator
import joblib
import numpy as np

# 🌦️ Weather GIFs
rainy_gif = "https://i.gifer.com/Xm74.gif"
sunny_gif = "https://i.gifer.com/srG.gif"
cloudy_gif = "https://i.gifer.com/RS5Y.gif"
error_gif = "https://i.gifer.com/DKke.gif"

# 🎨 Background setup
def set_background_gif(gif_url):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("{gif_url}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }}
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background-color: rgba(0, 0, 0, 0.4);  /* Overlay for contrast */
            z-index: -1;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Set default background 🌤️
set_background_gif(cloudy_gif)

# 🔮 Load model
model = joblib.load("rain_predictor_all_features.pkl")

# 🌍 Translation
def translate_text(text, target_language):
    try:
        return GoogleTranslator(source='auto', target=target_language).translate(text)
    except Exception as e:
        return f"Translation Error: {e}"

# 🌧️ Prediction
def predict_rain(Humidity, Pressure, Rainfall, TrackTemp,
                 WindDirection, WindSpeed, precipitation, temperature, language):

    input_features = np.array([[Humidity, Pressure, Rainfall, TrackTemp,
                                WindDirection, WindSpeed, precipitation, temperature]])
    try:
        proba = model.predict_proba(input_features)[0][1]
        rain_percentage = round(proba * 100, 2)

        result_text = f"🌧️ Probability of rain: {rain_percentage}%"
        translated_result = translate_text(result_text, language)

        # Pick background
        if rain_percentage >= 85:
            bg = rainy_gif
        elif rain_percentage <= 60:
            bg = sunny_gif
        else:
            bg = cloudy_gif

        return translated_result, bg
    except Exception as e:
        return f"Error: {e}", error_gif

# 🏎️ Streamlit App UI
st.title("🌧️ Rain Prediction Platform")

# 🌍 Language selection
language_code_map = {
    "English": "en",
    "Français": "fr",
    "Español": "es",
    "Deutsch": "de"
}
language_selection = st.radio("🌍 Choose Language", list(language_code_map.keys()), index=0)
language = language_code_map[language_selection]

# 📝 Input form
col1, col2 = st.columns(2)

with col1:
    humidity = st.number_input("💧 Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
    pressure = st.number_input("📊 Pressure (hPa)", min_value=800.0, max_value=1100.0, value=1013.0)
    rainfall = st.number_input("☔ Rainfall (mm)", min_value=0.0, value=0.0)
    track_temp = st.number_input("🔥 Track Temperature (°C)", value=30.0)

with col2:
    wind_dir = st.number_input("🧭 Wind Direction (°)", min_value=0.0, max_value=360.0, value=180.0)
    wind_speed = st.number_input("💨 Wind Speed (km/h)", min_value=0.0, value=10.0)
    precipitation = st.number_input("🌧️ Precipitation (mm)", value=0.0)
    temperature = st.number_input("🌡️ General Temperature (°C)", value=22.0)

# 🔍 Predict button
if st.button("🔍 Predict"):
    result, selected_gif = predict_rain(
        humidity, pressure, rainfall, track_temp,
        wind_dir, wind_speed, precipitation, temperature, language
    )

    # Update background
    set_background_gif(selected_gif)

    # Show result
    st.subheader("📢 Result")
    st.write(result)

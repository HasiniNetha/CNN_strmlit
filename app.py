import streamlit as st
from PIL import Image

from utils.predict import predict_weather

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AI Weather Vision",
    page_icon="🌦️",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main-header {
    background: linear-gradient(
        135deg,
        #2563EB,
        #06B6D4
    );
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
}

.main-header h1{
    margin:0;
    font-size: 42px;
}

.main-header p{
    margin-top:10px;
    font-size:18px;
}

.prediction-box{
    padding:15px;
    border-radius:15px;
    background-color:#f8fafc;
}

.stButton > button{
    width:100%;
    height:55px;
    font-size:18px;
    font-weight:bold;
    border-radius:12px;
}

</style>
""",
unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.markdown("""
<div class="main-header">
<h1>🌦️ AI Weather Vision</h1>
<p>
Upload a weather image and let our CNN model
identify the weather condition.
</p>
</div>
""",
unsafe_allow_html=True)

# =====================================
# FILE UPLOADER
# =====================================

uploaded_file = st.file_uploader(
    "📤 Upload Weather Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    try:

        img = Image.open(uploaded_file)

        col1, col2 = st.columns([1.2,1])

        with col1:

            st.image(
                img,
                caption="Uploaded Image",
                width=500
            )

        with open(
            "temp_image.jpg",
            "wb"
        ) as f:

            f.write(
                uploaded_file.getbuffer()
            )

        with col2:

            st.subheader(
                "🔍 Weather Analysis"
            )

            st.write(
                "Click Predict to classify the image."
            )

            predict_btn = st.button(
                "🚀 Predict Weather"
            )

        if predict_btn:

            with st.spinner(
                "Analyzing Image..."
            ):

                label, confidence = predict_weather(
                    "temp_image.jpg"
                )

            icons = {

                "Cloudy":"☁️",
                "Rainy":"🌧️",
                "Shine":"☀️",
                "Sunrise":"🌅"
            }

            descriptions = {

                "Cloudy":
                "Sky covered with clouds.",

                "Rainy":
                "Rainfall conditions detected.",

                "Shine":
                "Bright sunny weather.",

                "Sunrise":
                "Sunrise scene detected."
            }

            st.divider()

            st.subheader(
                "📊 Prediction Result"
            )

            st.success(
                f"{icons.get(label,'🌦️')} {label}"
            )

            st.metric(
                "Confidence",
                f"{confidence*100:.2f}%"
            )

            st.progress(
                float(confidence)
            )

            st.info(
                descriptions.get(
                    label,
                    "Weather condition identified."
                )
            )

            if confidence > 0.90:

                st.success(
                    "Very High Confidence Prediction"
                )

            elif confidence > 0.70:

                st.warning(
                    "Moderate Confidence Prediction"
                )

            else:

                st.error(
                    "Low Confidence Prediction"
                )

    except Exception as e:

        st.error(
            f"Error processing image: {e}"
        )

else:

    st.info(
        "Upload an image to start."
    )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.caption(
    "Powered by MobileNetV2 Transfer Learning"
)
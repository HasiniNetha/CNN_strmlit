import streamlit as st
from PIL import Image

from utils.predict import predict_weather

# ===================================
# PAGE CONFIG
# ===================================

st.set_page_config(
    page_title="AI Weather Vision",
    page_icon="🌦️",
    layout="wide"
)

# ===================================
# CUSTOM CSS
# ===================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.hero {
    background: linear-gradient(
        135deg,
        #3B82F6,
        #06B6D4
    );
    padding: 2rem;
    border-radius: 20px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
}

.hero h1{
    font-size: 3rem;
    margin-bottom: 0px;
}

.hero p{
    font-size: 1.1rem;
}

.result-card{
    background: black;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}

.stButton > button{
    width: 100%;
    background: linear-gradient(
        90deg,
        #2563EB,
        #06B6D4
    );
    color: white;
    border-radius: 12px;
    height: 55px;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover{
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ===================================
# HEADER
# ===================================

st.markdown("""
<div class="hero">
    <h1>🌦️ AI Weather Vision</h1>
    <p>
        Upload an image and let our CNN model
        identify the weather condition.
    </p>
</div>
""", unsafe_allow_html=True)

# ===================================
# FILE UPLOAD
# ===================================

uploaded_file = st.file_uploader(
    "📤 Upload Weather Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with open(
        "temp_image.jpg",
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    with col2:

        st.markdown("""
        <div class="result-card">
        <h3>🔍 Weather Analysis</h3>
        <p>
        Click Predict to analyze the image.
        </p>
        </div>
        """,
        unsafe_allow_html=True)

        predict_btn = st.button(
            "🚀 Predict Weather"
        )

    if predict_btn:

        label, confidence = predict_weather(
            "temp_image.jpg"
        )

        icons = {

            "Cloudy": "☁️",
            "Rainy": "🌧️",
            "Shine": "☀️",
            "Sunrise": "🌅"
        }

        descriptions = {

            "Cloudy":
            "Sky appears covered with clouds.",

            "Rainy":
            "Rainfall conditions detected.",

            "Shine":
            "Bright and sunny weather detected.",

            "Sunrise":
            "Beautiful sunrise scene detected."
        }

        st.divider()

        st.markdown("""
        <div class="result-card">
        """,
        unsafe_allow_html=True)

        st.subheader("📊 Prediction Result")

        st.markdown(
            f"""
            ## {icons.get(label,'🌦️')} {label}
            """
        )

        st.metric(
            "Confidence Score",
            f"{confidence*100:.2f}%"
        )

        st.progress(
            float(confidence)
        )

        st.info(
            descriptions.get(label)
        )

        st.markdown("""
        </div>
        """,
        unsafe_allow_html=True)

        if confidence > 0.85:

            st.success(
                "High confidence prediction."
            )

        elif confidence > 0.60:

            st.warning(
                "Moderate confidence prediction."
            )

        else:

            st.error(
                "Low confidence prediction."
            )

else:

    st.info(
        "Upload an image to begin."
    )

# ===================================
# FOOTER
# ===================================

st.markdown("---")

st.caption(
    "Powered by CNN + MobileNetV2 Transfer Learning"
)
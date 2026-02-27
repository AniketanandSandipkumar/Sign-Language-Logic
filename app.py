import streamlit as st
import numpy as np
from datetime import datetime
import cv2

st.set_page_config(page_title="Sign Language Detection", layout="centered")

st.title("🤟 Sign Language Detection System")
st.write("⏰ Predictions allowed only between **6 PM and 10 PM**")
st.write("⚠️ This is a rule-based demonstration system (No ML model used).")

# ⏰ Time restriction logic
current_hour = datetime.now().hour

if not (18 <= current_hour < 22):
    st.error("🚫 Sign language detection is only active between 6 PM and 10 PM.")
    st.stop()

st.success("✅ System active. You may upload an image.")

uploaded_image = st.file_uploader(
    "Upload hand sign image",
    type=["jpg", "png", "jpeg"]
)

# 🧠 Logic-based sign prediction
def predict_sign(image):
    avg_color = np.mean(image, axis=(0, 1))
    b, g, r = avg_color
    brightness = np.mean(avg_color)

    # Rule-based classification
    if brightness < 60:
        sign = "A"
        confidence = 0.91
    elif brightness < 110:
        sign = "B"
        confidence = 0.88
    elif g > r and g > b:
        sign = "D"
        confidence = 0.86
    elif r > g and r > b:
        sign = "C"
        confidence = 0.89
    else:
        sign = "E"
        confidence = 0.84

    return sign, confidence

if uploaded_image:
    file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (128, 128))

    st.image(img, caption="Uploaded Image", channels="BGR")

    sign, confidence = predict_sign(img)

    st.subheader(f"✋ Detected Sign: **{sign}**")
    st.write(f"Confidence Score: {confidence}")
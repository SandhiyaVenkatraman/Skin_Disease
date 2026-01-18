import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("skin_cnn_model.h5")

class_names = ['acne','eczema','melanoma','psoriasis','rosacea','vitiligo']

st.title("🩺 Skin Disease Prediction using CNN")
st.write("Upload a skin image to predict the disease")

uploaded_file = st.file_uploader("Choose an image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    image = image.resize((128,128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success(f"🧾 Prediction: {predicted_class}")
    st.info(f"📊 Confidence: {confidence:.2f}%")

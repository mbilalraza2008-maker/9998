from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Fruit & Vegetable Classifier", page_icon="🍎")
st.title("🍎 Fruit & Vegetable Classification")
st.write("Upload an image to classify it using the trained deep-learning model.")

MODEL_FILE = Path("model.keras")
LABEL_FILE = Path("labels.txt")
IMAGE_SIZE = (224, 224)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_FILE)

if not MODEL_FILE.exists():
    st.error("Trained model not found. Run `python train.py` first to create model.keras.")
    st.stop()

model = load_model()
labels = [x.strip() for x in LABEL_FILE.read_text(encoding="utf-8").splitlines() if x.strip()] if LABEL_FILE.exists() else []

uploaded = st.file_uploader("Upload a fruit or vegetable photo", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    if st.button("Predict", type="primary"):
        resized = image.resize(IMAGE_SIZE)
        batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
        scores = model.predict(batch, verbose=0)[0]
        index = int(np.argmax(scores))
        label = labels[index] if index < len(labels) else f"Class {index}"
        st.success(f"Prediction: **{label}**")
        st.metric("Model confidence", f"{float(scores[index]) * 100:.2f}%")
        st.subheader("Class scores")
        if len(labels) == len(scores):
            st.bar_chart({labels[i]: float(scores[i]) for i in range(len(scores))})
        else:
            st.write(scores.tolist())
        st.caption("Confidence is the model's softmax score and may not be calibrated.")
else:
    st.info("Choose an image to start.")

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "malaria_cnn.keras"
IMG_SIZE = (64, 64)  # must match training
THRESHOLD = 0.5

st.set_page_config(page_title="Malaria Cell Classifier", page_icon="🔬", layout="wide")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title("🔬 Malaria Cell Classifier")
st.caption("Research prototype. Not a diagnostic tool.")
st.info(
    "Trained and tested on the NIH Malaria Cell Images dataset (test accuracy 95.0%, "
    "sensitivity 91.4%, specificity 98.6%). Confirm any result with microscopy or a clinician."
)

uploaded = st.file_uploader(
    "Upload a single red blood cell image (PNG or JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded is None:
    st.write("Upload an image to begin.")
else:
    image = Image.open(uploaded).convert("RGB")
    x = np.array(image.resize(IMG_SIZE), dtype=np.float32)[None, ...]
    prob = float(model.predict(x, verbose=0)[0][0])  # probability of Parasitized

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded cell")
    with col2:
        if prob >= THRESHOLD:
            st.error("Parasitized (possible infection). Confirm with microscopy or a clinician.")
        else:
            st.success(
                "Uninfected (no infection detected). A negative result does not rule out "
                "infection; the model missed about 1 in 12 infected cells in testing."
            )
        st.metric("Probability of parasitized cell", f"{prob * 100:.1f}%")
        st.progress(prob)

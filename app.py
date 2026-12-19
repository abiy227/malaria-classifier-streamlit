import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "malaria_cnn.keras"
IMG_SIZE = (64, 64)  # must match training
THRESHOLD = 0.5

st.set_page_config(page_title="Malaria Cell Classifier", page_icon="🔬", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {
        background: linear-gradient(120deg, #1e3a8a, #2563eb);
        color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;
    }
    .hero h1 {color: white; margin: 0; font-size: 2.2rem;}
    .hero p {color: #dbeafe; margin: 0.5rem 0 0 0; font-size: 1.1rem;}
    .result-card {
        border-radius: 16px; padding: 1.8rem; color: white; text-align: center;
    }
    .result-card .label {font-size: 1.1rem; opacity: 0.95;}
    .result-card .value {font-size: 3.8rem; font-weight: 800; line-height: 1.1;}
    .result-card .verdict {font-size: 1.3rem; font-weight: 700; margin-top: 0.5rem;}
    .result-card .note {font-size: 1rem; margin-top: 0.6rem; opacity: 0.95;}
    .pos {background: linear-gradient(135deg, #b91c1c, #ef4444);}
    .neg {background: linear-gradient(135deg, #15803d, #22c55e);}
    .panel-note {color: #475569; font-size: 1rem; margin-top: 0.5rem;}
    .footer {
        color: #475569; font-size: 1rem; margin-top: 2.5rem;
        border-top: 2px solid #e2e8f0; padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.markdown(
    """
    <div class="hero">
        <h1>🔬 Malaria Cell Classifier</h1>
        <p>Upload one red blood cell microscope image to estimate whether it is parasitized.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Trained and tested on the NIH Malaria Cell Images dataset (test accuracy 95.0%, "
    "sensitivity 91.4%, specificity 98.6%). Research prototype, not a diagnostic tool."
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
    is_pos = prob >= THRESHOLD

    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.image(image, caption="Uploaded cell", width=340)

    with col2:
        css_class = "pos" if is_pos else "neg"
        verdict = "Parasitized (possible infection)" if is_pos else "Uninfected (no infection detected)"
        note = (
            "Confirm with microscopy or a clinician."
            if is_pos
            else "A negative result does not rule out infection. About 1 in 12 infected cells was missed in testing."
        )
        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <div class="label">Probability of parasitized cell</div>
                <div class="value">{prob * 100:.1f}%</div>
                <div class="verdict">{verdict}</div>
                <div class="note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="panel-note">Cells at 50% or above are flagged as parasitized.</div>',
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="footer">
    <b>Research prototype.</b> Results must be confirmed by microscopy or a clinician and must not
    be used for clinical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

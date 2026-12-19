import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

MODEL_PATH = "malaria_cnn.keras"
IMG_SIZE = (64, 64)  # must match training
THRESHOLD = 0.5

model = tf.keras.models.load_model(MODEL_PATH)

def predict(image):
    if image is None:
        return "### Upload a cell image to begin", ""

    img = image.convert("RGB").resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)[None, ...]
    prob = float(model.predict(x, verbose=0)[0][0])

    if prob >= THRESHOLD:
        verdict = "### Parasitized (possible infection)"
        advice = ("The model flags this cell as likely infected. "
                  "Confirm with microscopy or a clinician before any decision.")
    else:
        verdict = "### Uninfected (no infection detected)"
        advice = ("The model does not flag this cell. A negative result does not rule out "
                  "infection; the model missed about 1 in 12 infected cells in testing.")

    summary = f"**Estimated probability of parasitized cell:** {prob * 100:.1f}%"
    return verdict + "\n\n" + summary, advice

DISCLAIMER = (
    "**Research prototype.** Trained and tested on the NIH Malaria Cell Images dataset "
    "(test accuracy 95.0%, sensitivity 91.4%, specificity 98.6%). It is not a diagnostic tool "
    "and must not be used for clinical decisions."
)

with gr.Blocks(theme=gr.themes.Soft(), title="Malaria Cell Classifier") as demo:
    gr.Markdown("# 🔬 Malaria Cell Classifier")
    gr.Markdown("Upload a microscope image of a single red blood cell to estimate whether it is parasitized.")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Cell image (PNG or JPG)", height=320)
            btn = gr.Button("Classify cell", variant="primary", size="lg")
        with gr.Column():
            result = gr.Markdown("### Upload a cell image to begin")
            note = gr.Markdown()
    btn.click(predict, inputs=image_in, outputs=[result, note])

if __name__ == "__main__":
    demo.launch()

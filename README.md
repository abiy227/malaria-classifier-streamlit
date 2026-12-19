# Malaria Cell Classifier (Streamlit)

A Streamlit web app that classifies a single red blood cell microscope image as **Parasitized** (infected) or **Uninfected**, using a small convolutional neural network (CNN).

**Research prototype. Not a diagnostic tool.** Results must be confirmed by microscopy or a clinician and must not be used for clinical decisions.

## Dataset

NIH Malaria Cell Images dataset (Kaggle: `iarunava/cell-images-for-detecting-malaria`), 27,558 labeled cell images in two classes: Parasitized and Uninfected. The data was split 80% training, 10% validation, and 10% test.

## Model

- Input: each image is converted to RGB and resized to 64 × 64 pixels.
- Architecture: three convolutional blocks (32, 64, and 128 filters) with max pooling, global average pooling, dropout (0.3), and a sigmoid output.
- Augmentation during training: random horizontal and vertical flips and small rotations.
- Training: Adam optimizer (learning rate 0.001), binary cross-entropy loss, up to 15 epochs with early stopping on validation AUC.
- Trained in Google Colab with a GPU.

## Results (held-out test set, 2,790 images)

| Metric | Value |
|---|---|
| Accuracy | 95.0% |
| Sensitivity (parasitized detected) | 91.4% |
| Specificity (uninfected cleared) | 98.6% |
| ROC-AUC | 0.990 |

Confusion matrix: 1,378 uninfected correctly cleared, 20 uninfected wrongly flagged, 120 parasitized missed, 1,272 parasitized correctly detected.

## Limitations

- **Patient leakage:** The dataset has no patient IDs, so cells from the same patient may appear in both training and test sets. This can inflate the reported results, especially ROC-AUC.
- **Missed infections:** About 1 in 12 infected cells was missed in testing. A negative result does not rule out infection.
- **Single source:** The model was tested only on this dataset. Performance on images from other microscopes, stains, or labs is unknown.
- **Image quality:** The app assumes a single, centered red blood cell image. Multi-cell images or collages will give meaningless results.

## Files

- `app.py`: Streamlit web interface
- `malaria_cnn.keras`: trained model
- `requirements.txt`: Python dependencies

## Running locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

This project is for education and research. It is not approved for medical use.

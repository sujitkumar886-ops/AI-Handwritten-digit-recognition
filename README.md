# DigitAI: Handwritten Digit Recognition Dashboard

DigitAI is a deep learning web app that recognizes handwritten digits (0-9). A Convolutional Neural Network (CNN) trained on the MNIST dataset powers the predictions, and a Streamlit dashboard lets you draw a digit, upload an image, and explore the model's performance.

## Results

Evaluated on the 10,000 MNIST test images:

| Metric | Score |
|---|---|
| Accuracy | **99.17%** |
| Precision (macro) | 99.17% |
| Recall (macro) | 99.16% |
| F1 score (macro) | 99.16% |
| Test loss | 0.0239 |

## Features

- **Digit Recognition Studio:** draw a digit on a canvas and get an instant prediction with a confidence score and a probability distribution.
- **Image Prediction:** upload a PNG or JPG of a handwritten digit and predict it.
- **Smart preprocessing:** crops the digit, scales it to fit a 20×20 box, and centers it by center of mass on a 28×28 canvas, the same way MNIST digits are prepared.
- **Prediction history:** every prediction in the session is logged and can be downloaded as CSV.
- **User feedback:** mark each prediction as correct or incorrect to see a user-rated accuracy.
- **Analytics:** digit frequency, average confidence and feedback summary.
- **Model Information:** real layer-by-layer architecture, tensor shapes, parameter counts, training curves, confusion matrix and sample predictions.

## Model Architecture

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 1 | Conv2D (32 filters, 3×3, ReLU) | (26, 26, 32) | 320 |
| 2 | MaxPooling2D (2×2) | (13, 13, 32) | 0 |
| 3 | Conv2D (64 filters, 3×3, ReLU) | (11, 11, 64) | 18,496 |
| 4 | MaxPooling2D (2×2) | (5, 5, 64) | 0 |
| 5 | Flatten | (1600) | 0 |
| 6 | Dropout (0.5) | (1600) | 0 |
| 7 | Dense (128, ReLU) | (128) | 204,928 |
| 8 | Dense (10, Softmax) | (10) | 1,290 |

Total trainable parameters: **225,034**. The model was trained for 10 epochs with the Adam optimizer, batch size 128, and a 10% validation split (random seed 42).

## Training Results

| Accuracy | Loss |
|---|---|
| ![Training accuracy](accuracy_curve.png) | ![Training loss](loss_curve.png) |

**Confusion matrix**

![Confusion matrix](confusion_matrix.png)

**Sample predictions (first 10 test images)**

![Sample predictions](sample_predictions.png)

**Wrong predictions (where the model failed)**

![Wrong predictions](wrong_predictions.png)

## Tech Stack

Python, TensorFlow / Keras, Streamlit, streamlit-drawable-canvas, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Pillow.

## Project Structure

```
.
├── dashboard.py            # Streamlit app
├── digit_recognition.py    # Model training and evaluation script
├── mnist_cnn_model.keras   # Trained model
├── model_metrics.json      # Saved test metrics (used by the dashboard)
├── accuracy_curve.png
├── loss_curve.png
├── confusion_matrix.png
├── sample_predictions.png
├── wrong_predictions.png
├── requirements.txt
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS / Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model.** A trained model is already included. To train again and regenerate the metrics and charts:
   ```bash
   python digit_recognition.py
   ```

5. **Run the dashboard**
   ```bash
   streamlit run dashboard.py
   ```
   Then open http://localhost:8501 in your browser.

## Limitations

- The 99.17% accuracy is measured on the MNIST test set. Hand-drawn or photographed digits can look different from MNIST, so real-world accuracy may be lower.
- The model expects one clear digit per image. Multiple digits, very thin strokes or cluttered backgrounds reduce accuracy.
- The "user-rated accuracy" in the dashboard comes from your own feedback in a single session. It is not a benchmark.

## Future Improvements

- Data augmentation (small rotations, shifts, zoom) for better accuracy on hand-drawn digits.
- Top-3 predictions per input.
- Feature-map visualization of the convolutional layers.
- Deployment on Streamlit Community Cloud.

## Author

**Sujit Kumar**

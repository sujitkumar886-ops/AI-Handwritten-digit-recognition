import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from datetime import datetime
import os
import json

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="DigitAI | Intelligence Dashboard",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM DESIGN =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: rgba(11,16,32,0.9);
}

[data-testid="stSidebar"] {
    background: #11182b;
    border-right: 1px solid #25304a;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #aab7cf;
}

.hero {
    background: linear-gradient(120deg, #202b52, #422477, #24205a);
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #51428b;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #d5d4f5;
    font-size: 15px;
}

.metric {
    background: #151e32;
    border: 1px solid #283653;
    border-radius: 14px;
    padding: 22px;
    min-height: 125px;
}

.metric-title {
    color: #9baac5;
    font-size: 13px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.panel {
    background: #151e32;
    border: 1px solid #283653;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 18px;
}

.result {
    background: linear-gradient(135deg, #202b52, #39266d);
    border: 1px solid #6651ad;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

.result-number {
    font-size: 85px;
    font-weight: 800;
    color: #c4b5fd;
}

.small-muted {
    color: #9baac5;
    font-size: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #7357e8, #9b59e9);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover {
    border: 1px solid #c4b5fd;
    color: white;
}

[data-testid="stMetric"] {
    background: #151e32;
    padding: 15px;
    border: 1px solid #283653;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #c4b5fd;
}

hr {
    border-color: #283653;
}


/* ===== Sidebar navigation (new) ===== */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100% !important;
    display: flex !important;
    align-items: center;
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    padding: 12px 16px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: all 0.2s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(79,124,255,0.16) !important;
    border-color: rgba(120,160,255,0.5) !important;
    transform: translateX(3px);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, #2563eb, #6554d9) !important;
    border-color: transparent !important;
    box-shadow: 0 6px 18px rgba(37,99,235,0.4);
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #d6e0fa !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* MAIN MENU label */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    font-size: 11px !important;
    letter-spacing: 1.5px;
    font-weight: 700 !important;
    color: #8fa3d1 !important;
    margin-bottom: 6px;
}

/* INTELLIGENCE PLATFORM caption */
.stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #9db4ff !important;
    font-size: 11px !important;
    letter-spacing: 2px;
    font-weight: 600;
}

/* Brand block */
.brand { display: flex; align-items: center; gap: 12px; }
.brand-logo {
    width: 42px; height: 42px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #4f7cff, #8b5cf6);
    font-size: 20px;
    box-shadow: 0 4px 14px rgba(79,124,255,0.45);
}
.brand-name { font-size: 24px; font-weight: 800; color: #ffffff; }

/* ===== FULL APPLICATION PROFESSIONAL THEME ===== */
:root {
    color-scheme: dark;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: radial-gradient(circle at 85% 5%, #172554 0%, #0b1224 34%, #080d19 78%) !important;
    color: #e8eefc !important;
}

[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #101b35 0%, #0b1428 55%, #101a32 100%) !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #263b63 !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}

/* Text and headings */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp label, .stApp li {
    color: #e8eefc;
}
.stApp [data-testid="stCaptionContainer"] p,
.stApp small {
    color: #9aaccb !important;
}

/* Cards */
.metric, .panel, [data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(24, 39, 69, 0.96), rgba(15, 27, 50, 0.98)) !important;
    border: 1px solid #2c426b !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
}
.metric, .panel {
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.metric:hover, .panel:hover {
    transform: translateY(-2px);
    border-color: #5478bd !important;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.25);
}

.hero {
    background: linear-gradient(115deg, #172d59 0%, #273d78 48%, #49317f 100%) !important;
    border: 1px solid #526eaa !important;
    box-shadow: 0 16px 40px rgba(16, 30, 65, 0.38);
}

.result {
    background: linear-gradient(145deg, #172e5b, #34245f 80%) !important;
    border: 1px solid #7563c7 !important;
    box-shadow: 0 12px 30px rgba(54, 42, 110, 0.25);
}

/* Sidebar status alert */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #123c38 !important;
    border: 1px solid #23796b !important;
    color: #baf7e8 !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] svg {
    color: #baf7e8 !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(100deg, #2563eb, #6554d9) !important;
    color: #ffffff !important;
    border: 1px solid #6287ed !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
    box-shadow: 0 5px 16px rgba(37, 99, 235, 0.2);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(100deg, #3478ff, #8068ed) !important;
    border-color: #a5bfff !important;
    color: #ffffff !important;
}

/* Dataframes and tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111d34 !important;
    border: 1px solid #2c426b !important;
    border-radius: 12px !important;
    overflow: hidden;
}
[data-testid="stDataFrame"] * {
    color: #e8eefc !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: rgba(20, 36, 65, 0.82) !important;
    border: 1px dashed #5274b4 !important;
    border-radius: 14px !important;
}
[data-testid="stFileUploader"] section * {
    color: #dce7ff !important;
}

/* Inputs, select boxes and expanders */
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="select"] > div {
    background: #111d34 !important;
    color: #edf3ff !important;
    border-color: #344d78 !important;
}
[data-testid="stExpander"] {
    background: #14213a !important;
    border: 1px solid #2c426b !important;
    border-radius: 12px !important;
}

/* Low-confidence message: match the blue-purple dashboard theme */
.low-confidence-alert {
    background: linear-gradient(105deg, #173d78 0%, #244c91 55%, #44317f 100%) !important;
    color: #f3f7ff !important;
    border: 1px solid #5b83d5 !important;
    border-left: 5px solid #8db7ff !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    margin: 10px 0 16px 0 !important;
    box-shadow: 0 8px 22px rgba(25, 70, 145, 0.24);
    font-weight: 600;
}
.low-confidence-alert p {
    color: #f3f7ff !important;
    margin: 0 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid #344d78 !important;
}

/* Chart area and separators */
[data-testid="stImage"] img {
    border-radius: 12px;
}
hr {
    border-color: #2c426b !important;
}

/* Top toolbar */
[data-testid="stToolbar"] {
    background: transparent !important;
}

/* Premium CNN model status card in sidebar */
.model-status-card {
    background: linear-gradient(135deg, #123c46 0%, #145b66 48%, #173d70 100%);
    border: 1px solid #2b9aab;
    border-radius: 14px;
    padding: 15px 14px;
    margin: 8px 0 14px 0;
    box-shadow: 0 8px 22px rgba(0, 150, 170, 0.16);
}
.model-status-top {
    display: flex;
    align-items: center;
    gap: 9px;
    color: #eaffff;
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 7px;
}
.model-status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #4ade80;
    box-shadow: 0 0 10px rgba(74, 222, 128, 0.8);
    display: inline-block;
}
.model-status-sub {
    color: #c4f1f4;
    font-size: 11px;
    line-height: 1.5;
}
.model-info-card {
    background: linear-gradient(145deg, rgba(25, 48, 82, 0.96), rgba(16, 31, 55, 0.98));
    border: 1px solid #345783;
    border-radius: 12px;
    padding: 13px 14px;
    margin-top: 8px;
    color: #dceaff;
    font-size: 12px;
    line-height: 1.9;
}

/* Premium Model Summary section */
.model-summary-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(118deg, #102b50 0%, #183e73 38%, #39266f 72%, #241b52 100%);
    border: 1px solid #5279c7;
    border-radius: 20px;
    padding: 25px 28px;
    margin: 12px 0 22px 0;
    box-shadow: 0 14px 35px rgba(20, 70, 150, 0.24), inset 0 1px 0 rgba(255,255,255,0.10);
}
.model-summary-hero:after {
    content: "";
    position: absolute;
    width: 230px;
    height: 230px;
    right: -65px;
    top: -115px;
    border-radius: 50%;
    background: rgba(129, 167, 255, 0.13);
    box-shadow: 0 0 0 28px rgba(129, 167, 255, 0.045), 0 0 0 58px rgba(129, 167, 255, 0.025);
}
.model-summary-hero h2 {
    color: #ffffff !important;
    font-size: 25px !important;
    font-weight: 800 !important;
    margin: 0 0 7px 0 !important;
}
.model-summary-hero p {
    color: #d4e4ff !important;
    margin: 0 !important;
    font-size: 13px;
}
.model-summary-kicker {
    color: #a9c7ff;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 9px;
}
.model-summary-panel {
    background: linear-gradient(145deg, rgba(22, 39, 70, 0.98), rgba(14, 25, 47, 0.98));
    border: 1px solid #344f7d;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.16);
    min-height: 116px;
}
.model-summary-panel .summary-label {
    color: #9bb9e9;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}
.model-summary-panel .summary-value {
    color: #f4f7ff;
    font-size: 24px;
    font-weight: 800;
    margin-top: 9px;
}
.model-summary-panel .summary-note {
    color: #9eafd0;
    font-size: 11px;
    margin-top: 4px;
}
[data-testid="stDataFrame"] {
    border: 1px solid #344f7d !important;
    border-radius: 14px !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] {
    background: linear-gradient(145deg, #142746, #101b32) !important;
    border: 1px solid #344f7d !important;
    border-radius: 13px !important;
}
/* ===== Sidebar buttons nav ===== */
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    padding: 12px 16px !important;
    min-height: 46px !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    box-shadow: none !important;
    color: #d6e0fa !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] .stButton > button div {
    text-align: left !important;
    justify-content: flex-start !important;
    margin: 0 !important;
    font-size: 15px !important;
    color: inherit !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(79,124,255,0.18) !important;
    border-color: rgba(120,160,255,0.55) !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(100deg, #2563eb, #6554d9) !important;
    border-color: transparent !important;
    box-shadow: 0 6px 18px rgba(37,99,235,0.45) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}
.menu-label {
    font-size: 11px; letter-spacing: 1.5px; font-weight: 700;
    color: #8fa3d1; margin: 4px 0 8px 2px;
}
/* ===== Alerts + uploader button dark theme ===== */
[data-testid="stAlert"],
[data-testid="stAlertContainer"],
[data-testid="stAlert"] > div {
    background: linear-gradient(105deg, #173d78 0%, #244c91 55%, #44317f 100%) !important;
    border: 1px solid #5b83d5 !important;
    border-radius: 12px !important;
    color: #f3f7ff !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] svg {
    color: #f3f7ff !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(100deg, #2563eb, #6554d9) !important;
    color: #ffffff !important;
    border: 1px solid #6287ed !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "mnist_cnn_model.keras"
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

@st.cache_data          
def load_model_metrics():
    if os.path.exists("model_metrics.json"):
        with open("model_metrics.json", "r") as f:
            return json.load(f)
    return None

model_metrics = load_model_metrics()

# ================= SESSION STATE =================

if "history" not in st.session_state:
    st.session_state.history = []

if "canvas_id" not in st.session_state:
    st.session_state.canvas_id = 0

if "page_nav" not in st.session_state:
    st.session_state.page_nav = "Overview"

if "next_prediction_id" not in st.session_state:
    st.session_state.next_prediction_id = 1

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ================= IMAGE PROCESSING =================

def preprocess_image(image):
    """
    Convert a handwritten digit into MNIST-style 28x28 input:
    - grayscale
    - normalize foreground to white on black
    - crop empty borders
    - resize digit proportionally to fit inside 20x20
    - center digit by its center of mass
    """
    image = image.convert("RGBA")

    # Composite transparent pixels onto black before grayscale conversion.
    black_bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
    image = Image.alpha_composite(black_bg, image).convert("L")

    arr = np.asarray(image, dtype=np.uint8)

    # MNIST uses white strokes on a black background.
    border = np.concatenate([
        arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]
    ])
    if float(np.median(border)) > 127:
        arr = 255 - arr

    # Remove faint noise and find the handwritten digit's bounding box.
    arr = np.where(arr > 25, arr, 0).astype(np.uint8)
    ys, xs = np.where(arr > 0)

    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No handwritten digit found. Draw or upload a clear digit.")

    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    cropped = Image.fromarray(arr[y_min:y_max, x_min:x_max], mode="L")

    # Resize proportionally so the digit fits in a 20x20 box.
    width, height = cropped.size
    scale = 20.0 / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Place on a 28x28 canvas, then center by intensity-weighted centroid.
    canvas = Image.new("L", (28, 28), 0)
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2
    canvas.paste(resized, (x_offset, y_offset))

    centered = np.asarray(canvas, dtype=np.float32)
    total = float(centered.sum())

    if total > 0:
        yy, xx = np.indices(centered.shape)
        center_x = float((xx * centered).sum() / total)
        center_y = float((yy * centered).sum() / total)

        shift_x = int(round(13.5 - center_x))
        shift_y = int(round(13.5 - center_y))

        # Shift without wrapping pixels around the opposite edge.
        shifted = np.zeros_like(centered)
        src_x0 = max(0, -shift_x)
        src_x1 = min(28, 28 - shift_x)
        src_y0 = max(0, -shift_y)
        src_y1 = min(28, 28 - shift_y)
        dst_x0 = max(0, shift_x)
        dst_x1 = min(28, 28 + shift_x)
        dst_y0 = max(0, shift_y)
        dst_y1 = min(28, 28 + shift_y)

        if src_x1 > src_x0 and src_y1 > src_y0:
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = centered[
                src_y0:src_y1, src_x0:src_x1
            ]
        centered = shifted

    normalized = centered / 255.0
    return normalized.reshape(1, 28, 28, 1).astype(np.float32)

# ================= PREDICTION =================

def predict_digit(image, source="Canvas"):

    processed = preprocess_image(image)
    predictions = model.predict(processed, verbose=0)[0]

    digit = int(np.argmax(predictions))
    confidence = float(np.max(predictions) * 100)
    prediction_id = st.session_state.next_prediction_id
    st.session_state.next_prediction_id += 1

    st.session_state.history.insert(0, {
        "ID": prediction_id,
        "Digit": digit,
        "Confidence": round(confidence, 2),
        "Source": source,
        "Feedback": "Not reviewed",
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    st.session_state.last_result = {
        "ID": prediction_id,
        "Digit": digit,
        "Confidence": confidence,
        "Probabilities": predictions.tolist(),
        "Processed": processed[0].squeeze().tolist(),
        "Source": source
    }
    return digit, confidence, predictions, processed


def save_prediction_feedback(prediction_id):
    widget_key = f"prediction_feedback_{prediction_id}"
    selected_feedback = st.session_state.get(widget_key, "Not reviewed")
    for item in st.session_state.history:
        if item["ID"] == prediction_id:
            item["Feedback"] = selected_feedback
            break


def render_prediction_result(result):
    if not result:
        return

    digit = result["Digit"]
    confidence = result["Confidence"]
    probabilities = np.asarray(result["Probabilities"], dtype=np.float32)
    prediction_id = result["ID"]

    st.markdown(f"""
    <div class="result">
        <div class="small-muted">PREDICTED DIGIT</div>
        <div class="result-number">{digit}</div>
        <h3>{confidence:.2f}% Confidence</h3>
    </div>
    """, unsafe_allow_html=True)

    if confidence < 60:
        st.markdown(
            '<div class="low-confidence-alert">'
            '⚠️ The model is not very confident. Try one clear, centered digit.'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("### Probability Distribution")
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#151e32")
    ax.set_facecolor("#151e32")
    bars = ax.bar(range(10), probabilities * 100, color="#8065e9")
    bars[digit].set_color("#c4b5fd")
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit", color="white")
    ax.set_ylabel("Probability (%)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#34415c")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Processed 28 × 28 Image")
    st.image(np.asarray(result["Processed"], dtype=np.float32), width=140, clamp=True)

    st.markdown("### Prediction Feedback")
    st.caption("Was the model's prediction correct? Your feedback is recorded in this session.")
    widget_key = f"prediction_feedback_{prediction_id}"
    existing = next(
        (item["Feedback"] for item in st.session_state.history
         if item["ID"] == prediction_id),
        "Not reviewed"
    )
    if widget_key not in st.session_state:
        st.session_state[widget_key] = existing

    st.radio(
        "Select feedback",
        ["Not reviewed", "Correct", "Incorrect"],
        key=widget_key,
        horizontal=True,
        label_visibility="collapsed",
        on_change=save_prediction_feedback,
        args=(prediction_id,)
    )

# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-logo">🔢</div>
        <div class="brand-name">DigitAI</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("INTELLIGENCE PLATFORM")

    st.markdown("---")

    st.markdown('<div class="menu-label">MAIN MENU</div>', unsafe_allow_html=True)

    NAV_ITEMS = [
        "Overview",
        "Digit Recognition",
        "Image Prediction",
        "Analytics",
        "Model Information"
    ]

    def _go_to(name):
        st.session_state.page_nav = name

    for _name in NAV_ITEMS:
        _kw = dict(
            key=f"nav_{_name}",
            type="primary" if st.session_state.page_nav == _name else "secondary",
            on_click=_go_to,
            args=(_name,),
        )
        try:
            st.button(_name, width="stretch", **_kw)
        except TypeError:
            st.button(_name, use_container_width=True, **_kw)

    page = st.session_state.page_nav
    st.markdown("---")

    st.markdown("### MODEL STATUS")

    st.markdown("""
    <div class="model-status-card">
        <div class="model-status-top">
            <span class="model-status-dot"></span>
            CNN MODEL LOADED
        </div>
        <div class="model-status-sub">
            Deep learning engine is ready<br>
            Status: Active &nbsp; • &nbsp; Framework: TensorFlow
        </div>
    </div>
    <div class="model-info-card">
        <b>DATASET</b> &nbsp; MNIST<br>
        <b>INPUT</b> &nbsp; 28 × 28 Pixels<br>
        <b>CLASSES</b> &nbsp; 0–9<br>
        <b>MODEL</b> &nbsp; CNN
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("DigitAI • Deep Learning Project")

# ================= OVERVIEW =================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>🔢 Handwritten Digit Recognition</h1>
        <p>
        An intelligent deep learning platform powered by
        Convolutional Neural Networks and the MNIST dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Dashboard Overview")

    total_predictions = len(st.session_state.history)
    average_confidence = (
        np.mean([item["Confidence"] for item in st.session_state.history])
        if total_predictions else 0
    )
    reviewed_items = [
        item for item in st.session_state.history
        if item["Feedback"] in ("Correct", "Incorrect")
    ]
    correct_count = sum(item["Feedback"] == "Correct" for item in reviewed_items)
    feedback_accuracy = (
        correct_count / len(reviewed_items) * 100 if reviewed_items else None
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Total Predictions", total_predictions)
    p2.metric("Average Confidence", f"{average_confidence:.2f}%" if total_predictions else "—")
    p3.metric("User-rated Accuracy", f"{feedback_accuracy:.1f}%" if feedback_accuracy is not None else "Not rated")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("MODEL", "CNN"),
        ("DATASET", "MNIST"),
        ("CLASSES", "10"),
        ("INPUT SIZE", "28 × 28")
    ]

    for col, (title, value) in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    left, right = st.columns([1.3, 1])

    with left:

        st.markdown("""
        <div class="panel">
            <h3>🚀 Welcome to DigitAI</h3>
            <p>
            DigitAI recognizes handwritten numerical digits
            using a trained Convolutional Neural Network.
            </p>
            <p>
            Draw a digit or upload an image and let the
            deep learning model predict the result.
            </p>
        </div>
        """, unsafe_allow_html=True)

        def go_to_recognition():
            st.session_state.page_nav = "Digit Recognition"

        st.button(
            "🚀 Start Digit Recognition →",
            on_click=go_to_recognition,
            use_container_width=True
        )

    with right:

        st.markdown("""
        <div class="panel">
            <h3>⚡ Core Capabilities</h3>
            <p>✓ Handwritten digit prediction</p>
            <p>✓ Image-based recognition</p>
            <p>✓ Confidence score analysis</p>
            <p>✓ Probability distribution</p>
            <p>✓ Prediction history</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Recent Predictions")

    if st.session_state.history:

        recent_df = pd.DataFrame(st.session_state.history[:5])
        st.dataframe(
            recent_df[["Digit", "Confidence", "Source", "Feedback", "Time"]],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No predictions yet. Start recognizing digits!")

# ================= DRAWING CANVAS =================

elif page == "Digit Recognition":

    st.title("✍️ Digit Recognition Studio")
    st.caption("Draw ONE handwritten digit (0–9), large and near the center, then click Predict.")

    left, right = st.columns([1, 1.1])

    with left:

        st.markdown("### Drawing Canvas")

        canvas = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=300,
            width=300,
            drawing_mode="freedraw",
            return_image_data=True,
            key=f"canvas_{st.session_state.canvas_id}"
        )

        b1, b2 = st.columns(2)

        with b1:
            if st.button("🧹 Clear Canvas", use_container_width=True):
                st.session_state.canvas_id += 1
                st.rerun()

        with b2:
            predict_button = st.button(
                "🔍 Predict Digit",
                type="primary",
                use_container_width=True
            )

    with right:

        st.markdown("### AI Prediction")

        if predict_button:
            if canvas.image_data is None:
                st.warning("Please draw a digit first.")
            elif not np.any(canvas.image_data[:, :, :3] > 30):
                st.warning("Please draw something on the canvas.")
            else:
                image = Image.fromarray(canvas.image_data.astype("uint8"))
                predict_digit(image, source="Canvas")

        latest = st.session_state.last_result
        if latest and latest["Source"] == "Canvas":
            render_prediction_result(latest)

        elif not (st.session_state.last_result and st.session_state.last_result["Source"] == "Canvas"):
            st.markdown("""
            <div class="panel">
                <h3>Waiting for Input</h3>
                <p>
                Your prediction will appear here after
                drawing a digit and clicking Predict.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ================= IMAGE UPLOAD =================

elif page == "Image Prediction":

    st.title("📤 Image Recognition")
    st.caption("Upload a handwritten digit image first, then click Predict.")

    st.markdown("""
    <div class="panel">
        <h3>Upload Your Digit Image</h3>
        <p>Supported formats: PNG, JPG and JPEG. For best results, upload one clear handwritten digit with a plain background.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image to predict",
        type=["png", "jpg", "jpeg"],
        key="digit_image_upload"
    )

    if uploaded_file is None:
        st.info("⬆️ Please upload an image. The Predict button will appear after a file is selected.")
    else:
        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1])

        with left:
            st.markdown("### Uploaded Image")
            st.image(image, use_container_width=True)
            st.caption(f"File: {uploaded_file.name}")

        with right:
            st.markdown("### Ready for Analysis")
            st.markdown("<div class='panel'><p>Your image has been uploaded successfully. Click the button below to send it to the trained CNN model.</p></div>", unsafe_allow_html=True)

            if st.button("🔍 Predict Uploaded Image", type="primary", use_container_width=True):
                with st.spinner("CNN model is analyzing your image..."):
                    predict_digit(image, source="Uploaded Image")

            latest = st.session_state.last_result
            if latest and latest["Source"] == "Uploaded Image":
                render_prediction_result(latest)

# ================= ANALYTICS =================

elif page == "Analytics":

    st.title("📊 Prediction Analytics")

    history = st.session_state.history

    reviewed_items = [
        item for item in history
        if item.get("Feedback") in ("Correct", "Incorrect")
    ]
    correct_count = sum(item.get("Feedback") == "Correct" for item in reviewed_items)
    incorrect_count = sum(item.get("Feedback") == "Incorrect" for item in reviewed_items)
    feedback_accuracy = (
        correct_count / len(reviewed_items) * 100 if reviewed_items else None
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Predictions", len(history))

    with c2:
        st.metric(
            "Average Confidence",
            f"{np.mean([x['Confidence'] for x in history]):.2f}%"
            if history else "—"
        )

    with c3:
        st.metric(
            "Unique Digits",
            len(set(x["Digit"] for x in history))
            if history else 0
        )

    with c4:
        st.metric(
            "User-rated Accuracy",
            f"{feedback_accuracy:.1f}%" if feedback_accuracy is not None else "—"
        )

    st.markdown("---")

    if history:

        df = pd.DataFrame(history)

        st.markdown("### Prediction History")

        display_columns = ["Digit", "Confidence", "Source", "Feedback", "Time"]
        st.dataframe(
            df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        csv_data = df[display_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Prediction History (CSV)",
            data=csv_data,
            file_name="digitai_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("### Feedback Summary")
        f1, f2, f3 = st.columns(3)
        f1.metric("Marked Correct", correct_count)
        f2.metric("Marked Incorrect", incorrect_count)
        f3.metric("Not Reviewed", len(history) - len(reviewed_items))

        st.markdown("### Digit Frequency")

        frequency = df["Digit"].value_counts().reindex(
            range(10), fill_value=0
        )

        # Dark-theme Digit Frequency chart (matplotlib avoids Streamlit's
        # default light chart canvas and keeps the dashboard palette consistent).
        fig, ax = plt.subplots(figsize=(9, 3.8), facecolor="#151e32")
        fig.patch.set_facecolor("#151e32")
        ax.set_facecolor("#151e32")

        bar_colors = ["#4f7df3" if value > 0 else "#293650" for value in frequency.values]
        bars = ax.bar(
            [str(digit) for digit in frequency.index],
            frequency.values,
            color=bar_colors,
            edgecolor="#8b9cf7",
            linewidth=0.7,
            width=0.62
        )

        ax.set_title("Predictions by Digit", color="#f8fafc", fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Digit", color="#cbd5e1", labelpad=9)
        ax.set_ylabel("Number of Predictions", color="#cbd5e1", labelpad=9)
        ax.tick_params(axis="x", colors="#e2e8f0", labelsize=10)
        ax.tick_params(axis="y", colors="#cbd5e1", labelsize=9)
        ax.grid(axis="y", color="#40506d", linestyle="--", linewidth=0.7, alpha=0.55)
        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_color("#40506d")

        max_count = int(frequency.max()) if len(frequency) else 0
        ax.set_ylim(0, max(1, max_count * 1.18))
        for bar, value in zip(bars, frequency.values):
            if value > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(0.04, max_count * 0.025),
                    str(int(value)),
                    ha="center", va="bottom",
                    color="#f8fafc", fontsize=9, fontweight="bold"
                )

        fig.tight_layout(pad=1.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:
        st.info("Make some predictions to view analytics.")


# ================= MODEL INFORMATION =================

elif page == "Model Information":

    st.title("🧠 Model Information")

    st.markdown("""
    <div class="panel">
        <h3>Convolutional Neural Network (CNN)</h3>
        <p>
        This project uses a CNN model trained to classify
        handwritten numerical digits from 0 to 9.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Dataset Information")
        st.write("• Dataset: MNIST")
        st.write("• Image dimensions: 28 × 28")
        st.write("• Number of classes: 10")
        st.write("• Grayscale images")

    with c2:
        st.markdown("### Technologies")
        st.write("• Python")
        st.write("• TensorFlow / Keras")
        st.write("• NumPy")
        st.write("• Pandas")
        st.write("• Matplotlib")
        st.write("• Streamlit")

    st.markdown("---")

    st.markdown("### Model Architecture")


    st.markdown("---")
    st.markdown("### 🚀 Advanced CNN Performance")

    if model_metrics:

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Test Accuracy",
            f"{model_metrics['accuracy']:.2f}%"
        )

        m2.metric(
            "Precision",
            f"{model_metrics['precision']:.2f}%"
        )

        m3.metric(
            "Recall",
            f"{model_metrics['recall']:.2f}%"
        )

        m4.metric(
            "F1 Score",
            f"{model_metrics['f1_score']:.2f}%"
        )

        st.caption(
            f"Model: {model_metrics['model_name']} | "
            f"Dataset: {model_metrics['dataset']}"
        )

    else:
        st.info(
            "Training metrics not available. "
            "Run digit_recognition.py first."
        )

    if os.path.exists("accuracy_curve.png"):
        st.markdown("### Training Accuracy")
        st.image("accuracy_curve.png", use_container_width=True)

    if os.path.exists("loss_curve.png"):
        st.markdown("### Training Loss")
        st.image("loss_curve.png", use_container_width=True)
        
    if os.path.exists("sample_predictions.png"):
        st.markdown("### Sample Test Predictions")
        st.image("sample_predictions.png", use_container_width=True)

    if os.path.exists("confusion_matrix.png"):
        st.markdown("### Confusion Matrix")
        st.image("confusion_matrix.png", use_container_width=True)


        st.code("""
    Input Layer       : 28 × 28 × 1
    Model Type        : CNN
    Output Classes    : 10
    Activation        : Model-defined
    Framework         : TensorFlow / Keras
        """, language="text")

    
        # ================= PROFESSIONAL MODEL SUMMARY =================

        st.markdown("---")
        st.markdown("""
        <div class="model-summary-hero">
            <div class="model-summary-kicker">DEEP LEARNING • MODEL INSIGHTS</div>
            <h2>🧩 CNN Model Summary</h2>
            <p>Explore the real architecture, tensor dimensions and parameter details of your trained digit-recognition network.</p>
        </div>
        """, unsafe_allow_html=True)

        try:
            total_params = int(model.count_params())
            trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
            non_trainable_params = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))

            def format_shape(shape):
                try:
                    return str(tuple(int(dim) if dim is not None else None for dim in shape))
                except Exception:
                    return str(shape)

            input_shape_text = format_shape(model.input_shape)
            output_shape_text = format_shape(model.output_shape)

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Total Layers", f"{len(model.layers)}")
            p2.metric("Total Parameters", f"{total_params:,}")
            p3.metric("Trainable Parameters", f"{trainable_params:,}")
            p4.metric("Non-trainable Parameters", f"{non_trainable_params:,}")

            st.markdown("### Architecture Overview")
            shape_left, shape_right = st.columns(2)

            with shape_left:
                st.markdown(f"""
                <div class="model-summary-panel">
                    <div class="summary-label">INPUT TENSOR SHAPE</div>
                    <div class="summary-value">{input_shape_text}</div>
                    <div class="summary-note">Image tensor received by the network</div>
                </div>
                """, unsafe_allow_html=True)

            with shape_right:
                st.markdown(f"""
                <div class="model-summary-panel">
                    <div class="summary-label">OUTPUT TENSOR SHAPE</div>
                    <div class="summary-value">{output_shape_text}</div>
                    <div class="summary-note">Prediction scores produced by the network</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### Layer-by-Layer Details")
            layer_rows = []

            for index, layer in enumerate(model.layers, start=1):
                try:
                    layer_output = format_shape(layer.output.shape)
                except Exception:
                    layer_output = "Not available"

                try:
                    layer_params = int(layer.count_params())
                except Exception:
                    layer_params = 0

                layer_rows.append({
                    "No.": index,
                    "Layer Name": layer.name,
                    "Layer Type": layer.__class__.__name__,
                    "Output Shape": layer_output,
                    "Parameters": f"{layer_params:,}"
                })

            st.dataframe(
                pd.DataFrame(layer_rows),
                use_container_width=True,
                hide_index=True,
                height=min(440, 44 + 36 * len(layer_rows))
            )

            with st.expander("View original TensorFlow / Keras summary", expanded=False):
                summary_lines = []
                model.summary(print_fn=lambda line: summary_lines.append(line))
                st.code("\n".join(summary_lines), language="text")

            st.caption("All layer names, shapes and parameter counts above come from the actual loaded model. Model accuracy is not inferred here.")

        except Exception as e:
            st.warning(f"Detailed model summary could not be generated: {e}")
            with st.expander("View basic model summary"):
                summary_lines = []
                model.summary(print_fn=lambda line: summary_lines.append(line))
                st.code("\n".join(summary_lines), language="text")

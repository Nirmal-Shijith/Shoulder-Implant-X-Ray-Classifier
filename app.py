import base64
import io
import os

import requests
import streamlit as st
import torch
from PIL import Image
from streamlit_lottie import st_lottie

from model import CLASS_NAMES, MODEL_PATH, get_model, preprocess_image

LOTTIE_URL = "https://assets6.lottiefiles.com/packages/lf20_xc7cuxu5.json"

CUSTOM_CSS = """
    <style>
        .background-container {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-image: url("https://images.unsplash.com/photo-1744315900478-fa44dc6a4e89?q=80&w=2574&auto=format&fit=crop");
            background-size: cover;
            background-position: center;
            filter: blur(16px);
            z-index: -2;
        }
        .overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.5);
            z-index: -1;
        }
        .stApp {
            z-index: 1;
            padding: 2rem;
        }
        .title {
            text-align: center;
            font-size: 36px;
            font-weight: bold;
            color: #1f77b4;
        }
        .subtitle {
            text-align: center;
            font-size: 22px;
            color: #a1ffcb;
            margin-bottom: 24px;
        }
        .prediction-card {
            background-color: rgba(133, 255, 141, 0.55);
            border-left: 8px solid #1f77b4;
            padding: 1rem 1.5rem;
            margin-top: 1.5rem;
            border-radius: 10px;
            font-size: 20px;
        }
        .footer {
            position: fixed;
            bottom: 10px;
            left: 20px;
            font-size: 14px;
            color: #f7f9fc;
            z-index: 10;
        }
        .preview-container img {
            display: block;
            margin: 0 auto;
            max-width: 500px;
            height: auto;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        }
    </style>
    <div class="background-container"></div>
    <div class="overlay"></div>
"""


@st.cache_data(show_spinner=False)
def load_lottie_url(url: str):
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        return None
    return None


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path: str, device: torch.device):
    model = get_model(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict(model: torch.nn.Module, image: Image.Image, device: torch.device):
    image_tensor = preprocess_image(image).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)
        confidence, pred_idx = torch.max(probabilities, dim=1)
    return CLASS_NAMES[pred_idx.item()], confidence.item()


def main():
    st.set_page_config(page_title="Shoulder Implant Classifier", layout="centered")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown('<div class="title">Shoulder Implant X-ray Classifier</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload an X-ray to identify the implant type</div>', unsafe_allow_html=True)
    st.markdown("---")

    lottie_json = load_lottie_url(LOTTIE_URL)
    if lottie_json:
        st_lottie(lottie_json, speed=1, width=180, height=180, key="loading", frame_rate=60)

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model weights not found at `{MODEL_PATH}`. Place the trained checkpoint in the project root or run `main.py`.")
        st.stop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)

    uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        encoded_image = base64.b64encode(file_bytes).decode()
        mime_type = uploaded_file.type or "image/jpeg"

        st.markdown(
            f"""
            <div class="preview-container">
                <img src="data:{mime_type};base64,{encoded_image}" alt="Uploaded Image" />
                <p style="text-align: center; font-size: 16px; color: #7a8cff;">Uploaded Image</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        predicted_class, confidence = predict(model, image, device)

        st.markdown(
            f"""
            <div class="prediction-card">
                <strong>Predicted Class:</strong> {predicted_class}<br />
                <strong>Confidence:</strong> {confidence * 100:.1f}%
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Please upload a shoulder implant X-ray image to begin.")

    st.markdown('<div class="footer">Shoulder Implant Classifier | Nirmal Shijith</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

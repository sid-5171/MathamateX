"""MathamateX - snap one handwritten equation, get instant LaTeX.

Run with:  streamlit run app.py
"""

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from scripts.predict import run_onnx_inference
from src.data.preprocess import preprocess_image
from src.tokenizer.latex_tokenizer import LatexTokenizer, detokenize
from src.tokenizer.skeleton import PRESERVED_TOKENS, skeleton_to_latex
from streamlit_cropper import st_cropper

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
USE_MOCK = False

st.set_page_config(page_title="MathamateX", layout="centered")


# --------------------------------------------------------------------------
# Recognizer
# --------------------------------------------------------------------------
def mock_recognize():
    """Fake result so you can build and test the UI without the AI."""
    # Joining every token's text gives the full LaTeX.
    tokens = [
        {"token": r"\frac{", "prob": 0.99, "is_operand": False},
        {"token": "1", "prob": 0.97, "is_operand": True},
        {"token": r"}{\sqrt{", "prob": 0.99, "is_operand": False},
        {"token": "x", "prob": 0.58, "is_operand": True},
        {"token": "^{", "prob": 0.98, "is_operand": False},
        {"token": "3", "prob": 0.92, "is_operand": True},
        {"token": "}", "prob": 0.99, "is_operand": False},
        {"token": "+", "prob": 0.99, "is_operand": False},
        {"token": "y", "prob": 0.94, "is_operand": True},
        {"token": "^{", "prob": 0.98, "is_operand": False},
        {"token": "2", "prob": 0.90, "is_operand": True},
        {"token": "}}}", "prob": 0.99, "is_operand": False},
    ]
    return {
        "full_latex": r"\frac{1}{\sqrt{x^{3}+y^{2}}}",
        "skeleton_latex": r"\frac{\square}{\sqrt{\square^{\square}+\square^{\square}}}",
        "tokens": tokens,
    }


@st.cache_resource
def get_tokenizer():
    return LatexTokenizer()


def real_recognize(image):
    """Run the offline ONNX recognizer on an uploaded or captured image."""
    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tensor = preprocess_image(bgr)
    pred_tokens, pred_probs = run_onnx_inference(
        tensor, Path("exported_onnx"), get_tokenizer()
    )
    return {
        "full_latex": detokenize(pred_tokens),
        "skeleton_latex": skeleton_to_latex(pred_tokens),
        "tokens": [
            {"token": tok, "prob": prob, "is_operand": tok not in PRESERVED_TOKENS}
            for tok, prob in zip(pred_tokens, pred_probs)
        ],
        "eyes_vis": preprocess_image(bgr, return_uint8=True),
    }


def recognize(image):
    if USE_MOCK:
        with st.spinner("Reading math..."):
            time.sleep(0.5)
            return mock_recognize()
    with st.spinner("Reading math..."):
        return real_recognize(image)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def hybrid_latex(tokens, threshold):
    """Replace uncertain operands with \\square."""
    pieces = []
    for t in tokens:
        if t["is_operand"] and t["prob"] < threshold:
            pieces.append(r"\square")
        else:
            pieces.append(t["token"])
    return detokenize(pieces)


def fill_blanks(latex, key_prefix):
    """Show one text box per \\square and substitute typed values live."""
    count = latex.count(r"\square")
    if count == 0:
        return latex

    st.caption(f"{count} blank(s). Type to fill them in:")
    values = []
    cols = st.columns(min(count, 4))
    for i in range(count):
        with cols[i % len(cols)]:
            values.append(st.text_input(f"Blank {i + 1}", key=f"{key_prefix}_blank_{i}"))

    parts = latex.split(r"\square")
    out = parts[0]
    for i, rest in enumerate(parts[1:]):
        out += (values[i].strip() or r"\square") + rest
    return out


def show_result(latex, key_prefix, with_blanks):
    """Render the math and raw LaTeX (st.code has a built-in copy button)."""
    if with_blanks:
        latex = fill_blanks(latex, key_prefix)
    st.latex(latex)
    st.code(latex, language="latex")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("MathamateX")
st.caption("Snap one handwritten equation -> get instant LaTeX")

# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
mode = st.radio("Choose input", ["Upload Image", "Use Camera"], horizontal=True)

if mode == "Upload Image":
    file = st.file_uploader("Upload a photo of one equation", type=["png", "jpg", "jpeg"])
else:
    file = st.camera_input("Take a photo of one equation")

image = None
image_to_use = None
if file is not None:
    image = Image.open(file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    st.image(image, caption="Your equation", width="stretch")
    crop_mode = st.checkbox(
        "Crop around 1 equation (recommended for phone photos)", value=True
    )
    if crop_mode:
        image_to_use = st_cropper(
            image, realtime_update=True, box_color="#4F46E5", aspect_ratio=None
        )
        st.image(image_to_use, caption="Selected crop", width=320)
    else:
        image_to_use = image

# --------------------------------------------------------------------------
# Recognize
# --------------------------------------------------------------------------
if st.button("Recognize Math", type="primary", disabled=image_to_use is None):
    st.session_state["result"] = recognize(image_to_use)

if image_to_use is None:
    st.info("Add a photo to get started.")

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
result = st.session_state.get("result")

if result:
    st.divider()
    tab_full, tab_struct, tab_hybrid = st.tabs(["Full LaTeX", "Structure Only", "Hybrid Mode"])

    with tab_full:
        show_result(result["full_latex"], "full", with_blanks=False)

    with tab_struct:
        st.write("Layout is kept; numbers and letters become boxes.")
        show_result(result["skeleton_latex"], "struct", with_blanks=True)

    with tab_hybrid:
        st.write("Only symbols the model is unsure about become boxes.")
        threshold = st.slider("Confidence Threshold", 0.50, 0.95, 0.75, 0.05)
        show_result(hybrid_latex(result["tokens"], threshold), "hybrid", with_blanks=True)

    if "eyes_vis" in result:
        with st.expander("See what the AI saw (160x640)"):
            st.image(result["eyes_vis"], width="stretch")

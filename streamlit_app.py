import glob
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Digit Lab", page_icon="✏️")
st.title("Digit Lab: AI Sketchpad")
st.caption("Draw a digit from 0 to 9 and let the CNN guess it.")


@st.cache_resource
def load_model():
    import tensorflow as tf

    base = os.path.dirname(os.path.abspath(__file__))
    paths = []
    for ext in ("keras", "h5"):
        paths += glob.glob(os.path.join(base, "models", "*." + ext))
        paths += glob.glob(os.path.join(base, "*." + ext))
    if not paths:
        return None, None
    path = max(paths, key=os.path.getmtime)
    return tf.keras.models.load_model(path), os.path.basename(path)


def preprocess(rgba):
    gray = rgba[:, :, :3].mean(axis=2)
    ys, xs = np.where(gray > 30)
    if len(xs) == 0:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    img = Image.fromarray(crop.astype("uint8"))
    w, h = img.size
    scale = 20.0 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    arr = np.asarray(img, dtype="float32")
    cy, cx = (np.indices(arr.shape) * arr).sum(axis=(1, 2)) / max(arr.sum(), 1e-6)
    top = int(round(14 - cy))
    left = int(round(14 - cx))
    top = max(0, min(28 - arr.shape[0], top))
    left = max(0, min(28 - arr.shape[1], left))
    out = np.zeros((28, 28), dtype="float32")
    out[top:top + arr.shape[0], left:left + arr.shape[1]] = arr
    return (out / 255.0).reshape(1, 28, 28, 1)


model, model_name = load_model()
if model is None:
    st.error("No model file found. Put a .keras or .h5 file in the models folder.")
    st.stop()
st.sidebar.success("Model loaded: " + model_name)

options = dict(
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)
try:
    canvas = st_canvas(return_image_data=True, **options)
except TypeError:
    canvas = st_canvas(**options)

if st.button("Run prediction", type="primary"):
    if canvas.image_data is None:
        st.warning("Draw a digit first.")
    else:
        x = preprocess(canvas.image_data)
        if x is None:
            st.warning("Draw a digit first.")
        else:
            probs = model.predict(x, verbose=0)[0]
            digit = int(np.argmax(probs))
            st.metric("Most likely", digit, f"{probs[digit] * 100:.1f}% confidence")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=range(10)))
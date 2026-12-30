import threading

import numpy as np
import streamlit as st
from PIL import Image

from inference import load_model, predict

st.set_page_config(page_title="Pneumonia X-ray classifier")
st.title("Chest X-ray pneumonia classifier")
st.error("Learning project. NOT a medical device. Do not use it for any health decision.")
st.caption("Trained on chest X-rays of children aged 1-5 from one hospital. It gives a score "
           "for any picture, even one that is not an X-ray.")


@st.cache_resource
def get_model():
    return load_model(), threading.Lock()


model, lock = get_model()
threshold = model[2]
file = st.file_uploader("Upload a frontal chest X-ray", type=["jpg", "jpeg", "png"])

if file:
    try:
        with lock:
            score, cam, x = predict(model, Image.open(file))
    except (OSError, ValueError):
        st.error("Could not read that image.")
        st.stop()

    if score >= threshold:
        st.subheader("Flagged: resembles the pneumonia images")
    else:
        st.subheader("Not flagged")
        st.write("Not flagged does **not** mean healthy. The model misses some cases.")
    st.write(f"Model score **{score:.3f}**, flag threshold **{threshold:.3f}**. "
             "The score is not the probability of having pneumonia.")

    gray = np.repeat(x[..., None], 3, axis=2) / 255
    alpha = 0.5 * cam[..., None]
    overlay = np.clip(gray * (1 - alpha) + alpha * np.array([1.0, 0.0, 0.0]), 0, 1)
    left, right = st.columns(2)
    left.image(gray, caption="What the model receives")
    right.image(overlay, caption="Red: areas raising the score (rough, scaled per image)")

with st.expander("How well does it work?"):
    st.write("On 624 test images it caught 384 of 390 pneumonia cases and wrongly flagged "
             "36 of 234 healthy ones. This was the second model scored on that test set, "
             "so treat the numbers as slightly optimistic.")



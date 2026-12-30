"""Shared by the notebook check and the Streamlit app, so both preprocess the same way."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter   # app environment
except ImportError:
    import tensorflow as tf                              # training environment
    Interpreter = tf.lite.Interpreter

MODELS = Path(__file__).parent / "models"
SIZE = 224


def preprocess(image):
    """Grayscale, then the same bilinear resize (no antialiasing) used in training."""
    image.draft("L", image.size)  # decode JPEGs straight to gray
    a = np.asarray(image.convert("L"), dtype=np.float32)

    def axis(n):
        pos = (np.arange(SIZE) + 0.5) * n / SIZE - 0.5
        low = np.floor(pos)
        return (np.clip(low, 0, n - 1).astype(int),
                np.clip(low + 1, 0, n - 1).astype(int),
                (pos - low).astype(np.float32))

    y0, y1, fy = axis(a.shape[0])
    x0, x1, fx = axis(a.shape[1])
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bottom = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    out = top * (1 - fy[:, None]) + bottom * fy[:, None]
    return np.round(out).astype(np.float32)


def load_model():
    interpreter = Interpreter(model_path=str(MODELS / "pneumonia.tflite"))
    interpreter.allocate_tensors()
    weights = np.load(MODELS / "cam_weights.npy")
    threshold = json.loads((MODELS / "config.json").read_text())["threshold"]
    return interpreter, weights, threshold


def predict(model, image):
    """Return (model score, heat map 0-1, the 224x224 gray input)."""
    interpreter, weights, _ = model
    x = preprocess(image)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x[None, :, :, None])
    interpreter.invoke()
    outputs = [interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()]
    features = next(o for o in outputs if o.ndim == 4)[0]
    score = float(next(o for o in outputs if o.ndim == 2)[0, 0])

    cam = np.maximum(features @ weights, 0)     # equals Grad-CAM for this kind of head
    cam = (cam / (cam.max() + 1e-8)).astype(np.float32)
    cam = np.asarray(Image.fromarray(cam).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    return score, cam, x

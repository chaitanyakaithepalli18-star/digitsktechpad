"""Flask app: drawing canvas image -> MNIST-like preprocessing -> CNN probabilities."""
from pathlib import Path
import base64
import io
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
MODEL_PATH = BASE_DIR / "models" / "digit_cnn.keras"
model = None

def load_digit_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python train_model.py' first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_canvas(data_url):
    """Convert black canvas/white ink into MNIST's white-on-black 28x28 format."""
    if "," not in data_url:
        raise ValueError("Invalid canvas image data.")
    encoded = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(image_bytes)).convert("L")

    # Keras MNIST uses white digit strokes on a black background, matching the canvas.
    arr = np.asarray(image)

    # Find the bright digit strokes and ignore the black canvas background.
    mask = arr > 10
    if not mask.any():
        return np.zeros((1, 28, 28, 1), dtype=np.float32)

    ys, xs = np.where(mask)
    cropped = image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    # Keep aspect ratio and fit digit into 20x20, then center on 28x28.
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    x_offset = (28 - cropped.width) // 2
    y_offset = (28 - cropped.height) // 2
    canvas.paste(cropped, (x_offset, y_offset))

    processed = np.asarray(canvas, dtype=np.float32) / 255.0
    return processed.reshape(1, 28, 28, 1)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        if not image_data:
            return jsonify({"error": "No canvas image received."}), 400

        x = preprocess_canvas(image_data)
        if np.max(x) == 0:
            return jsonify({"prediction": None, "probabilities": [0.0] * 10})

        probabilities = model.predict(x, verbose=0)[0]
        predicted_digit = int(np.argmax(probabilities))
        return jsonify({
            "prediction": predicted_digit,
            "probabilities": [float(p) for p in probabilities]
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    load_digit_model()
    app.run(debug=True)
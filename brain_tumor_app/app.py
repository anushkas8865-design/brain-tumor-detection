import io
import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "tuned_cnn_best.keras")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
TARGET_SIZE = (224, 224)
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit

# Verified class-index mapping from brain_tumor_cnn.ipynb (train_gen.class_indices)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation or decoding."""


class PredictionError(Exception):
    """Raised when model inference or output validation fails."""


def load_trained_model(model_path=MODEL_PATH):
    """Load the trained Keras model once at application startup and verify shapes."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError("Trained model file is missing from models directory.")
    loaded_model = tf.keras.models.load_model(model_path, compile=False)
    if tuple(loaded_model.input_shape) != (None, 224, 224, 3):
        raise ValueError(f"Unexpected model input shape: {loaded_model.input_shape}")
    if tuple(loaded_model.output_shape) != (None, len(CLASS_NAMES)):
        raise ValueError(f"Unexpected model output shape: {loaded_model.output_shape}")
    return loaded_model


model = load_trained_model()


def is_allowed_extension(filename):
    """Return True if filename has a supported JPG, JPEG, or PNG extension."""
    _, ext = os.path.splitext(filename or "")
    return ext.lower() in ALLOWED_EXTENSIONS


def preprocess_mri_image(image_bytes):
    """Validate, RGB-convert, resize to (224, 224), normalize, and batch-expand image bytes."""
    if not image_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    # First pass: verify header integrity and actual image format (not just file extension)
    try:
        with io.BytesIO(image_bytes) as verify_buf:
            with Image.open(verify_buf) as verify_img:
                actual_format = (verify_img.format or "").upper()
                verify_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is corrupted or not a valid image.") from exc

    if actual_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            "Unsupported image content. Only valid JPEG and PNG images are accepted."
        )

    # Second pass: decode full pixel stream, convert to RGB, resize, and normalize to [0, 1]
    try:
        with io.BytesIO(image_bytes) as decode_buf:
            with Image.open(decode_buf) as img:
                original_mode = img.mode
                original_size = [int(img.width), int(img.height)]
                with img.convert("RGB") as rgb_img:
                    with rgb_img.resize(TARGET_SIZE, Image.Resampling.BILINEAR) as resized_img:
                        img_array = np.asarray(resized_img, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("Unable to decode the uploaded MRI image.") from exc

    batch_array = np.expand_dims(img_array, axis=0)
    metadata = {
        "original_format": actual_format,
        "original_mode": original_mode,
        "original_size": original_size,
        "preprocessed_shape": list(batch_array.shape),
        "pixel_min": float(batch_array.min()),
        "pixel_max": float(batch_array.max()),
    }
    return batch_array, metadata


def format_prediction_output(raw_output):
    """Validate (1, 4) softmax model output and format ordered class scores."""
    scores_array = np.asarray(raw_output, dtype=np.float64)
    if scores_array.shape != (1, len(CLASS_NAMES)):
        raise PredictionError("Model returned an unexpected output shape.")

    scores = scores_array[0]
    if not np.all(np.isfinite(scores)):
        raise PredictionError("Model output contains non-finite values.")

    if np.any(scores < 0.0):
        raise PredictionError("Model output contains negative score values.")

    raw_sum = float(np.sum(scores))
    if not np.isclose(raw_sum, 1.0, atol=1e-3):
        raise PredictionError("Model softmax scores are not normalized.")

    predicted_idx = int(np.argmax(scores))
    predicted_class = CLASS_NAMES[predicted_idx]
    predicted_score_percent = round(float(scores[predicted_idx]) * 100.0, 2)

    formatted_scores = []
    for idx, cls_name in enumerate(CLASS_NAMES):
        raw_val = float(scores[idx])
        formatted_scores.append(
            {
                "class_index": idx,
                "class_name": cls_name,
                "display_name": DISPLAY_LABELS[cls_name],
                "raw_score": round(raw_val, 6),
                "score_percent": round(raw_val * 100.0, 2),
            }
        )

    return {
        "predicted_class": predicted_class,
        "predicted_label": DISPLAY_LABELS[predicted_class],
        "predicted_score_percent": predicted_score_percent,
        "raw_score_sum": round(raw_sum, 6),
        "scores": formatted_scores,
    }


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    """Return JSON error when uploaded payload exceeds MAX_CONTENT_LENGTH."""
    return (
        jsonify(
            {
                "status": "error",
                "message": "Uploaded file exceeds the 10 MB size limit.",
            }
        ),
        413,
    )


@app.route("/", methods=["GET"])
def index():
    """Render the Brain Tumor Detection dashboard page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Validate, preprocess, and classify an uploaded MRI scan with the Tuned CNN."""
    uploaded_file = request.files.get("file") or request.files.get("image")
    if uploaded_file is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No image file provided. Use form field 'file'.",
                }
            ),
            400,
        )

    raw_filename = (uploaded_file.filename or "").strip()
    if not raw_filename:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No image selected. Please choose a JPG, JPEG, or PNG file.",
                }
            ),
            400,
        )

    if not is_allowed_extension(raw_filename):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Unsupported file extension. Only JPG, JPEG, and PNG files are allowed.",
                }
            ),
            400,
        )

    safe_name = secure_filename(raw_filename) or "uploaded_mri"

    try:
        image_bytes = uploaded_file.read()
        if len(image_bytes) > MAX_CONTENT_LENGTH:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Uploaded file exceeds the 10 MB size limit.",
                    }
                ),
                413,
            )
        batch_array, metadata = preprocess_mri_image(image_bytes)
    except ImageValidationError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    finally:
        uploaded_file.close()

    try:
        raw_output = model.predict(batch_array, verbose=0)
        prediction = format_prediction_output(raw_output)
    except (PredictionError, Exception):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Model inference failed while processing the uploaded image.",
                }
            ),
            500,
        )

    return (
        jsonify(
            {
                "status": "success",
                "prediction_connected": True,
                "filename": safe_name,
                "predicted_class": prediction["predicted_class"],
                "predicted_label": prediction["predicted_label"],
                "predicted_score_percent": prediction["predicted_score_percent"],
                "score_type": "softmax_model_score",
                "score_unit": "percent",
                "raw_score_sum": prediction["raw_score_sum"],
                "scores": prediction["scores"],
                "preprocessed_shape": metadata["preprocessed_shape"],
                "image_info": metadata,
                "disclaimer": (
                    "Model scores are softmax outputs for educational and research purposes only, "
                    "not medically calibrated probabilities or a medical diagnosis."
                ),
            }
        ),
        200,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

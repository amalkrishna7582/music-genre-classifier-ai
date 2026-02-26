"""
Flask API for music genre classification using a pre-trained SVM model.

The model is trained on 3-second segments from the GTZAN dataset.
This service:
- Accepts an uploaded audio file (wav or mp3)
- Splits it into 3-second segments
- Extracts features per segment using feature_extraction
- Scales features with the saved StandardScaler
- Predicts a genre per segment and aggregates via majority voting
"""

import os
import tempfile
from collections import Counter
from typing import Optional

import numpy as np
import pickle
import joblib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from flask_socketio import SocketIO

from feature_extraction import extract_features
from config import MODEL_PATH, LABEL_ENCODER_PATH


# Paths for saved artifacts
SCALER_PATH = os.path.join(os.path.dirname(MODEL_PATH), "scaler.pkl")

# Allowed file extensions
ALLOWED_EXTENSIONS = {"wav", "mp3"}


model = None
scaler = None
label_encoder = None

# Socket.IO server (async_mode uses eventlet by default when available)
socketio = SocketIO(cors_allowed_origins="*", async_mode="eventlet")


def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed audio extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def load_artifacts() -> None:
    """Load model, scaler, and label encoder into global variables."""
    global model, scaler, label_encoder

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
    if not os.path.exists(LABEL_ENCODER_PATH):
        raise FileNotFoundError(f"Label encoder file not found at {LABEL_ENCODER_PATH}")

    # Load model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Load label encoder
    with open(LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)

    # Load scaler
    scaler = joblib.load(SCALER_PATH)


def create_app() -> Flask:
    """Application factory for the Flask API and web UI."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    CORS(app)

    # Initialize Socket.IO with the Flask app
    socketio.init_app(app)

    # Load artifacts at startup
    try:
        load_artifacts()
        app.logger.info("Model, scaler, and label encoder loaded successfully.")
    except Exception as e:
        app.logger.error(f"Failed to load artifacts: {e}")
        # We still start the app; /predict will return 500 if artifacts are missing

    @app.route("/", methods=["GET"])
    def index():
        """Serve the frontend UI."""
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        """Predict the genre of an uploaded audio file."""
        if model is None or scaler is None or label_encoder is None:
            return (
                jsonify({"error": "Model artifacts not loaded on server."}),
                500,
            )

        if "file" not in request.files:
            return jsonify({"error": "No file part in the request."}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected for upload."}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file format. Use .wav or .mp3."}), 400

        tmp_path: Optional[str] = None
        try:
            filename = secure_filename(file.filename)
            ext = filename.rsplit(".", 1)[1].lower()

            # Save to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp_path = tmp.name
                file.save(tmp_path)

            # Extract segment features (list of numpy arrays)
            segment_vectors = extract_features(tmp_path)
            if not segment_vectors:
                return (
                    jsonify(
                        {
                            "error": "Feature extraction failed or no valid 3-second segments found."
                        }
                    ),
                    400,
                )

            # Stack to 2D array: (n_segments, n_features)
            X = np.vstack(segment_vectors)

            # Scale features
            X_scaled = scaler.transform(X)

            # Predict per segment
            segment_preds = model.predict(X_scaled)
            # If a Socket.IO client provided its sid, emit progress updates to that client
            sid = request.form.get("sid") or request.args.get("sid")

            # Emit progress per segment so the frontend can update in realtime
            total = int(len(segment_preds))
            for i in range(total):
                partial = list(segment_preds[: i + 1])
                partial_counts = Counter(partial)
                maj_label, maj_count = partial_counts.most_common(1)[0]
                segments_analyzed = int(i + 1)
                confidence = round(maj_count * 100.0 / segments_analyzed, 2)
                predicted_genre = label_encoder.inverse_transform([maj_label])[0]

                progress_payload = {
                    "predicted_genre": predicted_genre,
                    "confidence": confidence,
                    "segments_analyzed": segments_analyzed,
                    "total_segments": total,
                }

                if sid:
                    try:
                        socketio.emit("prediction_progress", progress_payload, room=sid)
                    except Exception:
                        # If emit fails, continue silently — REST response will still be returned
                        pass

            # Final aggregated result (majority over all segments)
            counts = Counter(segment_preds)
            majority_label, majority_count = counts.most_common(1)[0]
            segments_analyzed = int(len(segment_preds))
            confidence = round(majority_count * 100.0 / segments_analyzed, 2)
            predicted_genre = label_encoder.inverse_transform([majority_label])[0]

            final_payload = {
                "predicted_genre": predicted_genre,
                "confidence": confidence,
                "segments_analyzed": segments_analyzed,
            }

            if sid:
                try:
                    socketio.emit("prediction_result", final_payload, room=sid)
                except Exception:
                    pass

            return (jsonify(final_payload), 200)

        except Exception as e:
            return (
                jsonify({"error": "Prediction failed.", "details": str(e)}),
                500,
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return app


if __name__ == "__main__":
    # Run development server; for production use a WSGI server (e.g. gunicorn, uwsgi).
    flask_app = create_app()
    # Use Socket.IO runner so websocket support is enabled (eventlet/gevent)
    socketio.run(flask_app, host="0.0.0.0", port=5000, debug=False)


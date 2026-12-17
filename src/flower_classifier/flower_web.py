"""FastAPI app: upload a flower photo and get its predicted type.

Loads the artifacts saved by flower_model (model, class names, config) from MODEL_DIR.
"""

import json
import os
import pathlib
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from omegaconf import OmegaConf
from tensorflow import keras

from flower_classifier.flower_data import prepare_image_array

MODEL_DIR = pathlib.Path(os.environ.get("MODEL_DIR", "models"))

PAGE = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Flower classifier</title></head>
<body>
  <h1>Flower classifier</h1>
  <form id="form">
    <input type="file" name="file" accept="image/*" required>
    <button type="submit">Predict</button>
  </form>
  <p id="result"></p>
  <script>
    document.getElementById("form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const result = document.getElementById("result");
      result.textContent = "Predicting...";
      const response = await fetch("/predict", { method: "POST", body: new FormData(event.target) });
      const body = await response.json();
      result.textContent = response.ok ? "Prediction: " + body.prediction : "Error: " + body.detail;
    });
  </script>
</body>
</html>
"""


def load_artifacts(model_dir):
    """Load the config, class names and trained model saved by flower_model."""
    cfg = OmegaConf.load(model_dir / "config.yaml")
    class_names = json.loads((model_dir / "class_names.json").read_text())
    model = keras.models.load_model(model_dir / "flower_model.keras")
    return cfg, class_names, model


@asynccontextmanager
async def lifespan(app):
    """Load the model once when the server starts, not on every request."""
    app.state.cfg, app.state.class_names, app.state.model = load_artifacts(MODEL_DIR)
    yield


app = FastAPI(title="Flower classifier", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file")

    data = await file.read()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)  # BGR
    if image is None:
        raise HTTPException(status_code=400, detail="File is not a readable image")

    batch = np.expand_dims(prepare_image_array(image, app.state.cfg).astype(np.float32), axis=0)
    probabilities = app.state.model.predict(batch, verbose=0)[0]
    class_names = app.state.class_names

    return {
        "prediction": class_names[int(np.argmax(probabilities))],
        "probabilities": {name: float(p) for name, p in zip(class_names, probabilities)},
    }

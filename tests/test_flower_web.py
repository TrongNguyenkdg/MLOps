import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from flower_classifier.flower_web import app


class DummyModel:
    def predict(self, batch, verbose=0):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def client(cfg):
    # Set the state directly. Without a `with` block, TestClient skips the lifespan
    # (which would load the real model from disk).
    app.state.cfg = cfg
    app.state.class_names = ["daisy", "rose"]
    app.state.model = DummyModel()
    return TestClient(app)


def jpeg_bytes():
    ok, buffer = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


def test_index_serves_upload_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Flower classifier" in response.text


def test_health_endpoint(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_class_and_probabilities(client):
    response = client.post(
        "/predict", files={"file": ("flower.jpg", jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "rose"
    assert body["probabilities"]["rose"] == pytest.approx(0.8)


def test_predict_rejects_non_image_upload(client):
    response = client.post(
        "/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_predict_rejects_corrupt_image(client):
    response = client.post(
        "/predict", files={"file": ("broken.jpg", b"not really a jpeg", "image/jpeg")})
    assert response.status_code == 400

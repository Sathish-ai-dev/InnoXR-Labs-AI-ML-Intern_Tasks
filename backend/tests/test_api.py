import cv2
import io
import numpy as np
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database.database import memory_db

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"

def test_get_persons_empty():
    memory_db.clear()
    response = client.get("/api/v1/persons")
    assert response.status_code == 200
    assert response.json()["total_persons"] == 0
    assert len(response.json()["persons"]) == 0

def test_get_person_not_found():
    response = client.get("/api/v1/person/P999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]

def test_detect_endpoint():
    # Create a dummy image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    _, img_encoded = cv2.imencode(".jpg", img)
    img_bytes = img_encoded.tobytes()

    response = client.post(
        "/api/v1/detect",
        files={"file": ("test.jpg", io.BytesIO(img_bytes), "image/jpeg")}
    )
    
    assert response.status_code == 200
    assert "persons" in response.json()
    assert "annotated_image" in response.json()

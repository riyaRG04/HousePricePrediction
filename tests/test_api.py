from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health():
    assert client.get("/health").status_code == 200

def test_predict():
    r = client.post("/predict", json={})   # defaults are valid
    assert r.status_code == 200
    assert r.json()["predicted_price_usd"] > 0
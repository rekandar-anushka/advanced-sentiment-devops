
from fastapi.testclient import TestClient
from app import app


client = TestClient(app)


# ==========================================
# TEST 1: HOME / HEALTH ENDPOINT
# ==========================================

def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Sentiment Analysis API is running!",
        "status": "healthy"
    }


# ==========================================
# TEST 2: API DOCUMENTATION
# ==========================================

def test_api_documentation():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "paths" in response.json()


# ==========================================
# TEST 3: PROMETHEUS METRICS
# ==========================================

def test_prometheus_metrics():

    response = client.get("/metrics")

    assert response.status_code == 200

    assert "http_requests_total" in response.text

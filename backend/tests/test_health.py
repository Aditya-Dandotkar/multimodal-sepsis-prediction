from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)

def test_api_documentation():

    response = client.get("/docs")

    assert response.status_code == 200

def test_openapi_schema():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "paths" in response.json()

def test_unknown_endpoint():

    response = client.get("/unknown-endpoint")

    assert response.status_code == 404

def test_protected_endpoint():

    response = client.get("/api/v1/patients")

    assert response.status_code == 401
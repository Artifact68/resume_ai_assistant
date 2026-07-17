import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient

from app.api.main import app

client = TestClient(app)


def test_health_returns_status():
    response = client.get("/health")
    assert response.status_code == 200
    assert "collection_name" in response.json()


def test_analyze_accepts_vacancy_and_returns_json():
    response = client.post(
        "/analyze",
        json={
            "resume_text": "Junior analyst: Python, SQL, pandas. Проект по анализу продаж.",
            "vacancy_text": "Требования: Python, SQL, Power BI.",
            "top_k": 3,
            "relevant_ids": ["chunk_12", "chunk_18"],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "match_score" in data
    assert isinstance(data["matched_skills"], list)
    assert isinstance(data["missing_skills"], list)
    assert "metrics" not in data


def test_empty_resume_validation_error():
    response = client.post("/analyze", json={"resume_text": ""})
    assert response.status_code == 422

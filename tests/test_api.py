from fastapi.testclient import TestClient

from api.main import app

import pytest

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metadata():
    response = client.get("/metadata")

    assert response.status_code == 200

    data = response.json()

    assert len(data["areas"]) > 0
    assert len(data["items"]) > 0
    assert data["target"] == "Yield_tons_per_hectare"
    assert data["unit"] == "t/ha"
    assert "training_stats" in data

# Reference agricultural and climatic conditions
CONTEXT = {
    "Area": "France",
    "pesticides_tonnes": 2282.0,
    "avg_temp": 20.62,
    "average_rain_fall_mm_per_year": 1083.0
}


def test_predict():
    payload = {**CONTEXT, "Item": "Wheat"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["Item"] == "Wheat"
    assert isinstance(data["Yield_tons_per_hectare"], (int, float))
    assert data["Yield_tons_per_hectare"] >= 0


def test_recommend():
    response = client.post("/recommend", json=CONTEXT)

    assert response.status_code == 200

    recommendations = response.json()["recommendations"]

    # Check that all available crops are returned
    metadata = client.get("/metadata").json()
    expected_items = metadata["items"]

    assert len(recommendations) == len(expected_items)
    assert {r["Item"] for r in recommendations} == set(expected_items)

    # Check predicted yields
    yields = [
        r["Yield_tons_per_hectare"]
        for r in recommendations
    ]

    assert all(y >= 0 for y in yields)

    # Check descending order
    assert yields == sorted(yields, reverse=True)

def test_predict_unknown_area():
    payload = {
        **CONTEXT,
        "Area": "Unknown country",
        "Item": "Wheat"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "Unknown area" in response.json()["detail"]


def test_predict_unknown_crop():
    payload = {**CONTEXT, "Item": "Unknown crop"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "Unknown crop" in response.json()["detail"]


def test_recommend_unknown_area():
    payload = {**CONTEXT, "Area": "Unknown country"}

    response = client.post("/recommend", json=payload)

    assert response.status_code == 422
    assert "Unknown area" in response.json()["detail"]


def test_prediction_recommendation_consistency():
    payload = {**CONTEXT, "Item": "Wheat"}

    prediction = client.post("/predict", json=payload)
    recommendation = client.post("/recommend", json=CONTEXT)

    assert prediction.status_code == 200
    assert recommendation.status_code == 200

    predicted_yield = prediction.json()["Yield_tons_per_hectare"]

    recommended_yield = next(
        r["Yield_tons_per_hectare"]
        for r in recommendation.json()["recommendations"]
        if r["Item"] == "Wheat"
    )

    assert predicted_yield == pytest.approx(recommended_yield)
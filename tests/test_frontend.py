from unittest.mock import patch, Mock

from streamlit.testing.v1 import AppTest

from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


MOCK_METADATA = {
    "features": [
        "Area",
        "Item",
        "pesticides_tonnes",
        "avg_temp",
        "average_rain_fall_mm_per_year"
    ],
    "areas": ["France", "Brazil"],
    "items": ["Wheat", "Maize", "Potatoes"],
    "target": "Yield_tons_per_hectare",
    "unit": "t/ha",
    "training_stats": {
        "avg_temp": {
            "min": 1.30,
            "median": 20.62,
            "max": 30.32
        },
        "pesticides_tonnes": {
            "min": 0.04,
            "median": 2282.0,
            "max": 434540.76
        },
        "average_rain_fall_mm_per_year": {
            "min": 51,
            "median": 1083,
            "max": 3240
        }
    }
}


def mock_get(url, **kwargs):
    response = Mock()
    response.status_code = 200

    if url.endswith("/health"):
        response.json.return_value = {"status": "ok"}

    elif url.endswith("/metadata"):
        response.json.return_value = MOCK_METADATA

    else:
        raise AssertionError(f"Unexpected URL: {url}")

    return response


@patch("requests.get", side_effect=mock_get)
def test_frontend_loading(mock_request):
    app = AppTest.from_file(APP_PATH).run()

    assert len(app.exception) == 0
    assert app.radio[0].value == "Prediction"
    assert app.selectbox[0].value == "France"
    assert len(app.slider) == 2
    assert len(app.number_input) == 1

@patch("requests.get", side_effect=mock_get)
def test_frontend_mode_switch(mock_request):
    app = AppTest.from_file(APP_PATH).run()

    # Prediction mode
    assert app.radio[0].value == "Prediction"
    assert len(app.selectbox) == 2

    # Switch to Recommendation mode
    app.radio[0].set_value("Recommendation").run()

    assert len(app.exception) == 0
    assert app.radio[0].value == "Recommendation"
    assert len(app.selectbox) == 1

    # Switch back to Prediction mode
    app.radio[0].set_value("Prediction").run()

    assert len(app.exception) == 0
    assert len(app.selectbox) == 2

@patch("requests.post")
@patch("requests.get", side_effect=mock_get)
def test_frontend_prediction(mock_get_request, mock_post_request):

    # Mock prediction response
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "Item": "Wheat",
        "Yield_tons_per_hectare": 5.42
    }

    mock_post_request.return_value = response

    # Load application
    app = AppTest.from_file(APP_PATH).run()

    # Select crop
    app.selectbox[1].set_value("Wheat").run()

    # Click prediction button
    app.button[0].click().run()

    # Check application and result
    assert len(app.exception) == 0
    assert len(app.metric) == 1
    assert "5.42" in app.metric[0].value

    # Check API request
    mock_post_request.assert_called_once()

    args, kwargs = mock_post_request.call_args

    assert args[0].endswith("/predict")
    assert kwargs["json"]["Area"] == "France"
    assert kwargs["json"]["Item"] == "Wheat"

@patch("requests.post")
@patch("requests.get", side_effect=mock_get)
def test_frontend_recommendation(mock_get_request, mock_post_request):

    # Mock recommendation response
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "recommendations": [
            {"Item": "Potatoes", "Yield_tons_per_hectare": 25.50},
            {"Item": "Maize", "Yield_tons_per_hectare": 8.20},
            {"Item": "Wheat", "Yield_tons_per_hectare": 5.42}
        ]
    }

    mock_post_request.return_value = response

    # Load application
    app = AppTest.from_file(APP_PATH).run()

    # Switch to Recommendation mode
    app.radio[0].set_value("Recommendation").run()

    # Click recommendation button
    app.button[0].click().run()

    # Check application and results
    assert len(app.exception) == 0
    assert len(app.dataframe) == 1

    results = app.dataframe[0].value

    assert len(results) == 3
    assert "Potatoes" in results.iloc[0].values

    # Check API request
    mock_post_request.assert_called_once()

    args, kwargs = mock_post_request.call_args

    assert args[0].endswith("/recommend")
    assert kwargs["json"]["Area"] == "France"
    assert "Item" not in kwargs["json"]


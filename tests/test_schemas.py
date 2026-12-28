import pytest
from pydantic import ValidationError

from api.schemas import ContextInput, PredictInput


CONTEXT = {
    "Area": "France",
    "pesticides_tonnes": 2282.0,
    "avg_temp": 20.62,
    "average_rain_fall_mm_per_year": 1083.0
}


def test_valid_context():
    data = ContextInput(**CONTEXT)

    assert data.model_dump() == CONTEXT


def test_valid_predict_input():
    data = PredictInput(**CONTEXT, Item="Wheat")

    assert data.Item == "Wheat"


@pytest.mark.parametrize("field, value", [
    ("pesticides_tonnes", -1.0),
    ("average_rain_fall_mm_per_year", -1.0),
    ("Area", ""),
    ("avg_temp", "invalid")
])
def test_invalid_context(field, value):
    payload = {**CONTEXT, field: value}

    with pytest.raises(ValidationError):
        ContextInput(**payload)


@pytest.mark.parametrize("field", list(CONTEXT))
def test_missing_context_field(field):
    payload = CONTEXT.copy()
    del payload[field]

    with pytest.raises(ValidationError):
        ContextInput(**payload)


def test_extra_field():
    with pytest.raises(ValidationError):
        ContextInput(**CONTEXT, unknown_field=123)


def test_missing_crop():
    with pytest.raises(ValidationError):
        PredictInput(**CONTEXT)


def test_empty_crop():
    with pytest.raises(ValidationError):
        PredictInput(**CONTEXT, Item="")
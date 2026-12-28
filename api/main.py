from pathlib import Path

import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    ContextInput,
    PredictInput,
    PredictOutput,
    RecommendOutput
)

# Model loading
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "extratrees_final_pipeline.pkl"
)

pipeline = joblib.load(MODEL_PATH)

# Load training statistics
METADATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "training_metadata.json"
)

with open(METADATA_PATH, encoding="utf-8") as f:
    TRAINING_STATS = json.load(f)

# Model metadata
FEATURES = pipeline.feature_names_in_.tolist()

encoder = (
    pipeline
    .named_steps["preprocessor"]
    .named_transformers_["cat"]
)

AREAS = encoder.categories_[0].tolist()
ITEMS = encoder.categories_[1].tolist()

# API initialization
app = FastAPI(
    title="Crop Yield Prediction API",
    description=(
        "API for crop yield prediction "
        "and crop recommendation."
    ),
    version="1.0.0"
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metadata")
def metadata():
    return {
        "features": FEATURES,
        "areas": AREAS,
        "items": ITEMS,
        "target": "Yield_tons_per_hectare",
        "unit": "t/ha",
        "training_stats": TRAINING_STATS
    }

@app.post("/predict", response_model=PredictOutput)
def predict(data: PredictInput):

    # Validate categorical features
    if data.Area not in AREAS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown area: {data.Area}"
        )

    if data.Item not in ITEMS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown crop: {data.Item}"
        )

    # Prepare input data
    X_input = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES
    )

    # Predict crop yield
    prediction = pipeline.predict(X_input)[0]

    # Return prediction
    return PredictOutput(
        Item=data.Item,
        Yield_tons_per_hectare=float(prediction)
    )

@app.post("/recommend", response_model=RecommendOutput)
def recommend(data: ContextInput):

    # Validate area
    if data.Area not in AREAS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown area: {data.Area}"
        )

    # Prepare input data for all crops
    context = data.model_dump()

    X_input = pd.DataFrame(
        [{**context, "Item": item} for item in ITEMS],
        columns=FEATURES
    )

    # Predict yields for all crops
    predictions = pipeline.predict(X_input)

    # Add predictions and sort by decreasing yield
    results = X_input[["Item"]].copy()
    results["Yield_tons_per_hectare"] = predictions

    results = results.sort_values(
        by="Yield_tons_per_hectare",
        ascending=False
    )

    # Return recommendations
    return RecommendOutput(
        recommendations=results.to_dict(orient="records")
    )
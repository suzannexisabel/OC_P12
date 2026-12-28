from pydantic import BaseModel, Field, ConfigDict


class ContextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Area: str = Field(min_length=1)
    pesticides_tonnes: float = Field(ge=0)
    avg_temp: float
    average_rain_fall_mm_per_year: float = Field(ge=0)


class PredictInput(ContextInput):
    Item: str = Field(min_length=1)

class PredictOutput(BaseModel):
    Item: str
    Yield_tons_per_hectare: float


class RecommendOutput(BaseModel):
    recommendations: list[PredictOutput]
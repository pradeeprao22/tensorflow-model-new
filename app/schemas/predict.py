from pydantic import BaseModel, validator
from typing import List

class PredictRequest(BaseModel):
    pixels: List[List[float]]

    @validator("pixels")
    def validate_pixels(cls, v):
        if len(v) != 28:
            raise ValueError(f"Expected 28 rows, got {len(v)}")
        for i, row in enumerate(v):
            if len(row) != 28:
                raise ValueError(f"Row {i} has {len(row)} columns, expected 28")
        return v

class PredictResponse(BaseModel):
    predicted_class: int
    confidence: float
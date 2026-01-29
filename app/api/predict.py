import numpy as np
from fastapi import APIRouter
from app.schemas.predict import PredictRequest, PredictResponse
from app.core.model import load_model

router = APIRouter()

@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    print("RAW REQUEST:", request)
        # return {"received": True}
    model = load_model()

    image = np.array(request.pixels).reshape(1, 28, 28)
    preds = model.predict(image)

    predicted_class = int(preds.argmax())
    confidence = float(preds.max())

    return PredictResponse(
        predicted_class=predicted_class,
        confidence=confidence
    )
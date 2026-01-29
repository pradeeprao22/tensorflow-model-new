from fastapi import FastAPI
from app.api.predict import router as predict_router

app = FastAPI(title="TensorFlow Prediction API")

app.include_router(predict_router)
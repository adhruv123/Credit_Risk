"""FastAPI service: prediction API plus the static web form."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app.predictor import Predictor
from app.schemas import LoanApplication, Prediction

STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()
    yield


app = FastAPI(title="Explainable Credit Risk API", version="2.0.0", lifespan=lifespan)


@app.get("API_URL +/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    """Threshold, test metrics and training-data ranges of the deployed model."""
    return request.app.state.predictor.metadata


@app.post("/predict", response_model=Prediction)
def predict(application: LoanApplication, request: Request):
    return request.app.state.predictor.predict(application)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")

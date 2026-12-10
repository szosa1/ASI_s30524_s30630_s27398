from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from asi_project.api.schemas import PredictRequest, PredictResponse
from asi_project.api.settings import Settings
from asi_project.data import normalize_input
from asi_project.model_package import load_model_package

settings = Settings()
model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    package = load_model_package(settings.model_dir)
    model["package"] = package
    model["version"] = f"{package.metadata['model_name']}@{package.metadata['git_sha'][:7]}"
    yield


app = FastAPI(title="Online Shoppers API", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": model["version"], "persistence": settings.persistence}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    X = normalize_input(pd.DataFrame([request.model_dump()]))
    label = int(model["package"].model.predict(X)[0])
    probability = float(model["package"].model.predict_proba(X)[0, 1])
    return {"label": label, "probability": probability, "model_version": model["version"]}

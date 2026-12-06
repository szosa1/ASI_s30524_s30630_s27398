from contextlib import asynccontextmanager

from fastapi import FastAPI

from asi_project.api.settings import Settings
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

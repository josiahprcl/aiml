import logging, os, pickle
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("api")
MODEL_PATH = os.getenv("MODEL_PATH", "proski_reg.pkl")
state = {}

@asynccontextmanager
async def lifespan(app):
    try:
        with open(MODEL_PATH, "rb") as f:
            state.update(pickle.load(f))
    except FileNotFoundError:
        log.error("Model file missing: %s", MODEL_PATH)
        raise
    yield
    state.clear()

app = FastAPI(title="ProSki Success Prediction API", lifespan=lifespan)

class PredictionInput(BaseModel):
    generic_proski: float = Field(gt=0, le=1)
    candidate_proski: float = Field(ge=0, le=1)
    job_proski: float = Field(gt=0, le=1)

@app.post("/predict")
def predict(d: PredictionInput):
    g, c, j = d.generic_proski, d.candidate_proski, d.job_proski
    x = round(c / g, 4)
    y = round(c / j, 4)
    row = {"Generic ProSki": g, "Candidate ProSki": c, "Job Proski": j,
           "x": x, "y": y, "z": round(x / y, 4) if y else 0.0}
    try:
        score = state["model"].predict(pd.DataFrame([row])[state["features"]])[0]
    except Exception as e:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    return {"score": round(float(score), 4)}

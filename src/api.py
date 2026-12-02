"""FastAPI service: detects room occupancy and returns a home automation action.

The client sends the recent sensor history of a room (e.g. the last hour,
one reading per minute). The service computes the features on that series,
predicts occupancy for the latest reading and suggests an action.

Run:  uvicorn src.api:app --reload      then open http://127.0.0.1:8000/docs
"""
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import add_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    True: joblib.load(ROOT / "models" / "all_sensors.joblib"),
    False: joblib.load(ROOT / "models" / "no_light_sensor.joblib"),
}

app = FastAPI(title="Smart Home Occupancy Detection API", version="1.0")


class Reading(BaseModel):
    date: datetime
    temperature: float = Field(ge=-10, le=50, description="°C")
    humidity: float = Field(ge=0, le=100, description="%")
    co2: float = Field(ge=300, le=5000, description="ppm")
    humidity_ratio: float = Field(ge=0, le=0.03)
    light: Optional[float] = Field(default=None, ge=0, description="lux (optional)")


class Request(BaseModel):
    readings: list[Reading] = Field(min_length=1, description="Recent readings, oldest first")


def action_for(occupied: bool) -> dict:
    if occupied:
        return {"mode": "comfort", "lights": "keep current", "hvac_setpoint_c": 22.0}
    return {"mode": "eco", "lights": "off", "hvac_setpoint_c": 26.0}


@app.get("/health")
def health():
    return {"status": "ok", "models": {("with_light" if k else "without_light"): v["name"]
                                       for k, v in MODELS.items()}}


@app.post("/predict")
def predict(req: Request):
    df = pd.DataFrame([r.model_dump() for r in req.readings]).sort_values("date")
    use_light = df["light"].notna().all()
    art = MODELS[use_light]
    if not use_light:
        df["light"] = 0.0  # not used by the no-light model
    feats = add_features(df)[art["features"]]
    proba = float(art["model"].predict_proba(feats.tail(1))[0, 1])
    occupied = proba >= 0.5
    note = "Less than 15 minutes of history: CO2 trend features are less reliable." if len(df) < 15 else None
    return {
        "occupied": occupied,
        "probability": round(proba, 3),
        "model_used": f"{art['name']} ({'with' if use_light else 'without'} light sensor)",
        "action": action_for(occupied),
        "note": note,
    }

"""Loading and feature engineering for the UCI Occupancy Detection dataset.

Sensors (one reading per minute): temperature, humidity, light, CO2, humidity ratio.
Engineered features:
- co2_slope, co2_slope_15: CO2 change over the last 5 / 15 minutes (people raise CO2)
- co2_above_base: CO2 above its 12-hour rolling minimum (the room's empty baseline)
- temp_above_base: temperature above its 12-hour rolling minimum
- hour, is_weekend: daily routine

The "above baseline" features are relative, so they keep working when the
absolute CO2 or temperature level of the building drifts between weeks.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SENSORS_ALL = ["temperature", "humidity", "light", "co2", "humidity_ratio"]
ENGINEERED = ["co2_slope", "co2_slope_15", "co2_above_base", "temp_above_base", "hour", "is_weekend"]
NO_LIGHT = ENGINEERED  # relative CO2/temperature features + time, no light sensor
TARGET = "occupancy"

BASELINE_WINDOW = "12h"

SPLITS = {"train": "datatraining.txt", "test_1": "datatest.txt", "test_2": "datatest2.txt"}


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / SPLITS[name], index_col=0)
    df.columns = ["date", "temperature", "humidity", "light", "co2", "humidity_ratio", "occupancy"]
    df["date"] = pd.to_datetime(df["date"])
    return add_features(df.sort_values("date").reset_index(drop=True))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # readings are ~1 minute apart; slope in ppm per minute over 5 minutes
    out["co2_slope"] = out["co2"].diff(5).fillna(0) / 5
    out["co2_slope_15"] = out["co2"].diff(15).fillna(0) / 15
    rolling = out.set_index("date")[["co2", "temperature"]].rolling(BASELINE_WINDOW, min_periods=1).min()
    out["co2_above_base"] = out["co2"].values - rolling["co2"].values
    out["temp_above_base"] = out["temperature"].values - rolling["temperature"].values
    out["hour"] = out["date"].dt.hour
    out["is_weekend"] = (out["date"].dt.dayofweek >= 5).astype(int)
    return out

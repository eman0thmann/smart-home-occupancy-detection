from fastapi.testclient import TestClient

from src.api import app
from src.features import load_split

client = TestClient(app)


def window(df, end_idx, minutes=60, light=True):
    rows = df.iloc[max(0, end_idx - minutes + 1): end_idx + 1]
    cols = ["date", "temperature", "humidity", "co2", "humidity_ratio"] + (["light"] if light else [])
    out = rows[cols].copy()
    out["date"] = out["date"].astype(str)
    return {"readings": out.to_dict(orient="records")}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_occupied_and_empty_room_with_light():
    df = load_split("test_1")
    occ_idx = df.index[df.occupancy == 1][200]
    empty_idx = df.index[(df.occupancy == 0) & (df.hour == 3)][30]  # middle of the night
    assert client.post("/predict", json=window(df, occ_idx)).json()["occupied"] is True
    out = client.post("/predict", json=window(df, empty_idx)).json()
    assert out["occupied"] is False and out["action"]["lights"] == "off"


def test_without_light_uses_co2_model():
    df = load_split("test_1")
    occ_idx = df.index[df.occupancy == 1][200]
    out = client.post("/predict", json=window(df, occ_idx, light=False)).json()
    assert "without light" in out["model_used"]


def test_short_history_warning():
    df = load_split("test_1")
    assert client.post("/predict", json=window(df, 100, minutes=5)).json()["note"] is not None


def test_invalid_reading_rejected():
    bad = {"readings": [{"date": "2015-02-03T10:00:00", "temperature": 21, "humidity": 25,
                         "co2": 50, "humidity_ratio": 0.004}]}
    assert client.post("/predict", json=bad).status_code == 422

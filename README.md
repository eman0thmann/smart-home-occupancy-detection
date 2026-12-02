# Smart Home Occupancy Detection

Detects whether a room is occupied from environmental sensors (CO₂, temperature, humidity, light) and returns a **home automation action**: eco mode (lights off, HVAC setback) when the room is empty, comfort mode when it is occupied. This is the logic behind demand-controlled lighting and HVAC in smart homes and BMS.

Two models are provided:
- **With light sensor**: highest accuracy.
- **Without light sensor**: uses only CO₂/temperature trends, for rooms that have a CO₂ sensor (common in HVAC) but no light sensor, or where daylight makes the light sensor unreliable.

**Stack:** Python, Pandas, Scikit-learn, Matplotlib, FastAPI, Pytest

![One test day](reports/figures/test_day.png)

## Results

Training data is one week; the two test sets are **other days** (before and after), so this is a time-based evaluation, not a random split.

| Model | Sensors | Test 1 F1 | Test 2 F1 | Test 2 Accuracy |
|---|---|---|---|---|
| **Logistic Regression** | **all (incl. light)** | **0.971** | **0.979** | **0.991** |
| Random Forest | all (incl. light) | 0.948 | 0.960 | 0.983 |
| KNN | all (incl. light) | 0.951 | 0.824 | 0.922 |
| Decision Tree | all (incl. light) | 0.837 | 0.844 | 0.936 |
| **Logistic Regression** | **no light** | **0.872** | **0.716** | **0.869** |
| KNN | no light | 0.871 | 0.712 | 0.858 |
| Random Forest | no light | 0.902 | 0.666 | 0.847 |
| Decision Tree | no light | 0.940 | 0.527 | 0.715 |

## Dataset

[Occupancy Detection dataset](https://archive.ics.uci.edu/dataset/357/occupancy+detection) (UCI; Candanedo & Feldheim, *Energy and Buildings*, 2016): ~20,500 one-minute readings from an office room, with ground-truth occupancy from time-stamped pictures. Split by the authors into training (Feb 4–10), test 1 (Feb 2–4) and test 2 (Feb 11–18).

## Approach and what I learned

1. **Light is the strongest signal.** With the light sensor, even Logistic Regression reaches F1 0.98 on the later week.
2. **Without light, absolute sensor values don't transfer between weeks.** In test 2 the empty-room CO₂ baseline is ~590 ppm vs ~450 ppm during training, and humidity is higher. Models trained on absolute CO₂/humidity dropped to **F1 ≈ 0.57** on test 2.
3. **Relative features fixed most of that drift.** I replaced absolute values with:
   - `co2_above_base`: CO₂ above its 12-hour rolling minimum (the room's empty baseline)
   - `temp_above_base`: the same for temperature
   - `co2_slope`, `co2_slope_15`: CO₂ trend over 5 and 15 minutes (people breathing raise CO₂)
   - `hour`, `is_weekend`

   This raised the no-light model on test 2 from **0.57 to 0.72 F1**.
4. **The simplest model generalized best.** Decision Tree scored highest on test 1 (0.94) but collapsed on test 2 (0.53): it memorized the training week's levels. Logistic Regression was the most stable.
5. **Practical conclusion:** for reliable automation, fuse CO₂ with a light or motion sensor. CO₂ alone is useful but lags (CO₂ rises a few minutes after people enter), as the figure above shows.

## API

```bash
uvicorn src.api:app --reload      # docs at http://127.0.0.1:8000/docs
```

`POST /predict` takes the room's recent readings (e.g. the last 60 minutes, oldest first). If every reading has `light`, the light model is used; otherwise the CO₂ model.

```json
{"readings": [
  "... 59 earlier readings ...",
  {"date": "2015-02-02T18:02:00", "temperature": 22.39, "humidity": 24.91, "co2": 782.8, "humidity_ratio": 0.00417, "light": 418.6}
]}
```

Response (real output for a 60-minute window from test 1):

```json
{
  "occupied": true,
  "probability": 0.771,
  "model_used": "Logistic Regression (with light sensor)",
  "action": {"mode": "comfort", "lights": "keep current", "hvac_setpoint_c": 22.0},
  "note": null
}
```

## Run locally

```bash
pip install -r requirements.txt
python -m src.train
pytest -q
```

## Project structure

```
├── data/                 # UCI occupancy data (train, test 1, test 2)
├── src/
│   ├── features.py       # loading + relative CO2/temperature features
│   ├── train.py          # 4 models x 2 sensor sets, time-based evaluation
│   └── api.py            # FastAPI: occupancy + automation action
├── models/               # all_sensors.joblib, no_light_sensor.joblib
├── reports/              # metrics.json + figures
└── tests/
```

## Limitations

- One office room in one season; a real deployment needs data from the target building.
- The automation action uses fixed example setpoints. In a real system they would come from the BMS schedule and user comfort settings.

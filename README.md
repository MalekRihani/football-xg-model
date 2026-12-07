# Football Expected Goals (xG) Model

An expected-goals model trained on **5,606 open-play shots** from the FIFA World Cups 2018 & 2022 and UEFA Euros 2020 & 2024 ([StatsBomb Open Data](https://github.com/statsbomb/open-data)). It estimates the probability that a shot becomes a goal.

**Stack:** Python · Pandas · Scikit-learn · XGBoost · Matplotlib

## Approach
- **Data:** shot events downloaded from StatsBomb Open Data (penalties excluded).
- **Features:** distance to goal, shooting angle (how wide the goal mouth looks from the shot location), header, first-time shot, under pressure, direct free kick, counter-attack, set-piece origin.
- **Validation:** train/test split **by match** (25% of matches held out), so shots from the same game never leak between sets.
- **Models:** logistic regression and XGBoost, benchmarked against StatsBomb's own professional xG model.

## Results (held-out matches)

| Model | ROC AUC | Log loss | Brier |
|---|---|---|---|
| Logistic regression | 0.786 | 0.253 | 0.071 |
| XGBoost | 0.780 | 0.252 | 0.071 |
| StatsBomb xG (reference) | 0.828 | 0.231 | 0.065 |

With only 8 simple features, the model gets reasonably close to the professional reference; the gap comes mostly from information StatsBomb uses and this model does not (goalkeeper and defender positions at the moment of the shot).

Running the script also saves `figures/xg_map.png` (xG by shot location) and `figures/calibration.png` (predicted vs observed goal rate).

## Run it
```bash
pip install -r requirements.txt
python train.py
```

## Next steps
- Add freeze-frame features (goalkeeper position, defenders between ball and goal).
- Aggregate xG per player and team to compare finishing over/under-performance.

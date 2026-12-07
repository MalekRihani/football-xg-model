"""Download shots from StatsBomb Open Data and build a feature table."""
import json
import math
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = Path(__file__).resolve().parent / "data_cache"

# (competition_id, season_id): men's international tournaments
COMPETITIONS = {
    (43, 106): "FIFA World Cup 2022",
    (43, 3): "FIFA World Cup 2018",
    (55, 282): "UEFA Euro 2024",
    (55, 43): "UEFA Euro 2020",
}

GOAL_X, GOAL_Y, POST_HALF_WIDTH = 120.0, 40.0, 3.66


def fetch_json(path: str):
    local = CACHE / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{path}") as r:
            local.write_bytes(r.read())
    return json.loads(local.read_text(encoding="utf-8"))


def shot_angle(x: float, y: float) -> float:
    """Angle (radians) under which the shooter sees the goal mouth."""
    a = math.atan2(POST_HALF_WIDTH * 2 * (GOAL_X - x),
                   (GOAL_X - x) ** 2 + (y - GOAL_Y) ** 2 - POST_HALF_WIDTH ** 2)
    return a if a >= 0 else a + math.pi


def shot_rows(match: dict, competition: str):
    for ev in fetch_json(f"events/{match['match_id']}.json"):
        if ev["type"]["name"] != "Shot":
            continue
        shot = ev["shot"]
        if shot["type"]["name"] == "Penalty":
            continue  # penalties are modelled separately
        x, y = ev["location"][:2]
        yield {
            "competition": competition,
            "match_id": match["match_id"],
            "x": x,
            "y": y,
            "distance": math.hypot(GOAL_X - x, GOAL_Y - y),
            "angle": shot_angle(x, y),
            "header": int(shot["body_part"]["name"] == "Head"),
            "first_time": int(shot.get("first_time", False)),
            "under_pressure": int(ev.get("under_pressure", False)),
            "free_kick": int(shot["type"]["name"] == "Free Kick"),
            "from_counter": int(ev["play_pattern"]["name"] == "From Counter"),
            "from_set_piece": int(ev["play_pattern"]["name"] in
                                  {"From Corner", "From Free Kick", "From Throw In"}),
            "statsbomb_xg": shot.get("statsbomb_xg"),
            "goal": int(shot["outcome"]["name"] == "Goal"),
        }


def build_dataset() -> pd.DataFrame:
    rows = []
    for (cid, sid), name in COMPETITIONS.items():
        matches = fetch_json(f"matches/{cid}/{sid}.json")
        for m in matches:
            rows.extend(shot_rows(m, name))
        print(f"{name}: {len(matches)} matches")
    return pd.DataFrame(rows)


from collections import defaultdict, deque

import numpy as np
import pandas as pd

from config.settings import START_YEAR


FEATURES = [
    "driver_finish_5",
    "driver_points_5",
    "driver_win_rate_5",
    "driver_podium_rate_5",
    "team_points_5",
    "team_win_rate_5",
    "circuit_finish_3",
    "circuit_win_rate_3",
    "driver_history_count",
    "grid",
    "circuit_grid_avg_finish"
]


# Archivi storici utilizzati per calcolare le features.
drivers = defaultdict(lambda: deque(maxlen=5))
teams = defaultdict(lambda: deque(maxlen=5))
circuits = defaultdict(lambda: deque(maxlen=3))
circuit_grid = defaultdict(lambda: defaultdict(list))


def avg(records, column):
    return (
        float(np.mean([r[column] for r in records]))
        if records else np.nan
    )


def get_circuit_grid_avg_finish(circuit, grid):
    historical_results = circuit_grid[circuit][grid]

    if not historical_results:
        return np.nan

    return float(np.mean(historical_results))


def features(driver, team, circuit, grid):
    d = drivers[driver]
    t = teams[team]
    c = circuits[(driver, circuit)]

    avg_grid_finish = get_circuit_grid_avg_finish(circuit, grid)

    return dict(zip(FEATURES, [
        avg(d, "finish"),
        avg(d, "points"),
        avg(d, "win"),
        avg(d, "podium"),
        avg(t, "points"),
        avg(t, "win"),
        avg(c, "finish"),
        avg(c, "win"),
        len(d),
        grid,
        avg_grid_finish
    ]))


def build_training_table(history):
    drivers.clear()
    teams.clear()
    circuits.clear()
    circuit_grid.clear()

    rows = []

    for (season, rnd), race in history.groupby(
        ["season", "round"], sort=True
    ):

        # Calcolo le features prima di aggiornare gli archivi.
        for _, r in race.iterrows():
            grid = float(r["grid"])

            rows.append({
                **features(
                    r.driverId,
                    r.constructorId,
                    r.circuitId,
                    grid
                ),
                "season": int(season),
                "round": int(rnd),
                "race_id": f"{season}-{rnd}",
                "raceName": r.raceName,
                "circuitId": r.circuitId,
                "driverId": r.driverId,
                "driver": f"{r.givenName} {r.familyName}",
                "won": int(r.position == 1)
            })

        # Aggiorno lo storico dei piloti e dei circuiti.
        for _, r in race.iterrows():
            record = {
                "finish": float(r.position),
                "points": float(r.points),
                "win": int(r.position == 1),
                "podium": int(r.position <= 3)
            }

            drivers[r.driverId].append(record)
            circuits[(r.driverId, r.circuitId)].append(record)

        # Aggiorno lo storico delle squadre.
        for team, team_race in race.groupby("constructorId"):
            teams[team].append({
                "points": float(team_race.points.sum()),
                "win": int(team_race.position.eq(1).any())
            })

        # Aggiorno lo storico delle posizioni di partenza
        # per ogni circuito.
        for _, r in race.iterrows():
            grid = float(r["grid"])

            circuit_grid[r.circuitId][grid].append(
                float(r.position)
            )

    data = pd.DataFrame(rows)

    data = data.loc[data.season > START_YEAR].copy()

    return data



import fastf1
import pandas as pd

from config.settings import (
    TARGET_YEAR,
    TARGET_ROUND,
    TARGET_CIRCUIT,
    OUTPUT_DIR
)
from data.data_collector import retry
from features.feature_engineering import FEATURES, features


# recupera la griglia di partenza tramite FastF1
def get_grid(year, event):

    quali = retry(
        lambda: fastf1.get_session(year, event, "Q")
    )

    quali.load()

    grid = quali.results[
        ["DriverId", "Position"]
    ].copy()

    grid = grid.rename(columns={
        "DriverId": "driverId",
        "Position": "grid"
    })

    grid["grid"] = pd.to_numeric(
        grid["grid"],
        errors="coerce"
    )

    return grid

# prepara i piloti della gara target e calcola le features necessarie per il modello
def prepare_prediction_field(history):

    # Recupero i partecipanti dall'ultima gara disponibile.
    latest = history.loc[
        history["raceDate"].eq(history["raceDate"].max())
    ].copy()

    entries = latest[
        [
            "driverId",
            "constructorId",
            "constructorName",
            "givenName",
            "familyName"
        ]
    ].copy()

    # Creo il nome completo del pilota.
    entries["driver"] = (
        entries["givenName"] + " " + entries["familyName"]
    )

    # Rinomino il team e mantengo le colonne necessarie.
    entries = entries.rename(
        columns={"constructorName": "team"}
    )[
        ["driverId", "constructorId", "driver", "team"]
    ]

    # Controllo che i partecipanti siano validi.
    assert entries["driverId"].is_unique
    assert len(entries) >= 18

    assert entries[
        ["driverId", "constructorId", "driver", "team"]
    ].notna().all().all()

    # Recupero la griglia di partenza.
    grid = get_grid(TARGET_YEAR, TARGET_ROUND)

    # Associo a ogni pilota la propria posizione in griglia.
    entries = entries.merge(
        grid[["driverId", "grid"]],
        on="driverId",
        how="left"
    )

    assert entries["grid"].notna().all(), (
        "Missing grid positions for one or more drivers."
    )

    # Calcolo le features per ogni pilota.
    input_rows = []

    for _, r in entries.iterrows():

        row = features(
            r["driverId"],
            r["constructorId"],
            TARGET_CIRCUIT,
            r["grid"]
        )

        input_rows.append(row)

    inputs = pd.DataFrame(input_rows)

    # Unisco le features alle informazioni dei piloti.
    field = pd.concat(
        [
            entries.reset_index(drop=True),
            inputs.reset_index(drop=True)
        ],
        axis=1
    )

    return field


# calcola la prediction della gara
def predict_race(field, fitted_model):

    result = field[
        ["driverId", "driver", "team", "grid"]
    ].copy()

    # Calcolo i punteggi originali del modello.
    scores = fitted_model.predict_proba(
        field[FEATURES]
    )[:, 1]

    result["raw_score"] = scores

    # Normalizzo i punteggi rispetto a tutti i partecipanti.
    result["win_score"] = scores / scores.sum()

    # Ordino i piloti dal punteggio più alto al più basso.
    result = result.sort_values(
        "win_score",
        ascending=False
    ).reset_index(drop=True)

    result.insert(
        0,
        "position",
        range(1, len(result) + 1)
    )

    return result


# salva la top10 della previsione in formato CSV
def save_prediction(prediction):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR /
        f"abu_dhabi_{TARGET_YEAR}_prediction.csv"
    )

    prediction.head(10).to_csv(
        output_file,
        index=False
    )

    print(f"Prediction salvata in: {output_file}")

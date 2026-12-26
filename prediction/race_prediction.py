import fastf1
import pandas as pd
import matplotlib.pyplot as plt

from config.settings import (
    TARGET_YEAR,
    OUTPUT_DIR
)
from data.data_collector import retry
from features.feature_engineering import FEATURES, features


# Recupera la griglia di partenza tramite FastF1.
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


# Prepara i piloti della gara target e calcola le features necessarie per il modello.
def prepare_prediction_field(history, target_circuit, target_round):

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

    # Recupero la griglia di partenza della gara selezionata.
    grid = get_grid(TARGET_YEAR, target_round)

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
            target_circuit,
            r["grid"]
        )

        input_rows.append(row)

    inputs = pd.DataFrame(input_rows)

    # Unisco le features alle informazioni dei piloti.
    field = pd.concat(
        [
            entries.drop(columns=["grid"]).reset_index(drop=True),
            inputs.reset_index(drop=True)
        ],
        axis=1
    )

    return field


# Calcola la prediction della gara.
def predict_race(field, fitted_model):

    result = field[
        ["driverId", "driver", "team", "grid"]
    ].copy()

    # Calcolo i punteggi del modello.
    scores = fitted_model.predict_proba(
        field[FEATURES]
    )[:, 1]

    # Normalizzo i punteggi e li converto in percentuale.
    result["win_score"] = (
        scores / scores.sum() * 100
    )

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


# Salva la top 10 della previsione in formato CSV.
def save_prediction(prediction, target_circuit):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR /
        f"{target_circuit}_{TARGET_YEAR}_prediction.csv"
    )

    prediction.head(10).to_csv(
        output_file,
        index=False
    )

    print(f"Prediction salvata in: {output_file}")


# Crea e salva un grafico a barre orizzontali della previsione.
def save_prediction_chart(prediction, target_circuit):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    top10 = prediction.head(10).sort_values(
        "win_score",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        top10["driver"],
        top10["win_score"]
    )

    # Aggiungo i valori percentuali accanto alle barre.
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_title(
        f"Predicted Race Results - {target_circuit.replace('_', ' ').title()} {TARGET_YEAR}"
    )

    ax.set_xlabel("Relative win score (%)")
    ax.set_ylabel("Driver")

    ax.set_xlim(
        0,
        top10["win_score"].max() * 1.15
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR /
        f"results_predicted_{target_circuit}_{TARGET_YEAR}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Grafico della prediction salvato in: {output_file}")


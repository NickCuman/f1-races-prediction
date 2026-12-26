import pandas as pd

from config.settings import (
    START_YEAR,
    TARGET_YEAR,
    TARGET_CIRCUIT,
    TEST_YEAR
)

from data.data_collector import api, retry, season_results
from data.data_preparation import prepare_history

from features.feature_engineering import (
    FEATURES,
    build_training_table
)

from models.xgboost_model import new_model

from prediction.race_prediction import (
    prepare_prediction_field,
    predict_race,
    save_prediction,
    save_prediction_chart
)


def main():

    # 1. Recupero il calendario della stagione target.
    print("\nRECUPERO CALENDARIO")

    schedule = retry(
        lambda: api.get_race_schedule(season=TARGET_YEAR)
    )

    target_event = schedule.loc[
        schedule["circuitId"].eq(TARGET_CIRCUIT)
    ]

    assert len(target_event) == 1, (
        "Target circuit not found or duplicated in the calendar."
    )

    target = target_event.iloc[0]
    target_circuit = TARGET_CIRCUIT
    target_round = int(target["round"])

    target_date = (
        pd.to_datetime(target["raceDate"])
        .tz_localize(None)
        .normalize()
    )

    print(f"Gara target: {target['raceName']}")
    print(f"Data: {target_date.date()}")

    # 2. Recupero i risultati delle stagioni storiche.
    print("\nRECUPERO RISULTATI")

    seasons = range(START_YEAR, TARGET_YEAR + 1)

    raw = pd.concat(
        [season_results(year) for year in seasons],
        ignore_index=True
    )

    print(f"Risultati recuperati: {len(raw)}")

    # 3. Preparo lo storico delle gare.
    print("\nPREPARAZIONE DATI")

    history = prepare_history(raw, target_date)

    print(f"Gare disponibili: {history.groupby(['season', 'round']).ngroups}")
    print(f"Ultima gara: {history['raceName'].iloc[-1]}")

    # 4. Costruisco la tabella delle features.
    print("\nFEATURE ENGINEERING")

    data = build_training_table(history)

    print(f"Osservazioni: {len(data)}")
    print(f"Features: {len(FEATURES)}")

    # 5. Divido i dati in training e test set.
    print("\nTRAINING E TEST")

    train = data.loc[data["season"] < TEST_YEAR]
    test = data.loc[data["season"] == TEST_YEAR].copy()

    assert train["race_id"].nunique() >= 30
    assert test["race_id"].nunique() >= 10

    assert set(train["race_id"]).isdisjoint(
        test["race_id"]
    )

    print(
        f"TRAIN: {train['season'].min()}–"
        f"{train['season'].max()} | "
        f"{train['race_id'].nunique()} gare"
    )

    print(
        f"TEST: {TEST_YEAR} | "
        f"{test['race_id'].nunique()} gare"
    )

    # 6. Addestro il modello per la valutazione.
    evaluation_model = new_model()

    evaluation_model.fit(
        train[FEATURES],
        train["won"]
    )

    print("\nTraining completato.")

    # 7. Valuto le previsioni sulla stagione di test.
    test["raw_score"] = evaluation_model.predict_proba(
        test[FEATURES]
    )[:, 1]

    test["win_score"] = (
        test["raw_score"]
        / test.groupby("race_id")["raw_score"].transform("sum")
    )

    picks = test.loc[
        test.groupby("race_id")["win_score"].idxmax()
    ]

    correct_predictions = int(picks["won"].sum())
    total_races = len(picks)

    print("\nRISULTATI DEL TEST")

    print(
        f"Vincitori indovinati: "
        f"{correct_predictions}/{total_races}"
    )

    print(
        f"Accuratezza: "
        f"{correct_predictions / total_races:.2%}"
    )

    # 8. Addestro il modello definitivo su tutti i dati disponibili.
    print("\nADDESTRAMENTO MODELLO FINALE")

    final_model = new_model()

    final_model.fit(
        data[FEATURES],
        data["won"]
    )

    print("Modello finale addestrato.")

    # 9. Preparo i piloti della gara target.
    print("\nPREPARAZIONE GARA TARGET")

    field = prepare_prediction_field(
        history,
        target_circuit,
        target_round
    )

    # 10. Calcolo la previsione.
    prediction = predict_race(field, final_model)

    print("\nPREVISIONE FINALE")

    print(
        prediction.head(10).to_string(
            index=False,
            formatters={
                "win_score": "{:.2f}%".format
            }
        )
    )

    # 11. Salvo la previsione.
    save_prediction(prediction, target_circuit)

    # 12. Salvo il grafico
    save_prediction_chart(prediction, target_circuit)


if __name__ == "__main__":
    main()


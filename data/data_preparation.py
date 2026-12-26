import pandas as pd

# Prepara i risultati storici ed esclude le gare successive alla data della gara target.
def prepare_history(raw, target_date):

    # Converto raceDate in datetime e rimuovo il fuso orario.
    raw = raw.copy()
    raw["raceDate"] = pd.to_datetime(raw["raceDate"]).dt.tz_localize(None)

    # Mantengo solamente le gare precedenti alla gara target.
    history = raw.loc[raw["raceDate"] < target_date].copy()

    # Controllo che siano disponibili risultati storici.
    if history.empty:
        raise ValueError(
            "No historical race results available before the target date."
        )

    # Converto posizioni e punti in valori numerici.
    history["position"] = pd.to_numeric(history["position"], errors="raise")
    history["points"] = pd.to_numeric(history["points"], errors="raise")

    # Ordino cronologicamente i risultati.
    history = history.sort_values(
        ["raceDate", "season", "round", "position"]
    )

    # Controllo che non ci siano risultati duplicati.
    assert not history.duplicated(
        ["season", "round", "driverId"]
    ).any(), "Duplicate driver results detected."

    # Controllo il numero di partecipanti e di vincitori per gara.
    #race_checks = history.groupby(["season", "round"]).agg(
    #    entrants=("driverId", "size"),
    #    winners=("position", lambda s: s.eq(1).sum())
    #)
    race_checks = history.groupby(["season", "round"]).agg(
        raceName=("raceName", "first"),
        entrants=("driverId", "size"),
        winners=("position", lambda s: s.eq(1).sum())
    )

    # Individuo le gare con meno di 18 partecipanti.
    incomplete_races = race_checks.loc[
        race_checks["entrants"] < 18
        ]

    print("\nGARE CON MENO DI 18 PARTECIPANTI:")
    print(incomplete_races.to_string())


    assert race_checks["entrants"].ge(18).all(), (
        "Incomplete race data detected."
    )

    assert race_checks["winners"].eq(1).all(), (
        "Each race must have exactly one winner."
    )

    return history


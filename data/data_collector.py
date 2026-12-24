from datetime import datetime, timezone
import time

import pandas as pd
from fastf1.ergast import Ergast

from config.settings import CACHE_DIR, ERGAST_LIMIT


api = Ergast(limit=ERGAST_LIMIT)


# funzione che esegue tentativi ripetuti in caso di errore e gestisce l'errore Too Many Requests.
def retry(fn):

    for attempt in range(5):
        try:
            return fn()

        except Exception as e:
            if attempt == 4:
                raise

            if "Too Many Requests" in str(e):
                wait = 30 * (2 ** attempt)
            else:
                wait = 2 ** (attempt + 1)

            print(f"Errore: {e}")
            print(f"Nuovo tentativo tra {wait} secondi...")

            time.sleep(wait)

    raise RuntimeError("Numero massimo di tentativi raggiunto.")


# recupera i risultati di una stagione tramite Ergast
def season_results(year):

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cache_file = CACHE_DIR / (
        f"results_{year}_{datetime.now(timezone.utc):%Y%m%d}.csv"
    )

    if cache_file.exists():
        print(f"Caricamento risultati {year} dalla cache...")
        return pd.read_csv(cache_file, parse_dates=["raceDate"])

    print(f"Recupero risultati della stagione {year}...")

    chunks = []
    received = 0

    page = retry(lambda: api.get_race_results(season=year))

    while page is not None:

        for frame in page.content:
            if frame.empty:
                continue

            frame = frame.copy()

            frame["season"] = year
            frame["round"] = page.description["round"]
            frame["raceDate"] = page.description["raceDate"]
            frame["circuitId"] = page.description["circuitId"]
            frame["raceName"] = page.description["raceName"]

            chunks.append(frame)

            received += len(frame)

        if received >= page.total_results:
            break

        try:
            page = retry(page.get_next_result_page)

        except ValueError as e:
            if "No more data" in str(e):
                break
            raise

    if not chunks:
        raise ValueError(f"Nessun risultato trovato per la stagione {year}.")

    results = pd.concat(chunks, ignore_index=True)

    results = results.drop_duplicates(
        subset=["season", "round", "driverId"]
    )

    results.to_csv(cache_file, index=False)

    print(f"Risultati {year} salvati nella cache.")

    return results
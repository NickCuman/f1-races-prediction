from datetime import datetime, timezone
import time

import fastf1
import pandas as pd
from fastf1.ergast import Ergast

from config.settings import CACHE_DIR, ERGAST_LIMIT


# Inizializzo la cache interna di FastF1.
FASTF1_CACHE_DIR = CACHE_DIR / "fastf1"
FASTF1_CACHE_DIR.mkdir(parents=True, exist_ok=True)

fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))


api = Ergast(limit=ERGAST_LIMIT)


# Esegue tentativi ripetuti in caso di errori recuperabili.
def retry(fn):

    for attempt in range(5):
        try:
            return fn()

        except ValueError:
            raise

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


# Recupera i risultati di una stagione tramite Ergast.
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

        for i, frame in enumerate(page.content):

            if frame.empty:
                continue

            frame = frame.copy()

            # Recupero i metadati della gara corrispondente.
            metadata = page.description.iloc[i]

            frame["season"] = year
            frame["round"] = metadata["round"]
            frame["raceDate"] = metadata["raceDate"]
            frame["circuitId"] = metadata["circuitId"]
            frame["raceName"] = metadata["raceName"]

            chunks.append(frame)

            received += len(frame)

        # Controllo se tutte le pagine sono state recuperate.
        if page.is_complete:
            break

        try:
            page = retry(page.get_next_result_page)

        except ValueError as e:
            if "No more data after this response" in str(e):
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
    print(f"Risultati piloti recuperati: {received}")

    return results

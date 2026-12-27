# F1 Race Prediction
[🇬🇧 Click here for English version](README_EN.md)

Progetto di Machine Learning sviluppato in Python, con 
l'obiettivo di prevedere il vincitore dei Gran Premi 
di Formula 1 attraverso l'analisi dei risultati storici 
e delle prestazioni di piloti e squadre.

## 1. Panoramica del progetto
L'obiettivo del progetto è quindi prevedere il pilota con 
maggiori possibilità di vincere un Gran Premio di Formula 1, 
utilizzando i risultati delle gare precedenti e le prestazioni 
di piloti e squadre.
La pipeline combina diverse fasi: raccolta dei dati, 
preparazione del dataset, feature engineering, addestramento 
di un modello di Machine Learning e generazione della 
previsione finale.

Il circuito e la stagione della gara da prevedere possono 
essere modificati attraverso il file di configurazione, 
consentendo di applicare il modello a differenti Gran Premi.

La configurazione attuale è impostata sull'ultimo evento della
stagione 2026, ovvero il Gran Premio di Abu Dhabi 2026, 
disputato sul circuito di Yas Marina.

## 2. Fonti dei dati
Il progetto utilizza due principali strumenti per il recupero dei dati della Formula 1.

### 2.1 Jolpica-F1 API (compatibile con Ergast)
Il progetto utilizza **l'API Jolpica-F1** per recuperare i risultati storici delle gare di Formula 1.

Jolpica-F1 è il successore di **_Ergast Motor Racing 
Database (Ergast MRD)_**, un database pubblico che per 
anni ha fornito statistiche e risultati storici della 
Formula 1 attraverso _un'API (Application Programming 
Interface)_, consentendo alle applicazioni di accedere 
automaticamente ai dati.
Dopo la dismissione del servizio originale Ergast 
nel 2025, _Jolpica-F1_ ne ha raccolto l'eredità, 
mantenendo la compatibilità con la sua _API_.

Nel progetto, l'accesso avviene tramite la classe 
_Ergast_ della libreria FastF1, mantenuta per compatibilità 
con il sistema originale ma utilizzata per interrogare 
Jolpica-F1.

**Riferimenti:**
- [Jolpica-F1 – Documentazione API](https://api.jolpi.ca/ergast/f1/): documentazione degli endpoint disponibili e delle modalità di accesso ai dati storici della Formula 1.
- [FastF1 – Documentazione Jolpica-F1 API](https://docs.fastf1.dev/api_reference/jolpica.html): spiega come FastF1 integra e utilizza l'API Jolpica-F1 attraverso la classe `Ergast`.

### 2.2 FastF1
FastF1 è una libreria Python dedicata al recupero e 
all'analisi dei dati della Formula 1.

Nel progetto viene utilizzata anche per recuperare le 
informazioni relative alle sessioni di qualifica del 
Gran Premio selezionato, che poi saranno utilizzate come una 
delle _feature_ per il modello di previsione.

FastF1 mette inoltre a disposizione un sistema di cache 
che permette di ridurre i download ripetuti.

**Riferimenti:**
- [Fast F1 - Documentazione Ufficiale](https://docs.fastf1.dev/). Documentazione generale della libreria FastF1: installazione, utilizzo, sessioni, risultati, telemetria e altre funzionalità.

## 3. Funzionamento del progetto
Il progetto è organizzato in una pipeline modulare, nella quale ogni componente svolge una specifica fase del processo.

### 3.1 Raccolta dei dati
I risultati storici vengono recuperati stagione per stagione 
attraverso l'interfaccia compatibile con Ergast fornita da 
FastF1.
I dati raccolti comprendono risultati dei piloti, 
informazioni sui costruttori, date delle gare, 
identificativi dei circuiti e punti conquistati.

I risultati vengono salvati localmente in formato CSV, 
così da evitare di ripetere inutilmente le richieste API.


### 3.2 Preparazione dei dati
I dataset delle diverse stagioni vengono combinati in un 
unico DataFrame.

La fase di preparazione comprende:
- Conversione delle colonne nei rispettivi tipi di dato.
- Esclusione delle gare successive alla data del Gran Premio da prevedere.
- Controllo della presenza di risultati duplicati.
- Verifica della completezza dei risultati delle gare.
In questo modo il modello utilizza esclusivamente informazioni disponibili prima della gara target.

### 3.3 Feature Engineering
Fase che trasforma i dati storici in variabili numeriche che descrivono le prestazioni dei piloti, delle squadre e dei circuiti.

Le feature vengono calcolate progressivamente, gara dopo gara. Per ogni Gran Premio, infatti, le variabili vengono calcolate prima di aggiornare gli archivi storici con i risultati della gara stessa.
Questo approccio evita il _data leakage_, impedendo che informazioni relative a una gara vengano utilizzate per calcolare le feature della medesima gara.

Attualmente il modello utilizza 11 _features:_

| Feature | Descrizione |
|---|---|
| `driver_finish_5` | Posizione media ottenuta dal pilota nelle ultime 5 gare. |
| `driver_points_5` | Media dei punti conquistati dal pilota nelle ultime 5 gare. |
| `driver_win_rate_5` | Percentuale di vittorie del pilota nelle ultime 5 gare. |
| `driver_podium_rate_5` | Percentuale di piazzamenti sul podio del pilota nelle ultime 5 gare. |
| `team_points_5` | Media dei punti conquistati dalla squadra nelle ultime 5 gare. |
| `team_win_rate_5` | Percentuale di gare vinte dalla squadra nelle ultime 5 gare. |
| `circuit_finish_3` | Posizione media ottenuta dal pilota nelle ultime 3 partecipazioni al circuito. |
| `circuit_win_rate_3` | Percentuale di vittorie del pilota nelle ultime 3 partecipazioni al circuito. |
| `driver_history_count` | Numero di risultati storici disponibili per il pilota. |
| `grid` | Posizione di partenza del pilota, ricavata dai risultati delle qualifiche del Gran Premio target. |
| `circuit_grid_avg_finish` | Posizione finale media storicamente ottenuta dai piloti partiti dalla stessa posizione in griglia sul circuito. |


### 3.4 Addestramento del modello
Il progetto utilizza un **XGBoost Classifier**, un algoritmo di _Machine Learning_ basato sul _gradient boosting_ di alberi decisionali.

Il modello affronta un problema di classificazione binaria:
- 1: il pilota ha vinto la gara.
- 0: il pilota non ha vinto la gara.
Il dataset di addestramento viene costruito utilizzando le feature precedentemente calcolate.

Il modello, attualmente, viene valutato attraverso una suddivisione temporale dei dati:
- **_Training set:_** stagioni precedenti al 2025.
- **_Test set:_** stagione 2025.

Nel test sulla stagione 2025, il modello ha individuato correttamente il vincitore in 11 gare su 24, ottenendo una _Top-1 Accuracy_ del 45,83%.

Dopo la valutazione, viene addestrato un modello finale utilizzando tutti i dati storici disponibili prima della gara target.

### 3.5 Generazione della previsione
Una volta addestrato il modello finale, vengono preparati 
i partecipanti alla gara target e calcolate le rispettive 
_feature_.

Il modello assegna a ciascun pilota uno score che 
rappresenta la sua competitività relativa rispetto agli 
altri partecipanti alla gara. Gli score vengono 
successivamente normalizzati su una scala percentuale, 
con un totale pari al 100%.

I piloti vengono quindi ordinati in base allo score ottenuto, generando una classifica previsionale.

**Nota:** i valori percentuali rappresentano score relativi del modello e non probabilità calibrate di vittoria. La normalizzazione al 100% permette di confrontare più facilmente i punteggi dei piloti all'interno della stessa gara.

### 3.6 Generazione degli output
Il progetto genera due file di output:
- Un file CSV contenente i primi 10 piloti previsti e i rispettivi score relativi.
- Un grafico PNG che rappresenta visivamente i primi 10 piloti della previsione.

I nomi dei file includono l'identificativo del circuito target e la stagione di riferimento.
(Vedi cartella _/outputs_).

## 4. Struttura del progetto
Il progetto è organizzato in diversi moduli, ciascuno 
dedicato a una fase specifica del processo: raccolta e 
preparazione dei dati, creazione delle _features_, 
addestramento del modello e generazione delle 
previsioni.
```text
f1-races-prediction/
│
├── main.py
├── f1_pred.ipynb
├── requirements.txt
├── README.md
├── README_EN.md
├── LICENSE
├── .gitignore
│
├── config/
│   └── settings.py
│
├── data/
│   ├── data_collector.py
│   └── data_preparation.py
│
├── features/
│   └── feature_engineering.py
│
├── models/
│   └── xgboost_model.py
│
├── prediction/
│   └── race_prediction.py
│
│
└── outputs/
```

### 4.1 Descrizione componenti principali
| File / Cartella | Descrizione                                                                                                                                                     |
|---|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `main.py` | Coordina le diverse fasi del progetto e gestisce l'esecuzione della pipeline.                                                                                   |
| `f1_pred.ipynb` | Notebook utilizzato per l'esplorazione e lo sviluppo iniziale, con test intermedi per verificare il corretto funzionamento delle diverse fasi. |
| `config/settings.py` | Contiene le impostazioni generali, come la stagione target, l'anno iniziale e il circuito da analizzare.                                                        |
| `data/data_collector.py` | Recupera i risultati storici tramite Jolpica-F1 e gestisce la cache dei dati.                                                                                   |
| `data/data_preparation.py` | Prepara e verifica i dati storici prima dell'analisi.                                                                                                           |
| `features/feature_engineering.py` | Calcola le feature utilizzate dal modello.                                                                                                                      |
| `models/xgboost_model.py` | Definisce la configurazione del modello XGBoost.                                                                                                                |
| `prediction/race_prediction.py` | Prepara i dati della gara target, genera le previsioni e salva i risultati.                                                                                     | |
| `outputs/` | Contiene i risultati delle previsioni in formato CSV e i relativi grafici in formato PNG.                                                                       |


## 5. Installazione e utilizzo
### 5.1 Requisiti
Per eseguire il progetto sono necessari:
- Python.
- Git.

Inoltre, servono le librerie Python indicate nel file requirements.txt.

### 5.2 Installazione
È possibile ottenere il progetto in due modi:

- **Opzione 1 – Clonare il repository tramite Git**
```bash
git clone https://github.com/NickCuman/f1-races-prediction.git
```
Accedere alla cartella del progetto:
```bash
cd f1-races-prediction
```

- **Opzione 2 – Scaricare il progetto**
  1. Aprire il repository GitHub. 
  2. Cliccare sul pulsante Code. 
  3. Selezionare Download ZIP. 
  4. Estrarre l'archivio nella cartella desiderata.

**Installazione delle dipendenze:** da terminale, posizionarsi nella cartella principale del progetto ed eseguire:
```bash
pip install -r requirements.txt
```

### 5.3 Configurazione
Prima di eseguire il progetto, è possibile modificare i parametri presenti in `config/settings.py`

In particolare:
```bash
TARGET_YEAR = 2026
START_YEAR = 2018
TARGET_CIRCUIT = "yas_marina"
```

`TARGET_YEAR`: stagione del Gran Premio da prevedere.

`START_YEAR`: prima stagione da cui recuperare i dati storici.

`TARGET_CIRCUIT`: identificativo del circuito da analizzare.

Modificando **soltanto** `TARGET_CIRCUIT` è possibile generare previsioni per circuiti differenti, senza intervenire sul resto del codice. Il programma individua automaticamente la gara corrispondente nel calendario della stagione selezionata, ne recupera la data e utilizza i risultati storici precedenti a tale data per preparare i dati di addestramento e generare la previsione.
(Ad esempio, ho eseguito anche la _prediction_ sul Gran Premio del Belgio 2026 e i risultati della
previsione sono salvati nella cartella `/outputs`)

### 5.4 Esecuzione
Una volta completata la configurazione, avviare il progetto eseguendo:
```bash
python main.py
```
Il programma gestisce automaticamente la raccolta dei dati, la preparazione del dataset, il calcolo delle feature, l'addestramento del modello e la generazione delle previsioni.

I risultati vengono salvati nella cartella `outputs`.

## 6. Limiti e sviluppi futuri
Il progetto rappresenta una prima implementazione di un sistema di previsione dei vincitori dei Gran Premi di Formula 1. Sono tuttavia possibili diversi miglioramenti:

- _**Feature Engineering:**_ introduzione di nuove variabili relative alle prestazioni in qualifica, al passo gara rilevato durante le prove libere, alla costanza dei piloti, al degrado degli pneumatici, alle performance delle squadre e alle condizioni meteorologiche.


- **_Validazione temporale:_** valutazione del modello su più stagioni per ottenere un'analisi più completa delle prestazioni.


- **_Ottimizzazione degli iperparametri:_** ricerca di configurazioni alternative per migliorare le prestazioni del modello.


- **_Calibrazione delle probabilità:_** sviluppo di un sistema in grado di produrre stime di probabilità di vittoria più affidabili.


- **_Griglia di partenza:_** integrazione delle penalità e delle modifiche alla griglia ufficiale, anziché utilizzare esclusivamente le posizioni ottenute in qualifica.


- _**Integrazione di dati in tempo reale:**_ possibile sviluppo futuro di un sistema in grado di acquisire ed elaborare dati durante il weekend di gara e, in una fase più avanzata, durante la corsa stessa, per aggiornare dinamicamente le previsioni. Questa funzionalità verrà valutata dopo aver completato i miglioramenti relativi alle feature e alle prestazioni del modello attuale.
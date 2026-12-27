# F1 Race Prediction
[🇮🇹 Premi qui per Versione italiana](README.md)

A Machine Learning project developed in Python, aimed at predicting the winner of Formula 1 Grand Prix races through the analysis of historical results and driver and team performance.

## 1. Project Overview

The goal of this project is to predict which driver is most likely to win a Formula 1 Grand Prix, using previous race results and driver and team performance.

The pipeline combines several stages: data collection, dataset preparation, feature engineering, Machine Learning model training, and final prediction generation.

The circuit and season of the target race can be changed through the configuration file, allowing the model to be applied to different Grand Prix events.

The current configuration is set to the final event of the 2026 season, the 2026 Abu Dhabi Grand Prix, held at the Yas Marina Circuit.

## 2. Data Sources

The project uses two main tools to retrieve Formula 1 data.

### 2.1 Jolpica-F1 API (Ergast-compatible)

The project uses the **Jolpica-F1 API** to retrieve historical Formula 1 race results.

Jolpica-F1 is the successor to the **_Ergast Motor Racing Database (Ergast MRD)_**, a public database that provided Formula 1 statistics and historical results for many years through an _API (Application Programming Interface)_, allowing applications to access data automatically.

After the original Ergast service was discontinued in 2025, _Jolpica-F1_ took over its role while maintaining compatibility with its _API_.

In this project, access is provided through the _Ergast_ class of the FastF1 library, which is maintained for compatibility with the original system but is used to query Jolpica-F1.

**References:**
- [Jolpica-F1 – API Documentation](https://api.jolpi.ca/ergast/f1/): documentation of the available endpoints and methods for accessing historical Formula 1 data.
- [FastF1 – Jolpica-F1 API Documentation](https://docs.fastf1.dev/api_reference/jolpica.html): explains how FastF1 integrates and uses the Jolpica-F1 API through the `Ergast` class.

### 2.2 FastF1

FastF1 is a Python library designed for retrieving and analysing Formula 1 data.

In this project, it is also used to retrieve information about the qualifying sessions of the selected Grand Prix, which is then used as one of the model's _features_.

FastF1 also provides a caching system that helps reduce repeated downloads.

**References:**
- [FastF1 – Official Documentation](https://docs.fastf1.dev/): general documentation covering the FastF1 library, including installation, usage, sessions, results, telemetry, and other features.

## 3. Project Workflow

The project is organised into a modular pipeline, in which each component performs a specific stage of the process.

### 3.1 Data Collection

Historical results are retrieved season by season through the Ergast-compatible interface provided by FastF1.

The collected data includes driver results, constructor information, race dates, circuit identifiers, and points scored.

The results are saved locally in CSV format to avoid making unnecessary repeated API requests.

### 3.2 Data Preparation

The datasets from different seasons are combined into a single DataFrame.

The data preparation stage includes:
- Converting columns to their appropriate data types.
- Excluding races held after the target Grand Prix date.
- Checking for duplicate results.
- Verifying the completeness of race results.

This ensures that the model only uses information that was available before the target race.

### 3.3 Feature Engineering

This stage transforms historical data into numerical variables describing driver, team, and circuit performance.

Features are calculated progressively, race by race. For each Grand Prix, the features are calculated before updating the historical records with the results of that race.

This approach prevents _data leakage_, ensuring that information from a race is not used to calculate the features for that same race.

The model currently uses 11 _features_:

| Feature | Description |
|---|---|
| `driver_finish_5` | Driver's average finishing position over the last 5 races. |
| `driver_points_5` | Average points scored by the driver over the last 5 races. |
| `driver_win_rate_5` | Driver's win rate over the last 5 races. |
| `driver_podium_rate_5` | Driver's podium rate over the last 5 races. |
| `team_points_5` | Average points scored by the team over the last 5 races. |
| `team_win_rate_5` | Team's win rate over the last 5 races. |
| `circuit_finish_3` | Driver's average finishing position over their last 3 appearances at the circuit. |
| `circuit_win_rate_3` | Driver's win rate over their last 3 appearances at the circuit. |
| `driver_history_count` | Number of historical results available for the driver. |
| `grid` | Driver's starting position, obtained from the qualifying results of the target Grand Prix. |
| `circuit_grid_avg_finish` | Historical average finishing position of drivers starting from the same grid position at that circuit. |

### 3.4 Model Training

The project uses an **XGBoost Classifier**, a Machine Learning algorithm based on gradient boosting of decision trees.

The model addresses a binary classification problem:
- 1: the driver won the race.
- 0: the driver did not win the race.

The training dataset is built using the previously calculated features.

The model is currently evaluated using a time-based data split:
- **_Training set:_** seasons before 2025.
- **_Test set:_** the 2025 season.

In the 2025 season test, the model correctly identified the winner in 11 out of 24 races, achieving a _Top-1 Accuracy_ of 45.83%.

After evaluation, a final model is trained using all historical data available before the target race.

### 3.5 Prediction Generation

Once the final model has been trained, the participants in the target race are prepared and their respective _features_ are calculated.

The model assigns each driver a score representing their relative competitiveness compared to the other participants in the race. The scores are then normalised to a percentage scale, with a total of 100%.

The drivers are then ranked according to their scores, generating a predicted classification.

**Note:** the percentages represent relative model scores, not calibrated win probabilities. Normalising the scores to 100% makes it easier to compare drivers' scores within the same race.

### 3.6 Output Generation
The project generates two output files:
- A CSV file containing the top 10 predicted drivers and their respective relative scores.
- A PNG chart visually representing the top 10 drivers in the prediction.

The filenames include the target circuit identifier and the reference season.
(See the _/outputs_ folder.)

## 4. Project Structure
The project is organized into several modules, each dedicated to a specific stage of the process: data collection and preparation, feature creation, model training, and prediction generation.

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
└── outputs/
```

### 4.1 Main Components

| File / Folder | Description |
|---|---|
| `main.py` | Coordinates the different project stages and manages pipeline execution. |
| `f1_pred.ipynb` | Notebook used for initial exploration and development, including intermediate tests to verify that the different stages work correctly. |
| `config/settings.py` | Contains general settings, such as the target season, starting year, and circuit to analyse. |
| `data/data_collector.py` | Retrieves historical results through Jolpica-F1 and manages the data cache. |
| `data/data_preparation.py` | Prepares and validates historical data before analysis. |
| `features/feature_engineering.py` | Calculates the features used by the model. |
| `models/xgboost_model.py` | Defines the XGBoost model configuration. |
| `prediction/race_prediction.py` | Prepares target race data, generates predictions, and saves the results. |
| `outputs/` | Contains prediction results in CSV format and the corresponding charts in PNG format. |

## 5. Installation and Usage

### 5.1 Requirements

The following are required to run the project:
- Python.
- Git.

Additionally, the Python libraries listed in the `requirements.txt` file are required.

### 5.2 Installation
There are two ways to obtain the project:

- **Option 1 – Clone the repository using Git**

```bash
git clone https://github.com/NickCuman/f1-races-prediction.git
```
Navigate to the project folder:
```bash
cd f1-races-prediction
```

- **Option 2 – Download the project**
  1. Open the GitHub repository.
  2. Click the Code button.
  3. Select Download ZIP.
  4. Extract the archive into the desired folder.

**Installing dependencies:** open a terminal, navigate to the project's root folder, and run:
```bash
pip install -r requirements.txt
```

### 5.3 Configuration
Before running the project, you can modify the parameters in config/settings.py.

In particular:
```bash
TARGET_YEAR = 2026
START_YEAR = 2018
TARGET_CIRCUIT = "yas_marina"
```

`TARGET_YEAR`: season of the Grand Prix to predict.

`START_YEAR`: first season from which historical data is retrieved.

`TARGET_CIRCUIT`: identifier of the circuit to analyse.

By modifying **only `TARGET_CIRCUIT`**, predictions can be generated for different circuits without changing any other part of the code. The program automatically identifies the corresponding race in the selected season's calendar, retrieves its date, and uses historical results from before that date to prepare the training data and generate the prediction.

(For example, I also ran a prediction for the 2026 Belgian Grand Prix, and its prediction results are saved in the `/outputs` folder.)

### 5.4 Execution
Once the configuration is complete, run the project using:
```bash
python main.py
```
The program automatically handles data collection, dataset preparation, feature calculation, model training, and prediction generation.

The results are saved in the `/outputs` folder.


## 6. Limitations and Future Improvements
This project represents an initial implementation of a system for predicting the winners of Formula 1 Grand Prix races. However, several improvements are possible:

- **_Feature Engineering:_** introducing new variables related to qualifying performance, race pace observed during practice sessions, driver consistency, tyre degradation, team performance, and weather conditions.


- **_Temporal Validation:_** evaluating the model across multiple seasons to obtain a more comprehensive assessment of its performance.


- **_Hyperparameter Optimisation:_** searching for alternative configurations to improve model performance.


- **_Probability Calibration:_** developing a system capable of producing more reliable win probability estimates.


- **_Starting Grid:_** incorporating penalties and official grid changes instead of relying exclusively on qualifying positions.


- **_Real-Time Data Integration:_** potential future development of a system capable of collecting and processing data during the race weekend and, at a more advanced stage, during the race itself, in order to dynamically update predictions. This functionality will be considered after completing the improvements to the current model's features and performance.
# Sensor Data Classification Using Machine Learning

## Project Overview
This project builds a complete, beginner-friendly machine learning pipeline to predict whether a room is **Occupied (1)** or **Unoccupied (0)** using environmental sensor readings.

The project uses the real **UCI Occupancy Detection** dataset and includes:
- dataset download and exploration
- preprocessing and leakage-safe splitting
- training of 3 classification models
- evaluation with multiple metrics and confusion matrices
- performance (timing) measurement
- saved charts and reports
- a working prediction script for new sensor readings

This is a **software-only** project (no physical IoT hardware required).

## Problem Statement
Rooms in buildings may be occupied or empty at different times. Using sensor readings (temperature, humidity, light, CO2), we want a machine learning model that can classify room occupancy automatically.

## Objectives
- Use a genuine public dataset (UCI Occupancy Detection)
- Train and compare multiple ML classification models
- Evaluate models using more than just accuracy
- Measure prediction/training performance
- Build a reusable prediction script for new sensor inputs

## Dataset Source (Official)
- **Dataset:** Occupancy Detection
- **Source:** UCI Machine Learning Repository  
  https://archive.ics.uci.edu/dataset/357/occupancy+detection

### Dataset files used
Downloaded from UCI (original files):
- `datatraining.txt` (8143 rows)
- `datatest.txt` (2665 rows)
- `datatest2.txt` (9752 rows)

**Total combined rows:** 20,560

### Features and target
**Input features used (as required):**
1. `Temperature`
2. `Humidity`
3. `Light`
4. `CO2`

**Target:**
- `Occupancy` = `0` (Unoccupied), `1` (Occupied)

> Note: The UCI files also include `date` and `HumidityRatio`. We kept `date` for time-aware splitting and used the 4 required sensor features for modeling.

## Technologies Used
- **Python** (programming language)
- **Pandas** (data loading/manipulation)
- **NumPy** (numerical operations)
- **Scikit-learn** (ML models, preprocessing, metrics)
- **Matplotlib / Seaborn** (visualization)
- **Joblib** (saving/loading trained models)
- **Flask** (local web dashboard for virtual real-time demo)
- **Paho-MQTT** (MQTT publisher/subscriber real-time simulation)
- **Git / GitHub** (version control and hosting)

## Project Architecture
```text
SENSOR - ML/
│
├── dataset/                         # Original UCI dataset files
│   ├── occupancy+detection.zip
│   ├── datatraining.txt
│   ├── datatest.txt
│   └── datatest2.txt
│
├── notebooks/
│   └── data_exploration.ipynb       # Exploration notebook
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Load dataset files
│   ├── preprocessing.py             # Cleaning, X/y split, pipeline helpers, time-based split
│   ├── train.py                     # Train and save models
│   ├── evaluate.py                  # Evaluate metrics and confusion matrices
│   ├── performance.py               # Measure training/prediction timing
│   ├── visualize.py                 # Generate charts
│   ├── predict.py                   # Predict occupancy for new readings
│   ├── app.py                       # Flask virtual real-time dashboard (Option 2)
│   ├── mqtt_sensor_publisher.py     # Virtual MQTT sensor publisher (Option 3A)
│   └── mqtt_occupancy_subscriber.py # MQTT subscriber + ML predictor (Option 3A)
│
├── models/                          # Saved trained pipelines/models
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── best_model.joblib
│   └── best_model_metadata.json
│
├── results/
│   ├── charts/                      # Saved charts/images
│   ├── evaluation_metrics.csv
│   ├── timing_results.csv
│   └── performance_report.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Working Procedure (What was done)
1. **Environment setup**: created `.venv`, installed dependencies, created project structure.
2. **Dataset collection**: downloaded the original UCI Occupancy Detection dataset.
3. **Exploration**: inspected shape, columns, types, missing values, duplicates, statistics, and class balance.
4. **Preprocessing**: cleaned/validated data, selected features (`Temperature, Humidity, Light, CO2`) and target (`Occupancy`).
5. **Split**: used a **time-based 80/20 split** (sorted by timestamp) to reduce data leakage from adjacent sensor readings.
6. **Training**: trained Logistic Regression, Decision Tree, and Random Forest.
7. **Evaluation**: calculated Accuracy, Precision, Recall, F1-score, and confusion matrices.
8. **Performance analysis**: measured training time and prediction latency using `time.perf_counter()`.
9. **Visualization**: saved charts in `results/charts/`.
10. **Prediction system**: saved the best full pipeline and created `src/predict.py`.

## Machine Learning Algorithms Used

### 1. Logistic Regression
- **How it learns:** learns weights for each feature and combines them into a probability using the sigmoid function; optimizes log-loss.
- **Why pipeline/scaling:** Logistic Regression is sensitive to feature scale, so it was trained with a **StandardScaler + LogisticRegression** pipeline.

### 2. Decision Tree Classifier
- **How it learns:** learns if/else decision rules by splitting on feature thresholds that best separate classes.
- **Note:** easy to interpret but can overfit.

### 3. Random Forest Classifier
- **How it learns:** trains many decision trees on random samples/features and combines their votes.
- **Note:** usually more robust than a single tree, but slower.

## Train/Test Split (Leakage-Safe)
- **Method:** time-based split (sorted by `date`)
- **Split ratio:** 80% train / 20% test
- **Actual sizes:** 16,448 train rows / 4,112 test rows
- **Time ranges:**
  - Train: `2015-02-02 14:19:00` to `2015-02-15 12:47:00`
  - Test:  `2015-02-15 12:48:00` to `2015-02-18 09:19:00`
- **No time overlap:** `True`

**Why this split?**  
The dataset is time-ordered sensor data. A random split can leak nearby readings into both sets and produce overly optimistic results. Stratified random splitting is useful for i.i.d. data, but it would break time order here.

## Evaluation Results (Actual)
Metrics were calculated on the real time-based test split.

| Model | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.995379 | 0.983842 | 0.999088 | 0.991407 | 2997 | 18 | 1 | 1096 |
| Decision Tree | 0.986138 | 0.974453 | 0.973564 | 0.974008 | 2987 | 28 | 29 | 1068 |
| Random Forest | 0.995379 | 0.984712 | 0.998177 | 0.991399 | 2998 | 17 | 2 | 1095 |

### Interpretation
- All models performed very well on this dataset.
- **Logistic Regression** and **Random Forest** tied on accuracy and were nearly identical on F1.
- **Logistic Regression** had the highest recall (missed only 1 occupied case).
- **Decision Tree** performed well but was behind the other two.

## Performance Analysis (Actual)
Measured with `time.perf_counter()` in the same run (same split/data; 50 prediction runs on 4,112 test records).

| Model | Training Time (s) | Avg Prediction Latency (s) | Prediction Time / Record (ms) |
|---|---:|---:|---:|
| Logistic Regression | 0.108116 | 0.003077 | 0.000748 |
| Decision Tree | 0.539062 | 0.002103 | 0.000511 |
| Random Forest | 0.970815 | 0.026090 | 0.006345 |

## Visualisations
Saved charts in `results/charts/`:
- `occupancy_distribution.png`
- `feature_distributions.png`
- `feature_boxplots.png`
- `correlation_heatmap.png`
- `model_accuracy_comparison.png`
- `model_metrics_comparison.png`
- `prediction_latency_comparison.png`
- `training_time_comparison.png`
- `confusion_matrix_logistic_regression.png`
- `confusion_matrix_decision_tree.png`
- `confusion_matrix_random_forest.png`

## Installation Instructions (VS Code + Windows PowerShell)
> Run these commands in the VS Code integrated terminal from the project folder.

### 1. Open the project folder in VS Code
Open this folder:
`C:\Users\AVANTHIKA SIVAKUMAR.RAJKUMARSARAVAN\Desktop\SENSOR - ML`

### 2. Create and use a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Select interpreter in VS Code
- Press `Ctrl+Shift+P`
- Choose `Python: Select Interpreter`
- Select `.venv\Scripts\python.exe`

## Execution Instructions

### Run data loader check
```powershell
.\.venv\Scripts\python.exe src/data_loader.py
```

### Run preprocessing demo
```powershell
.\.venv\Scripts\python.exe src/preprocessing.py
```

### Train models
```powershell
.\.venv\Scripts\python.exe src/train.py
```

### Evaluate models
```powershell
.\.venv\Scripts\python.exe src/evaluate.py
```

### Measure performance (timing)
```powershell
.\.venv\Scripts\python.exe src/performance.py
```

### Generate charts
```powershell
.\.venv\Scripts\python.exe src/visualize.py
```

### Run prediction (example)
```powershell
.\.venv\Scripts\python.exe src/predict.py --temperature 23.18 --humidity 27.27 --light 426.0 --co2 721.25
```

## Virtual Real-Time Demo (No Physical Sensors)

### Option 2: Local web dashboard (Flask)
Run the dashboard:
```powershell
.\.venv\Scripts\python.exe src/app.py
```
Then open in browser:
```text
http://127.0.0.1:5000
```
You can move sliders (Temperature, Humidity, Light, CO2) to simulate sensor values and see live occupancy predictions.

### Option 3A: Real MQTT simulation (Publisher + Subscriber)
This simulates an IoT setup using MQTT.

**Terminal 1 (subscriber / ML predictor):**
```powershell
.\.venv\Scripts\python.exe src/mqtt_occupancy_subscriber.py
```

**Terminal 2 (virtual sensor publisher):**
```powershell
.\.venv\Scripts\python.exe src/mqtt_sensor_publisher.py
```

The publisher sends simulated sensor readings to an MQTT topic, and the subscriber receives them and predicts occupancy in real time using the saved model. Default broker: `test.mosquitto.org:1883`.

## Sample Prediction (Actual Output)
Command:
```powershell
.\.venv\Scripts\python.exe src/predict.py --temperature 23.18 --humidity 27.27 --light 426.0 --co2 721.25
```

Output:
```text
=== Occupancy Prediction ===
Model used   : ...\models\best_model.joblib
Input readings:
  Temperature: 23.18
  Humidity   : 27.27
  Light      : 426.0
  CO2        : 721.25
Prediction   : 1 (Occupied)
Confidence   : Occupied=0.6234, Unoccupied=0.3766
```

Another example (unoccupied):
```powershell
.\.venv\Scripts\python.exe src/predict.py --temperature 20.0 --humidity 23.0 --light 0.0 --co2 450.0
```

Output:
```text
Prediction   : 0 (Unoccupied)
Confidence   : Occupied=0.0006, Unoccupied=0.9994
```

## Best Model
**Best model saved:** `models/best_model.joblib`  
**Selected model:** Logistic Regression

Reason: tied top accuracy/F1 with Random Forest, highest recall, and much lower prediction latency (simpler and efficient).

## Limitations
- The model is trained on one dataset (one office environment/time period). It may not generalize to all rooms.
- Sensor readings are time-series-like; although a time-based split was used, real deployment performance should be validated on additional periods/locations.
- The class distribution is imbalanced (~77% unoccupied, ~23% occupied), so accuracy alone is not sufficient.
- `HumidityRatio` was available but not used (the project used the 4 requested features).

## Future Improvements
- Try including `HumidityRatio` and compare results.
- Perform cross-validation with time-series-aware splits.
- Tune hyperparameters (GridSearch/RandomizedSearch with proper CV).
- Add a simple web/UI interface for predictions.
- Add model monitoring and retraining pipeline for real deployments.
- Add automated tests for data loading and prediction functions.

## GitHub Publication (Suggested)
```powershell
git init
git add .
git commit -m "Initial commit: sensor occupancy classification ML project"
```
Then create a GitHub repository and push the local repo.

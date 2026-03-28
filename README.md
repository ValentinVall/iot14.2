# Practical Work 14.2: Edge AI Integration with OpenHAB

## Topic
ML Models and Intelligent Automation on the Edge

## Project goal
This project implements a fully local anomaly detection pipeline for openHAB 4.x. The solution is designed for intelligent automation on the edge: it collects telemetry, learns normal behaviour, adapts thresholds to daily seasonality, performs local inference, detects drift, and retrains the model without any cloud dependency.

## What is new in this project
This is a fresh implementation built specifically around the assignment requirements. Instead of a single-sensor fixed-threshold demo, the project uses a multi-sensor edge pipeline with model versioning, adaptive thresholds, synthetic validation metrics, alert deduplication, and lifecycle automation.

## Architecture

```mermaid
graph TD
    Sensors[Temperature / Humidity / Power] --> Rules[openHAB Rules DSL]
    Rules --> Collector[edge_dataset.py]
    Collector --> Store[(history_samples.jsonl)]
    Store --> Trainer[edge_train.py]
    Trainer --> Models[(versioned model JSON)]
    Models --> Infer[edge_infer.py]
    Infer --> Rules
    Rules --> UI[Basic UI Sitemap]
    Rules --> Alerts[Deduplicated anomaly alerts]
    Rules --> RRD[(rrd4j persistence)]
```

## Edge ML approach

### 1. Normal behaviour learning
- Historical telemetry is stored locally in `conf/ml/data/history_samples.jsonl`.
- The trainer builds hourly baseline profiles for temperature, humidity, and power.
- Each profile contains mean, standard deviation, range, and score distributions.
- Hour-of-day segmentation acts as simplified seasonal modelling for edge deployment.

### 2. Outlier detection
- The model performs multivariate anomaly scoring across three sensors.
- Each incoming sample is compared against the matching hourly baseline.
- Per-feature z-scores are combined into one anomaly score.
- The explanation highlights the strongest contributors to the anomaly.

### 3. Adaptive thresholds
- Thresholds are not hardcoded per sensor.
- The trainer derives warning and alert thresholds from the historical score distribution for each hour bucket.
- If a bucket has too few samples, the runtime falls back to global thresholds.
- Recent samples are also checked for drift to detect baseline shifts.

### 4. Alert generation
- Inference returns `score`, `severity`, `drift`, `explanation`, and `model version` in JSON.
- openHAB rules publish the result to items and dashboard widgets.
- Alert deduplication suppresses repeated notifications for the same anomaly fingerprint during a cooldown window.

## Model lifecycle

### Training data collection
- `edge_dataset.py append ...` stores each telemetry snapshot.
- `edge_dataset.py seed` creates a deterministic local dataset for demos and testing.

### Training and deployment
- `edge_train.py train` creates a versioned model in `conf/ml/models/` and updates `latest_model.json`.
- A startup rule seeds the dataset if needed and trains the initial model.
- A scheduled rule retrains the model every night and updates the latest metrics in openHAB items.

### Monitoring and retraining
- Runtime inference checks for drift using the recent data window.
- Precision and recall are estimated through synthetic validation during training.
- The model version, last training time, precision, and recall are exposed in the UI.

## Performance metrics
The training script calculates synthetic validation metrics after every retraining cycle:
- Precision: stored in `AI_Model_Precision`
- Recall: stored in `AI_Model_Recall`

These metrics are generated from normal holdout samples and injected anomaly samples, which makes the evaluation reproducible for a local lab environment.

## Project structure
- `Dockerfile` - custom openHAB 4.x image with Python runtime for edge scripts.
- `docker-compose.yml` - container orchestration for the edge stack.
- `conf/items/ml.items` - sensor, analytics, lifecycle, and control items.
- `conf/rules/edge_ai.rules` - live inference, alerting, startup bootstrap.
- `conf/rules/model_lifecycle.rules` - scheduled and manual retraining.
- `conf/rules/simulation.rules` - reproducible multi-sensor anomaly scenario.
- `conf/scripts/edge_dataset.py` - data collection and seed dataset generation.
- `conf/scripts/edge_train.py` - profile training, threshold adaptation, model versioning.
- `conf/scripts/edge_infer.py` - local inference and explanation generation.
- `conf/scripts/edge_ai_lib.py` - shared scoring and model utilities.
- `conf/persistence/rrd4j.persist` - local persistence for telemetry and anomaly metrics.
- `conf/sitemaps/default.sitemap` - dashboard with analytics and charts.

## How to run

1. Build and start the system:

```bash
docker compose up --build
```

2. Open openHAB at `http://localhost:8080`.
3. Wait for the startup rule to seed the initial dataset and train the first model.
4. Run `Start_Simulation` from the sitemap to inject a correlated anomaly.
5. Inspect `AI_Combined_Score`, `AI_Severity`, `AI_Drift_Status`, `AI_Model_Precision`, and `AI_Model_Recall`.

## How the project matches the assignment
- openHAB integration: yes, via Rules DSL and item updates.
- Historical data analysis: yes, with local telemetry history and hourly profiling.
- Pattern extraction and baseline establishment: yes, via multi-sensor training profiles.
- Statistical profiling: yes, via mean, deviation, range, and score distribution.
- Outlier detection: yes, multivariate z-score scoring with explanations.
- Adaptive thresholds: yes, hourly score-based thresholds and drift detection.
- Alert mechanism: yes, severity levels and deduplicated alerts.
- Model storage and versioning: yes, versioned model files and latest pointer.
- Dashboard visualization: yes, live widgets and persisted charts.

## Notes
- The solution intentionally uses a lightweight statistical model so it can run on constrained edge hardware without optional ML runtimes.
- If needed, the scoring module can later be replaced with TFLite or ONNX inference while keeping the same openHAB integration flow.
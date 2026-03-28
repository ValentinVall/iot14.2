import json
import sys

from edge_ai_lib import (
    DATASET_PATH,
    LATEST_MODEL_PATH,
    compute_score,
    detect_drift,
    explanation_from_components,
    load_json,
    load_samples,
    sample_from_values,
    select_profile,
    select_thresholds,
    severity_from_score,
)


def infer(timestamp, temperature, humidity, power):
    model = load_json(LATEST_MODEL_PATH)
    if not model:
        print(json.dumps({"error": "Model has not been trained yet"}))
        return

    sample = sample_from_values(timestamp, temperature, humidity, power)
    _, profile = select_profile(model, timestamp)
    score, components = compute_score(profile, sample)
    warn_threshold, alert_threshold = select_thresholds(model, timestamp)
    recent_samples = load_samples(DATASET_PATH)
    drift_flag = detect_drift(model, recent_samples, timestamp)
    max_z = components[0]["z_score"] if components else 0.0
    severity = severity_from_score(score, warn_threshold, alert_threshold, max_z, drift_flag)
    anomaly = severity != "NONE"
    explanation = explanation_from_components(components, severity, drift_flag)

    payload = {
        "anomaly": anomaly,
        "score": round(score, 4),
        "warn_threshold": round(warn_threshold, 4),
        "alert_threshold": round(alert_threshold, 4),
        "severity": severity,
        "drift": drift_flag,
        "model_version": model["version"],
        "explanation": explanation,
        "top_feature": components[0]["feature"] if components else "none",
    }
    print(json.dumps(payload))


def main():
    if len(sys.argv) != 5:
        print(json.dumps({"error": "Usage: edge_infer.py <timestamp> <temperature> <humidity> <power>"}))
        return

    infer(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
import json
import sys
from datetime import datetime, timezone

from edge_ai_lib import (
    DATASET_PATH,
    LATEST_MODEL_PATH,
    MODEL_DIR,
    MODEL_INDEX_PATH,
    FEATURES,
    build_profile,
    compute_score,
    ensure_directories,
    load_json,
    load_samples,
    percentile,
    save_json,
    select_thresholds,
)


def build_hourly_slices(samples):
    buckets = {}
    for sample in samples:
        hour = datetime.fromisoformat(sample["timestamp"].replace("Z", "+00:00")).hour
        buckets.setdefault(str(hour), []).append(sample)
    return buckets


def build_model(samples):
    global_profile = build_profile(samples)
    hourly_samples = build_hourly_slices(samples)

    hourly_profiles = {}
    hourly_thresholds = {}
    global_scores = []

    for hour, bucket_samples in hourly_samples.items():
        if len(bucket_samples) < 6:
            continue

        profile = build_profile(bucket_samples)
        hourly_profiles[hour] = profile
        scores = [compute_score(profile, sample)[0] for sample in bucket_samples]
        global_scores.extend(scores)
        hourly_thresholds[hour] = {
            "warn": round(max(percentile(scores, 0.90), 1.2), 4),
            "alert": round(max(percentile(scores, 0.97), 1.8), 4),
        }

    if not global_scores:
        global_scores = [compute_score(global_profile, sample)[0] for sample in samples]

    global_thresholds = {
        "warn": round(max(percentile(global_scores, 0.90), 1.2), 4),
        "alert": round(max(percentile(global_scores, 0.97), 1.8), 4),
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    version = datetime.now(timezone.utc).strftime("edge-profile-%Y%m%d-%H%M%S")

    return {
        "version": version,
        "trained_at": trained_at,
        "feature_names": list(FEATURES),
        "training_samples": len(samples),
        "global_profile": global_profile,
        "hourly_profiles": hourly_profiles,
        "global_thresholds": global_thresholds,
        "hourly_thresholds": hourly_thresholds,
    }


def synthetic_metrics(model, samples):
    holdout_size = max(12, len(samples) // 5)
    holdout = samples[-holdout_size:]

    false_positives = 0
    true_positives = 0
    synthetic_total = 0

    for sample in holdout:
        warn_threshold, alert_threshold = select_thresholds(model, sample["timestamp"])
        profile = model["hourly_profiles"].get(
            str(datetime.fromisoformat(sample["timestamp"].replace("Z", "+00:00")).hour),
            model["global_profile"],
        )
        normal_score, _ = compute_score(profile, sample)
        if normal_score >= warn_threshold:
            false_positives += 1

        injected = dict(sample)
        injected["temperature"] = float(sample["temperature"]) + profile["temperature"]["stdev"] * 3.6
        injected["humidity"] = float(sample["humidity"]) + profile["humidity"]["stdev"] * 2.8
        injected["power"] = float(sample["power"]) + profile["power"]["stdev"] * 4.2
        anomaly_score, anomaly_components = compute_score(profile, injected)
        if anomaly_score >= alert_threshold or anomaly_components[0]["z_score"] >= 4.0:
            true_positives += 1
        synthetic_total += 1

    predicted_positive = true_positives + false_positives
    precision = true_positives / predicted_positive if predicted_positive else 1.0
    recall = true_positives / synthetic_total if synthetic_total else 1.0
    return round(precision, 4), round(recall, 4)


def write_model(model):
    ensure_directories()
    version_path = MODEL_DIR / f"{model['version']}.json"
    save_json(version_path, model)
    save_json(LATEST_MODEL_PATH, model)

    index = load_json(MODEL_INDEX_PATH, default={"versions": []})
    versions = [entry for entry in index.get("versions", []) if entry.get("version") != model["version"]]
    versions.append({
        "version": model["version"],
        "trained_at": model["trained_at"],
        "training_samples": model["training_samples"],
    })
    save_json(MODEL_INDEX_PATH, {"latest": model["version"], "versions": versions[-10:]})


def train():
    samples = load_samples(DATASET_PATH)
    if len(samples) < 48:
        print(json.dumps({"error": "Not enough samples to train", "samples": len(samples)}))
        return

    model = build_model(samples)
    precision, recall = synthetic_metrics(model, samples)
    model["metrics"] = {"precision": precision, "recall": recall}

    write_model(model)
    print(
        json.dumps(
            {
                "status": "trained",
                "version": model["version"],
                "trained_at": model["trained_at"],
                "samples": model["training_samples"],
                "precision": precision,
                "recall": recall,
            }
        )
    )


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "train":
        print(json.dumps({"error": "Usage: edge_train.py train"}))
        return
    train()


if __name__ == "__main__":
    main()
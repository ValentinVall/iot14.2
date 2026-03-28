import json
import math
import statistics
from datetime import datetime
from pathlib import Path

BASE_DIR = Path("/openhab/conf/ml")
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "history_samples.jsonl"
LATEST_MODEL_PATH = MODEL_DIR / "latest_model.json"
MODEL_INDEX_PATH = MODEL_DIR / "model_index.json"
FEATURES = ("temperature", "humidity", "power")


def ensure_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def parse_timestamp(timestamp):
    normalized = timestamp.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def sample_from_values(timestamp, temperature, humidity, power):
    return {
        "timestamp": timestamp,
        "temperature": float(temperature),
        "humidity": float(humidity),
        "power": float(power),
    }


def append_jsonl(path, payload):
    ensure_directories()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def load_samples(path=DATASET_PATH):
    if not path.exists():
        return []

    samples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    return samples


def overwrite_samples(path, samples):
    ensure_directories()
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, sort_keys=True) + "\n")


def save_json(path, payload):
    ensure_directories()
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_json(path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def stddev(values):
    if len(values) < 2:
        return 1.0
    deviation = statistics.pstdev(values)
    if deviation <= 0.0:
        return 1.0
    return deviation


def percentile(values, ratio):
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    ordered = sorted(values)
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])

    lower_value = ordered[lower]
    upper_value = ordered[upper]
    weight = position - lower
    return float(lower_value + (upper_value - lower_value) * weight)


def build_feature_stats(values):
    minimum = min(values)
    maximum = max(values)
    average = mean(values)
    deviation = stddev(values)
    return {
        "mean": round(average, 6),
        "stdev": round(max(deviation, max((maximum - minimum) / 12.0, 0.5)), 6),
        "min": round(minimum, 6),
        "max": round(maximum, 6),
    }


def bucket_for_timestamp(timestamp):
    return str(parse_timestamp(timestamp).hour)


def build_profile(samples):
    feature_stats = {}
    for feature in FEATURES:
        values = [float(sample[feature]) for sample in samples]
        feature_stats[feature] = build_feature_stats(values)
    return feature_stats


def compute_score(feature_stats, sample):
    component_details = []
    total = 0.0

    for feature in FEATURES:
        stats = feature_stats[feature]
        value = float(sample[feature])
        z_score = abs(value - stats["mean"]) / max(stats["stdev"], 0.1)
        bounded = min(z_score, 8.0)
        component_details.append(
            {
                "feature": feature,
                "value": round(value, 3),
                "mean": stats["mean"],
                "stdev": stats["stdev"],
                "z_score": round(z_score, 3),
            }
        )
        total += bounded * bounded

    combined_score = math.sqrt(total / len(FEATURES))
    component_details.sort(key=lambda entry: entry["z_score"], reverse=True)
    return round(combined_score, 4), component_details


def select_profile(model, timestamp):
    bucket = bucket_for_timestamp(timestamp)
    hourly_profiles = model.get("hourly_profiles", {})
    return bucket, hourly_profiles.get(bucket, model["global_profile"])


def select_thresholds(model, timestamp):
    bucket = bucket_for_timestamp(timestamp)
    hourly_thresholds = model.get("hourly_thresholds", {})
    thresholds = hourly_thresholds.get(bucket, model["global_thresholds"])
    warn_threshold = max(float(thresholds["warn"]), 1.0)
    alert_threshold = max(float(thresholds["alert"]), warn_threshold + 0.2)
    return round(warn_threshold, 4), round(alert_threshold, 4)


def detect_drift(model, recent_samples, timestamp):
    if len(recent_samples) < 12:
        return False

    _, profile = select_profile(model, timestamp)

    for feature in FEATURES:
        recent_mean = mean([float(sample[feature]) for sample in recent_samples[-12:]])
        baseline = profile[feature]["mean"]
        deviation = profile[feature]["stdev"]
        if abs(recent_mean - baseline) > deviation * 1.75:
            return True
    return False


def severity_from_score(score, warn_threshold, alert_threshold, max_z, drift_flag):
    if score >= alert_threshold * 1.2 or max_z >= 4.5:
        return "HIGH"
    if score >= alert_threshold or (drift_flag and score >= warn_threshold):
        return "MEDIUM"
    if score >= warn_threshold:
        return "LOW"
    return "NONE"


def explanation_from_components(components, severity, drift_flag):
    top_two = components[:2]
    contributors = ", ".join(
        f"{component['feature']} z={component['z_score']}" for component in top_two
    )
    if severity == "NONE":
        if drift_flag:
            return f"Current sample is within threshold, but recent telemetry suggests drift: {contributors}."
        return f"Current sample matches learned baseline. Main contributors: {contributors}."
    drift_suffix = " Drift was also detected." if drift_flag else ""
    return f"Severity {severity}. Strongest contributors: {contributors}.{drift_suffix}"
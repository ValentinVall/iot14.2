import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone

from edge_ai_lib import DATASET_PATH, append_jsonl, ensure_directories, load_samples, overwrite_samples, sample_from_values

MAX_SAMPLES = 5000
MIN_SEED_SAMPLES = 7 * 24 * 2


def compact_dataset():
    samples = load_samples(DATASET_PATH)
    if len(samples) > MAX_SAMPLES:
        overwrite_samples(DATASET_PATH, samples[-MAX_SAMPLES:])


def append_sample(args):
    if len(args) != 4:
        raise ValueError("Usage: edge_dataset.py append <timestamp> <temperature> <humidity> <power>")

    timestamp, temperature, humidity, power = args
    payload = sample_from_values(timestamp, temperature, humidity, power)
    append_jsonl(DATASET_PATH, payload)
    compact_dataset()

    sample_count = len(load_samples(DATASET_PATH))
    print(json.dumps({"status": "appended", "samples": sample_count}))


def generate_seed_samples():
    ensure_directories()
    existing_samples = load_samples(DATASET_PATH)
    if len(existing_samples) >= MIN_SEED_SAMPLES:
        print(json.dumps({"status": "kept-existing", "samples": len(existing_samples)}))
        return

    rng = random.Random(42)
    start = datetime(2026, 3, 20, 0, 0, tzinfo=timezone.utc)
    samples = []

    for step in range(7 * 24 * 2):
        current = start + timedelta(minutes=30 * step)
        hour_fraction = current.hour + (current.minute / 60.0)

        temperature = 21.5 + 1.6 * math.sin((hour_fraction / 24.0) * math.tau) + rng.uniform(-0.35, 0.35)
        humidity = 47.0 + 4.2 * math.cos((hour_fraction / 24.0) * math.tau) + rng.uniform(-1.2, 1.2)
        evening_peak = 120.0 if 18 <= current.hour <= 22 else 0.0
        power = 280.0 + evening_peak + 18.0 * math.sin((hour_fraction / 24.0) * math.tau * 2) + rng.uniform(-12.0, 12.0)

        samples.append(
            sample_from_values(
                current.isoformat(),
                round(temperature, 3),
                round(humidity, 3),
                round(power, 3),
            )
        )

    overwrite_samples(DATASET_PATH, samples)
    print(json.dumps({"status": "seeded", "samples": len(samples)}))


def main():
    if len(sys.argv) < 2:
        raise ValueError("Usage: edge_dataset.py <append|seed> ...")

    command = sys.argv[1]
    if command == "append":
        append_sample(sys.argv[2:])
    elif command == "seed":
        generate_seed_samples()
    else:
        raise ValueError(f"Unsupported command: {command}")


if __name__ == "__main__":
    main()
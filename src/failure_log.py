from __future__ import annotations

import csv
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FAILURE_CSV = os.path.join(_THIS_DIR, "..", "results", "failure_analysis", "failure_cases.csv")
FIELDS = ["image_id", "object_id", "expected_class", "predicted_class", "confidence", "failure_type", "observation"]


def log_failure(
    image_id: str,
    object_id,
    expected_class: str,
    predicted_class: str,
    confidence,
    failure_type: str,
    observation: str = "",
) -> None:
    new_file = not os.path.exists(FAILURE_CSV)
    os.makedirs(os.path.dirname(FAILURE_CSV), exist_ok=True)
    with open(FAILURE_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "image_id": image_id,
                "object_id": object_id,
                "expected_class": expected_class,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "failure_type": failure_type,
                "observation": observation,
            }
        )

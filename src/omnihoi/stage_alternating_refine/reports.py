"""Report rows, locked report merging and YAML writing for the Stage 5/6 runner."""

from __future__ import annotations

import csv
import fcntl
import json
import os
from pathlib import Path

import yaml

from omnihoi.manifest import sample_keys_from_arg

STAGE5_REPORT_FIELDS = [
    "key",
    "hand",
    "side",
    "status",
    "steps",
    "elapsed_s",
    "total_start",
    "total_end",
    "ord_start",
    "ord_end",
    "ord_viol_frac_start",
    "ord_viol_frac_end",
    "theta_max_deg",
    "beta_l2",
    "max_selfpen_mm",
    "input_fingerprint",
]
STAGE6_REPORT_FIELDS = [
    "key",
    "hand",
    "side",
    "status",
    "steps",
    "elapsed_s",
    "total_start",
    "total_end",
    "grasp_start",
    "grasp_end",
    "max_object_pen_mm_start",
    "max_object_pen_mm_end",
    "inter_hand_pen_start",
    "inter_hand_pen_end",
    "max_inter_hand_pen_mm_start",
    "max_inter_hand_pen_mm_end",
    "inter_hand_pen_area_cm2_start",
    "inter_hand_pen_area_cm2_end",
    "T_trans_delta_l",
    "T_rot_delta_deg",
    "theta_max_deg",
    "input_fingerprint",
]


def stage5_report_rows(sample: dict, summary: dict) -> list[dict]:
    return [
        {
            "key": sample["key"],
            "hand": hand["hand"],
            "side": hand["side"],
            "status": "ok",
            "steps": summary["config"]["steps"],
            "elapsed_s": summary["elapsed_s"],
            "total_start": hand["total_start"],
            "total_end": hand["total_end"],
            "ord_start": hand["ord_start"],
            "ord_end": hand["ord_end"],
            "ord_viol_frac_start": hand["ord_viol_frac_start"],
            "ord_viol_frac_end": hand["ord_viol_frac_end"],
            "theta_max_deg": hand["theta_max_deg"],
            "beta_l2": hand["beta_l2"],
            "max_selfpen_mm": hand["max_selfpen_mm"],
            "input_fingerprint": summary["input_fingerprint"],
        }
        for hand in summary["hands"]
    ]


def stage6_report_rows(sample: dict, summary: dict) -> list[dict]:
    return [
        {
            "key": sample["key"],
            "hand": hand["hand"],
            "side": hand["side"],
            "status": "ok",
            "steps": summary["config"]["steps"],
            "elapsed_s": summary["elapsed_s"],
            "total_start": hand["total_start"],
            "total_end": hand["total_end"],
            "grasp_start": hand["grasp_start"],
            "grasp_end": hand["grasp_end"],
            "max_object_pen_mm_start": hand["max_pen_mm_start"],
            "max_object_pen_mm_end": hand["max_pen_mm_end"],
            "inter_hand_pen_start": hand["inter_hand_pen_start"],
            "inter_hand_pen_end": hand["inter_hand_pen_end"],
            "max_inter_hand_pen_mm_start": hand["max_inter_hand_pen_mm_start"],
            "max_inter_hand_pen_mm_end": hand["max_inter_hand_pen_mm_end"],
            "inter_hand_pen_area_cm2_start": hand["inter_hand_pen_area_cm2_start"],
            "inter_hand_pen_area_cm2_end": hand["inter_hand_pen_area_cm2_end"],
            "T_trans_delta_l": hand["T_trans_delta_l"],
            "T_rot_delta_deg": hand["T_rot_delta_deg"],
            "theta_max_deg": hand["theta_max_deg"],
            "input_fingerprint": summary["input_fingerprint"],
        }
        for hand in summary["hands"]
    ]


def merge_report(path: Path, rows: list[dict], fields: list[str], sample_key: str | None) -> None:
    """Rewrite a stage report.csv under a file lock; with ``sample_key`` (one
    key or an @shard file) only the requested keys are refreshed."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if sample_key and path.exists():
            with path.open(newline="") as handle:
                previous = list(csv.DictReader(handle))
            refreshed = {row["key"] for row in rows}
            refreshed.update(sample_keys_from_arg(sample_key) or [])
            rows = [row for row in previous if row.get("key") not in refreshed] + rows
        rows.sort(key=lambda row: (row.get("key", ""), int(row.get("hand") or -1)))
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)


def merge_control_report(path: Path, payload: dict, sample_key: str | None) -> None:
    """Rewrite the root alternating_report.json under a file lock (same key
    refresh rule as ``merge_report``)."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = list(payload["samples"])
        if sample_key and path.exists():
            previous = json.loads(path.read_text()).get("samples", [])
            refreshed = {record["key"] for record in records}
            refreshed.update(sample_keys_from_arg(sample_key) or [])
            records = [record for record in previous if record.get("key") not in refreshed] + records
        records.sort(key=lambda record: record["key"])
        payload = {**payload, "samples": records}
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            temporary.write_text(json.dumps(payload, indent=2))
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)


def write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(yaml.safe_dump(value, sort_keys=False))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

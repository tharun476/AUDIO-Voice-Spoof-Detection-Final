from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from models.cnn_detector import LFCCCNNDetector
from training.audio_preprocessing import load_preprocessing_config, process_audio_file
from training.dataset import Recording, read_manifest_records
from training.evaluate import (
    _load_checkpoint,
    _load_model,
    _read_evaluation_records,
    _resolve_device,
)
from training.evaluation_metrics import compute_binary_metrics, select_f1_threshold


ROOT = Path(__file__).resolve().parents[1]


def select_dev_sample(records: list[Recording], limit: int) -> list[Recording]:
    if limit <= 0:
        return records

    selected = []

    for label in (0, 1):
        class_records = [record for record in records if record.label == label]

        if not class_records:
            raise ValueError(f"No development recordings found for label {label}")

        count = min(limit, len(class_records))
        indices = np.linspace(
            0, len(class_records) - 1, num=count, dtype=np.int64
        )

        selected.extend(class_records[int(index)] for index in indices)

    return sorted(selected, key=lambda record: str(record.file_path))


def score_recording_both(
    model: LFCCCNNDetector,
    record: Recording,
    preprocessing,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    _, feature_array = process_audio_file(record.file_path, preprocessing)

    features = torch.from_numpy(
        np.array(feature_array[:, None, ...], dtype=np.float32, copy=True)
    )

    outputs = []

    with torch.inference_mode():
        for offset in range(0, features.size(0), batch_size):
            batch = features[offset : offset + batch_size].to(device)
            outputs.append(model(batch).float().cpu())

    logits = torch.cat(outputs, dim=0)

    # Method 1: Original evaluation scoring.
    mean_logits = logits.mean(dim=0)
    original_score = float(torch.softmax(mean_logits, dim=0)[1].item())

    # Method 2: Current live scoring.
    window_scores = torch.softmax(logits, dim=1)[:, 1].numpy()

    if len(window_scores) >= 3:
        consecutive_scores = np.convolve(
            window_scores,
            np.ones(3, dtype=np.float32) / 3.0,
            mode="valid",
        )
        live_score = float(np.max(consecutive_scores))
    else:
        live_score = float(np.mean(window_scores))

    return original_score, float(np.clip(live_score, 0.0, 1.0))


def score_records(
    records: list[Recording],
    model: LFCCCNNDetector,
    preprocessing,
    device: torch.device,
    batch_size: int,
    title: str,
) -> tuple[list[int], list[float], list[float]]:
    labels = []
    original_scores = []
    live_scores = []

    print(f"\nScoring {len(records)} {title} recordings...")

    for index, record in enumerate(records, start=1):
        original, live = score_recording_both(
            model, record, preprocessing, device, batch_size
        )

        labels.append(record.label)
        original_scores.append(original)
        live_scores.append(live)

        if index % 100 == 0 or index == len(records):
            print(f"  {index}/{len(records)} completed")

    return labels, original_scores, live_scores


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare original and live A.U.D.I.O. scoring methods."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt"
    )
    parser.add_argument(
        "--dev-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "asvspoof2019-la.csv",
    )
    parser.add_argument(
        "--eval-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "quick_eval.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "evaluation" / "scoring_comparison",
    )
    parser.add_argument("--dev-limit-per-class", type=int, default=500)
    parser.add_argument("--window-batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")

    args = parser.parse_args()

    if args.dev_limit_per_class < 0 or args.window_batch_size < 1:
        raise ValueError("Invalid development limit or window batch size")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    print(f"Device: {device}")
    print("Loading checkpoint...")

    checkpoint = _load_checkpoint(args.checkpoint, device)
    model = _load_model(checkpoint, device)

    checkpoint_config = checkpoint.get("preprocessing_config")
    if not isinstance(checkpoint_config, dict):
        raise TypeError("Checkpoint has no valid preprocessing configuration")

    config_path = args.output_dir / ".checkpoint_preprocessing.yaml"
    config_path.write_text(
        yaml.safe_dump(checkpoint_config, sort_keys=False), encoding="utf-8"
    )

    try:
        preprocessing = load_preprocessing_config(config_path)
    finally:
        config_path.unlink(missing_ok=True)

    print("Loading development and evaluation recordings...")

    dev_records = read_manifest_records(args.dev_manifest, "dev")
    dev_records = select_dev_sample(dev_records, args.dev_limit_per_class)

    eval_records = _read_evaluation_records(args.eval_manifest, "eval")

    print(f"Development sample: {len(dev_records)} recordings")
    print(f"Held-out evaluation: {len(eval_records)} recordings")

    dev_labels, dev_original, dev_live = score_records(
        dev_records, model, preprocessing, device,
        args.window_batch_size, "development"
    )

    eval_labels, eval_original, eval_live = score_records(
        eval_records, model, preprocessing, device,
        args.window_batch_size, "evaluation"
    )

    print("\nSelecting thresholds using development scores...")

    original_threshold, original_selection = select_f1_threshold(
        dev_labels, dev_original
    )
    live_threshold, live_selection = select_f1_threshold(
        dev_labels, dev_live
    )

    original_metrics = compute_binary_metrics(
        eval_labels, eval_original, original_threshold
    )
    live_metrics = compute_binary_metrics(
        eval_labels, eval_live, live_threshold
    )

    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "development_records": len(dev_records),
        "development_limit_per_class": args.dev_limit_per_class,
        "evaluation_records": len(eval_records),
        "evaluation_source": "quick_eval held-out manifest",
        "threshold_selection": "F1 selected on development data only",
        "methods": {
            "original_mean_logits": {
                "description": "Mean raw window logits, then softmax.",
                "threshold": original_threshold,
                "development_selection": original_selection,
                "evaluation_metrics": original_metrics.to_dict(),
            },
            "live_max_three_consecutive": {
                "description": "Maximum mean of three consecutive window spoof probabilities.",
                "threshold": live_threshold,
                "development_selection": live_selection,
                "evaluation_metrics": live_metrics.to_dict(),
            },
        },
    }

    report_path = args.output_dir / "comparison.json"
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    predictions_path = args.output_dir / "comparison_predictions.csv"

    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "file_path",
            "true_label",
            "original_spoof_score",
            "original_prediction",
            "live_spoof_score",
            "live_prediction",
        ])

        for record, original, live in zip(
            eval_records, eval_original, eval_live
        ):
            writer.writerow([
                str(record.file_path),
                record.label,
                original,
                int(original >= original_threshold),
                live,
                int(live >= live_threshold),
            ])

    print("\n========== COMPARISON RESULTS ==========")

    for name, metrics in (
        ("ORIGINAL METHOD", original_metrics),
        ("LIVE METHOD", live_metrics),
    ):
        print(f"\n{name}")
        print(f"Threshold:  {metrics.threshold:.6f}")
        print(f"Accuracy:   {(sum(metrics.confusion_matrix[0]) + sum(metrics.confusion_matrix[1])) / metrics.support * 100:.2f}%")
        print(f"Precision:  {metrics.precision * 100:.2f}%")
        print(f"Recall:     {metrics.recall * 100:.2f}%")
        print(f"F1 score:   {metrics.f1 * 100:.2f}%")
        print(f"False positives: {metrics.confusion_matrix[0][1]}")
        print(f"False negatives: {metrics.confusion_matrix[1][0]}")

    print("\nReports saved:")
    print(report_path)
    print(predictions_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

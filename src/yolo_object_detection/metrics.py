"""Evaluation, bounding-box matching, and scikit-learn metric utilities for YOLO PPE detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Distinct BGR/RGB palette for the 6 PPE classes + fallback
CLASS_COLORS_RGB: list[tuple[int, int, int]] = [
    (34, 197, 94),    # Helmet - green
    (59, 130, 246),   # Person - blue
    (245, 158, 11),   # Safety_shoes - amber
    (16, 185, 129),   # Vest - emerald
    (239, 68, 68),    # no-helmet - red
    (249, 115, 22),   # no-vest - orange
]


@dataclass
class BoxRecord:
    """Single bounding box in pixel XYXY coordinates."""

    class_id: int
    class_name: str
    xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass
class MatchResult:
    """Result of 1-to-1 IoU matching between ground truth and predicted boxes."""

    matched_pairs: list[dict[str, Any]]
    unmatched_gt: list[BoxRecord]
    unmatched_pred: list[BoxRecord]
    y_true_full: list[int]
    y_pred_full: list[int]
    y_true_matched: list[int]
    y_pred_matched: list[int]


def get_project_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_class_names(data_yaml_path: Path) -> list[str]:
    """Load ordered class names from a YOLO data.yaml file."""
    with open(data_yaml_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    names = config.get("names", [])
    if isinstance(names, dict):
        return [names[idx] for idx in sorted(names.keys())]
    return list(names)


def parse_yolo_label_text(
    label_text: str,
    image_width: int,
    image_height: int,
    class_names: list[str],
) -> list[BoxRecord]:
    """Parse YOLO normalized label lines into pixel XYXY BoxRecord objects."""
    boxes: list[BoxRecord] = []
    for raw_line in label_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            continue

        x1 = max(0.0, (xc - w / 2.0) * image_width)
        y1 = max(0.0, (yc - h / 2.0) * image_height)
        x2 = min(float(image_width), (xc + w / 2.0) * image_width)
        y2 = min(float(image_height), (yc + h / 2.0) * image_height)

        if x2 <= x1 or y2 <= y1:
            continue

        name = (
            class_names[class_id]
            if 0 <= class_id < len(class_names)
            else f"class_{class_id}"
        )
        boxes.append(
            BoxRecord(
                class_id=class_id,
                class_name=name,
                xyxy=(x1, y1, x2, y2),
                confidence=1.0,
            )
        )
    return boxes


def load_yolo_label_file(
    label_path: Path,
    image_width: int,
    image_height: int,
    class_names: list[str],
) -> list[BoxRecord]:
    """Load YOLO ground-truth annotations from a .txt file if present."""
    if not label_path.exists():
        return []
    text = label_path.read_text(encoding="utf-8")
    return parse_yolo_label_text(text, image_width, image_height, class_names)


def extract_yolo_predictions(
    yolo_result: Any,
    model_names: dict[int, str] | list[str],
) -> list[BoxRecord]:
    """Convert an Ultralytics Results object into a list of BoxRecord instances."""
    boxes: list[BoxRecord] = []
    if yolo_result is None or yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return boxes

    xyxy_arr = yolo_result.boxes.xyxy.cpu().numpy()
    cls_arr = yolo_result.boxes.cls.cpu().numpy().astype(int)
    conf_arr = yolo_result.boxes.conf.cpu().numpy()

    for coords, class_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
        if isinstance(model_names, dict):
            name = model_names.get(int(class_id), f"class_{int(class_id)}")
        elif 0 <= int(class_id) < len(model_names):
            name = model_names[int(class_id)]
        else:
            name = f"class_{int(class_id)}"

        boxes.append(
            BoxRecord(
                class_id=int(class_id),
                class_name=name,
                xyxy=(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])),
                confidence=float(conf),
            )
        )
    return boxes


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union (IoU) between two XYXY boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0.0:
        return 0.0
    return inter_area / union


def match_boxes(
    gt_boxes: list[BoxRecord],
    pred_boxes: list[BoxRecord],
    background_id: int,
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Perform greedy 1-to-1 IoU matching between ground truth and predictions."""
    candidate_pairs: list[tuple[float, int, int]] = []
    for gt_idx, gt in enumerate(gt_boxes):
        for pred_idx, pred in enumerate(pred_boxes):
            iou = compute_iou(gt.xyxy, pred.xyxy)
            if iou >= iou_threshold:
                candidate_pairs.append((iou, gt_idx, pred_idx))

    # Prioritize exact class matches slightly only on identical IoU, otherwise highest IoU first
    candidate_pairs.sort(
        key=lambda item: (
            item[0],
            gt_boxes[item[1]].class_id == pred_boxes[item[2]].class_id,
        ),
        reverse=True,
    )

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched_pairs: list[dict[str, Any]] = []
    y_true_full: list[int] = []
    y_pred_full: list[int] = []
    y_true_matched: list[int] = []
    y_pred_matched: list[int] = []

    for iou, gt_idx, pred_idx in candidate_pairs:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        gt = gt_boxes[gt_idx]
        pred = pred_boxes[pred_idx]

        matched_pairs.append(
            {
                "gt_idx": gt_idx,
                "pred_idx": pred_idx,
                "gt_class_id": gt.class_id,
                "gt_class": gt.class_name,
                "pred_class_id": pred.class_id,
                "pred_class": pred.class_name,
                "confidence": pred.confidence,
                "iou": iou,
                "correct_class": gt.class_id == pred.class_id,
            }
        )
        y_true_full.append(gt.class_id)
        y_pred_full.append(pred.class_id)
        y_true_matched.append(gt.class_id)
        y_pred_matched.append(pred.class_id)

    unmatched_gt: list[BoxRecord] = []
    for gt_idx, gt in enumerate(gt_boxes):
        if gt_idx not in matched_gt:
            unmatched_gt.append(gt)
            y_true_full.append(gt.class_id)
            y_pred_full.append(background_id)

    unmatched_pred: list[BoxRecord] = []
    for pred_idx, pred in enumerate(pred_boxes):
        if pred_idx not in matched_pred:
            unmatched_pred.append(pred)
            y_true_full.append(background_id)
            y_pred_full.append(pred.class_id)

    return MatchResult(
        matched_pairs=matched_pairs,
        unmatched_gt=unmatched_gt,
        unmatched_pred=unmatched_pred,
        y_true_full=y_true_full,
        y_pred_full=y_pred_full,
        y_true_matched=y_true_matched,
        y_pred_matched=y_pred_matched,
    )


def compute_sklearn_metrics(
    y_true_full: list[int],
    y_pred_full: list[int],
    y_true_matched: list[int],
    y_pred_matched: list[int],
    class_names: list[str],
    ious: list[float] | None = None,
) -> dict[str, Any]:
    """Compute scikit-learn classification & detection accuracy metrics."""
    num_classes = len(class_names)
    fg_labels = list(range(num_classes))
    all_labels = fg_labels + [num_classes]
    all_label_names = list(class_names) + ["Background"]

    if not y_true_full:
        return {
            "has_samples": False,
            "detection_accuracy": 0.0,
            "matched_accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_weighted": 0.0,
            "mean_iou": 0.0,
            "matched_count": 0,
            "report_df": pd.DataFrame(),
            "confusion_matrix": np.zeros((num_classes + 1, num_classes + 1), dtype=int),
            "confusion_labels": all_label_names,
        }

    # Include any out-of-range label IDs if evaluating an unaligned pretrained model (e.g. COCO)
    observed_fg = sorted(
        {
            lbl
            for lbl in (y_true_full + y_pred_full)
            if lbl != num_classes and 0 <= lbl < num_classes
        }
    )
    metric_labels = observed_fg if observed_fg else fg_labels

    detection_acc = float(accuracy_score(y_true_full, y_pred_full))
    matched_acc = (
        float(accuracy_score(y_true_matched, y_pred_matched))
        if y_true_matched
        else 0.0
    )

    precision_macro = float(
        precision_score(
            y_true_full, y_pred_full, labels=metric_labels, average="macro", zero_division=0
        )
    )
    recall_macro = float(
        recall_score(
            y_true_full, y_pred_full, labels=metric_labels, average="macro", zero_division=0
        )
    )
    f1_macro = float(
        f1_score(
            y_true_full, y_pred_full, labels=metric_labels, average="macro", zero_division=0
        )
    )

    precision_weighted = float(
        precision_score(
            y_true_full,
            y_pred_full,
            labels=metric_labels,
            average="weighted",
            zero_division=0,
        )
    )
    recall_weighted = float(
        recall_score(
            y_true_full,
            y_pred_full,
            labels=metric_labels,
            average="weighted",
            zero_division=0,
        )
    )
    f1_weighted = float(
        f1_score(
            y_true_full,
            y_pred_full,
            labels=metric_labels,
            average="weighted",
            zero_division=0,
        )
    )

    report_dict = classification_report(
        y_true_full,
        y_pred_full,
        labels=fg_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for name in class_names:
        if name in report_dict:
            entry = report_dict[name]
            report_rows.append(
                {
                    "Class": name,
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support (GT)": int(entry["support"]),
                }
            )
    for avg_key in ("macro avg", "weighted avg"):
        if avg_key in report_dict:
            entry = report_dict[avg_key]
            report_rows.append(
                {
                    "Class": avg_key.title(),
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support (GT)": int(entry["support"]),
                }
            )

    cm = confusion_matrix(y_true_full, y_pred_full, labels=all_labels)
    mean_iou = float(np.mean(ious)) if ious else 0.0

    return {
        "has_samples": True,
        "detection_accuracy": detection_acc,
        "matched_accuracy": matched_acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "mean_iou": mean_iou,
        "matched_count": len(y_true_matched),
        "report_df": pd.DataFrame(report_rows),
        "confusion_matrix": cm,
        "confusion_labels": all_label_names,
    }


def draw_boxes_on_image(
    image: Image.Image,
    boxes: list[BoxRecord],
    show_confidence: bool = False,
    prefix: str = "",
) -> Image.Image:
    """Draw bounding boxes and labels onto a PIL RGB image."""
    rgb = np.array(image.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    thickness = max(2, round(min(h, w) / 280))
    font_scale = max(0.45, min(h, w) / 1100.0)

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy)
        color = CLASS_COLORS_RGB[box.class_id % len(CLASS_COLORS_RGB)]

        cv2.rectangle(rgb, (x1, y1), (x2, y2), color, thickness)

        label = f"{prefix}{box.class_name}"
        if show_confidence:
            label = f"{label} {box.confidence:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y1 = max(0, y1 - text_h - baseline - 6)
        label_y2 = max(text_h + baseline + 6, y1)
        label_x2 = min(w, x1 + text_w + 8)

        cv2.rectangle(rgb, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            rgb,
            label,
            (x1 + 4, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return Image.fromarray(rgb)


def load_training_results(results_csv_path: Path) -> pd.DataFrame | None:
    """Load and clean Ultralytics results.csv training log if available."""
    if not results_csv_path.exists():
        return None
    df = pd.read_csv(results_csv_path)
    df.columns = [col.strip() for col in df.columns]
    return df

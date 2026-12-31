"""Streamlit frontend for PPE YOLO11n inference, reference comparison, and scikit-learn scoring."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

# Ensure `src` is importable when launched via `streamlit run src/app.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yolo_object_detection.metrics import (
    IMAGE_EXTENSIONS,
    BoxRecord,
    compute_sklearn_metrics,
    draw_boxes_on_image,
    extract_yolo_predictions,
    get_project_root,
    load_class_names,
    load_training_results,
    load_yolo_label_file,
    match_boxes,
    parse_yolo_label_text,
)

ROOT = get_project_root()
DATASET_DIR = ROOT / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
RUNS_DIR = ROOT / "runs" / "ppe_yolo11n"
DEFAULT_WEIGHTS = RUNS_DIR / "weights" / "best.pt"
LAST_WEIGHTS = RUNS_DIR / "weights" / "last.pt"
BASELINE_WEIGHTS = ROOT / "yolo11n.pt"


@st.cache_resource(show_spinner="Loading YOLO model weights...")
def load_yolo_model(weights_path: str, file_mtime: float) -> YOLO:
    """Load and cache YOLO model, busting cache if weight file updates."""
    _ = file_mtime
    return YOLO(weights_path)


def discover_weights() -> list[tuple[str, Path]]:
    """Discover available YOLO weight files in the repository."""
    candidates: list[tuple[str, Path]] = []
    if DEFAULT_WEIGHTS.exists():
        candidates.append(("Trained PPE YOLO11n (best.pt)", DEFAULT_WEIGHTS))
    if LAST_WEIGHTS.exists():
        candidates.append(("Trained PPE YOLO11n (last.pt)", LAST_WEIGHTS))
    if BASELINE_WEIGHTS.exists():
        candidates.append(("Pretrained Baseline (yolo11n.pt)", BASELINE_WEIGHTS))
    return candidates


def list_split_images(split: str) -> list[Path]:
    """Return sorted list of image paths for a dataset split."""
    img_dir = DATASET_DIR / split / "images"
    if not img_dir.exists():
        return []
    return sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str) -> plt.Figure:
    """Render a clean annotated confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("Ground Truth Label", fontsize=10)
    ax.set_title(title, fontsize=11, pad=10)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            color = "white" if value > threshold else "#111827"
            ax.text(j, i, str(value), ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    return fig


def render_metrics_section(
    metrics: dict,
    title_prefix: str = "",
) -> None:
    """Display accuracy and scikit-learn evaluation metrics in Streamlit."""
    if not metrics["has_samples"]:
        st.info("No ground-truth or predicted boxes available to compute scores.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        f"{title_prefix}Detection Accuracy",
        f"{metrics['detection_accuracy'] * 100:.2f}%",
        help="sklearn.metrics.accuracy_score across matched boxes, missed GT (FN), and spurious detections (FP).",
    )
    c2.metric(
        "Matched Box Accuracy",
        f"{metrics['matched_accuracy'] * 100:.2f}%",
        help="sklearn.metrics.accuracy_score on spatially localized GT-prediction pairs (IoU >= threshold).",
    )
    c3.metric(
        "Macro Precision",
        f"{metrics['precision_macro'] * 100:.2f}%",
        help="sklearn.metrics.precision_score (macro average across PPE classes).",
    )
    c4.metric(
        "Macro Recall",
        f"{metrics['recall_macro'] * 100:.2f}%",
        help="sklearn.metrics.recall_score (macro average across PPE classes).",
    )
    c5.metric(
        "Macro F1-Score",
        f"{metrics['f1_macro'] * 100:.2f}%",
        help="sklearn.metrics.f1_score (macro average across PPE classes).",
    )

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Weighted Precision", f"{metrics['precision_weighted'] * 100:.2f}%")
    c7.metric("Weighted Recall", f"{metrics['recall_weighted'] * 100:.2f}%")
    c8.metric("Weighted F1-Score", f"{metrics['f1_weighted'] * 100:.2f}%")
    c9.metric("Mean Matched IoU", f"{metrics['mean_iou']:.3f}")

    col_report, col_cm = st.columns([1.05, 1.15])
    with col_report:
        st.markdown("**Scikit-learn Classification Report**")
        st.dataframe(metrics["report_df"], width="stretch", hide_index=True)
    with col_cm:
        st.markdown("**Scikit-learn Confusion Matrix**")
        fig = plot_confusion_matrix(
            metrics["confusion_matrix"],
            metrics["confusion_labels"],
            title="Ground Truth vs Predicted (incl. Background FN/FP)",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def run_single_inference(
    model: YOLO,
    image: Image.Image,
    conf: float,
    iou: float,
    device: str | int,
) -> tuple[list[BoxRecord], float]:
    """Run YOLO inference on one PIL image and return predictions + latency (ms)."""
    start = time.perf_counter()
    results = model.predict(
        source=image,
        imgsz=640,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    preds = extract_yolo_predictions(results[0], model.names) if results else []
    return preds, latency_ms


def main() -> None:
    st.set_page_config(
        page_title="PPE YOLO11n Detection & Scoring",
        page_icon="🦺",
        layout="wide",
    )

    st.title("🦺 PPE Object Detection — Trained YOLO11n & Scikit-learn Dashboard")
    st.caption(
        "Compare ground-truth reference images with trained YOLO11n predictions and inspect "
        "accuracy, precision, recall, F1-score, classification report, and confusion matrix."
    )

    if not DATA_YAML.exists():
        st.error(f"Dataset configuration not found at `{DATA_YAML}`.")
        return

    class_names = load_class_names(DATA_YAML)
    device: str | int = 0 if torch.cuda.is_available() else "cpu"
    device_label = (
        f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
    )

    # Sidebar configuration
    with st.sidebar:
        st.header("Model & Thresholds")
        weight_options = discover_weights()
        if not weight_options:
            st.error("No YOLO `.pt` weight files found in `runs/ppe_yolo11n/weights/` or root.")
            return

        selected_label = st.selectbox(
            "Model Weights",
            options=[label for label, _ in weight_options],
            index=0,
        )
        selected_weights = dict(weight_options)[selected_label]
        custom_path_str = st.text_input(
            "Or custom `.pt` path (optional)",
            value="",
            placeholder="runs/ppe_yolo11n/weights/best.pt",
        ).strip()
        if custom_path_str:
            candidate = Path(custom_path_str)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if candidate.exists():
                selected_weights = candidate
            else:
                st.warning(f"Custom path not found: `{candidate}`. Using selected dropdown model.")

        conf_threshold = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
        nms_iou_threshold = st.slider("NMS IoU Threshold", 0.10, 0.95, 0.45, 0.05)
        match_iou_threshold = st.slider(
            "Evaluation Match IoU",
            0.10,
            0.95,
            0.50,
            0.05,
            help="Minimum IoU between a predicted box and a ground-truth box to count as a localized match.",
        )

        st.divider()
        st.markdown(f"**Compute Device:** `{device_label}`")
        st.markdown(f"**Classes ({len(class_names)}):** {', '.join(class_names)}")
        st.markdown(f"**Active Weights:** `{selected_weights.relative_to(ROOT) if selected_weights.is_relative_to(ROOT) else selected_weights}`")

        if "Baseline" in selected_label:
            st.warning(
                "Baseline `yolo11n.pt` uses 80 COCO classes, not the 6 PPE classes. "
                "Scikit-learn PPE scores apply properly to the fine-tuned PPE weights (`best.pt` / `last.pt`)."
            )

    model = load_yolo_model(str(selected_weights), selected_weights.stat().st_mtime)

    tab_single, tab_eval, tab_training = st.tabs(
        [
            "🔍 Image Detection & Reference Comparison",
            "📊 Dataset Split Evaluation (Scikit-learn)",
            "📈 Training Progress & Dataset Overview",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Image Inference + Reference Image + Scikit-learn
    # ------------------------------------------------------------------
    with tab_single:
        input_mode = st.radio(
            "Select Input Source",
            options=["Dataset Split Image (with Ground-Truth Reference)", "Upload Custom Image"],
            horizontal=True,
        )

        pil_image: Image.Image | None = None
        gt_boxes: list[BoxRecord] = []
        extra_reference_image: Image.Image | None = None
        image_title = ""

        if input_mode == "Dataset Split Image (with Ground-Truth Reference)":
            col_split, col_img, col_rand = st.columns([1, 2.5, 0.8])
            with col_split:
                split_choice = st.selectbox("Dataset Split", ["test", "valid", "train"], index=0)
            split_images = list_split_images(split_choice)

            if not split_images:
                st.warning(f"No images found in `dataset/{split_choice}/images`.")
            else:
                state_key = f"selected_idx_{split_choice}"
                if state_key not in st.session_state:
                    st.session_state[state_key] = 0

                with col_rand:
                    st.write("")
                    st.write("")
                    if st.button("🎲 Random Image", width="stretch"):
                        st.session_state[state_key] = random.randrange(len(split_images))

                with col_img:
                    idx = st.selectbox(
                        f"Select Image ({len(split_images)} available)",
                        options=list(range(len(split_images))),
                        index=min(st.session_state[state_key], len(split_images) - 1),
                        format_func=lambda i: split_images[i].name,
                    )
                    st.session_state[state_key] = idx

                chosen_path = split_images[idx]
                image_title = chosen_path.name
                pil_image = Image.open(chosen_path).convert("RGB")
                label_path = DATASET_DIR / split_choice / "labels" / f"{chosen_path.stem}.txt"
                gt_boxes = load_yolo_label_file(
                    label_path, pil_image.width, pil_image.height, class_names
                )
        else:
            up_col1, up_col2, up_col3 = st.columns(3)
            with up_col1:
                uploaded_img = st.file_uploader(
                    "Upload Target Image",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                )
            with up_col2:
                uploaded_label = st.file_uploader(
                    "Optional: YOLO Ground-Truth `.txt`",
                    type=["txt"],
                    help="Provide YOLO annotations for the uploaded image to compute accuracy & scikit-learn metrics.",
                )
            with up_col3:
                uploaded_ref_img = st.file_uploader(
                    "Optional: Separate Reference Image",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    help="Optional visual reference image to display alongside the model prediction.",
                )

            if uploaded_img is not None:
                image_title = uploaded_img.name
                pil_image = Image.open(uploaded_img).convert("RGB")
                if uploaded_label is not None:
                    label_text = uploaded_label.getvalue().decode("utf-8", errors="replace")
                    gt_boxes = parse_yolo_label_text(
                        label_text, pil_image.width, pil_image.height, class_names
                    )
                if uploaded_ref_img is not None:
                    extra_reference_image = Image.open(uploaded_ref_img).convert("RGB")

        if pil_image is not None:
            preds, latency_ms = run_single_inference(
                model, pil_image, conf_threshold, nms_iou_threshold, device
            )
            pred_image = draw_boxes_on_image(pil_image, preds, show_confidence=True)

            show_gt_overlay = True
            if gt_boxes:
                show_gt_overlay = st.checkbox(
                    "Overlay Ground-Truth Annotations on Reference Image", value=True
                )

            if extra_reference_image is not None:
                ref_image = extra_reference_image
                ref_caption = f"Uploaded Reference Image ({extra_reference_image.width}x{extra_reference_image.height})"
            elif gt_boxes and show_gt_overlay:
                ref_image = draw_boxes_on_image(
                    pil_image, gt_boxes, show_confidence=False, prefix="GT: "
                )
                ref_caption = f"Reference Image with Ground Truth ({len(gt_boxes)} boxes)"
            else:
                ref_image = pil_image
                ref_caption = f"Original Reference Image ({pil_image.width}x{pil_image.height})"

            col_ref, col_pred = st.columns(2)
            with col_ref:
                st.subheader("Reference Image")
                st.image(ref_image, caption=ref_caption, width="stretch")
            with col_pred:
                st.subheader("Trained YOLO Model Output")
                st.image(
                    pred_image,
                    caption=f"YOLO Output — {len(preds)} detections in {latency_ms:.1f} ms ({image_title})",
                    width="stretch",
                )

            st.divider()

            # Per-image metrics & scikit-learn evaluation
            if gt_boxes:
                st.subheader("Image Accuracy & Scikit-learn Evaluation")
                match_res = match_boxes(
                    gt_boxes,
                    preds,
                    background_id=len(class_names),
                    iou_threshold=match_iou_threshold,
                )
                img_metrics = compute_sklearn_metrics(
                    match_res.y_true_full,
                    match_res.y_pred_full,
                    match_res.y_true_matched,
                    match_res.y_pred_matched,
                    class_names,
                    ious=[p["iou"] for p in match_res.matched_pairs],
                )

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Ground-Truth Objects", len(gt_boxes))
                s2.metric("Predicted Objects", len(preds))
                s3.metric("Matched (IoU ≥ thresh)", len(match_res.matched_pairs))
                s4.metric(
                    "Missed (FN) / Spurious (FP)",
                    f"{len(match_res.unmatched_gt)} / {len(match_res.unmatched_pred)}",
                )

                render_metrics_section(img_metrics)

                with st.expander("Detailed Box-by-Box Matching & Predictions", expanded=False):
                    rows = []
                    for pair in match_res.matched_pairs:
                        rows.append(
                            {
                                "Status": "✅ Correct" if pair["correct_class"] else "⚠️ Misclassified",
                                "GT Class": pair["gt_class"],
                                "Predicted Class": pair["pred_class"],
                                "Confidence": round(pair["confidence"], 4),
                                "IoU": round(pair["iou"], 4),
                            }
                        )
                    for fn_box in match_res.unmatched_gt:
                        rows.append(
                            {
                                "Status": "❌ Missed (FN)",
                                "GT Class": fn_box.class_name,
                                "Predicted Class": "Background",
                                "Confidence": 0.0,
                                "IoU": 0.0,
                            }
                        )
                    for fp_box in match_res.unmatched_pred:
                        rows.append(
                            {
                                "Status": "🚫 Spurious (FP)",
                                "GT Class": "Background",
                                "Predicted Class": fp_box.class_name,
                                "Confidence": round(fp_box.confidence, 4),
                                "IoU": 0.0,
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.subheader("Detection Summary")
                d1, d2, d3 = st.columns(3)
                d1.metric("Total Detections", len(preds))
                d2.metric(
                    "Mean Confidence",
                    f"{np.mean([p.confidence for p in preds]):.3f}" if preds else "0.000",
                )
                d3.metric("Inference Latency", f"{latency_ms:.1f} ms")
                st.info(
                    "No ground-truth `.txt` labels attached to this image. Upload a YOLO `.txt` "
                    "annotation file above or switch to **Dataset Split Image** to compute per-image "
                    "accuracy and scikit-learn scores, or run full-split scoring in the next tab."
                )

            if preds:
                with st.expander("Raw Predicted Bounding Boxes", expanded=not bool(gt_boxes)):
                    pred_df = pd.DataFrame(
                        [
                            {
                                "Class": p.class_name,
                                "Confidence": round(p.confidence, 4),
                                "x1": round(p.xyxy[0], 1),
                                "y1": round(p.xyxy[1], 1),
                                "x2": round(p.xyxy[2], 1),
                                "y2": round(p.xyxy[3], 1),
                            }
                            for p in preds
                        ]
                    )
                    st.dataframe(pred_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: Full Dataset Split Evaluation (Scikit-learn + Ultralytics)
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Aggregate Scikit-learn Evaluation on Dataset Split")
        ev_c1, ev_c2, ev_c3 = st.columns([1, 1.5, 1.5])
        with ev_c1:
            eval_split = st.selectbox("Split to Evaluate", ["test", "valid"], index=0)
        eval_images = list_split_images(eval_split)
        with ev_c2:
            max_images = st.slider(
                "Number of Images",
                min_value=1,
                max_value=max(1, len(eval_images)),
                value=len(eval_images),
            )
        with ev_c3:
            st.write("")
            st.write("")
            run_eval_btn = st.button(
                "🚀 Run Scikit-learn Evaluation", type="primary", width="stretch"
            )

        if run_eval_btn and eval_images:
            subset = eval_images[:max_images]
            progress = st.progress(0, text="Running YOLO inference across dataset split...")
            all_y_true_full: list[int] = []
            all_y_pred_full: list[int] = []
            all_y_true_matched: list[int] = []
            all_y_pred_matched: list[int] = []
            all_ious: list[float] = []
            latencies: list[float] = []
            per_image_rows: list[dict] = []

            for idx, img_path in enumerate(subset):
                img = Image.open(img_path).convert("RGB")
                lbl_path = DATASET_DIR / eval_split / "labels" / f"{img_path.stem}.txt"
                gt = load_yolo_label_file(lbl_path, img.width, img.height, class_names)
                preds, lat_ms = run_single_inference(
                    model, img, conf_threshold, nms_iou_threshold, device
                )
                latencies.append(lat_ms)

                m = match_boxes(
                    gt,
                    preds,
                    background_id=len(class_names),
                    iou_threshold=match_iou_threshold,
                )
                all_y_true_full.extend(m.y_true_full)
                all_y_pred_full.extend(m.y_pred_full)
                all_y_true_matched.extend(m.y_true_matched)
                all_y_pred_matched.extend(m.y_pred_matched)
                pair_ious = [p["iou"] for p in m.matched_pairs]
                all_ious.extend(pair_ious)

                correct = sum(1 for p in m.matched_pairs if p["correct_class"])
                total_events = len(m.y_true_full)
                img_acc = (correct / total_events) if total_events > 0 else 1.0
                per_image_rows.append(
                    {
                        "Image": img_path.name,
                        "GT Boxes": len(gt),
                        "Pred Boxes": len(preds),
                        "Correct Matches": correct,
                        "Image Accuracy": round(img_acc, 4),
                        "Latency (ms)": round(lat_ms, 2),
                    }
                )
                progress.progress(
                    (idx + 1) / len(subset),
                    text=f"Evaluated {idx + 1}/{len(subset)} images...",
                )

            progress.empty()
            split_metrics = compute_sklearn_metrics(
                all_y_true_full,
                all_y_pred_full,
                all_y_true_matched,
                all_y_pred_matched,
                class_names,
                ious=all_ious,
            )
            st.session_state["split_eval_result"] = {
                "split": eval_split,
                "count": len(subset),
                "metrics": split_metrics,
                "avg_latency": float(np.mean(latencies)),
                "per_image_df": pd.DataFrame(per_image_rows),
            }

        if "split_eval_result" in st.session_state:
            res = st.session_state["split_eval_result"]
            avg_lat = res["avg_latency"]
            fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0
            st.success(
                f"Evaluated **{res['count']}** images from `{res['split']}` — "
                f"Avg Latency: **{avg_lat:.2f} ms/img** (~{fps:.1f} FPS)"
            )
            render_metrics_section(res["metrics"], title_prefix="Split ")

            with st.expander("Per-Image Accuracy & Latency Breakdown", expanded=False):
                st.dataframe(res["per_image_df"], width="stretch", hide_index=True)

        st.divider()
        st.subheader("Native Ultralytics Validation Metrics (mAP50 / mAP50-95)")
        if st.button("📐 Run Ultralytics `model.val()` on Selected Split"):
            with st.spinner(f"Running Ultralytics validation on `{eval_split}`..."):
                val_split_arg = "val" if eval_split == "valid" else eval_split
                val_res = model.val(
                    data=str(DATA_YAML),
                    split=val_split_arg,
                    imgsz=640,
                    conf=conf_threshold,
                    iou=nms_iou_threshold,
                    device=device,
                    verbose=False,
                    plots=False,
                )
                box_metrics = val_res.box
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Box Precision (mp)", f"{float(box_metrics.mp) * 100:.2f}%")
                v2.metric("Box Recall (mr)", f"{float(box_metrics.mr) * 100:.2f}%")
                v3.metric("mAP@0.50", f"{float(box_metrics.map50) * 100:.2f}%")
                v4.metric("mAP@0.50:0.95", f"{float(box_metrics.map) * 100:.2f}%")

    # ------------------------------------------------------------------
    # TAB 3: Training Progress & Dataset Overview
    # ------------------------------------------------------------------
    with tab_training:
        st.subheader("YOLO11n Training Progress (`runs/ppe_yolo11n/results.csv`)")
        results_df = load_training_results(RUNS_DIR / "results.csv")
        if results_df is None or results_df.empty:
            st.info("No `results.csv` found yet.")
        else:
            latest = results_df.iloc[-1]
            best_map_idx = results_df["metrics/mAP50(B)"].idxmax()
            best_row = results_df.loc[best_map_idx]

            t1, t2, t3, t4, t5 = st.columns(5)
            t1.metric("Logged Epochs", int(latest["epoch"]))
            t2.metric("Best mAP@50", f"{float(best_row['metrics/mAP50(B)']) * 100:.2f}%")
            t3.metric("Best mAP@50-95", f"{float(best_row['metrics/mAP50-95(B)']) * 100:.2f}%")
            t4.metric("Latest Precision", f"{float(latest['metrics/precision(B)']) * 100:.2f}%")
            t5.metric("Latest Recall", f"{float(latest['metrics/recall(B)']) * 100:.2f}%")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Validation Precision, Recall & mAP**")
                metric_cols = [
                    "metrics/precision(B)",
                    "metrics/recall(B)",
                    "metrics/mAP50(B)",
                    "metrics/mAP50-95(B)",
                ]
                st.line_chart(results_df.set_index("epoch")[metric_cols])
            with ch2:
                st.markdown("**Training & Validation Box/Class Losses**")
                loss_cols = [
                    "train/box_loss",
                    "train/cls_loss",
                    "val/box_loss",
                    "val/cls_loss",
                ]
                st.line_chart(results_df.set_index("epoch")[loss_cols])

            with st.expander("Raw Training Log (`results.csv`)", expanded=False):
                st.dataframe(results_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Dataset Overview")
        split_counts = {
            split: len(list_split_images(split)) for split in ("train", "valid", "test")
        }
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Train Images", split_counts["train"])
        dc2.metric("Validation Images", split_counts["valid"])
        dc3.metric("Test Images", split_counts["test"])
        dc4.metric("Total Images", sum(split_counts.values()))

        dist_img = ROOT / "results" / "class_distribution.png"
        if dist_img.exists():
            st.image(str(dist_img), caption="PPE Dataset Object Class Distribution")


if __name__ == "__main__":
    main()

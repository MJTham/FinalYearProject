"""
Continual Learning Dashboard (Streamlit)

Decouples pure inference, annotation, metrics parsing, and temp-file safety helpers
from Streamlit rendering so core logic is unit-testable and resilient across platforms.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.config import DEFAULT_CONFIG, VOC_CLASSES, resolve_device, verify_artifact_sha256

# Configuration & Safety Bounds
FONT_SIZE = 24
YOLO_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_FRAME_STRIDE = 3
MAX_UPLOAD_MB = 100
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_VIDEO_FRAMES = 3000

VOC_CLASS_LIST = list(VOC_CLASSES)
TASK1_SET = set(VOC_CLASS_LIST[:10])
VOC_TASKS = ["Task 1 (0-9)"] * 10 + ["Task 2 (10-19)"] * 10

# Okabe-Ito colorblind-safe palette
TASK_COLORS = {
    "Task 1 (0-9)": "#0072B2",
    "Task 2 (10-19)": "#D55E00",
}

MODEL_LABELS = {
    "Baseline": "Baseline (Model T1)",
    "Naive": "2nd training without exemplar (Model T2)",
    "Continual": "Continual (Model T2)",
}


@dataclass(frozen=True)
class Detection:
    bbox: tuple[int, int, int, int]
    cls_name: str
    confidence: float
    task_label: str


def get_overlay_font(size: int = FONT_SIZE):
    """Load scalable default font with fallback for older Pillow versions."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def safe_eval_metric(metrics_dict: Any, key: str) -> Optional[float]:
    if not isinstance(metrics_dict, Mapping):
        return None
    val = metrics_dict.get(key)
    return float(val) if isinstance(val, (int, float)) else None


def load_metrics_file(path: str | Path) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Load and validate evaluation_results/metrics.json safely."""
    metrics_path = Path(path)
    if not metrics_path.exists():
        return None, f"Metrics file not found at `{metrics_path}`. Run `python src/06_evaluate.py` first."
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, f"Invalid JSON structure in `{metrics_path}` (expected JSON object)."
        return data, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Failed to read `{metrics_path}`: {exc}"


def build_stability_df(metrics_data: Mapping[str, Any]) -> pd.DataFrame:
    """Build Task 1 (Stability) comparison table."""
    baseline_map50 = safe_eval_metric(metrics_data.get("Baseline", {}).get("T1_Eval"), "map50")
    rows = []
    for key in ("Baseline", "Naive", "Continual"):
        t1_eval = metrics_data.get(key, {}).get("T1_Eval")
        curr_map50 = safe_eval_metric(t1_eval, "map50")
        forgetting_val = (
            baseline_map50 - curr_map50
            if key != "Baseline" and baseline_map50 is not None and curr_map50 is not None
            else None
        )
        rows.append(
            {
                "Model": MODEL_LABELS[key],
                "Task 1 mAP@50": fmt_pct(curr_map50),
                "Task 1 mAP@50-95": fmt_pct(safe_eval_metric(t1_eval, "map50-95")),
                "Task 1 Precision": fmt_pct(safe_eval_metric(t1_eval, "precision")),
                "Task 1 Recall": fmt_pct(safe_eval_metric(t1_eval, "recall")),
                "Forgetting mAP@50": fmt_pct(forgetting_val) if key != "Baseline" else "N/A",
            }
        )
    return pd.DataFrame(rows)


def build_plasticity_df(metrics_data: Mapping[str, Any]) -> pd.DataFrame:
    """Build Task 2 (Plasticity) comparison table."""
    rows = []
    for key in ("Baseline", "Naive", "Continual"):
        t2_eval = metrics_data.get(key, {}).get("T2_Eval")
        rows.append(
            {
                "Model": MODEL_LABELS[key],
                "Task 2 mAP@50": fmt_pct(safe_eval_metric(t2_eval, "map50")),
                "Task 2 mAP@50-95": fmt_pct(safe_eval_metric(t2_eval, "map50-95")),
                "Task 2 Precision": fmt_pct(safe_eval_metric(t2_eval, "precision")),
                "Task 2 Recall": fmt_pct(safe_eval_metric(t2_eval, "recall")),
            }
        )
    return pd.DataFrame(rows)


def format_plasticity_conclusion(naive_t2: Optional[float], cont_t2: Optional[float]) -> tuple[str, str]:
    """Return (level, markdown_message) handling positive, zero, and negative gaps cleanly."""
    if naive_t2 is None or cont_t2 is None:
        return "info", "**Plasticity (New Learning):** Insufficient Task 2 metrics to compare models."

    diff = cont_t2 - naive_t2
    if diff >= 0:
        return (
            "success",
            f"**Plasticity (New Learning):** Strong Learning Capability. The Continual model achieved "
            f"**{cont_t2:.2%}** mAP@50, outperforming the Naive model without exemplars by "
            f"**+{diff * 100:.2f}** percentage points.",
        )

    gap = -diff
    if gap < 0.10:
        return (
            "success",
            f"**Plasticity (New Learning):** Strong Learning Capability. The Continual model achieved "
            f"**{cont_t2:.2%}** mAP@50, only **{gap * 100:.2f}** percentage points lower than the "
            f"Naive model without exemplars.",
        )
    return (
        "info",
        f"**Plasticity (New Learning):** Moderate Learning Capability. The Continual model achieved "
        f"**{cont_t2:.2%}** mAP@50 with a **{gap * 100:.2f}** percentage point trade-off.",
    )


def validate_upload_size(num_bytes: int, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """Reject oversized uploads before writing to disk."""
    if num_bytes <= 0:
        raise ValueError("Uploaded file is empty.")
    if num_bytes > max_bytes:
        raise ValueError(
            f"Uploaded video ({num_bytes / (1024 * 1024):.1f} MB) exceeds the "
            f"{max_bytes / (1024 * 1024):.0f} MB safety limit."
        )


def write_temp_video(data: bytes, suffix: str = ".mp4") -> Path:
    """Write uploaded video bytes to a closed temporary file (caller cleans up in finally)."""
    validate_upload_size(len(data))
    safe_suffix = suffix if suffix in (".mp4", ".mov", ".avi") else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        return Path(tmp.name)


def run_inference(
    image_rgb: np.ndarray,
    model: Any,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    device: Optional[str] = None,
) -> tuple[list[Detection], dict[str, int]]:
    """Run YOLO detection on an RGB numpy frame and return structured detections + counts."""
    image_pil = Image.fromarray(image_rgb)
    kwargs: dict[str, Any] = {"conf": conf_threshold, "verbose": False}
    if device:
        kwargs["device"] = device
    results = model(image_pil, **kwargs)

    counts = {cls: 0 for cls in VOC_CLASS_LIST}
    detections: list[Detection] = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        cls_id = int(box.cls[0].item())
        cls_name = model.names[cls_id]
        if cls_name in counts:
            counts[cls_name] += 1
        task_label = "Task 1 (0-9)" if cls_name in TASK1_SET else "Task 2 (10-19)"
        detections.append(Detection((x1, y1, x2, y2), cls_name, conf, task_label))

    return detections, counts


def annotate_frame(
    image_rgb: np.ndarray,
    detections: list[Detection],
    font=None,
) -> np.ndarray:
    """Draw accessible task-coded bounding boxes and high-contrast label pills."""
    font = font or get_overlay_font()
    image_pil = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(image_pil)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = TASK_COLORS[det.task_label]
        tag = "T1" if det.cls_name in TASK1_SET else "T2"
        label = f"[{tag}] {det.cls_name} {det.confidence:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        label_y = max(0, y1 - th - 6)
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=color)
        draw.text((x1 + 4, label_y + 3), label, fill="#FFFFFF", font=font)

    return np.array(image_pil)


def create_chart(counts: Mapping[str, int], title: str) -> alt.Chart:
    """Generate an accessible Okabe-Ito color-coded Altair detection bar chart."""
    data = pd.DataFrame(
        {
            "Class": VOC_CLASS_LIST,
            "Count": [counts.get(c, 0) for c in VOC_CLASS_LIST],
            "Task": VOC_TASKS,
        }
    )
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Class",
                sort=None,
                axis=alt.Axis(labelAngle=-45, title="Class (0-19)", labelFontSize=12, titleFontSize=13),
            ),
            y=alt.Y("Count", title="Total Detections", axis=alt.Axis(labelFontSize=12, titleFontSize=13)),
            color=alt.Color(
                "Task",
                scale=alt.Scale(
                    domain=["Task 1 (0-9)", "Task 2 (10-19)"],
                    range=[TASK_COLORS["Task 1 (0-9)"], TASK_COLORS["Task 2 (10-19)"]],
                ),
            ),
            tooltip=["Class", "Count", "Task"],
        )
        .properties(title=title, height=300)
    )


def render_app() -> None:
    import cv2
    import streamlit as st
    from ultralytics import YOLO

    st.set_page_config(page_title="Continual Learning Demo", layout="wide")
    st.title("Continual Learning Dashboard")

    @st.cache_resource
    def load_models() -> tuple[dict[str, Any], dict[str, str]]:
        model_paths = {
            "Baseline": DEFAULT_CONFIG.models_dir / "model_t1.pt",
            "Naive": DEFAULT_CONFIG.models_dir / "model_t2_naive.pt",
            "Continual": DEFAULT_CONFIG.models_dir / "model_t2_continual.pt",
        }
        models: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for name, path in model_paths.items():
            if not path.exists():
                errors[name] = f"Missing weights: {path.name}"
                continue
            try:
                verify_artifact_sha256(path)
                models[name] = YOLO(str(path))
            except Exception as exc:
                errors[name] = f"Failed to load {path.name}: {exc}"
        return models, errors

    with st.spinner("Loading verified YOLO models..."):
        loaded_models, model_errors = load_models()

    active_device = resolve_device()

    with st.sidebar:
        st.subheader("Runtime & Controls")
        st.caption(f"Compute device: `{active_device}`")
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=YOLO_CONFIDENCE_THRESHOLD,
            step=0.05,
        )
        frame_stride = st.slider(
            "Process every Nth frame",
            min_value=1,
            max_value=10,
            value=DEFAULT_FRAME_STRIDE,
            step=1,
        )
        st.markdown("**Model Status**")
        for name in ("Baseline", "Naive", "Continual"):
            if name in loaded_models:
                st.success(f"{name}: Ready")
            else:
                st.warning(f"{name}: {model_errors.get(name, 'Unavailable')}")

    tab1, tab2 = st.tabs(["Live Demo", "Research Metrics"])

    with tab1:
        if "counts" not in st.session_state:
            st.session_state.counts = {
                m: {cls: 0 for cls in VOC_CLASS_LIST} for m in ("Baseline", "Naive", "Continual")
            }
        if "is_running" not in st.session_state:
            st.session_state.is_running = False

        if not loaded_models:
            st.error("No verified models found! Please run the training scripts first.")
        else:
            comparison_mode = st.radio(
                "Select Comparison Mode:",
                ("Baseline vs 2nd training", "Continual Learning (Final)"),
            )
            uploaded_video = st.file_uploader(
                f"Choose a video (max {MAX_UPLOAD_MB} MB, up to {MAX_VIDEO_FRAMES} frames)...",
                type=["mp4", "mov", "avi"],
                key="upload_demo",
            )

            if uploaded_video is None:
                st.info("Upload an MP4, MOV, or AVI video above to run live continual-learning comparison.")
            else:
                if st.session_state.get("last_video_name") != uploaded_video.name:
                    st.session_state.counts = {
                        m: {cls: 0 for cls in VOC_CLASS_LIST} for m in ("Baseline", "Naive", "Continual")
                    }
                    st.session_state.last_video_name = uploaded_video.name
                    st.session_state.is_running = False

                active_models = (
                    [
                        ("Baseline", "Baseline Model (Task 1 Only)", "Baseline Cumulative Counts"),
                        ("Naive", "Naive Model (Task 2 Only)", "Naive Cumulative Counts"),
                    ]
                    if comparison_mode == "Baseline vs 2nd training"
                    else [
                        ("Continual", "Continual Learning Model (Experience Replay)", "Continual Model Cumulative Counts")
                    ]
                )

                col1, col2, col3 = st.columns(3)
                if col1.button("Run Detection", disabled=st.session_state.is_running):
                    st.session_state.is_running = True
                    for m_key, _, _ in active_models:
                        st.session_state.counts[m_key] = {cls: 0 for cls in VOC_CLASS_LIST}
                if col2.button("Stop", disabled=not st.session_state.is_running):
                    st.session_state.is_running = False
                if col3.button("Reset Counts"):
                    for m_key, _, _ in active_models:
                        st.session_state.counts[m_key] = {cls: 0 for cls in VOC_CLASS_LIST}

                placeholders: dict[str, dict[str, Any]] = {}
                for m_key, heading, _ in active_models:
                    st.markdown("---")
                    st.subheader(heading)
                    if m_key not in loaded_models:
                        st.warning(f"{m_key} model unavailable: {model_errors.get(m_key, 'missing')}")
                    placeholders[m_key] = {
                        "frame": st.empty(),
                        "chart": st.empty(),
                        "table": st.empty(),
                    }

                if st.session_state.is_running:
                    tmp_path: Optional[Path] = None
                    cap = None
                    try:
                        raw_bytes = uploaded_video.getvalue()
                        suffix = Path(uploaded_video.name).suffix.lower()
                        tmp_path = write_temp_video(raw_bytes, suffix=suffix)

                        cap = cv2.VideoCapture(str(tmp_path))
                        if not cap.isOpened():
                            st.error("Unable to open the uploaded video file.")
                        else:
                            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                            max_frames = min(total_frames, MAX_VIDEO_FRAMES) if total_frames > 0 else MAX_VIDEO_FRAMES
                            progress = st.progress(0.0, text="Processing video frames...")
                            font = get_overlay_font()
                            frame_idx = 0

                            while cap.isOpened() and frame_idx < MAX_VIDEO_FRAMES:
                                ret, frame_bgr = cap.read()
                                if not ret:
                                    break
                                if frame_idx % frame_stride == 0:
                                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                    for m_key, _, chart_title in active_models:
                                        if m_key not in loaded_models:
                                            continue
                                        dets, counts = run_inference(
                                            frame_rgb, loaded_models[m_key], conf_threshold, device=active_device
                                        )
                                        annotated = annotate_frame(frame_rgb, dets, font=font)
                                        for cls, c in counts.items():
                                            st.session_state.counts[m_key][cls] += c
                                        placeholders[m_key]["frame"].image(
                                            annotated,
                                            channels="RGB",
                                            caption=f"{m_key} detections (frame {frame_idx})",
                                            use_container_width=True,
                                        )
                                        placeholders[m_key]["chart"].altair_chart(
                                            create_chart(st.session_state.counts[m_key], chart_title),
                                            use_container_width=True,
                                        )
                                frame_idx += 1
                                progress.progress(
                                    min(frame_idx / max(max_frames, 1), 1.0),
                                    text=f"Processed frame {frame_idx}/{max_frames}",
                                )

                            if frame_idx == 0:
                                st.warning("No readable frames were found in this video.")
                            else:
                                st.success(f"Video processing complete ({frame_idx} frames processed).")
                                for m_key, _, _ in active_models:
                                    with placeholders[m_key]["table"].expander(f"View {m_key} raw counts table"):
                                        df_counts = pd.DataFrame(
                                            {
                                                "Class": VOC_CLASS_LIST,
                                                "Task": VOC_TASKS,
                                                "Count": [st.session_state.counts[m_key][c] for c in VOC_CLASS_LIST],
                                            }
                                        )
                                        st.dataframe(df_counts, hide_index=True, use_container_width=True)
                    except ValueError as exc:
                        st.error(str(exc))
                    finally:
                        if cap is not None:
                            cap.release()
                        if tmp_path is not None and tmp_path.exists():
                            tmp_path.unlink(missing_ok=True)
                        st.session_state.is_running = False

    with tab2:
        st.header("Model Performance Analysis")
        metrics_data, err = load_metrics_file(DEFAULT_CONFIG.eval_dir / "metrics.json")
        if err or metrics_data is None:
            st.error(err or "Unable to load evaluation metrics.")
        else:
            st.subheader("1. Stability Analysis (Task 1 Classes)")
            st.table(build_stability_df(metrics_data))

            st.subheader("2. Plasticity Analysis (Task 2 Classes)")
            st.table(build_plasticity_df(metrics_data))

            st.subheader("3. Conclusions")
            baseline_t1 = safe_eval_metric(metrics_data.get("Baseline", {}).get("T1_Eval"), "map50")
            naive_t1 = safe_eval_metric(metrics_data.get("Naive", {}).get("T1_Eval"), "map50")
            cont_t1 = safe_eval_metric(metrics_data.get("Continual", {}).get("T1_Eval"), "map50")

            if baseline_t1 is not None and naive_t1 is not None and cont_t1 is not None:
                naive_forget = baseline_t1 - naive_t1
                cont_forget = baseline_t1 - cont_t1
                if cont_forget < naive_forget:
                    improvement = naive_forget - cont_forget
                    st.success(
                        f"**Stability (Memory):** Experience Replay reduced forgetting by "
                        f"**{improvement * 100:.2f}** percentage points compared to Naive training."
                    )
                else:
                    st.warning("**Stability (Memory):** No significant reduction in forgetting observed.")

            naive_t2 = safe_eval_metric(metrics_data.get("Naive", {}).get("T2_Eval"), "map50")
            cont_t2 = safe_eval_metric(metrics_data.get("Continual", {}).get("T2_Eval"), "map50")
            level, msg = format_plasticity_conclusion(naive_t2, cont_t2)
            getattr(st, level)(msg)


if __name__ == "__main__":
    render_app()
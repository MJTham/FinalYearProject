"""
PSEUDOCODE / STEPS:
1. Define Pure Core Helpers ('compute_forgetting', 'build_results_payload', 'write_metrics'):
   - Keep metric calculation, schema construction, and atomic JSON writing decoupled from YOLO.
2. Define 'evaluate_model' Helper Function:
   - Verify model exists and passes SHA-256 integrity check before loading.
   - Run YOLOv8 validation on auto-detected or configured device.
   - Return standardized float metrics dict.
3. Define 'run_evaluation' Orchestrator:
   - Evaluate Baseline (T1), Naive (T1 & T2), and Continual (T1 & T2 if present).
   - Calculate Forgetting = Baseline T1 mAP@50 - Current T1 mAP@50.
   - Atomically persist metrics to evaluation_results/metrics.json (creating parent dirs).
4. Main Entry Point with argparse CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import DEFAULT_CONFIG, resolve_device, verify_artifact_sha256  # noqa: E402

REQUIRED_METRIC_KEYS = ("map50", "map50-95", "precision", "recall")
DEFAULT_MODEL_PATHS = {
    "baseline": str(DEFAULT_CONFIG.models_dir / "model_t1.pt"),
    "naive": str(DEFAULT_CONFIG.models_dir / "model_t2_naive.pt"),
    "continual": str(DEFAULT_CONFIG.models_dir / "model_t2_continual.pt"),
}
DEFAULT_DATA_PATHS = {
    "t1": str(DEFAULT_CONFIG.data_dir / "VOC_T1.yaml"),
    "t2": str(DEFAULT_CONFIG.data_dir / "VOC_T2.yaml"),
}
DEFAULT_OUTPUT_FILE = str(DEFAULT_CONFIG.eval_dir / "metrics.json")


def empty_metrics() -> dict[str, float]:
    """Return a zeroed evaluation metrics dictionary."""
    return {key: 0.0 for key in REQUIRED_METRIC_KEYS}


def _validate_metrics(metrics: Mapping[str, Any], label: str) -> dict[str, float]:
    if not isinstance(metrics, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(metrics).__name__}")
    missing = [k for k in REQUIRED_METRIC_KEYS if k not in metrics]
    if missing:
        raise ValueError(f"{label} missing required metric keys: {missing}")
    return {k: float(metrics[k]) for k in REQUIRED_METRIC_KEYS}


def compute_forgetting(
    baseline_t1: Mapping[str, Any],
    current_t1: Mapping[str, Any],
) -> float:
    """Calculate forgetting on Task 1 as Baseline mAP@50 minus Current mAP@50."""
    base = _validate_metrics(baseline_t1, "baseline_t1")
    curr = _validate_metrics(current_t1, "current_t1")
    return base["map50"] - curr["map50"]


def build_results_payload(
    metrics_t1_t1: Optional[Mapping[str, Any]],
    metrics_naive_t1: Optional[Mapping[str, Any]],
    metrics_naive_t2: Optional[Mapping[str, Any]],
    metrics_cont_t1: Optional[Mapping[str, Any]] = None,
    metrics_cont_t2: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the evaluation_results/metrics.json payload preserving the dashboard schema."""
    base_t1 = _validate_metrics(metrics_t1_t1, "metrics_t1_t1") if metrics_t1_t1 is not None else empty_metrics()
    naive_t1 = _validate_metrics(metrics_naive_t1, "metrics_naive_t1") if metrics_naive_t1 is not None else empty_metrics()
    naive_t2 = _validate_metrics(metrics_naive_t2, "metrics_naive_t2") if metrics_naive_t2 is not None else empty_metrics()
    forgetting_naive = compute_forgetting(base_t1, naive_t1)

    if metrics_cont_t1 is not None and metrics_cont_t2 is not None:
        cont_t1 = _validate_metrics(metrics_cont_t1, "metrics_cont_t1")
        cont_t2 = _validate_metrics(metrics_cont_t2, "metrics_cont_t2")
        forgetting_cont = compute_forgetting(base_t1, cont_t1)
    else:
        cont_t1 = empty_metrics()
        cont_t2 = empty_metrics()
        forgetting_cont = 0.0

    return {
        "Baseline": {
            "T1_Eval": base_t1,
            "T2_Eval": None,
        },
        "Naive": {
            "T1_Eval": naive_t1,
            "T2_Eval": naive_t2,
            "Forgetting": forgetting_naive,
        },
        "Continual": {
            "T1_Eval": cont_t1,
            "T2_Eval": cont_t2,
            "Forgetting": forgetting_cont,
        },
    }


def write_metrics(results_data: Mapping[str, Any], out_file: str | Path) -> Path:
    """Atomically write formatted JSON metrics, creating parent directories if needed."""
    if not isinstance(results_data, Mapping):
        raise TypeError(f"results_data must be a mapping, got {type(results_data).__name__}")

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(results_data, indent=4)

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return out_path


def evaluate_model(
    model_path: str | Path,
    task_name: str,
    data_yaml: str | Path,
    device: Optional[str] = None,
    workers: int = 0,
    verify_checksum: bool = True,
) -> dict[str, float]:
    """Validate a YOLOv8 checkpoint on a dataset YAML and return metrics."""
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    if verify_checksum:
        verify_artifact_sha256(model_file)

    from ultralytics import YOLO

    resolved_device = resolve_device(device)
    print(f"Evaluating {model_file} on {data_yaml} (device={resolved_device})...")
    model = YOLO(str(model_file))
    metrics = model.val(
        data=str(data_yaml),
        project=str(DEFAULT_CONFIG.eval_dir),
        name=f"{task_name}_eval",
        exist_ok=True,
        device=resolved_device,
        workers=workers,
    )
    return {
        "map50": float(metrics.box.map50),
        "map50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def run_evaluation(
    evaluator: Callable[[str, str, str], Mapping[str, Any]] = evaluate_model,
    out_file: str | Path = DEFAULT_OUTPUT_FILE,
    model_paths: Mapping[str, str] = DEFAULT_MODEL_PATHS,
    data_paths: Mapping[str, str] = DEFAULT_DATA_PATHS,
    path_exists: Callable[[str], bool] = os.path.exists,
) -> dict[str, Any]:
    """Run full evaluation across Baseline, Naive, and Continual models."""
    print("--- Evaluation Report ---")

    metrics_t1_t1 = (
        evaluator(model_paths["baseline"], "t1_on_t1", data_paths["t1"])
        if path_exists(model_paths["baseline"])
        else None
    )
    metrics_naive_t1 = (
        evaluator(model_paths["naive"], "naive_on_t1", data_paths["t1"])
        if path_exists(model_paths["naive"])
        else None
    )
    metrics_naive_t2 = (
        evaluator(model_paths["naive"], "naive_on_t2", data_paths["t2"])
        if path_exists(model_paths["naive"])
        else None
    )

    has_continual = path_exists(model_paths["continual"])
    if has_continual:
        metrics_cont_t1 = evaluator(model_paths["continual"], "continual_on_t1", data_paths["t1"])
        metrics_cont_t2 = evaluator(model_paths["continual"], "continual_on_t2", data_paths["t2"])
    else:
        metrics_cont_t1 = None
        metrics_cont_t2 = None

    results_data = build_results_payload(
        metrics_t1_t1=metrics_t1_t1,
        metrics_naive_t1=metrics_naive_t1,
        metrics_naive_t2=metrics_naive_t2,
        metrics_cont_t1=metrics_cont_t1,
        metrics_cont_t2=metrics_cont_t2,
    )

    print("\n--- Results Summary ---")
    print(f"Baseline T1 (T1 map50): {results_data['Baseline']['T1_Eval']['map50']:.4f}")
    print(
        f"Naive T2 (T1 map50):    {results_data['Naive']['T1_Eval']['map50']:.4f} "
        f"(Forgetting: {results_data['Naive']['Forgetting']:.4f})"
    )
    print(f"Naive T2 (T2 map50):    {results_data['Naive']['T2_Eval']['map50']:.4f}")
    if has_continual:
        print(
            f"Continual T2 (T1 map50): {results_data['Continual']['T1_Eval']['map50']:.4f} "
            f"(Forgetting: {results_data['Continual']['Forgetting']:.4f})"
        )
        print(f"Continual T2 (T2 map50): {results_data['Continual']['T2_Eval']['map50']:.4f}")

    saved_path = write_metrics(results_data, out_file)
    print(f"\nMetrics saved to {saved_path}")
    return results_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Baseline, Naive, and Continual models.")
    parser.add_argument("--device", default=None, help="Device override (auto/cpu/cuda/mps)")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE, help="Output metrics JSON path")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()

    run_evaluation(
        evaluator=lambda mp, tn, dy: evaluate_model(
            mp, tn, dy, device=args.device, workers=args.workers, verify_checksum=not args.skip_checksum
        ),
        out_file=args.output,
    )


if __name__ == "__main__":
    main()

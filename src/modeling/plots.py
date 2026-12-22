"""Diagnostic matplotlib plots owned by M2 (Optuna history and F2 threshold sweep)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

_DARK_STYLE: dict[str, str] = {
    "figure.facecolor": "#020617",
    "axes.facecolor": "#0f172a",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
}


def plot_optuna_history(
    trials_records: Sequence[dict[str, Any]],
    output_path: Path | str,
    *,
    model_name: str = "Model",
    base_rate: float | None = None,
) -> Path:
    """Render Optuna trial CV PR-AUC values and running best curve to PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [r for r in trials_records if r.get("cv_pr_auc") is not None]
    if not valid:
        raise ValueError("No completed trial records provided to plot_optuna_history.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    numbers = np.array([int(r["trial_number"]) for r in valid], dtype=np.int64)
    values = np.array([float(r["cv_pr_auc"]) for r in valid], dtype=np.float64)
    best_so_far = np.maximum.accumulate(values)

    with plt.rc_context(_DARK_STYLE):
        fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
        ax.scatter(
            numbers,
            values,
            color="#38bdf8",
            alpha=0.85,
            s=36,
            label="Trial Mean CV PR-AUC",
            zorder=3,
        )
        ax.step(
            numbers,
            best_so_far,
            where="post",
            color="#14b8a6",
            linewidth=2.2,
            label="Best So Far",
            zorder=2,
        )
        if base_rate is not None:
            ax.axhline(
                float(base_rate),
                color="#ef4444",
                linestyle="--",
                linewidth=1.5,
                label=f"Training Base Rate ({float(base_rate):.3f})",
            )

        ax.set_xlabel("Optuna Trial Number")
        ax.set_ylabel("Mean TimeSeriesSplit PR-AUC")
        ax.set_title(f"Optuna Optimization History — {model_name}")
        ax.grid(True, alpha=0.45)
        ax.legend(frameon=False)

        fig.tight_layout()
        fig.savefig(dest, facecolor=fig.get_facecolor())
        plt.close(fig)

    return dest


def plot_threshold_sweep(
    threshold_curve: dict[str, list[float]],
    best_threshold: float,
    output_path: Path | str,
    *,
    model_name: str = "Model",
    default_threshold: float = 0.50,
) -> Path:
    """Render Precision, Recall, and F2 curves highlighting the F2-optimal decision cutoff."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = threshold_curve.get("thresholds", [])
    if not thresholds:
        raise ValueError("threshold_curve is missing 'thresholds' data.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_DARK_STYLE):
        fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
        ax.plot(
            thresholds,
            threshold_curve["precision"],
            color="#38bdf8",
            linewidth=2.0,
            label="Precision",
        )
        ax.plot(
            thresholds,
            threshold_curve["recall"],
            color="#ef4444",
            linewidth=2.0,
            label="Recall",
        )
        ax.plot(
            thresholds,
            threshold_curve["f2"],
            color="#14b8a6",
            linewidth=2.4,
            label="F2-Score (Safety-First)",
        )
        ax.axvline(
            float(best_threshold),
            color="#f59e0b",
            linestyle="--",
            linewidth=1.8,
            label=f"F2-Tuned Cutoff ({float(best_threshold):.3f})",
        )
        ax.axvline(
            float(default_threshold),
            color="#94a3b8",
            linestyle=":",
            linewidth=1.4,
            label=f"Default Cutoff ({float(default_threshold):.2f})",
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Decision Threshold (Model Risk Score)")
        ax.set_ylabel("Out-of-Fold CV Score")
        ax.set_title(f"Threshold Tradeoff Sweep — {model_name}")
        ax.grid(True, alpha=0.45)
        ax.legend(frameon=False, loc="best")

        fig.tight_layout()
        fig.savefig(dest, facecolor=fig.get_facecolor())
        plt.close(fig)

    return dest

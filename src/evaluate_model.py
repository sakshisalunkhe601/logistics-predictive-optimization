"""
evaluate_model.py
------------------
Generates evaluation visualizations: model comparison bar chart,
actual vs predicted scatter plot, residual plot, and feature
importance chart.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless execution
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")


def save_model_comparison(results: dict, outputs_dir: Path, viz_dir: Path) -> pd.DataFrame:
    """Build and save the model comparison table + bar chart."""
    comparison_df = pd.DataFrame(
        [
            {"Model": name, "MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"]}
            for name, m in results.items()
        ]
    )
    comparison_df = comparison_df.sort_values("MAE").reset_index(drop=True)

    csv_path = outputs_dir / "model_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"[evaluate_model] Saved model comparison -> {csv_path}")

    # Bar chart: MAE, RMSE, R2 side by side
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = ["MAE", "RMSE", "R2"]
    colors = sns.color_palette("viridis", len(comparison_df))

    for ax, metric in zip(axes, metrics):
        ax.bar(comparison_df["Model"], comparison_df[metric], color=colors)
        ax.set_title(f"{metric} by Model")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = viz_dir / "model_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate_model] Saved chart -> {out_path}")

    return comparison_df


def plot_actual_vs_predicted(y_test, y_pred, viz_dir: Path) -> None:
    """Scatter plot of actual vs predicted delivery time with a diagonal reference line."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.5, color="#2563eb", edgecolor="white", linewidth=0.3)

    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", label="Perfect Prediction")

    ax.set_xlabel("Actual Delivery Time (min)")
    ax.set_ylabel("Predicted Delivery Time (min)")
    ax.set_title("Actual vs Predicted Delivery Time")
    ax.legend()
    fig.tight_layout()

    out_path = viz_dir / "actual_vs_predicted.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate_model] Saved chart -> {out_path}")


def plot_residuals(y_test, y_pred, viz_dir: Path) -> np.ndarray:
    """Residual scatter plot (predicted vs residual) with a zero reference line.

    Interpretation: if residuals are randomly scattered around zero
    with no obvious pattern, the model's errors are unbiased. If a
    funnel shape or curve appears, it can indicate the model
    systematically under/over-predicts for certain ranges.
    """
    residuals = y_test.values - y_pred if hasattr(y_test, "values") else y_test - y_pred

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.5, color="#059669", edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted Delivery Time (min)")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title("Residual Plot")
    fig.tight_layout()

    out_path = viz_dir / "residual_plot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate_model] Saved chart -> {out_path}")

    return residuals


def save_feature_importance(model, feature_cols, outputs_dir: Path, viz_dir: Path):
    """Save feature importance table + horizontal bar chart.

    Tree-based models (Decision Tree, Random Forest) expose native
    `feature_importances_`. Linear Regression does not, but its
    absolute coefficient magnitudes serve the same purpose: they
    indicate how strongly each feature is associated with the
    predicted delivery time (assuming features are on comparable
    scales). We use whichever is available.
    """
    if hasattr(model, "feature_importances_"):
        importance_values = model.feature_importances_
        importance_label = "importance"
    elif hasattr(model, "coef_"):
        importance_values = np.abs(model.coef_)
        importance_label = "importance"
        print("[evaluate_model] Best model is linear; using |coefficient| as importance.")
    else:
        print("[evaluate_model] Best model does not support feature importance. Skipping.")
        return None

    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": importance_values}
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    csv_path = outputs_dir / "feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"[evaluate_model] Saved feature importance -> {csv_path}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance_df["feature"], importance_df["importance"], color="#7c3aed")
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (Best Model)")
    fig.tight_layout()

    out_path = viz_dir / "feature_importance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate_model] Saved chart -> {out_path}")

    return importance_df

"""
optimization.py
----------------
Uses model predictions to identify high-risk routes and generate
operational optimization recommendations, plus cost-related
analysis.
"""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")


def identify_high_risk_routes(predictions_df: pd.DataFrame, outputs_dir: Path, viz_dir: Path,
                               percentile: float = 0.90) -> pd.DataFrame:
    """Flag shipments whose PREDICTED delivery time is above the given percentile.

    Why the 90th percentile:
    Rather than picking an arbitrary fixed number of minutes, using a
    percentile threshold adapts to the actual distribution of predicted
    delivery times in the data, flagging the slowest ~10% of routes as
    'High Risk' for operational attention.
    """
    threshold = predictions_df["predicted_delivery_time"].quantile(percentile)

    risk_df = predictions_df.copy()
    risk_df["risk_level"] = risk_df["predicted_delivery_time"].apply(
        lambda t: "High Risk" if t > threshold else "Normal"
    )

    high_risk_cols = [
        "shipment_id",
        "route_type",
        "distance_km",
        "shipment_volume",
        "number_of_stops",
        "predicted_delivery_time",
        "risk_level",
    ]
    high_risk_out = risk_df[high_risk_cols]

    csv_path = outputs_dir / "high_risk_routes.csv"
    high_risk_out.to_csv(csv_path, index=False)
    print(f"[optimization] 90th percentile threshold: {threshold:.2f} min")
    print(f"[optimization] Saved high-risk routes -> {csv_path}")

    # Visualization: High Risk vs Normal counts
    counts = risk_df["risk_level"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {"High Risk": "#dc2626", "Normal": "#16a34a"}
    ax.bar(counts.index, counts.values, color=[colors.get(i, "#6b7280") for i in counts.index])
    ax.set_title("High Risk vs Normal Routes")
    ax.set_ylabel("Number of Shipments")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1, str(v), ha="center", fontweight="bold")
    fig.tight_layout()

    out_path = viz_dir / "risk_routes.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[optimization] Saved chart -> {out_path}")

    return risk_df, threshold


def recommend_action(risk_level: str) -> str:
    """Map a risk level to a recommended operational action."""
    if risk_level == "High Risk":
        return (
            "Review route sequence; reduce number of stops if possible; "
            "allocate experienced driver; consider additional vehicle capacity; "
            "schedule earlier departure; prioritize route monitoring"
        )
    return "Normal scheduling"


def generate_optimization_recommendations(risk_df: pd.DataFrame, outputs_dir: Path) -> pd.DataFrame:
    """Generate per-shipment operational recommendations based on risk level."""
    rec_df = risk_df[["shipment_id", "predicted_delivery_time", "risk_level"]].copy()
    rec_df["recommended_action"] = rec_df["risk_level"].apply(recommend_action)

    csv_path = outputs_dir / "optimization_recommendations.csv"
    rec_df.to_csv(csv_path, index=False)
    print(f"[optimization] Saved optimization recommendations -> {csv_path}")

    return rec_df


def analyze_transportation_cost(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Analyze transportation cost relationships and summarize by route type.

    Prints correlations of transportation cost with distance, fuel
    cost, and number of stops, plus summary statistics grouped by
    route type. These findings are DESCRIPTIVE and any suggested
    optimizations are proposed strategies that should be validated
    against real operational data before being adopted.
    """
    corr_cols = ["transportation_cost", "distance_km", "fuel_cost", "number_of_stops"]
    corr_matrix = df_raw[corr_cols].corr()

    print("[optimization] Correlation of transportation_cost with key drivers:")
    print(corr_matrix["transportation_cost"].drop("transportation_cost").round(3))

    summary_by_route = df_raw.groupby("route_type")[
        ["transportation_cost", "distance_km", "fuel_cost", "number_of_stops"]
    ].mean().round(2)

    print("[optimization] Average cost metrics by route type:")
    print(summary_by_route)

    print(
        "[optimization] Proposed cost optimization strategies (to be validated with "
        "real operational data):\n"
        "  - Reduce unnecessary travel distance through route consolidation\n"
        "  - Consolidate compatible shipments to reduce trip count\n"
        "  - Balance route workloads across available vehicles\n"
        "  - Improve vehicle utilization (fuller loads per trip)\n"
        "  - Monitor high-cost routes identified in this analysis"
    )

    return summary_by_route

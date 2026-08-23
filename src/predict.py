"""
predict.py
----------
Interactive command-line script. Loads the trained best model and
asks the user for shipment details, then predicts delivery time and
flags whether the route is High Risk.

Run with:
    python src/predict.py
"""

from pathlib import Path
import sys
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_delivery_time_model.pkl"
HIGH_RISK_ROUTES_PATH = PROJECT_ROOT / "outputs" / "high_risk_routes.csv"

ROUTE_TYPES = ["Urban", "Suburban", "Rural"]

RECOMMENDATIONS = (
    "Review route sequence; reduce number of stops if possible; "
    "allocate experienced driver; consider additional vehicle capacity; "
    "schedule earlier departure; prioritize route monitoring"
)


def prompt_float(prompt_text: str) -> float:
    """Prompt the user for a numeric value, re-asking on invalid input."""
    while True:
        raw = input(prompt_text).strip()
        try:
            return float(raw)
        except ValueError:
            print("  Please enter a valid number.")


def prompt_route_type() -> str:
    """Prompt the user to choose a route type from the fixed set of options."""
    options_str = "/".join(ROUTE_TYPES)
    while True:
        raw = input(f"Route Type ({options_str}): ").strip().title()
        if raw in ROUTE_TYPES:
            return raw
        print(f"  Please enter one of: {options_str}")


def load_model(model_path: Path):
    """Load the trained model from disk, with a helpful error if missing."""
    if not model_path.exists():
        print(
            f"Error: model file not found at {model_path}.\n"
            "Please run 'python main.py' first to train and save the model."
        )
        sys.exit(1)
    return joblib.load(model_path)


def get_high_risk_threshold() -> float:
    """Derive a rough threshold from the saved high-risk routes output, if available.

    Falls back to a conservative default if the file isn't available
    (e.g. predict.py run before main.py has generated outputs).
    """
    if HIGH_RISK_ROUTES_PATH.exists():
        df = pd.read_csv(HIGH_RISK_ROUTES_PATH)
        normal = df.loc[df["risk_level"] == "Normal", "predicted_delivery_time"]
        high = df.loc[df["risk_level"] == "High Risk", "predicted_delivery_time"]
        if len(normal) and len(high):
            # Threshold sits between the highest "Normal" and lowest "High Risk" prediction
            return (normal.max() + high.min()) / 2
    return 120.0  # fallback default (minutes)


def build_feature_row(distance_km, shipment_volume, number_of_stops, fuel_cost,
                       delay_minutes, route_type, model_feature_names):
    """Construct a single-row DataFrame matching the model's expected feature columns."""
    row = {
        "distance_km": distance_km,
        "shipment_volume": shipment_volume,
        "number_of_stops": number_of_stops,
        "fuel_cost": fuel_cost,
        "delay_minutes": delay_minutes,
    }
    for rt in ROUTE_TYPES:
        row[f"route_{rt}"] = 1 if rt == route_type else 0

    df_row = pd.DataFrame([row])

    # Align columns exactly with what the model was trained on
    for col in model_feature_names:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[model_feature_names]

    return df_row


def main():
    print("=" * 50)
    print("LOGISTICS DELIVERY TIME PREDICTOR")
    print("=" * 50)

    model = load_model(MODEL_PATH)

    # Recover the feature names the model was trained on (works for
    # scikit-learn estimators fitted on a DataFrame).
    if hasattr(model, "feature_names_in_"):
        model_feature_names = list(model.feature_names_in_)
    else:
        # Fallback to a standard expected order if unavailable
        model_feature_names = [
            "distance_km", "shipment_volume", "number_of_stops",
            "fuel_cost", "delay_minutes", "route_Rural", "route_Suburban", "route_Urban",
        ]

    distance_km = prompt_float("Distance (km): ")
    shipment_volume = prompt_float("Shipment Volume: ")
    number_of_stops = prompt_float("Number of Stops: ")
    fuel_cost = prompt_float("Fuel Cost: ")
    delay_minutes = prompt_float("Delay Minutes: ")
    route_type = prompt_route_type()

    X_new = build_feature_row(
        distance_km, shipment_volume, number_of_stops,
        fuel_cost, delay_minutes, route_type, model_feature_names,
    )

    predicted_time = model.predict(X_new)[0]
    threshold = get_high_risk_threshold()
    risk_level = "High" if predicted_time > threshold else "Normal"

    print("\n" + "-" * 50)
    print(f"Predicted Delivery Time: {predicted_time:.1f} minutes")
    print(f"Risk Level: {risk_level}")
    print("-" * 50)

    if risk_level == "High":
        print("\nRecommended operational actions:")
        for action in RECOMMENDATIONS.split("; "):
            print(f"  - {action}")

    print()


if __name__ == "__main__":
    main()

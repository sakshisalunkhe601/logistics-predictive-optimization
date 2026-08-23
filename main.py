"""
main.py
-------
Runs the complete Logistics Predictive Analytics pipeline end-to-end:

1. Generate/load dataset
2. Preprocess data
3. Train models
4. Evaluate models
5. Cross-validation
6. Tune Random Forest
7. Select best model
8. Save model
9. Generate predictions
10. Feature importance
11. High-risk route identification
12. Optimization recommendations
13. Visualizations
14. Final KPI summary

Run with:
    python main.py
"""

from pathlib import Path
import sys
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generate_data import generate_logistics_data          # noqa: E402
from preprocess import run_preprocessing                    # noqa: E402
from train_model import (                                   # noqa: E402
    train_and_evaluate_models,
    run_cross_validation,
    tune_random_forest,
    select_best_model,
    evaluate_predictions,
    get_base_models,
)
from evaluate_model import (                                 # noqa: E402
    save_model_comparison,
    plot_actual_vs_predicted,
    plot_residuals,
    save_feature_importance,
)
from optimization import (                                   # noqa: E402
    identify_high_risk_routes,
    generate_optimization_recommendations,
    analyze_transportation_cost,
)


def ensure_directories():
    for sub in ["data", "models", "outputs", "visualizations"]:
        (PROJECT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def print_kpi_summary(df_raw: pd.DataFrame, high_risk_count: int):
    total_shipments = len(df_raw)
    avg_delivery_time = df_raw["delivery_time_min"].mean()
    median_delivery_time = df_raw["delivery_time_min"].median()
    avg_distance = df_raw["distance_km"].mean()
    avg_cost = df_raw["transportation_cost"].mean()
    avg_delay = df_raw["delay_minutes"].mean()
    on_time_rate = df_raw["on_time_delivery"].mean() * 100

    print("KPI SUMMARY")
    print("-" * 40)
    print(f"Total Shipments: {total_shipments}")
    print(f"Average Delivery Time: {avg_delivery_time:.2f} minutes")
    print(f"Median Delivery Time: {median_delivery_time:.2f} minutes")
    print(f"Average Distance: {avg_distance:.2f} km")
    print(f"Average Transportation Cost: {avg_cost:.2f}")
    print(f"Average Delay: {avg_delay:.2f} minutes")
    print(f"On-Time Delivery Rate: {on_time_rate:.2f}%")
    print(f"High-Risk Routes: {high_risk_count}")

    return {
        "total_shipments": total_shipments,
        "avg_delivery_time": avg_delivery_time,
        "median_delivery_time": median_delivery_time,
        "avg_distance": avg_distance,
        "avg_cost": avg_cost,
        "avg_delay": avg_delay,
        "on_time_rate": on_time_rate,
    }


def main():
    ensure_directories()

    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    outputs_dir = PROJECT_ROOT / "outputs"
    viz_dir = PROJECT_ROOT / "visualizations"
    csv_path = data_dir / "logistics_data.csv"

    print("=" * 40)
    print("LOGISTICS PREDICTIVE ANALYTICS")
    print("=" * 40)

    # --------------------------------------------------------------
    # 1. Generate / load dataset
    # --------------------------------------------------------------
    if not csv_path.exists():
        generate_logistics_data(n_records=1200, random_state=42).to_csv(csv_path, index=False)
    df_check = pd.read_csv(csv_path)
    print(f"\nDataset Records: {len(df_check)}\n")

    # --------------------------------------------------------------
    # 2. Preprocess data
    # --------------------------------------------------------------
    prep = run_preprocessing(csv_path)
    X_train, X_test = prep["X_train"], prep["X_test"]
    y_train, y_test = prep["y_train"], prep["y_test"]
    feature_cols = prep["feature_cols"]
    df_raw = prep["df_raw"]

    # --------------------------------------------------------------
    # 3 & 4. Train and evaluate baseline models
    # --------------------------------------------------------------
    print("\nModel Performance:")
    trained_models, results, predictions_by_model = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )

    # --------------------------------------------------------------
    # 5. Cross-validation (on Random Forest)
    # --------------------------------------------------------------
    print("\nCross-Validation (Random Forest):")
    rf_base = get_base_models()["Random Forest"]
    cv_mae, cv_scores = run_cross_validation(rf_base, prep["X"], prep["y"], cv=5)

    # --------------------------------------------------------------
    # 6. Hyperparameter tuning (Random Forest)
    # --------------------------------------------------------------
    print("\nHyperparameter Tuning (GridSearchCV on Random Forest):")
    tuned_rf, best_params = tune_random_forest(X_train, y_train, cv=5)
    tuned_pred = tuned_rf.predict(X_test)
    tuned_results = evaluate_predictions(y_test, tuned_pred)
    print(
        f"[main] Tuned Random Forest: MAE={tuned_results['MAE']:.2f}, "
        f"RMSE={tuned_results['RMSE']:.2f}, R2={tuned_results['R2']:.4f}"
    )

    # Add tuned RF as its own candidate for best-model selection
    all_results = dict(results)
    all_results["Random Forest (Tuned)"] = tuned_results
    all_models = dict(trained_models)
    all_models["Random Forest (Tuned)"] = tuned_rf
    all_predictions = dict(predictions_by_model)
    all_predictions["Random Forest (Tuned)"] = tuned_pred

    # --------------------------------------------------------------
    # 7 & 8. Select and save best model
    # --------------------------------------------------------------
    best_model_name = select_best_model(all_results)
    best_model = all_models[best_model_name]
    best_pred = all_predictions[best_model_name]

    joblib.dump(best_model, models_dir / "best_delivery_time_model.pkl")
    print(f"[main] Saved best model ({best_model_name}) -> models/best_delivery_time_model.pkl")

    # --------------------------------------------------------------
    # 9. Model comparison table + chart
    # --------------------------------------------------------------
    comparison_df = save_model_comparison(all_results, outputs_dir, viz_dir)

    # --------------------------------------------------------------
    # 10. Actual vs Predicted + Residuals
    # --------------------------------------------------------------
    plot_actual_vs_predicted(y_test, best_pred, viz_dir)
    plot_residuals(y_test, best_pred, viz_dir)

    # --------------------------------------------------------------
    # 11. Feature importance
    # --------------------------------------------------------------
    importance_df = save_feature_importance(best_model, feature_cols, outputs_dir, viz_dir)

    # --------------------------------------------------------------
    # 12. Prediction output for test set
    # --------------------------------------------------------------
    test_indices = X_test.index
    pred_df = pd.DataFrame({
        "shipment_id": df_raw.loc[test_indices, "shipment_id"].values,
        "actual_delivery_time": y_test.values,
        "predicted_delivery_time": best_pred,
        "route_type": df_raw.loc[test_indices, "route_type"].values,
        "distance_km": df_raw.loc[test_indices, "distance_km"].values,
        "shipment_volume": df_raw.loc[test_indices, "shipment_volume"].values,
        "number_of_stops": df_raw.loc[test_indices, "number_of_stops"].values,
        "delay_minutes": df_raw.loc[test_indices, "delay_minutes"].values,
    })
    pred_df["prediction_error"] = pred_df["actual_delivery_time"] - pred_df["predicted_delivery_time"]
    pred_df = pred_df[[
        "shipment_id", "actual_delivery_time", "predicted_delivery_time", "prediction_error",
        "route_type", "distance_km", "shipment_volume", "number_of_stops", "delay_minutes",
    ]]
    pred_df.to_csv(outputs_dir / "predictions.csv", index=False)
    print(f"[main] Saved predictions -> outputs/predictions.csv")

    # --------------------------------------------------------------
    # 13. High-risk route identification
    # --------------------------------------------------------------
    risk_df, threshold = identify_high_risk_routes(pred_df, outputs_dir, viz_dir, percentile=0.90)
    high_risk_count = (risk_df["risk_level"] == "High Risk").sum()

    # --------------------------------------------------------------
    # 14. Optimization recommendations + cost analysis
    # --------------------------------------------------------------
    generate_optimization_recommendations(risk_df, outputs_dir)
    analyze_transportation_cost(df_raw)

    # --------------------------------------------------------------
    # Final KPI summary + terminal report
    # --------------------------------------------------------------
    print("\n" + "=" * 40)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 40)
    for name, metrics in all_results.items():
        print(f"\n{name}")
        print(f"MAE: {metrics['MAE']:.2f}")
        print(f"RMSE: {metrics['RMSE']:.2f}")
        print(f"R2: {metrics['R2']:.4f}")

    print(f"\nBest Model: {best_model_name}")
    print(f"\nCross Validation MAE (base Random Forest): {cv_mae:.2f}")
    print(f"\nBest Parameters (tuned Random Forest):\n{best_params}")

    print("\n" + "=" * 40)
    kpis = print_kpi_summary(df_raw, high_risk_count)
    print("=" * 40)
    print("\nProject completed successfully.")
    print("=" * 40)

    return {
        "best_model_name": best_model_name,
        "all_results": all_results,
        "cv_mae": cv_mae,
        "best_params": best_params,
        "kpis": kpis,
        "high_risk_count": high_risk_count,
    }


if __name__ == "__main__":
    main()

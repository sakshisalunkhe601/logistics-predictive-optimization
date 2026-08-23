# Predictive Modeling and Optimization for Logistics Delivery Performance

## Project Overview

This is the Week 4 capstone of a 4-week Logistics Data Analytics project. It
builds a complete, end-to-end machine learning system that predicts logistics
delivery time from shipment-level operational data, then uses those
predictions to flag high-risk routes and recommend operational actions.

Weeks 1–3 covered strategic planning, data collection/cleaning, EDA, KPI
analysis, and visualization of delivery time, shipment volume, distance,
transportation cost, fuel cost, stops, delays, and route types. Week 4 turns
those insights into a predictive, actionable system.

## Problem Statement

Logistics operations lose efficiency and customer trust when delivery times
are unpredictable. Dispatchers currently have limited ability to know, in
advance, which shipments are likely to run late or take unusually long.
This project builds a model that predicts delivery time from route and
shipment characteristics, so that at-risk shipments can be identified and
addressed *before* they become delivery failures.

## Objectives

- Predict `delivery_time_min` from shipment/route features using regression models
- Compare multiple ML models objectively (not assume any one is "best")
- Identify the routes most likely to have long delivery times (high risk)
- Translate predictions into concrete operational recommendations
- Summarize logistics KPIs and cost drivers for decision-makers

## Dataset Description

Because no proprietary real-world dataset was available, a **realistic
synthetic dataset** (1,200 shipment records) was generated with intentional,
non-random relationships between variables (see `src/generate_data.py`):

- Distance depends on route type (Urban routes are short, Rural routes are long)
- Number of stops loosely increases with distance
- Fuel cost scales with distance (with a route-type-dependent per-km rate)
- Delivery time increases with distance, stops, shipment volume, and delay
- Transportation cost depends on distance, fuel cost, and number of stops
- `on_time_delivery` is derived from the delay experienced
- A modest amount of random noise is added throughout to mimic real-world variability

### Columns

| Column | Description |
|---|---|
| `shipment_id` | Unique shipment identifier |
| `delivery_date` | Date of delivery |
| `route_type` | Urban / Suburban / Rural |
| `distance_km` | Route distance in kilometers |
| `shipment_volume` | Shipment size (load units) |
| `number_of_stops` | Number of stops on the route |
| `fuel_cost` | Fuel cost for the trip |
| `delay_minutes` | Operational delay in minutes |
| `transportation_cost` | Total transportation cost |
| `delivery_time_min` | **Target** — total delivery time in minutes |
| `on_time_delivery` | 1 if delivered on time, else 0 |

## Technologies Used

- Python 3
- pandas, numpy — data handling
- matplotlib, seaborn — visualization
- scikit-learn — modeling, evaluation, cross-validation, tuning
- joblib — model persistence

## Project Structure

```
logistics-predictive-optimization/
│
├── data/
│   └── logistics_data.csv
├── models/
│   └── best_delivery_time_model.pkl
├── outputs/
│   ├── model_comparison.csv
│   ├── predictions.csv
│   ├── feature_importance.csv
│   ├── high_risk_routes.csv
│   └── optimization_recommendations.csv
├── visualizations/
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── risk_routes.png
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── optimization.py
│   └── predict.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

Run the full pipeline (generates data if missing, trains models, evaluates,
tunes, saves the best model, and writes all outputs/visualizations):

```bash
python main.py
```

Run the interactive delivery-time predictor (after `main.py` has been run at
least once, so the model exists):

```bash
python src/predict.py
```

## Modeling Approach

1. **Preprocessing** — load data, check for missing values/duplicates,
   one-hot encode `route_type`, split 80:20 train/test (`random_state=42`).
2. **Baseline models** — Linear Regression, Decision Tree (`max_depth=6`),
   Random Forest (`n_estimators=200, max_depth=10`), all trained on the
   identical train/test split for a fair comparison.
3. **Cross-validation** — 5-fold CV (`neg_mean_absolute_error`) on the
   Random Forest to get a more robust performance estimate than a single split.
4. **Hyperparameter tuning** — `GridSearchCV` over `n_estimators`,
   `max_depth`, and `min_samples_split` for Random Forest.
5. **Model selection** — the model with the lowest test-set MAE is selected
   as "best" (ties broken by RMSE, then R²) — the winner is **not** assumed
   in advance.

## Evaluation Metrics

MAE, RMSE, and R² are computed for every model on the held-out test set.

### Actual Results (from running `python main.py`)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Linear Regression** | **7.98** | **10.23** | **0.9774** |
| Random Forest | 9.84 | 12.96 | 0.9637 |
| Random Forest (Tuned) | 9.88 | 12.97 | 0.9636 |
| Decision Tree | 12.60 | 16.40 | 0.9419 |

- 5-fold CV MAE (base Random Forest): **9.70**
- GridSearchCV best parameters: `{'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 100}`
- **Best Model: Linear Regression**

**Why Linear Regression won:** the synthetic dataset was constructed so that
`delivery_time_min` is (by design) an approximately additive, linear function
of distance, stops, shipment volume, delay, and route-type overhead. A linear
model matches that structure almost exactly, so it edges out the tree-based
models here. On messier real-world data with more non-linear interactions,
tree ensembles like Random Forest often perform relatively better — the
pipeline re-evaluates this on every run rather than assuming it.

### Feature Importance

Since the winning model was Linear Regression (no native
`feature_importances_`), importance is measured using the absolute value of
each feature's coefficient — a standard substitute that reflects how
strongly each feature moves the prediction.

Top drivers of predicted delivery time (see `outputs/feature_importance.csv`):
1. `number_of_stops`
2. `route_Urban`
3. `route_Rural`
4. `route_Suburban`
5. `distance_km`

Stops and route type dominate — consistent with the data-generation logic,
where each stop adds fixed load/unload time and route type sets a base
overhead (Urban traffic/congestion carries the largest overhead).

### Residual Plot

Residuals (actual − predicted) are scattered roughly evenly around zero
across the range of predicted values, with no strong funnel or curve shape.
This indicates the model's errors are fairly unbiased and don't
systematically worsen for longer or shorter predicted delivery times.

## Optimization Strategy

Using the trained model's predictions on all shipments, routes are classified as:

- **High Risk** — predicted delivery time above the 90th percentile
- **Normal** — everything else

High-risk shipments receive a recommended action bundle: review route
sequence, reduce stops where possible, allocate an experienced driver,
consider additional vehicle capacity, schedule an earlier departure, and
prioritize route monitoring. Normal routes are recommended for standard
scheduling. See `outputs/high_risk_routes.csv` and
`outputs/optimization_recommendations.csv`.

### Cost Optimization

Transportation cost correlates strongly with distance (r≈0.99) and fuel cost
(r≈0.99), and moderately with number of stops (r≈0.75). Rural routes have
the highest average cost (~$732) and Urban routes the lowest (~$166),
reflecting distance differences. Proposed strategies — reducing unnecessary
travel distance, consolidating compatible shipments, balancing route
workloads, and improving vehicle utilization — are **proposed optimization
directions that should be validated against real operational data**, not
guaranteed cost reductions.

## KPI Summary (from most recent run)

- Total Shipments: 1,200
- Average Delivery Time: 144.65 minutes
- Median Delivery Time: 124.70 minutes
- Average Distance: 35.95 km
- Average Transportation Cost: 344.26
- Average Delay: 13.81 minutes
- On-Time Delivery Rate: 84.92%
- High-Risk Routes: 24

## Expected Business Impact

By flagging the ~10% of routes predicted to take the longest, dispatchers
can proactively intervene — reassigning drivers, adjusting stop sequences,
or adding capacity — before a delay occurs rather than reacting to it. Over
time this could reduce missed delivery windows and improve customer-facing
on-time performance, though actual impact depends on validating the model
against real operational outcomes.

## Limitations

- The dataset is **synthetic**; real logistics data may contain non-linear
  effects, seasonality, driver-specific variation, and traffic patterns not
  captured here.
- The model has not been validated against real-world ground truth.
- The 90th-percentile risk threshold is a simple heuristic, not a
  cost-optimized decision boundary.
- Cost optimization recommendations are qualitative directions, not
  guaranteed savings.

## Future Scope

- Replace synthetic data with real historical shipment records
- Add time-series/seasonal features (day of week, holidays, weather)
- Explore gradient boosting models (XGBoost, LightGBM) for potential
  non-linear performance gains
- Build a route-level optimization layer (e.g. stop-sequencing) rather than
  shipment-level recommendations only
- Deploy as a live scoring service integrated with dispatch systems

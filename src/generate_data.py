"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC logistics dataset with meaningful
relationships between variables (not pure random noise), and saves
it to data/logistics_data.csv.

Why synthetic data with built-in relationships?
Real logistics datasets are rarely public/free to use, but for a
predictive modeling project we still need the data to *behave* like
real logistics data (e.g. delivery time should genuinely depend on
distance, stops, etc.) so that the ML models trained later on have
real signal to learn from, rather than fitting to noise.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_logistics_data(n_records: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic logistics dataset with realistic relationships.

    Parameters
    ----------
    n_records : int
        Number of shipment records to generate.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        The generated logistics dataset.
    """
    rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # 1. Basic identifiers and categorical route type
    # ------------------------------------------------------------------
    shipment_id = [f"SHP{str(i).zfill(5)}" for i in range(1, n_records + 1)]

    route_types = rng.choice(
        ["Urban", "Suburban", "Rural"],
        size=n_records,
        p=[0.45, 0.35, 0.20],  # Urban routes are most common, rural least
    )

    # Random delivery dates across roughly the last year
    start_date = pd.Timestamp("2025-01-01")
    date_offsets = rng.integers(0, 365, size=n_records)
    delivery_date = start_date + pd.to_timedelta(date_offsets, unit="D")

    # ------------------------------------------------------------------
    # 2. Distance depends on route type
    #    Urban routes are short, rural routes are long.
    # ------------------------------------------------------------------
    distance_km = np.zeros(n_records)
    for route, (low, high) in {
        "Urban": (2, 25),
        "Suburban": (10, 60),
        "Rural": (30, 150),
    }.items():
        mask = route_types == route
        distance_km[mask] = rng.uniform(low, high, size=mask.sum())
    distance_km = np.round(distance_km, 2)

    # ------------------------------------------------------------------
    # 3. Shipment volume (in cubic meters / arbitrary load units)
    # ------------------------------------------------------------------
    shipment_volume = np.round(rng.gamma(shape=3.0, scale=3.0, size=n_records) + 1, 2)
    shipment_volume = np.clip(shipment_volume, 1, 40)

    # ------------------------------------------------------------------
    # 4. Number of stops - correlated loosely with distance
    #    (longer routes tend to have somewhat more stops)
    # ------------------------------------------------------------------
    base_stops = 1 + (distance_km / 20)
    number_of_stops = rng.poisson(lam=np.clip(base_stops, 1, None))
    number_of_stops = np.clip(number_of_stops, 1, 15)

    # ------------------------------------------------------------------
    # 5. Fuel cost - related to distance (with noise + per-km rate
    #    that varies slightly by route type due to traffic/terrain)
    # ------------------------------------------------------------------
    fuel_rate_per_km = np.select(
        [route_types == "Urban", route_types == "Suburban", route_types == "Rural"],
        [9.5, 7.5, 6.0],  # Urban traffic burns more fuel per km
    )
    fuel_cost = distance_km * fuel_rate_per_km + rng.normal(0, 15, size=n_records)
    fuel_cost = np.round(np.clip(fuel_cost, 20, None), 2)

    # ------------------------------------------------------------------
    # 6. Delay minutes - random operational delays (traffic, weather,
    #    loading issues). Urban routes see more traffic-related delay.
    # ------------------------------------------------------------------
    delay_shape = np.select(
        [route_types == "Urban", route_types == "Suburban", route_types == "Rural"],
        [2.2, 1.6, 1.0],
    )
    delay_minutes = rng.gamma(shape=delay_shape, scale=8.0, size=n_records)
    delay_minutes = np.round(np.clip(delay_minutes, 0, None), 1)

    # ------------------------------------------------------------------
    # 7. Delivery time (TARGET) - built from a realistic formula:
    #    base time + distance effect + stops effect + volume effect
    #    + delay + route-type overhead + noise
    # ------------------------------------------------------------------
    route_overhead = np.select(
        [route_types == "Urban", route_types == "Suburban", route_types == "Rural"],
        [15, 8, 5],  # Urban has more base overhead (traffic lights, congestion)
    )

    delivery_time_min = (
        30                                  # fixed base handling/loading time
        + distance_km * 1.8                 # ~1.8 min per km on average
        + number_of_stops * 6.0             # each stop adds load/unload time
        + shipment_volume * 0.8             # heavier/larger shipments take longer
        + delay_minutes * 1.0               # delays add directly to delivery time
        + route_overhead
        + rng.normal(0, 10, size=n_records)  # realistic random noise
    )
    delivery_time_min = np.round(np.clip(delivery_time_min, 15, None), 1)

    # ------------------------------------------------------------------
    # 8. Transportation cost - depends on distance, fuel cost, and stops
    # ------------------------------------------------------------------
    transportation_cost = (
        distance_km * 2.2
        + fuel_cost * 0.9
        + number_of_stops * 12.0
        + rng.normal(0, 20, size=n_records)
    )
    transportation_cost = np.round(np.clip(transportation_cost, 50, None), 2)

    # ------------------------------------------------------------------
    # 9. On-time delivery flag - derived from delay/delivery performance.
    #    A shipment counts as "on time" if its delay was below a
    #    reasonable threshold (30 minutes), with a little randomness
    #    to reflect real-world exceptions.
    # ------------------------------------------------------------------
    on_time_prob = np.where(delay_minutes <= 30, 0.92, 0.15)
    on_time_delivery = rng.binomial(1, on_time_prob)

    # ------------------------------------------------------------------
    # Assemble DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame(
        {
            "shipment_id": shipment_id,
            "delivery_date": delivery_date,
            "route_type": route_types,
            "distance_km": distance_km,
            "shipment_volume": shipment_volume,
            "number_of_stops": number_of_stops,
            "fuel_cost": fuel_cost,
            "delay_minutes": delay_minutes,
            "transportation_cost": transportation_cost,
            "delivery_time_min": delivery_time_min,
            "on_time_delivery": on_time_delivery,
        }
    )

    return df


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_logistics_data(n_records=1200, random_state=42)

    out_path = data_dir / "logistics_data.csv"
    df.to_csv(out_path, index=False)
    print(f"[generate_data] Generated {len(df)} records -> {out_path}")

    return df


if __name__ == "__main__":
    main()

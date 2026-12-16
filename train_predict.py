from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = [
    "pickup", "delivery", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "month", "dayofweek", "dayofyear",
    "weekofyear", "distance_per_weight"
]
CAT_FEATURES = ["pickup", "delivery", "equipment"]

def add_features(frame):
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["month"] = df["date"].dt.month
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    safe_weight = df["weight"].fillna(df["weight"].median())
    df["distance_per_weight"] = df["distance"] / (safe_weight / 1000.0)
    for col in CAT_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)
    return df

def make_model(iterations=662):
    return CatBoostRegressor(
        iterations=iterations,
        depth=8,
        learning_rate=0.045,
        loss_function="MAE",
        eval_metric="MAE",
        l2_leaf_reg=5,
        random_seed=42,
        verbose=False,
        allow_writing_files=False
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir/"train_test.csv")
    validation = pd.read_csv(data_dir/"validation.csv")
    template = pd.read_csv(data_dir/"validation_predictions_template.csv")
    december = pd.read_csv(data_dir/"december_chart_inputs.csv")

    # Chronological holdout: train Jan-Aug and validate on Sep-Oct.
    train["date"] = pd.to_datetime(train["date"])
    split_date = pd.Timestamp("2025-09-01")
    dev = add_features(train)
    fit_mask = dev["date"] < split_date
    holdout_mask = ~fit_mask
    validation_model = make_model()
    validation_model.fit(
        dev.loc[fit_mask, FEATURES], train.loc[fit_mask, "posted_rate"],
        cat_features=CAT_FEATURES
    )
    holdout_pred = validation_model.predict(dev.loc[holdout_mask, FEATURES])
    y_true = train.loc[holdout_mask, "posted_rate"].to_numpy()
    metrics = {
        "split": "Train: 2025-01-01 to 2025-08-31; holdout: 2025-09-01 to 2025-10-31",
        "train_rows": int(fit_mask.sum()),
        "holdout_rows": int(holdout_mask.sum()),
        "MAE": float(mean_absolute_error(y_true, holdout_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, holdout_pred))),
        "R2": float(r2_score(y_true, holdout_pred)),
        "MAPE_percent": float(np.mean(np.abs((y_true-holdout_pred)/np.maximum(np.abs(y_true), 1e-9)))*100)
    }
    (out_dir/"validation_metrics.json").write_text(__import__("json").dumps(metrics, indent=2))

    # Refit on all labeled development data for final predictions.
    final_model = make_model()
    final_model.fit(dev[FEATURES], train["posted_rate"], cat_features=CAT_FEATURES)
    final_model.save_model(out_dir/"freight_rate_catboost.cbm")

    val_features = add_features(validation)
    val_rates = np.maximum(final_model.predict(val_features[FEATURES]), 1.0)
    pred = template[["load_id"]].copy()
    pred["predicted_rate"] = val_rates
    pred.to_csv(out_dir/"validation_predictions.csv", index=False)

    # The December chart input file contains only the seven supplied fields.
    # City coordinates are recovered from labeled records; weight is provided.
    dec = december.copy()
    city_lookup = {}
    for city in pd.concat([train["pickup"], train["delivery"]]).dropna().unique():
        p = train.loc[train["pickup"] == city, ["pickup_lat", "pickup_lon"]].rename(
            columns={"pickup_lat":"lat", "pickup_lon":"lon"})
        q = train.loc[train["delivery"] == city, ["delivery_lat", "delivery_lon"]].rename(
            columns={"delivery_lat":"lat", "delivery_lon":"lon"})
        coords = pd.concat([p, q]).dropna()
        if len(coords):
            city_lookup[city] = (float(coords["lat"].median()), float(coords["lon"].median()))
    dec["pickup_lat"] = dec["pickup"].map(lambda x: city_lookup[x][0])
    dec["pickup_lon"] = dec["pickup"].map(lambda x: city_lookup[x][1])
    dec["delivery_lat"] = dec["delivery"].map(lambda x: city_lookup[x][0])
    dec["delivery_lon"] = dec["delivery"].map(lambda x: city_lookup[x][1])
    dec_features = add_features(dec)
    dec["predicted_rate"] = np.maximum(final_model.predict(dec_features[FEATURES]), 1.0)
    dec[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]].to_csv(
        data_dir/"december_chart_inputs.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Saved {len(pred)} validation predictions and {len(dec)} December predictions.")

if __name__ == "__main__":
    import json
    main()

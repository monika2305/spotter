"""
Freight rate prediction: train, validate and predict posted_rate.

Pipeline
  1. Load data (works whether files live in ./data/ with underscores or in ./ with hyphens).
  2. Quick data-quality report.
  3. Clean: clean_weight() runs inside make_features(), so the negative-weight fix (abs)
     and the missing-weight flag apply to every row (training, holdout, validation and
     December). Only the rate-per-mile outlier removal (drop_rate_outliers) is restricted
     to training data; holdout labels are never filtered.
  4. Build features that exist in the December file: distance, weight, equipment,
     pickup/delivery coordinates (looked up from the city name) and date features.
  5. Time-based holdout: last 2 months of train_test (Sep-Oct 2025) are held out.
  6. Compare a linear baseline and a gradient boosting model, both on log(posted_rate).
  7. Ablation: how much market_index / quote_signal would have helped (not used in final model).
  8. Refit the chosen model on ALL of train_test and predict validation + December.
  9. Sanity-check and save the prediction files.

Run:  python train_model.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42
HOLDOUT_MONTHS = 2
EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def find_file(stem: str) -> Path:
    """Locate a data file. The README uses data/<name_with_underscores>.csv, but the
    files may also sit in the project root with hyphens. Try both."""
    candidates = [
        ROOT / "data" / f"{stem}.csv",
        ROOT / "data" / f"{stem.replace('_', '-')}.csv",
        ROOT / f"{stem}.csv",
        ROOT / f"{stem.replace('_', '-')}.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {stem}.csv in any of: {[str(c) for c in candidates]}")


def load_data():
    train = pd.read_csv(find_file("train_test"), parse_dates=["date"])
    valid = pd.read_csv(find_file("validation"), parse_dates=["date"])
    template = pd.read_csv(find_file("validation_predictions_template"))
    december = pd.read_csv(find_file("december_chart_inputs"))
    return train, valid, template, december


# ---------------------------------------------------------------------------
# 2. Data-quality report (printed so it can be shown in the write-up)
# ---------------------------------------------------------------------------
def data_quality_report(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    print("=" * 70)
    print("DATA QUALITY REPORT")
    print("=" * 70)
    for name, df in [("train_test", train), ("validation", valid)]:
        nulls = df.isna().sum()
        print(f"{name}: shape={df.shape}, dates {df.date.min():%Y-%m-%d} -> {df.date.max():%Y-%m-%d}")
        print(f"  nulls: {nulls[nulls > 0].to_dict()}")
        print(f"  duplicate load_id: {df.load_id.duplicated().sum()}")
        print(f"  negative weights: {(df.weight < 0).sum()}, weight == 47,500 (cap): {(df.weight == 47500).sum()}")

    # Does each city always map to the same coordinates?
    coords = build_city_coords(train, valid, check=True)
    print(f"  cities with a single, consistent lat/lon: {len(coords)} (no conflicts)")
    unseen = (set(valid.pickup) | set(valid.delivery)) - (set(train.pickup) | set(train.delivery))
    n_rows = (valid.pickup.isin(unseen) | valid.delivery.isin(unseen)).sum()
    print(f"  validation cities never seen in training: {sorted(unseen)} ({n_rows} rows)")
    rpm = train.posted_rate / train.distance
    print(f"  rate-per-mile: median {rpm.median():.2f}, <$1/mi: {(rpm < 1).sum()}, >$5/mi: {(rpm > 5).sum()}")
    print(f"  distance == 70.0 (floor): {(train.distance == 70).sum()}")


# ---------------------------------------------------------------------------
# 3. Cleaning
# ---------------------------------------------------------------------------
def build_city_coords(*frames: pd.DataFrame, check: bool = False) -> pd.DataFrame:
    """City -> (lat, lon) lookup from pickup and delivery columns of every frame.
    Uses only input features (never labels). Lets us attach coordinates to the
    December file, which only has city names."""
    parts = []
    for df in frames:
        for side in ("pickup", "delivery"):
            parts.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if check and coords.city.duplicated().any():
        raise ValueError("Some cities have more than one set of coordinates")
    return coords.drop_duplicates("city").set_index("city")


def clean_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Negative weights are sign errors (their absolute values follow the normal weight
    distribution), so take abs(). Missing weights are kept as NaN plus a flag: the
    boosting model handles NaN natively, the linear model gets the training median."""
    df = df.copy()
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    return df


def drop_rate_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove training rows with implausible rate per mile (<$1 or >$5; median ~$2.15).
    These ~1.4% of rows look like entry errors ($67 for 144 miles, $10.8k for 2,154 mi).
    Only applied to data the model learns from, never to data we evaluate on."""
    rpm = df["posted_rate"] / df["distance"]
    keep = rpm.between(1.0, 5.0)
    return df[keep].copy()


# ---------------------------------------------------------------------------
# 4. Features (only things present in the December file + date-derived)
# ---------------------------------------------------------------------------
FEATURES = [
    "distance", "log_distance", "weight", "weight_missing", "equipment_code",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "day_of_week", "month", "day_of_year",
]
MARKET_FEATURES = ["market_index", "quote_signal"]  # only used for the ablation


def make_features(df: pd.DataFrame, city_coords: pd.DataFrame) -> pd.DataFrame:
    """Turn raw rows (train, validation or December) into the model matrix."""
    df = clean_weight(df)
    date = pd.to_datetime(df["date"])
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out["weight"] = df["weight"].astype(float)
    out["weight_missing"] = df["weight_missing"]
    # Fixed integer coding so train/validation/December always agree.
    out["equipment_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT_LEVELS)})
    if out["equipment_code"].isna().any():
        raise ValueError(f"Unknown equipment: {df.loc[out.equipment_code.isna(), 'equipment'].unique()}")
    # Coordinates come from the city-name lookup so December rows get them too.
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = df[side].map(city_coords["lat"]).values
        out[f"{side}_lon"] = df[side].map(city_coords["lon"]).values
    out["day_of_week"] = date.dt.dayofweek
    out["month"] = date.dt.month
    out["day_of_year"] = date.dt.dayofyear
    for col in MARKET_FEATURES:
        if col in df:
            out[col] = df[col]
    return out


# ---------------------------------------------------------------------------
# 5/6. Models
# ---------------------------------------------------------------------------
class LinearBaseline:
    """Linear regression of log(rate) on log(distance) and weight (median-imputed)."""

    cols = ["log_distance", "weight"]

    def fit(self, X: pd.DataFrame, y_log: np.ndarray):
        self.weight_median_ = X["weight"].median()
        self.model_ = LinearRegression().fit(self._prep(X), y_log)
        return self

    def _prep(self, X):
        Z = X[self.cols].copy()
        Z["weight"] = Z["weight"].fillna(self.weight_median_)
        return Z

    def predict(self, X):
        return self.model_.predict(self._prep(X))


def make_gbm(feature_names: list[str]) -> HistGradientBoostingRegressor:
    """Histogram gradient boosting (LightGBM-style). Equipment is declared categorical.
    Fixed hyperparameters (no early stopping) so the final refit is identical."""
    return HistGradientBoostingRegressor(
        loss="absolute_error",   # robust to remaining label noise; optimises median of log rate
        learning_rate=0.05,
        max_iter=800,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=[f == "equipment_code" for f in feature_names],
        early_stopping=False,
        random_state=RANDOM_STATE,
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "MAPE": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
    }


def fit_predict(model, X_tr, y_tr_log, X_te) -> np.ndarray:
    """Fit on log(rate), predict and convert back to dollars with exp()."""
    model.fit(X_tr, y_tr_log)
    return np.exp(model.predict(X_te))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    train, valid, template, december = load_data()
    data_quality_report(train, valid)
    city_coords = build_city_coords(train, valid)

    # ---- 5. Time-based split: hold out the last 2 calendar months ----------
    cutoff = (train["date"].max().to_period("M") - (HOLDOUT_MONTHS - 1)).to_timestamp()
    dev = train[train["date"] < cutoff]
    hold = train[train["date"] >= cutoff]     # never used for fitting
    print("\n" + "=" * 70)
    print("TIME-BASED HOLDOUT")
    print("=" * 70)
    print(f"fit   : {dev.date.min():%Y-%m-%d} -> {dev.date.max():%Y-%m-%d}  ({len(dev):,} rows)")
    print(f"hold  : {hold.date.min():%Y-%m-%d} -> {hold.date.max():%Y-%m-%d}  ({len(hold):,} rows, labels not filtered)")

    dev_clean = drop_rate_outliers(dev)
    print(f"fit rows after dropping rate outliers: {len(dev_clean):,} (removed {len(dev) - len(dev_clean)})")

    X_dev = make_features(dev_clean, city_coords)
    y_dev_log = np.log(dev_clean["posted_rate"].values)
    X_hold = make_features(hold, city_coords)
    y_hold = hold["posted_rate"].values

    results = {}
    # Baseline: linear regression on distance + weight
    results["Linear (log dist + weight)"] = metrics(
        y_hold, fit_predict(LinearBaseline(), X_dev, y_dev_log, X_hold))
    # Gradient boosting on December-compatible features
    gbm_pred = fit_predict(make_gbm(FEATURES), X_dev[FEATURES], y_dev_log, X_hold[FEATURES])
    results["Gradient boosting (final features)"] = metrics(y_hold, gbm_pred)

    # ---- 7. Ablation: what would the market signals add? -------------------
    feats_mkt = FEATURES + MARKET_FEATURES
    results["GBM + market_index + quote_signal"] = metrics(
        y_hold, fit_predict(make_gbm(feats_mkt), X_dev[feats_mkt], y_dev_log, X_hold[feats_mkt]))
    for extra in MARKET_FEATURES:
        f = FEATURES + [extra]
        results[f"GBM + {extra} only"] = metrics(
            y_hold, fit_predict(make_gbm(f), X_dev[f], y_dev_log, X_hold[f]))

    # Sensitivity: effect of the outlier cleaning on the chosen model
    X_dev_raw = make_features(dev, city_coords)
    results["GBM trained WITHOUT outlier removal"] = metrics(
        y_hold, fit_predict(make_gbm(FEATURES), X_dev_raw[FEATURES], np.log(dev.posted_rate.values), X_hold[FEATURES]))

    print("\nHoldout metrics (Sep-Oct 2025, all rows incl. noisy labels):")
    print(f"  {'model':<40}{'MAE ($)':>10}{'MAPE (%)':>10}")
    for name, m in results.items():
        print(f"  {name:<40}{m['MAE']:>10.2f}{m['MAPE']:>10.2f}")

    # Holdout metrics excluding rows with implausible $/mile labels (same model and predictions)
    ok = ((hold.posted_rate / hold.distance).between(1, 5)).values
    print(f"\n  Excluding {(~ok).sum()} holdout rows with implausible $/mile labels:")
    print(f"  GBM final features: MAE {metrics(y_hold[ok], gbm_pred[ok])['MAE']:.2f}, "
          f"MAPE {metrics(y_hold[ok], gbm_pred[ok])['MAPE']:.2f}%")

    # ---- 8. Refit chosen model (GBM) on ALL train_test, predict ------------
    full_clean = drop_rate_outliers(train)
    X_full = make_features(full_clean, city_coords)[FEATURES]
    final = make_gbm(FEATURES).fit(X_full, np.log(full_clean["posted_rate"].values))
    print("\n" + "=" * 70)
    print(f"FINAL MODEL: gradient boosting refit on all train_test ({len(full_clean):,} rows after cleaning)")
    print("=" * 70)

    X_valid = make_features(valid, city_coords)[FEATURES]
    valid_pred = np.exp(final.predict(X_valid))
    out = template[["load_id"]].merge(
        pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": valid_pred}), on="load_id", how="left")

    X_dec = make_features(december, city_coords)[FEATURES]
    if X_dec.isna().any().any():
        raise ValueError("December features contain NaN (city lookup failed?)")
    dec_out = december.copy()
    dec_out["predicted_rate"] = np.exp(final.predict(X_dec)).round(2)

    # ---- 9. Sanity checks before saving ------------------------------------
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert len(out) == 12_000 and out.load_id.is_unique
    assert set(out.load_id) == set(template.load_id)
    assert out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    assert len(dec_out) == 31 and (dec_out.predicted_rate > 0).all()

    out["predicted_rate"] = out["predicted_rate"].round(2)
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    dec_out.to_csv(ROOT / "december_predictions.csv", index=False)

    print(f"validation_predictions.csv: {len(out):,} rows, rate min {out.predicted_rate.min():.2f}, "
          f"median {out.predicted_rate.median():.2f}, max {out.predicted_rate.max():.2f}")
    print(f"december_predictions.csv: {len(dec_out)} rows, rate min {dec_out.predicted_rate.min():.2f}, "
          f"max {dec_out.predicted_rate.max():.2f}, unique values {dec_out.predicted_rate.nunique()}")
    print(dec_out[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()

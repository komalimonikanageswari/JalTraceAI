"""Seven-day water shortage forecasting module for JalTrace AI (R2 - Requirement 5).

Uses a transparent, deterministic rolling-average + dampened linear trend model
(pure pandas/numpy — no Prophet or black-box ML claims):

1. Cleans and aggregates historical daily records by (Locality, Date).
   (Summing multiple trips on the same day produces true daily totals.)
2. Requires at least MIN_HISTORY_DAYS valid daily observations per locality.
   Localities with fewer days are skipped safely instead of fabricating forecasts.
3. For each eligible locality, forecasts the next 7 calendar days:
   - Base level = mean of the last ROLLING_WINDOW_DAYS daily values.
   - Daily trend = ordinary least-squares slope over the last TREND_WINDOW_DAYS
     daily values, dampened by TREND_DAMPING (0.35) to limit noise amplification.
   - Forecast(h) = max(0, base_level + h * dampened_slope), for h = 1..7.
4. Shortage & risk:
   - Forecast_Shortage_Liters = max(0, Forecast_Demand_Liters - Forecast_Available_Liters)
   - Forecast_Shortage_Percentage = (Forecast_Shortage_Liters / Forecast_Demand_Liters) * 100
     (0.0 when demand is 0)
   - Risk_Level thresholds:
       Critical : >= 25.0%
       High     : >= 15.0% and < 25.0%
       Moderate : >=  5.0% and < 15.0%
       Low      : <   5.0%

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Forecasting configuration constants
FORECAST_HORIZON_DAYS = 7
MIN_HISTORY_DAYS = 5
ROLLING_WINDOW_DAYS = 7
TREND_WINDOW_DAYS = 14
TREND_DAMPING = 0.35

# Risk classification labels and percentage thresholds
RISK_CRITICAL = "Critical"
RISK_HIGH = "High"
RISK_MODERATE = "Moderate"
RISK_LOW = "Low"

THRESHOLD_CRITICAL_PCT = 25.0
THRESHOLD_HIGH_PCT = 15.0
THRESHOLD_MODERATE_PCT = 5.0

OUTPUT_COLUMNS = [
    "Locality",
    "Forecast_Date",
    "Forecast_Demand_Liters",
    "Forecast_Available_Liters",
    "Forecast_Shortage_Liters",
    "Forecast_Shortage_Percentage",
    "Risk_Level",
]


def _empty_forecast() -> pd.DataFrame:
    """Return an empty DataFrame with the required forecast schema."""
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def classify_risk(shortage_percentage: float) -> str:
    """Classify a predicted shortage percentage into a consistent risk tier."""
    if shortage_percentage is None or not np.isfinite(shortage_percentage):
        return RISK_LOW
    pct = max(0.0, float(shortage_percentage))
    if pct >= THRESHOLD_CRITICAL_PCT:
        return RISK_CRITICAL
    if pct >= THRESHOLD_HIGH_PCT:
        return RISK_HIGH
    if pct >= THRESHOLD_MODERATE_PCT:
        return RISK_MODERATE
    return RISK_LOW


def _clean_historical_daily(historical_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Validate historical records and aggregate to daily totals per locality."""
    if historical_df is None or not isinstance(historical_df, pd.DataFrame) or historical_df.empty:
        return pd.DataFrame()

    required_cols = {"Date", "Locality", "Planned_Liters", "Delivered_Liters"}
    if not required_cols.issubset(historical_df.columns):
        return pd.DataFrame()

    work = historical_df[["Date", "Locality", "Planned_Liters", "Delivered_Liters"]].copy()

    # Normalize locality names and reject placeholder missing tokens
    work["Locality"] = work["Locality"].where(work["Locality"].notna(), "").astype(str).str.strip()
    invalid_tokens = {"", "nan", "none", "nat", "null"}
    work = work.loc[~work["Locality"].str.casefold().isin(invalid_tokens)].copy()

    # Parse dates cleanly to timezone-naive midnight Timestamps
    dates = pd.to_datetime(work["Date"], errors="coerce")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    work["Date"] = dates.dt.normalize()

    work["Planned_Liters"] = pd.to_numeric(work["Planned_Liters"], errors="coerce").astype(float)
    work["Delivered_Liters"] = pd.to_numeric(work["Delivered_Liters"], errors="coerce").astype(float)

    # Keep only valid finite non-negative records
    valid_mask = (
        work["Date"].notna()
        & np.isfinite(work["Planned_Liters"])
        & np.isfinite(work["Delivered_Liters"])
        & (work["Planned_Liters"] >= 0)
        & (work["Delivered_Liters"] >= 0)
    )
    work = work.loc[valid_mask].copy()
    if work.empty:
        return pd.DataFrame()

    # Aggregate multiple records on the same day into daily totals per locality
    daily = (
        work.groupby(["Locality", "Date"], as_index=False)[["Planned_Liters", "Delivered_Liters"]]
        .sum()
        .sort_values(["Locality", "Date"])
        .reset_index(drop=True)
    )
    return daily


def _forecast_series(
    values: np.ndarray,
    horizon_days: int,
    rolling_window: int,
    trend_window: int,
    trend_damping: float,
) -> np.ndarray:
    """Forecast future values using rolling mean + dampened OLS linear trend."""
    if len(values) == 0:
        return np.zeros(horizon_days, dtype=float)

    w = max(1, min(len(values), int(rolling_window)))
    base_level = float(np.mean(values[-w:]))

    tw = min(len(values), int(trend_window))
    if tw >= 3 and np.std(values[-tw:]) > 0:
        t = np.arange(tw, dtype=float)
        slope = float(np.polyfit(t, values[-tw:], 1)[0])
    else:
        slope = 0.0

    dampened_slope = slope * float(trend_damping)
    steps = np.arange(1, horizon_days + 1, dtype=float)
    preds = base_level + steps * dampened_slope
    return np.clip(preds, a_min=0.0, a_max=None)


def get_ineligible_localities(
    historical_df: Optional[pd.DataFrame],
    min_history_days: int = MIN_HISTORY_DAYS,
) -> List[Tuple[str, int]]:
    """Return localities with fewer than min_history_days valid daily records."""
    daily = _clean_historical_daily(historical_df)
    if daily.empty:
        return []
    counts = daily.groupby("Locality")["Date"].nunique()
    return [
        (str(loc), int(cnt))
        for loc, cnt in counts.sort_index().items()
        if int(cnt) < int(min_history_days)
    ]


def forecast_shortages(
    historical_df: Optional[pd.DataFrame],
    horizon_days: int = FORECAST_HORIZON_DAYS,
    min_history_days: int = MIN_HISTORY_DAYS,
    rolling_window: int = ROLLING_WINDOW_DAYS,
    trend_window: int = TREND_WINDOW_DAYS,
    trend_damping: float = TREND_DAMPING,
) -> pd.DataFrame:
    """Forecast daily demand, available water, shortage, and risk for each eligible locality.

    Returns a deterministic DataFrame with exactly `horizon_days` consecutive
    calendar days following each locality's latest historical date.
    """
    daily = _clean_historical_daily(historical_df)
    if daily.empty or int(horizon_days) <= 0:
        return _empty_forecast()

    horizon = int(horizon_days)
    min_days = max(1, int(min_history_days))
    rows = []

    for locality, group in daily.groupby("Locality", sort=True):
        grp = group.sort_values("Date").reset_index(drop=True)
        # Skip localities lacking sufficient historical days
        if len(grp) < min_days:
            continue

        demand_hist = grp["Planned_Liters"].to_numpy(dtype=float)
        avail_hist = grp["Delivered_Liters"].to_numpy(dtype=float)
        # Require positive historical demand so forecasts are meaningful
        if float(np.sum(demand_hist)) <= 0:
            continue

        last_date = grp["Date"].iloc[-1]
        pred_demand = _forecast_series(demand_hist, horizon, rolling_window, trend_window, trend_damping)
        pred_avail = _forecast_series(avail_hist, horizon, rolling_window, trend_window, trend_damping)

        for step in range(horizon):
            forecast_date = last_date + pd.Timedelta(days=step + 1)
            demand_val = round(max(0.0, float(pred_demand[step])), 2)
            avail_val = round(max(0.0, float(pred_avail[step])), 2)
            shortage_val = round(max(0.0, demand_val - avail_val), 2)
            shortage_pct = round((shortage_val / demand_val) * 100.0, 2) if demand_val > 0 else 0.0
            risk = classify_risk(shortage_pct)

            rows.append({
                "Locality": str(locality),
                "Forecast_Date": forecast_date,
                "Forecast_Demand_Liters": demand_val,
                "Forecast_Available_Liters": avail_val,
                "Forecast_Shortage_Liters": shortage_val,
                "Forecast_Shortage_Percentage": shortage_pct,
                "Risk_Level": risk,
            })

    if not rows:
        return _empty_forecast()

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS).sort_values(
        ["Forecast_Date", "Locality"]
    ).reset_index(drop=True)


def summarize_forecast(forecast_df: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute area-wise risk summary table and overall 7-day forecast KPIs."""
    empty_kpis: Dict[str, object] = {
        "total_demand": 0.0,
        "total_available": 0.0,
        "total_shortage": 0.0,
        "total_shortage_pct": 0.0,
        "localities_forecasted": 0,
        "localities_at_risk": 0,
        "risk_counts": {RISK_CRITICAL: 0, RISK_HIGH: 0, RISK_MODERATE: 0, RISK_LOW: 0},
    }
    if forecast_df is None or not isinstance(forecast_df, pd.DataFrame) or forecast_df.empty:
        return pd.DataFrame(), empty_kpis

    area_summary = (
        forecast_df.groupby("Locality", as_index=False)
        .agg(
            Forecast_Days=("Forecast_Date", "count"),
            Total_Demand_Liters=("Forecast_Demand_Liters", "sum"),
            Total_Available_Liters=("Forecast_Available_Liters", "sum"),
            Total_Shortage_Liters=("Forecast_Shortage_Liters", "sum"),
            Peak_Shortage_Percentage=("Forecast_Shortage_Percentage", "max"),
        )
    )
    area_summary["Avg_Shortage_Percentage"] = np.where(
        area_summary["Total_Demand_Liters"] > 0,
        (area_summary["Total_Shortage_Liters"] / area_summary["Total_Demand_Liters"]) * 100.0,
        0.0,
    ).round(2)
    area_summary["Risk_Level"] = area_summary["Avg_Shortage_Percentage"].apply(classify_risk)
    area_summary = area_summary.sort_values(
        ["Total_Shortage_Liters", "Avg_Shortage_Percentage"],
        ascending=[False, False],
    ).reset_index(drop=True)

    total_demand = float(forecast_df["Forecast_Demand_Liters"].sum())
    total_available = float(forecast_df["Forecast_Available_Liters"].sum())
    total_shortage = float(forecast_df["Forecast_Shortage_Liters"].sum())
    total_shortage_pct = (total_shortage / total_demand) * 100.0 if total_demand > 0 else 0.0

    counts = area_summary["Risk_Level"].value_counts()
    risk_counts = {
        RISK_CRITICAL: int(counts.get(RISK_CRITICAL, 0)),
        RISK_HIGH: int(counts.get(RISK_HIGH, 0)),
        RISK_MODERATE: int(counts.get(RISK_MODERATE, 0)),
        RISK_LOW: int(counts.get(RISK_LOW, 0)),
    }
    localities_at_risk = risk_counts[RISK_CRITICAL] + risk_counts[RISK_HIGH] + risk_counts[RISK_MODERATE]

    kpis: Dict[str, object] = {
        "total_demand": total_demand,
        "total_available": total_available,
        "total_shortage": total_shortage,
        "total_shortage_pct": total_shortage_pct,
        "localities_forecasted": int(len(area_summary)),
        "localities_at_risk": int(localities_at_risk),
        "risk_counts": risk_counts,
    }
    return area_summary, kpis

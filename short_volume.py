"""Short-volume water tanker delivery detection for JalTrace AI (R2 - Requirement 2).

Compares expected/scheduled water volumes against actual delivered volumes for
recorded deliveries only. Missed deliveries (unrecorded, zero volume, or flagged
as MISSED DELIVERY by missed_delivery.py) and upcoming not-yet-due slots are
intentionally excluded so there is no overlap with Missed Delivery Detection.

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd

# Canonical short-volume classification labels
STATUS_SHORT = "SHORT DELIVERY"
STATUS_EXACT = "Exact Delivery"
STATUS_OVER = "Over-Delivery"

# Excluded upstream delivery statuses handled outside short-volume detection
EXCLUDED_DELIVERY_STATUSES = {
    "missed delivery",
    "scheduled (not due)",
}

# Output schema returned by detect_short_volumes / get_short_deliveries
OUTPUT_COLUMNS = [
    "Locality",
    "Delivery_Date",
    "Expected_Liters",
    "Actual_Liters",
    "Shortage_Liters",
    "Shortage_Percentage",
    "Volume_Status",
    "Is_Short_Volume",
]


def _empty_result() -> pd.DataFrame:
    """Return an empty DataFrame matching the short-volume output schema."""
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _first_present_column(df: pd.DataFrame, candidates) -> Optional[str]:
    """Return the first column name from candidates present in df."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _normalize_area(series: pd.Series) -> pd.Series:
    """Trim area names and convert placeholder missing strings to empty."""
    cleaned = series.where(series.notna(), "").astype(str).str.strip()
    invalid_tokens = {"", "nan", "none", "nat", "null"}
    return cleaned.where(~cleaned.str.casefold().isin(invalid_tokens), "")


def _parse_date_series(series: pd.Series) -> pd.Series:
    """Parse date/datetime values safely and strip timezone info if present."""
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def detect_short_volumes(records_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Evaluate recorded deliveries for short-volume shortages.

    Rules:
    - Expected litres must be a valid finite number strictly > 0.
    - Actual litres must be a valid finite number strictly > 0.
      (Missing, negative, or zero actual deliveries are excluded — zero/unrecorded
      deliveries belong to Missed Delivery Detection, not Short-Volume Detection.)
    - Rows explicitly flagged with Is_Missed=True or Delivery_Status in
      {"MISSED DELIVERY", "Scheduled (Not Due)"} are excluded.
    - A delivery is marked "SHORT DELIVERY" ONLY when 0 < Actual_Liters < Expected_Liters.
      Exact deliveries and over-deliveries are NOT marked short.
    - Calculations:
        Shortage_Liters = Expected_Liters - Actual_Liters  (0.0 when not short)
        Shortage_Percentage = (Shortage_Liters / Expected_Liters) * 100
    """
    if records_df is None or not isinstance(records_df, pd.DataFrame) or records_df.empty:
        return _empty_result()

    area_col = _first_present_column(records_df, ["Locality", "Area"])
    date_col = _first_present_column(
        records_df,
        ["Delivery_Date", "Scheduled_Date", "Date", "Scheduled_DateTime"],
    )
    expected_col = _first_present_column(
        records_df,
        ["Expected_Liters", "Expected_Volume_Liters", "Planned_Liters", "Scheduled_Volume_Liters"],
    )
    actual_col = _first_present_column(
        records_df,
        ["Actual_Liters", "Delivered_Volume_Liters", "Delivered_Liters"],
    )

    if area_col is None or date_col is None or expected_col is None or actual_col is None:
        return _empty_result()

    work = records_df.copy()

    # Exclude rows already classified as missed or not yet due by missed_delivery.py
    if "Is_Missed" in work.columns:
        is_missed_mask = work["Is_Missed"].fillna(False).astype(bool)
        work = work.loc[~is_missed_mask].copy()

    if "Delivery_Status" in work.columns:
        status_norm = work["Delivery_Status"].where(work["Delivery_Status"].notna(), "").astype(str).str.strip().str.casefold()
        work = work.loc[~status_norm.isin(EXCLUDED_DELIVERY_STATUSES)].copy()

    if work.empty:
        return _empty_result()

    work["_area"] = _normalize_area(work[area_col])
    work["_date"] = _parse_date_series(work[date_col])
    work["_expected"] = pd.to_numeric(work[expected_col], errors="coerce").astype(float)
    work["_actual"] = pd.to_numeric(work[actual_col], errors="coerce").astype(float)

    # Reject missing, non-finite, zero, or negative quantities
    valid_mask = (
        (work["_area"] != "")
        & work["_date"].notna()
        & np.isfinite(work["_expected"])
        & (work["_expected"] > 0)
        & np.isfinite(work["_actual"])
        & (work["_actual"] > 0)
    )
    work = work.loc[valid_mask].copy()
    if work.empty:
        return _empty_result()

    raw_shortage = work["_expected"] - work["_actual"]
    is_short = raw_shortage > 0

    work["Shortage_Liters"] = np.where(is_short, raw_shortage, 0.0)
    work["Shortage_Percentage"] = np.where(
        is_short,
        (work["Shortage_Liters"] / work["_expected"]) * 100.0,
        0.0,
    )
    work["Volume_Status"] = np.where(
        is_short,
        STATUS_SHORT,
        np.where(work["_actual"] == work["_expected"], STATUS_EXACT, STATUS_OVER),
    )
    work["Is_Short_Volume"] = is_short
    work["Locality"] = work["_area"]
    work["Delivery_Date"] = work["_date"].dt.strftime("%Y-%m-%d")
    work["Expected_Liters"] = work["_expected"]
    work["Actual_Liters"] = work["_actual"]

    result = work[OUTPUT_COLUMNS].copy()
    return result.sort_values(
        ["Delivery_Date", "Shortage_Percentage", "Locality"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def get_short_deliveries(records_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Return only deliveries classified as SHORT DELIVERY."""
    evaluated = detect_short_volumes(records_df)
    if evaluated.empty:
        return evaluated
    short_df = evaluated.loc[evaluated["Is_Short_Volume"]].copy()
    return short_df.sort_values(
        ["Shortage_Liters", "Delivery_Date", "Locality"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def summarize_short_volumes(short_df: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Compute dashboard KPI summary metrics from a short-deliveries DataFrame."""
    if short_df is None or not isinstance(short_df, pd.DataFrame) or short_df.empty:
        return {
            "total_short_deliveries": 0,
            "total_shortage_liters": 0.0,
            "affected_areas": 0,
            "average_shortage_percentage": 0.0,
        }

    # Ensure summary only aggregates actual SHORT DELIVERY rows even if passed full evaluated df
    data = short_df.loc[short_df["Is_Short_Volume"]].copy() if "Is_Short_Volume" in short_df.columns else short_df.copy()
    if data.empty:
        return {
            "total_short_deliveries": 0,
            "total_shortage_liters": 0.0,
            "affected_areas": 0,
            "average_shortage_percentage": 0.0,
        }

    return {
        "total_short_deliveries": int(len(data)),
        "total_shortage_liters": float(data["Shortage_Liters"].sum()),
        "affected_areas": int(data["Locality"].nunique()),
        "average_shortage_percentage": float(data["Shortage_Percentage"].mean()),
    }

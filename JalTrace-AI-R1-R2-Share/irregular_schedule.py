"""Irregular water tanker delivery schedule detection for JalTrace AI (R2 - Requirement 3).

Detects schedule irregularities strictly from recorded deliveries using each area's
own available historical timing pattern (no fabricated history is added):

1. Unusual gap between consecutive deliveries (per area):
   Uses a robust median + IQR fence across consecutive delivery intervals (hours).
   A gap is flagged only when it deviates from the area's median gap by at least
   max(GAP_MIN_EXCESS_HOURS, GAP_IQR_MULTIPLIER * IQR) AND at least
   GAP_RELATIVE_TOLERANCE (25%) relative to the median gap.

2. Substantially earlier or later delivery than the area's normal pattern:
   Uses signed deviation = (Actual_Delivery_Time - Scheduled_DateTime) in minutes
   (falling back to Delay_Minutes when exact timestamps are unavailable).
   A delivery is flagged only when it deviates from the area's median deviation by
   more than max(TIMING_MIN_DEVIATION_MINUTES, TIMING_IQR_MULTIPLIER * IQR).

3. Insufficient history guard:
   Areas with fewer than MIN_DELIVERIES_FOR_BASELINE recorded deliveries are marked
   "Insufficient History" and are NOT flagged as irregular.

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd

# Canonical classification labels
STATUS_IRREGULAR = "IRREGULAR SCHEDULE"
STATUS_NORMAL = "Normal Schedule"
STATUS_INSUFFICIENT = "Insufficient History"

# Upstream statuses excluded because they represent non-completed deliveries
EXCLUDED_DELIVERY_STATUSES = {
    "missed delivery",
    "scheduled (not due)",
}

# Transparent detection thresholds (documented in UI and README/report)
MIN_DELIVERIES_FOR_BASELINE = 5
GAP_IQR_MULTIPLIER = 2.5
GAP_MIN_EXCESS_HOURS = 6.0
GAP_RELATIVE_TOLERANCE = 0.25
TIMING_IQR_MULTIPLIER = 1.5
TIMING_MIN_DEVIATION_MINUTES = 60.0

OUTPUT_COLUMNS = [
    "Locality",
    "Scheduled_DateTime",
    "Actual_Delivery_Time",
    "Deviation_Minutes",
    "Gap_Hours",
    "Baseline_Deviation_Minutes",
    "Baseline_Gap_Hours",
    "Schedule_Status",
    "Is_Irregular",
    "Detection_Reason",
]


def _empty_result() -> pd.DataFrame:
    """Return an empty DataFrame with the expected irregular-schedule schema."""
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _first_present_column(df: pd.DataFrame, candidates) -> Optional[str]:
    """Return the first column name from candidates present in df."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _to_naive_series(series: pd.Series) -> pd.Series:
    """Parse date/datetime values safely and strip timezone info if present."""
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _normalize_area(series: pd.Series):
    """Return trimmed area display names and case-insensitive matching keys."""
    display = series.where(series.notna(), "").astype(str).str.strip()
    invalid_tokens = {"", "nan", "none", "nat", "null"}
    keys = display.str.casefold()
    keys = keys.where(~keys.isin(invalid_tokens), "")
    display = display.where(keys != "", "")
    return display, keys


def _combine_date_and_time(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    """Combine date values and HH:MM[:SS] strings into naive Timestamps."""
    date_dt = _to_naive_series(date_series)
    date_str = date_dt.dt.strftime("%Y-%m-%d")
    time_str = time_series.where(time_series.notna(), "").astype(str).str.strip()
    combined = date_str.where(date_dt.notna(), "") + " " + time_str
    combined = combined.where(date_dt.notna() & (time_str != ""), pd.NA)
    return _to_naive_series(combined)


def _iqr(series: pd.Series) -> float:
    """Compute interquartile range (Q3 - Q1) safely; returns 0.0 if insufficient."""
    clean = series.dropna()
    if len(clean) < 2:
        return 0.0
    return float(clean.quantile(0.75) - clean.quantile(0.25))


def detect_irregular_schedules(
    records_df: Optional[pd.DataFrame],
    min_deliveries: int = MIN_DELIVERIES_FOR_BASELINE,
    gap_iqr_multiplier: float = GAP_IQR_MULTIPLIER,
    gap_min_excess_hours: float = GAP_MIN_EXCESS_HOURS,
    gap_relative_tolerance: float = GAP_RELATIVE_TOLERANCE,
    timing_iqr_multiplier: float = TIMING_IQR_MULTIPLIER,
    timing_min_deviation_minutes: float = TIMING_MIN_DEVIATION_MINUTES,
) -> pd.DataFrame:
    """Detect irregular delivery schedules per area using historical timing patterns.

    Handles missing, invalid, duplicate, and insufficient historical records safely.
    Excludes missed deliveries and upcoming not-yet-due slots so those remain
    handled exclusively by Missed Delivery Detection.
    """
    if records_df is None or not isinstance(records_df, pd.DataFrame) or records_df.empty:
        return _empty_result()

    area_col = _first_present_column(records_df, ["Locality", "Area"])
    if area_col is None:
        return _empty_result()

    work = records_df.copy()

    # Exclude unrecorded/missed and not-yet-due deliveries
    if "Is_Missed" in work.columns:
        is_missed_mask = work["Is_Missed"].fillna(False).astype(bool)
        work = work.loc[~is_missed_mask].copy()

    if "Delivery_Status" in work.columns:
        status_norm = (
            work["Delivery_Status"]
            .where(work["Delivery_Status"].notna(), "")
            .astype(str)
            .str.strip()
            .str.casefold()
        )
        work = work.loc[~status_norm.isin(EXCLUDED_DELIVERY_STATUSES)].copy()

    if work.empty:
        return _empty_result()

    # If a delivered volume column exists, keep only records with positive valid deliveries
    vol_col = _first_present_column(
        work, ["Delivered_Volume_Liters", "Delivered_Liters", "Actual_Liters"]
    )
    if vol_col is not None:
        delivered = pd.to_numeric(work[vol_col], errors="coerce")
        work = work.loc[delivered.notna() & (delivered > 0)].copy()
        if work.empty:
            return _empty_result()

    work["_area_display"], work["_area_key"] = _normalize_area(work[area_col])

    # Resolve Scheduled_DateTime (if present or derivable from date + time columns)
    if "Scheduled_DateTime" in work.columns:
        work["_scheduled_dt"] = _to_naive_series(work["Scheduled_DateTime"])
    else:
        sched_date_col = _first_present_column(work, ["Scheduled_Date", "Date"])
        sched_time_col = _first_present_column(work, ["Scheduled_Time"])
        if sched_date_col is not None and sched_time_col is not None:
            work["_scheduled_dt"] = _combine_date_and_time(work[sched_date_col], work[sched_time_col])
        elif sched_date_col is not None:
            work["_scheduled_dt"] = _to_naive_series(work[sched_date_col])
        else:
            work["_scheduled_dt"] = pd.NaT

    # Resolve Actual_Delivery_Time (required for chronological gap and timing checks)
    actual_col = _first_present_column(work, ["Actual_Delivery_Time", "Delivered_At"])
    if actual_col is not None:
        work["_actual_dt"] = _to_naive_series(work[actual_col])
    else:
        # Fallback to calendar Date only if no explicit actual delivery timestamp exists
        date_fallback_col = _first_present_column(work, ["Delivery_Date", "Date"])
        if date_fallback_col is not None:
            work["_actual_dt"] = _to_naive_series(work[date_fallback_col])
        else:
            return _empty_result()

    # Track whether both scheduled and actual timestamps carry real time-of-day precision
    # Signed deviation = (Actual - Scheduled) in minutes when both exist
    has_both_ts = work["_scheduled_dt"].notna() & work["_actual_dt"].notna()
    work["_deviation_min"] = np.where(
        has_both_ts,
        (work["_actual_dt"] - work["_scheduled_dt"]).dt.total_seconds() / 60.0,
        np.nan,
    )

    # Optional Delay_Minutes fallback when signed deviation cannot be computed from timestamps
    if "Delay_Minutes" in work.columns:
        delay_vals = pd.to_numeric(work["Delay_Minutes"], errors="coerce")
        work["_deviation_min"] = work["_deviation_min"].fillna(delay_vals)

    # Drop invalid records with missing area or unparseable actual delivery timestamp
    work = work.loc[(work["_area_key"] != "") & work["_actual_dt"].notna()].copy()
    if work.empty:
        return _empty_result()

    # Deduplicate duplicate delivery records so they cannot create artificial 0-hour gaps
    work = work.drop_duplicates(subset=["_area_key", "_actual_dt"], keep="first")
    # Also deduplicate identical scheduled slots if present
    has_sched = work["_scheduled_dt"].notna()
    if has_sched.any():
        slotted = work.loc[has_sched].drop_duplicates(subset=["_area_key", "_scheduled_dt"], keep="first")
        unslotted = work.loc[~has_sched]
        work = pd.concat([slotted, unslotted], ignore_index=True)

    output_rows = []
    min_req = max(2, int(min_deliveries))

    for _, group in work.groupby("_area_key", sort=True):
        grp = group.sort_values("_actual_dt").reset_index(drop=True)
        area_name = grp.at[0, "_area_display"]
        n_records = len(grp)

        # Compute consecutive delivery gaps in hours for this area
        gaps_hours = grp["_actual_dt"].diff().dt.total_seconds() / 3600.0
        valid_gaps = gaps_hours.dropna()
        valid_devs = grp["_deviation_min"].dropna()

        # Insufficient history guard: avoid flagging normal variations without enough evidence
        if n_records < min_req:
            for i, row in grp.iterrows():
                gap_val = float(gaps_hours.iat[i]) if pd.notna(gaps_hours.iat[i]) else np.nan
                dev_val = float(row["_deviation_min"]) if pd.notna(row["_deviation_min"]) else np.nan
                output_rows.append({
                    "Locality": area_name,
                    "Scheduled_DateTime": row["_scheduled_dt"],
                    "Actual_Delivery_Time": row["_actual_dt"],
                    "Deviation_Minutes": dev_val,
                    "Gap_Hours": gap_val,
                    "Baseline_Deviation_Minutes": np.nan,
                    "Baseline_Gap_Hours": np.nan,
                    "Schedule_Status": STATUS_INSUFFICIENT,
                    "Is_Irregular": False,
                    "Detection_Reason": (
                        f"Insufficient history ({n_records} recorded delivery/ies; "
                        f"minimum {min_req} required)"
                    ),
                })
            continue

        # Robust per-area gap baseline (median + IQR)
        has_gap_baseline = len(valid_gaps) >= (min_req - 1)
        if has_gap_baseline:
            median_gap = float(valid_gaps.median())
            iqr_gap = _iqr(valid_gaps)
            gap_margin = max(
                float(gap_min_excess_hours),
                float(gap_iqr_multiplier) * iqr_gap,
                abs(median_gap) * float(gap_relative_tolerance),
            )
            gap_upper = median_gap + gap_margin
            gap_lower = max(0.0, median_gap - gap_margin)
        else:
            median_gap = np.nan
            gap_upper = np.nan
            gap_lower = np.nan

        # Robust per-area timing deviation baseline (median + IQR)
        has_dev_baseline = len(valid_devs) >= min_req
        if has_dev_baseline:
            median_dev = float(valid_devs.median())
            iqr_dev = _iqr(valid_devs)
            dev_margin = max(
                float(timing_min_deviation_minutes),
                float(timing_iqr_multiplier) * iqr_dev,
            )
            dev_upper = median_dev + dev_margin
            dev_lower = median_dev - dev_margin
        else:
            median_dev = np.nan
            dev_upper = np.nan
            dev_lower = np.nan

        for i, row in grp.iterrows():
            gap_val = float(gaps_hours.iat[i]) if pd.notna(gaps_hours.iat[i]) else np.nan
            dev_val = float(row["_deviation_min"]) if pd.notna(row["_deviation_min"]) else np.nan
            reasons = []

            # Rule 1: Unusual gap between consecutive deliveries for this area
            if has_gap_baseline and np.isfinite(gap_val):
                if gap_val > gap_upper:
                    reasons.append(
                        f"Unusual long gap: {gap_val:.1f} h between deliveries "
                        f"(area median {median_gap:.1f} h, upper threshold {gap_upper:.1f} h)"
                    )
                elif gap_val < gap_lower:
                    reasons.append(
                        f"Unusual short gap: {gap_val:.1f} h between deliveries "
                        f"(area median {median_gap:.1f} h, lower threshold {gap_lower:.1f} h)"
                    )

            # Rule 2: Substantially earlier or later than the area's normal pattern
            if has_dev_baseline and np.isfinite(dev_val):
                if dev_val > dev_upper:
                    reasons.append(
                        f"Substantially late: {dev_val:+.0f} min vs schedule "
                        f"(area median {median_dev:+.0f} min, upper threshold {dev_upper:+.0f} min)"
                    )
                elif dev_val < dev_lower:
                    reasons.append(
                        f"Substantially early: {dev_val:+.0f} min vs schedule "
                        f"(area median {median_dev:+.0f} min, lower threshold {dev_lower:+.0f} min)"
                    )

            is_irregular = len(reasons) > 0
            output_rows.append({
                "Locality": area_name,
                "Scheduled_DateTime": row["_scheduled_dt"],
                "Actual_Delivery_Time": row["_actual_dt"],
                "Deviation_Minutes": dev_val,
                "Gap_Hours": gap_val,
                "Baseline_Deviation_Minutes": median_dev if has_dev_baseline else np.nan,
                "Baseline_Gap_Hours": median_gap if has_gap_baseline else np.nan,
                "Schedule_Status": STATUS_IRREGULAR if is_irregular else STATUS_NORMAL,
                "Is_Irregular": is_irregular,
                "Detection_Reason": "; ".join(reasons) if is_irregular else "Within normal area pattern",
            })

    result = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)
    return result.sort_values(
        ["Is_Irregular", "Actual_Delivery_Time", "Locality"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def get_irregular_schedules(
    records_df: Optional[pd.DataFrame],
    **kwargs,
) -> pd.DataFrame:
    """Return only records classified as IRREGULAR SCHEDULE."""
    evaluated = detect_irregular_schedules(records_df, **kwargs)
    if evaluated.empty:
        return evaluated
    irregular = evaluated.loc[evaluated["Is_Irregular"]].copy()
    return irregular.sort_values(
        ["Actual_Delivery_Time", "Locality"],
        ascending=[False, True],
    ).reset_index(drop=True)


def summarize_irregular_schedules(irregular_df: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
    """Compute KPI summary metrics for irregular schedule events."""
    if irregular_df is None or not isinstance(irregular_df, pd.DataFrame) or irregular_df.empty:
        return {
            "total_irregular_events": 0,
            "affected_areas": 0,
            "average_deviation_minutes": None,
            "average_gap_hours": None,
        }

    data = (
        irregular_df.loc[irregular_df["Is_Irregular"]].copy()
        if "Is_Irregular" in irregular_df.columns
        else irregular_df.copy()
    )
    if data.empty:
        return {
            "total_irregular_events": 0,
            "affected_areas": 0,
            "average_deviation_minutes": None,
            "average_gap_hours": None,
        }

    avg_dev = None
    if "Deviation_Minutes" in data.columns:
        valid_devs = pd.to_numeric(data["Deviation_Minutes"], errors="coerce").dropna()
        if not valid_devs.empty:
            avg_dev = float(valid_devs.mean())

    avg_gap = None
    if "Gap_Hours" in data.columns:
        valid_gaps = pd.to_numeric(data["Gap_Hours"], errors="coerce").dropna()
        if not valid_gaps.empty:
            avg_gap = float(valid_gaps.mean())

    return {
        "total_irregular_events": int(len(data)),
        "affected_areas": int(data["Locality"].nunique()),
        "average_deviation_minutes": avg_dev,
        "average_gap_hours": avg_gap,
    }

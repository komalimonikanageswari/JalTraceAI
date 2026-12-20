"""Missed water tanker delivery detection for JalTrace AI (R2 - Requirement 1).

This module compares scheduled water tanker deliveries against actual delivery
records and flags deliveries that have not been recorded after their expected
scheduled date and time. It has no Streamlit dependency so it can be imported
and unit-tested directly.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

# Canonical delivery status labels used across the dashboard and tests
STATUS_MISSED = "MISSED DELIVERY"
STATUS_PENDING = "Scheduled (Not Due)"
STATUS_COMPLETED = "Completed"
STATUS_COMPLETED_LATE = "Completed (Late)"

# Default scheduled delivery time slots (24-hour HH:MM) for the existing
# JalTrace AI localities so each area follows its own synthetic schedule.
DEFAULT_DELIVERY_TIMES: Dict[str, str] = {
    "Green Park": "06:00",
    "Lake View": "07:00",
    "Hill Top": "07:30",
    "Old Town": "08:30",
    "East Colony": "09:30",
    "West Colony": "10:30",
    "River Side": "11:30",
    "Sunrise Nagar": "13:00",
    "Market Area": "15:00",
    "Central Ward": "17:00",
}

DEFAULT_FALLBACK_TIME = "08:00"

# Output schema returned by evaluate_delivery_schedule / get_missed_deliveries
OUTPUT_COLUMNS = [
    "Locality",
    "Scheduled_Date",
    "Scheduled_Time",
    "Scheduled_DateTime",
    "Expected_Volume_Liters",
    "Delivered_Volume_Liters",
    "Actual_Delivery_Time",
    "Delay_Minutes",
    "Delivery_Status",
    "Shortage_Liters",
    "Is_Missed",
]


def _empty_result() -> pd.DataFrame:
    """Return an empty result DataFrame with the expected column schema."""
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _to_naive_timestamp(value) -> pd.Timestamp:
    """Parse a timestamp value and strip timezone info for safe comparison."""
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    if getattr(ts, "tzinfo", None) is not None:
        return ts.tz_localize(None)
    return ts


def _to_naive_series(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to timezone-naive datetime64 values safely."""
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _normalize_area_series(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Return trimmed display names and case-insensitive matching keys."""
    display = series.where(series.notna(), "").astype(str).str.strip()
    # Treat literal placeholder strings from CSV parsing as missing
    invalid_tokens = {"", "nan", "none", "nat", "null"}
    keys = display.str.casefold()
    keys = keys.where(~keys.isin(invalid_tokens), "")
    display = display.where(keys != "", "")
    return display, keys


def _combine_date_and_time(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    """Combine date values and HH:MM[:SS] time values into naive Timestamps."""
    date_dt = _to_naive_series(date_series)
    date_str = date_dt.dt.strftime("%Y-%m-%d")
    time_str = time_series.where(time_series.notna(), "").astype(str).str.strip()
    combined_str = date_str.where(date_dt.notna(), "") + " " + time_str
    combined_str = combined_str.where((date_dt.notna()) & (time_str != ""), pd.NA)
    return _to_naive_series(combined_str)


def _first_present_column(df: pd.DataFrame, candidates) -> Optional[str]:
    """Return the first column name from candidates present in df."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _clean_scheduled_df(scheduled_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Validate, normalize, and deduplicate scheduled delivery records."""
    if scheduled_df is None or not isinstance(scheduled_df, pd.DataFrame) or scheduled_df.empty:
        return pd.DataFrame()

    area_col = _first_present_column(scheduled_df, ["Locality", "Area"])
    vol_col = _first_present_column(
        scheduled_df,
        ["Planned_Liters", "Expected_Volume_Liters", "Scheduled_Volume_Liters"],
    )
    if area_col is None or vol_col is None:
        return pd.DataFrame()

    work = scheduled_df.copy()
    work["_area_display"], work["_area_key"] = _normalize_area_series(work[area_col])

    # Resolve Scheduled_DateTime from a full datetime column or Date + Time columns
    if "Scheduled_DateTime" in work.columns:
        work["_scheduled_dt"] = _to_naive_series(work["Scheduled_DateTime"])
    else:
        date_col = _first_present_column(work, ["Scheduled_Date", "Date"])
        time_col = _first_present_column(work, ["Scheduled_Time", "Time"])
        if date_col is None or time_col is None:
            return pd.DataFrame()
        work["_scheduled_dt"] = _combine_date_and_time(work[date_col], work[time_col])

    work["_expected_vol"] = pd.to_numeric(work[vol_col], errors="coerce")

    # Drop invalid records: missing area, unparseable schedule datetime, or non-positive volume
    valid_mask = (
        (work["_area_key"] != "")
        & work["_scheduled_dt"].notna()
        & work["_expected_vol"].notna()
        & (work["_expected_vol"] > 0)
    )
    work = work.loc[valid_mask].copy()
    if work.empty:
        return pd.DataFrame()

    work["_scheduled_date"] = work["_scheduled_dt"].dt.normalize()

    # Prevent duplicate missed-delivery alerts when the same area and slot appear twice
    work = work.drop_duplicates(subset=["_area_key", "_scheduled_dt"], keep="first")
    return work.reset_index(drop=True)


def _clean_actual_df(actual_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Validate and normalize actual delivery records (ignoring missing/zero deliveries)."""
    if actual_df is None or not isinstance(actual_df, pd.DataFrame) or actual_df.empty:
        return pd.DataFrame()

    area_col = _first_present_column(actual_df, ["Locality", "Area"])
    vol_col = _first_present_column(actual_df, ["Delivered_Liters", "Delivered_Volume_Liters"])
    if area_col is None or vol_col is None:
        return pd.DataFrame()

    work = actual_df.copy()
    work["_area_display"], work["_area_key"] = _normalize_area_series(work[area_col])
    work["_delivered_vol"] = pd.to_numeric(work[vol_col], errors="coerce")

    # Optional scheduled timestamp lets late cross-midnight deliveries match their exact slot
    if "Scheduled_DateTime" in work.columns:
        work["_scheduled_dt"] = _to_naive_series(work["Scheduled_DateTime"])
    else:
        sched_date_col = _first_present_column(work, ["Scheduled_Date", "Date"])
        sched_time_col = _first_present_column(work, ["Scheduled_Time"])
        if sched_date_col is not None and sched_time_col is not None:
            work["_scheduled_dt"] = _combine_date_and_time(work[sched_date_col], work[sched_time_col])
        else:
            work["_scheduled_dt"] = pd.NaT

    # Optional actual delivery timestamp
    actual_dt_col = _first_present_column(work, ["Actual_Delivery_Time", "Delivered_At"])
    if actual_dt_col is not None:
        work["_actual_dt"] = _to_naive_series(work[actual_dt_col])
    else:
        work["_actual_dt"] = pd.NaT

    # Fallback date used when an actual record only specifies a calendar date
    date_col = _first_present_column(work, ["Scheduled_Date", "Date", "Delivery_Date"])
    if date_col is not None:
        fallback_date = _to_naive_series(work[date_col]).dt.normalize()
    else:
        fallback_date = pd.Series(pd.NaT, index=work.index)

    work["_match_date"] = (
        work["_scheduled_dt"].dt.normalize()
        .fillna(fallback_date)
        .fillna(work["_actual_dt"].dt.normalize())
    )

    # Optional delay column (used when exact Actual_Delivery_Time is unavailable)
    if "Delay_Minutes" in work.columns:
        work["_delay_min"] = pd.to_numeric(work["Delay_Minutes"], errors="coerce")
    else:
        work["_delay_min"] = np.nan

    # A valid completed delivery must have an area, a date/timestamp, and delivered volume > 0
    valid_mask = (
        (work["_area_key"] != "")
        & work["_match_date"].notna()
        & work["_delivered_vol"].notna()
        & (work["_delivered_vol"] > 0)
    )
    work = work.loc[valid_mask].copy()
    if work.empty:
        return pd.DataFrame()

    # Deduplicate exact duplicate actual records targeting the same scheduled slot
    has_slot = work["_scheduled_dt"].notna()
    if has_slot.any():
        slotted = work.loc[has_slot].drop_duplicates(
            subset=["_area_key", "_scheduled_dt"], keep="first"
        )
        unslotted = work.loc[~has_slot]
        work = pd.concat([slotted, unslotted], ignore_index=True)

    return work.reset_index(drop=True)


def evaluate_delivery_schedule(
    scheduled_df: Optional[pd.DataFrame],
    actual_df: Optional[pd.DataFrame],
    current_time=None,
) -> pd.DataFrame:
    """Compare scheduled deliveries against actual deliveries and classify each slot.

    Classification rules:
    - Matching valid actual record found (Delivered_Liters > 0):
        - "Completed (Late)" if Actual_Delivery_Time > Scheduled_DateTime or Delay_Minutes > 0
        - "Completed" otherwise
      (Neither is classified as missed.)
    - No matching actual record found:
        - "MISSED DELIVERY" if current_time > Scheduled_DateTime
        - "Scheduled (Not Due)" if current_time <= Scheduled_DateTime
    """
    sched = _clean_scheduled_df(scheduled_df)
    if sched.empty:
        return _empty_result()

    actual = _clean_actual_df(actual_df)
    ref_time = _to_naive_timestamp(current_time) if current_time is not None else _to_naive_timestamp(pd.Timestamp.now())
    if pd.isna(ref_time):
        ref_time = _to_naive_timestamp(pd.Timestamp.now())

    # Track which actual delivery rows have already been matched (1-to-1 slot matching)
    used_actual_indices = set()
    matched_actual_for_sched: Dict[int, int] = {}

    if not actual.empty:
        # Pass 1: exact match on (normalized area, scheduled date & time)
        exact_index: Dict[Tuple[str, pd.Timestamp], int] = {}
        for a_idx, a_row in actual.iterrows():
            if pd.notna(a_row["_scheduled_dt"]):
                key = (a_row["_area_key"], a_row["_scheduled_dt"])
                exact_index.setdefault(key, a_idx)

        for s_idx, s_row in sched.iterrows():
            key = (s_row["_area_key"], s_row["_scheduled_dt"])
            if key in exact_index:
                a_idx = exact_index[key]
                if a_idx not in used_actual_indices:
                    matched_actual_for_sched[s_idx] = a_idx
                    used_actual_indices.add(a_idx)

        # Pass 2: match remaining scheduled slots to unslotted actual records on the same date
        # Group remaining unslotted actual records by (area_key, match_date)
        date_actual_map: Dict[Tuple[str, pd.Timestamp], list] = {}
        for a_idx, a_row in actual.iterrows():
            if a_idx in used_actual_indices or pd.notna(a_row["_scheduled_dt"]):
                continue
            key = (a_row["_area_key"], a_row["_match_date"])
            date_actual_map.setdefault(key, []).append(a_idx)

        # Process unmatched scheduled rows in chronological order
        unmatched_sched_indices = [
            idx for idx in sched.sort_values("_scheduled_dt").index
            if idx not in matched_actual_for_sched
        ]

        # First match actual records that include an actual timestamp to the closest slot
        for a_idx, a_row in actual.iterrows():
            if a_idx in used_actual_indices or pd.notna(a_row["_scheduled_dt"]) or pd.isna(a_row["_actual_dt"]):
                continue
            candidates = [
                s_idx for s_idx in unmatched_sched_indices
                if s_idx not in matched_actual_for_sched
                and sched.at[s_idx, "_area_key"] == a_row["_area_key"]
                and sched.at[s_idx, "_scheduled_date"] == a_row["_match_date"]
            ]
            if not candidates:
                continue
            best_s_idx = min(
                candidates,
                key=lambda s_idx: (
                    abs((a_row["_actual_dt"] - sched.at[s_idx, "_scheduled_dt"]).total_seconds()),
                    sched.at[s_idx, "_scheduled_dt"],
                ),
            )
            matched_actual_for_sched[best_s_idx] = a_idx
            used_actual_indices.add(a_idx)

        # Finally match date-only actual records (no time info) to the earliest unmatched slot
        for s_idx in unmatched_sched_indices:
            if s_idx in matched_actual_for_sched:
                continue
            key = (sched.at[s_idx, "_area_key"], sched.at[s_idx, "_scheduled_date"])
            pool = [a_idx for a_idx in date_actual_map.get(key, []) if a_idx not in used_actual_indices]
            if pool:
                a_idx = pool[0]
                matched_actual_for_sched[s_idx] = a_idx
                used_actual_indices.add(a_idx)

    # Build normalized output rows
    records = []
    for s_idx, s_row in sched.iterrows():
        scheduled_dt = s_row["_scheduled_dt"]
        expected_vol = float(s_row["_expected_vol"])

        if s_idx in matched_actual_for_sched:
            a_row = actual.loc[matched_actual_for_sched[s_idx]]
            delivered_vol = float(a_row["_delivered_vol"])
            actual_dt = a_row["_actual_dt"]
            delay_val = a_row["_delay_min"]

            if pd.notna(actual_dt):
                computed_delay = max(0.0, (actual_dt - scheduled_dt).total_seconds() / 60.0)
                delay_minutes = float(delay_val) if pd.notna(delay_val) else computed_delay
                is_late = actual_dt > scheduled_dt
            else:
                delay_minutes = float(delay_val) if pd.notna(delay_val) and delay_val > 0 else 0.0
                is_late = delay_minutes > 0

            status = STATUS_COMPLETED_LATE if is_late else STATUS_COMPLETED
            shortage = max(0.0, expected_vol - delivered_vol)
            is_missed = False
        else:
            delivered_vol = 0.0
            actual_dt = pd.NaT
            delay_minutes = 0.0
            # Strict check: classify as missed ONLY after the expected delivery time has passed
            if ref_time > scheduled_dt:
                status = STATUS_MISSED
                shortage = expected_vol
                is_missed = True
            else:
                status = STATUS_PENDING
                shortage = 0.0
                is_missed = False

        records.append({
            "_area_key": s_row["_area_key"],
            "Locality": s_row["_area_display"],
            "Scheduled_Date": scheduled_dt.strftime("%Y-%m-%d"),
            "Scheduled_Time": scheduled_dt.strftime("%H:%M"),
            "Scheduled_DateTime": scheduled_dt,
            "Expected_Volume_Liters": expected_vol,
            "Delivered_Volume_Liters": delivered_vol,
            "Actual_Delivery_Time": actual_dt,
            "Delay_Minutes": delay_minutes,
            "Delivery_Status": status,
            "Shortage_Liters": shortage,
            "Is_Missed": is_missed,
        })

    result = pd.DataFrame(records)
    # Final safety deduplication guarantee on normalized (area, scheduled date & time)
    result = result.drop_duplicates(subset=["_area_key", "Scheduled_DateTime"], keep="first")
    result = result.drop(columns=["_area_key"])
    return result.sort_values(["Scheduled_DateTime", "Locality"], ascending=[False, True]).reset_index(drop=True)


def get_missed_deliveries(
    scheduled_df: Optional[pd.DataFrame],
    actual_df: Optional[pd.DataFrame],
    current_time=None,
) -> pd.DataFrame:
    """Return deduplicated records classified strictly as MISSED DELIVERY."""
    evaluated = evaluate_delivery_schedule(scheduled_df, actual_df, current_time=current_time)
    if evaluated.empty:
        return evaluated
    missed = evaluated.loc[evaluated["Is_Missed"]].copy()
    return missed.sort_values(["Scheduled_DateTime", "Locality"], ascending=[False, True]).reset_index(drop=True)


def build_schedule_and_actual_from_df(
    df: Optional[pd.DataFrame],
    default_times: Optional[Dict[str, str]] = None,
    use_synthetic_demo: bool = True,
    reference_time=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Derive scheduled and actual delivery tables from JalTrace's existing dataset.

    When `use_synthetic_demo=True`, this helper preserves the existing 30-day
    water supply data while synthetically:
    1. Assigning each locality a distinct scheduled time slot.
    2. Withholding a small deterministic set of recent past deliveries from the
       actual delivery log so missed deliveries are clearly demonstrated.
    3. Adding next-day scheduled deliveries with no actual record so upcoming
       (not-yet-due) deliveries are visibly kept out of missed-delivery alerts.

    When `use_synthetic_demo=False` (e.g., uploaded CSV), no synthetic missed or
    future deliveries are injected.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    times_map = default_times if default_times is not None else DEFAULT_DELIVERY_TIMES
    work = df.copy()
    work["Date"] = _to_naive_series(work["Date"])
    work = work.dropna(subset=["Date", "Locality"]).copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Reuse uploaded Scheduled_Time if supplied; otherwise map from locality defaults
    if "Scheduled_Time" in work.columns:
        fallback_times = work["Locality"].astype(str).str.strip().map(times_map).fillna(DEFAULT_FALLBACK_TIME)
        provided_times = work["Scheduled_Time"].where(work["Scheduled_Time"].notna(), "").astype(str).str.strip()
        work["Scheduled_Time"] = provided_times.where(provided_times != "", fallback_times)
    else:
        work["Scheduled_Time"] = (
            work["Locality"].astype(str).str.strip().map(times_map).fillna(DEFAULT_FALLBACK_TIME)
        )

    work["Scheduled_DateTime"] = _combine_date_and_time(work["Date"], work["Scheduled_Time"])
    work = work.dropna(subset=["Scheduled_DateTime"]).copy()

    # Build scheduled table from existing records
    scheduled_df = work[["Locality", "Date", "Scheduled_Time", "Scheduled_DateTime", "Planned_Liters"]].copy()
    scheduled_df = scheduled_df.rename(columns={"Date": "Scheduled_Date"})

    # Build actual table from records with positive delivered volume
    actual_df = work.copy()
    actual_df["Delivered_Liters"] = pd.to_numeric(actual_df["Delivered_Liters"], errors="coerce")
    actual_df["Delay_Minutes"] = pd.to_numeric(actual_df.get("Delay_Minutes", 0), errors="coerce").fillna(0)

    if "Actual_Delivery_Time" in actual_df.columns:
        actual_df["Actual_Delivery_Time"] = _to_naive_series(actual_df["Actual_Delivery_Time"])
    else:
        actual_df["Actual_Delivery_Time"] = actual_df["Scheduled_DateTime"] + pd.to_timedelta(
            actual_df["Delay_Minutes"].clip(lower=0), unit="m"
        )

    actual_df = actual_df.loc[actual_df["Delivered_Liters"].notna() & (actual_df["Delivered_Liters"] > 0)].copy()

    if use_synthetic_demo:
        ref_time = _to_naive_timestamp(reference_time) if reference_time is not None else _to_naive_timestamp(pd.Timestamp.now())
        if pd.isna(ref_time):
            ref_time = _to_naive_timestamp(pd.Timestamp.now())

        # Deterministic synthetic missed-delivery scenarios (days ago relative to today)
        # Only omit records strictly in the past so demo missed deliveries are genuinely past due.
        today = ref_time.normalize()
        synthetic_missed_targets = {
            ("Hill Top", today - pd.Timedelta(days=1)),
            ("Old Town", today - pd.Timedelta(days=1)),
            ("East Colony", today - pd.Timedelta(days=2)),
            ("Hill Top", today - pd.Timedelta(days=3)),
            ("West Colony", today - pd.Timedelta(days=4)),
            ("River Side", today - pd.Timedelta(days=5)),
            ("Old Town", today - pd.Timedelta(days=6)),
        }
        actual_dates = actual_df["Scheduled_DateTime"].dt.normalize()
        omit_mask = [
            (str(loc).strip(), dt) in synthetic_missed_targets and row_dt < ref_time
            for loc, dt, row_dt in zip(actual_df["Locality"], actual_dates, actual_df["Scheduled_DateTime"])
        ]
        if any(omit_mask):
            actual_df = actual_df.loc[~pd.Series(omit_mask, index=actual_df.index)].copy()

        # Keep future/not-yet-due synthetic slots unrecorded so they appear as Scheduled (Not Due)
        actual_df = actual_df.loc[actual_df["Scheduled_DateTime"] < ref_time].copy()

        # Add tomorrow's upcoming schedule (not yet due, no actual record yet)
        next_day = today + pd.Timedelta(days=1)
        localities = sorted(work["Locality"].astype(str).str.strip().unique())
        avg_planned = work.groupby(work["Locality"].astype(str).str.strip())["Planned_Liters"].mean().round(0)
        upcoming_rows = []
        for loc in localities:
            slot_time = times_map.get(loc, DEFAULT_FALLBACK_TIME)
            upcoming_dt = _to_naive_timestamp(f"{next_day.strftime('%Y-%m-%d')} {slot_time}")
            if pd.notna(upcoming_dt):
                upcoming_rows.append({
                    "Locality": loc,
                    "Scheduled_Date": next_day,
                    "Scheduled_Time": slot_time,
                    "Scheduled_DateTime": upcoming_dt,
                    "Planned_Liters": float(avg_planned.get(loc, 10000)),
                })
        if upcoming_rows:
            scheduled_df = pd.concat([scheduled_df, pd.DataFrame(upcoming_rows)], ignore_index=True)

    actual_cols = [
        "Locality",
        "Date",
        "Scheduled_Time",
        "Scheduled_DateTime",
        "Actual_Delivery_Time",
        "Delivered_Liters",
        "Delay_Minutes",
    ]
    return scheduled_df.reset_index(drop=True), actual_df[actual_cols].reset_index(drop=True)

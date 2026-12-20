"""Synthetic anomaly evaluation harness for JalTrace AI (R2 - Requirement 4).

Builds a deterministic synthetic water delivery dataset with exactly 20 injected
anomalies (missed deliveries, short-volume deliveries, and irregular delivery
schedules) and evaluates the existing three detectors WITHOUT passing ground-truth
labels to any detector.

Official R2 threshold:
- Precision >= 80%
- Recall    >= 80%

Formulas:
- Precision = TP / (TP + FP)   (0.0 when denominator is 0)
- Recall    = TP / (TP + FN)   (0.0 when denominator is 0)

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from missed_delivery import DEFAULT_DELIVERY_TIMES, evaluate_delivery_schedule
from short_volume import detect_short_volumes
from irregular_schedule import detect_irregular_schedules

# Official evaluation constants
TOTAL_INJECTED_ANOMALIES = 20
PRECISION_THRESHOLD_PCT = 80.0
RECALL_THRESHOLD_PCT = 80.0

# Ground-truth category labels
GT_NORMAL = "Normal"
GT_MISSED = "Missed Delivery"
GT_SHORT = "Short-Volume Delivery"
GT_IRREGULAR = "Irregular Schedule"

# Confusion-matrix outcome labels
OUTCOME_TP = "True Positive (TP)"
OUTCOME_FP = "False Positive (FP)"
OUTCOME_FN = "False Negative (FN)"
OUTCOME_TN = "True Negative (TN)"


def compute_classification_metrics(tp: int, fp: int, fn: int) -> Dict[str, object]:
    """Compute precision, recall, and threshold pass/fail safely from TP/FP/FN."""
    tp = int(tp)
    fp = int(fp)
    fn = int(fn)

    prec_denom = tp + fp
    rec_denom = tp + fn

    precision = (tp / prec_denom) if prec_denom > 0 else 0.0
    recall = (tp / rec_denom) if rec_denom > 0 else 0.0

    precision_pct = precision * 100.0
    recall_pct = recall * 100.0

    passes_precision = precision_pct >= PRECISION_THRESHOLD_PCT
    passes_recall = recall_pct >= RECALL_THRESHOLD_PCT

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "precision_pct": precision_pct,
        "recall_pct": recall_pct,
        "total_injected": tp + fn,
        "total_detected": tp + fp,
        "passes_precision": passes_precision,
        "passes_recall": passes_recall,
        "passes_both": passes_precision and passes_recall,
    }


def generate_synthetic_evaluation_dataset(
    seed: int = 42,
    reference_time: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a reproducible 200-record dataset with exactly 20 injected anomalies.

    Returns (scheduled_df, actual_df, ground_truth_df):
    - scheduled_df & actual_df contain NO ground-truth columns (strict separation).
    - ground_truth_df holds the true label and injection note for evaluation only.

    Injected anomaly mix (20 distinct non-overlapping slots):
    - 4 Missed Deliveries     (actual record omitted past scheduled time)
    - 8 Short-Volume          (recorded at 45%–78% of planned volume)
    - 8 Irregular Schedule    (5 substantially late +115..+210 min,
                               3 substantially early -95..-130 min)
    """
    rng = np.random.default_rng(seed)

    # Fixed past evaluation reference if none supplied (keeps runs fully deterministic)
    ref_time = (
        pd.Timestamp(reference_time)
        if reference_time is not None
        else pd.Timestamp("2026-12-18 23:00")
    )
    if getattr(ref_time, "tzinfo", None) is not None:
        ref_time = ref_time.tz_localize(None)

    end_day = ref_time.normalize()
    localities = list(DEFAULT_DELIVERY_TIMES.keys())  # 10 existing JalTrace localities
    num_days = 20
    dates = pd.date_range(end=end_day, periods=num_days)

    # Explicit, non-overlapping anomaly injection map: (locality, day_index) -> (type, note)
    # day_index runs from 0 (oldest) to 19 (most recent).
    injection_map: Dict[Tuple[str, int], Tuple[str, str]] = {
        # 4 Missed Deliveries (interior days — not hidden on the boundary day)
        ("Hill Top", 6): (GT_MISSED, "Tanker delivery unrecorded after scheduled time"),
        ("Old Town", 10): (GT_MISSED, "Tanker delivery unrecorded after scheduled time"),
        ("East Colony", 13): (GT_MISSED, "Tanker delivery unrecorded after scheduled time"),
        ("West Colony", 16): (GT_MISSED, "Tanker delivery unrecorded after scheduled time"),
        # 8 Short-Volume Deliveries (normal timing, reduced delivered volume)
        ("Green Park", 4): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Lake View", 7): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Hill Top", 11): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Old Town", 14): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("River Side", 8): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Sunrise Nagar", 12): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Market Area", 15): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        ("Central Ward", 17): (GT_SHORT, "Delivered volume reduced below expected quantity"),
        # 8 Irregular Schedule Deliveries (full volume, substantially late or early)
        ("Green Park", 12): (GT_IRREGULAR, "Substantially late arrival (+155 min vs schedule)"),
        ("Lake View", 15): (GT_IRREGULAR, "Substantially late arrival (+180 min vs schedule)"),
        ("East Colony", 5): (GT_IRREGULAR, "Substantially late arrival (+205 min vs schedule)"),
        ("West Colony", 9): (GT_IRREGULAR, "Substantially late arrival (+130 min vs schedule)"),
        ("River Side", 16): (GT_IRREGULAR, "Substantially late arrival (+165 min vs schedule)"),
        ("Sunrise Nagar", 6): (GT_IRREGULAR, "Substantially early arrival (-110 min vs schedule)"),
        ("Market Area", 11): (GT_IRREGULAR, "Substantially early arrival (-125 min vs schedule)"),
        ("Central Ward", 10): (GT_IRREGULAR, "Substantially early arrival (-100 min vs schedule)"),
    }

    # Fixed explicit timing shifts (minutes) for the 8 irregular schedule injections
    irregular_shifts_min: Dict[Tuple[str, int], int] = {
        ("Green Park", 12): 155,
        ("Lake View", 15): 180,
        ("East Colony", 5): 205,
        ("West Colony", 9): 130,
        ("River Side", 16): 165,
        ("Sunrise Nagar", 6): -110,
        ("Market Area", 11): -125,
        ("Central Ward", 10): -100,
    }

    scheduled_rows = []
    actual_rows = []
    gt_rows = []

    for day_idx, date in enumerate(dates):
        date_str = date.strftime("%Y-%m-%d")
        for locality in localities:
            slot_time = DEFAULT_DELIVERY_TIMES[locality]
            sched_dt = pd.Timestamp(f"{date_str} {slot_time}")
            planned = int(rng.integers(8500, 14501))

            key = (locality, day_idx)
            gt_type, note = injection_map.get(key, (GT_NORMAL, "Normal scheduled delivery"))
            is_anomaly = gt_type != GT_NORMAL

            scheduled_rows.append({
                "Locality": locality,
                "Scheduled_Date": date,
                "Scheduled_Time": slot_time,
                "Scheduled_DateTime": sched_dt,
                "Planned_Liters": planned,
            })

            gt_rows.append({
                "Locality": locality,
                "Scheduled_Date": date_str,
                "Scheduled_Time": slot_time,
                "Scheduled_DateTime": sched_dt,
                "Expected_Liters": float(planned),
                "Ground_Truth_Anomaly": is_anomaly,
                "Ground_Truth_Type": gt_type,
                "Injection_Note": note,
            })

            if gt_type == GT_MISSED:
                # Omit actual delivery record to simulate a genuinely missed tanker delivery
                continue

            if gt_type == GT_SHORT:
                # Normal timing jitter, materially short delivered volume (45%–78%)
                jitter_min = int(rng.integers(-8, 21))
                actual_dt = sched_dt + pd.Timedelta(minutes=jitter_min)
                delivered = int(round(planned * float(rng.uniform(0.45, 0.78))))
                delay_min = max(0, jitter_min)
            elif gt_type == GT_IRREGULAR:
                # Full volume delivered, substantially early or late vs normal pattern
                shift_min = irregular_shifts_min[key]
                actual_dt = sched_dt + pd.Timedelta(minutes=shift_min)
                delivered = int(round(planned * float(rng.uniform(1.00, 1.04))))
                delay_min = max(0, shift_min)
            else:
                # Normal baseline delivery: full/slight-overfill volume & modest timing jitter
                jitter_min = int(rng.integers(-10, 21))
                actual_dt = sched_dt + pd.Timedelta(minutes=jitter_min)
                delivered = int(round(planned * float(rng.uniform(1.00, 1.04))))
                delay_min = max(0, jitter_min)

            actual_rows.append({
                "Locality": locality,
                "Date": date,
                "Scheduled_Time": slot_time,
                "Scheduled_DateTime": sched_dt,
                "Actual_Delivery_Time": actual_dt,
                "Delivered_Liters": delivered,
                "Delay_Minutes": delay_min,
            })

    scheduled_df = pd.DataFrame(scheduled_rows)
    actual_df = pd.DataFrame(actual_rows)
    ground_truth_df = pd.DataFrame(gt_rows)
    return scheduled_df, actual_df, ground_truth_df


def evaluate_anomaly_detection(
    scheduled_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    current_time: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, Dict[str, object], pd.DataFrame]:
    """Run the existing three detectors and score them against ground-truth labels.

    Ground-truth labels are NEVER passed to any detector; they are joined only
    after all three detectors have produced their predictions.
    """
    ref_time = (
        pd.Timestamp(current_time)
        if current_time is not None
        else pd.Timestamp("2026-12-18 23:00")
    )

    # 1. Run existing detectors strictly on (scheduled_df, actual_df)
    schedule_eval = evaluate_delivery_schedule(scheduled_df, actual_df, current_time=ref_time)
    short_eval = detect_short_volumes(schedule_eval)
    irregular_eval = detect_irregular_schedules(schedule_eval)

    # 2. Build prediction lookup tables keyed by normalized slot identity
    gt = ground_truth_df.copy()
    gt["Scheduled_DateTime"] = pd.to_datetime(gt["Scheduled_DateTime"], errors="coerce")
    gt["Scheduled_Date"] = gt["Scheduled_DateTime"].dt.strftime("%Y-%m-%d")
    gt = gt.drop_duplicates(subset=["Locality", "Scheduled_DateTime"], keep="first").reset_index(drop=True)

    # Missed delivery predictions keyed on (Locality, Scheduled_DateTime)
    missed_keys = set()
    if not schedule_eval.empty:
        missed_rows = schedule_eval.loc[schedule_eval["Is_Missed"]]
        missed_keys = set(zip(missed_rows["Locality"], missed_rows["Scheduled_DateTime"]))

    # Short-volume predictions keyed on (Locality, Delivery_Date)
    short_keys = set()
    if not short_eval.empty:
        short_rows = short_eval.loc[short_eval["Is_Short_Volume"]]
        short_keys = set(zip(short_rows["Locality"], short_rows["Delivery_Date"]))

    # Irregular schedule predictions keyed on (Locality, Scheduled_DateTime)
    irregular_keys = set()
    irregular_reasons: Dict[Tuple[str, pd.Timestamp], str] = {}
    if not irregular_eval.empty:
        irreg_rows = irregular_eval.loc[irregular_eval["Is_Irregular"]]
        for _, r in irreg_rows.iterrows():
            key = (r["Locality"], r["Scheduled_DateTime"])
            irregular_keys.add(key)
            irregular_reasons[key] = str(r["Detection_Reason"])

    # Attach delivered volume / actual timestamp for transparent reporting
    sched_lookup = {}
    if not schedule_eval.empty:
        for _, r in schedule_eval.iterrows():
            sched_lookup[(r["Locality"], r["Scheduled_DateTime"])] = (
                float(r["Delivered_Volume_Liters"]),
                r["Actual_Delivery_Time"],
                float(r["Delay_Minutes"]),
            )

    # 3. Compare predictions vs ground truth (strictly 1 count per record)
    rows = []
    for _, gt_row in gt.iterrows():
        loc = gt_row["Locality"]
        sdt = gt_row["Scheduled_DateTime"]
        sdate = gt_row["Scheduled_Date"]
        key_dt = (loc, sdt)
        key_date = (loc, sdate)

        pred_missed = key_dt in missed_keys
        pred_short = key_date in short_keys
        pred_irregular = key_dt in irregular_keys
        pred_any = pred_missed or pred_short or pred_irregular

        gt_is_anom = bool(gt_row["Ground_Truth_Anomaly"])

        if gt_is_anom and pred_any:
            outcome = OUTCOME_TP
        elif (not gt_is_anom) and pred_any:
            outcome = OUTCOME_FP
        elif gt_is_anom and (not pred_any):
            outcome = OUTCOME_FN
        else:
            outcome = OUTCOME_TN

        detected_types = []
        if pred_missed:
            detected_types.append(GT_MISSED)
        if pred_short:
            detected_types.append(GT_SHORT)
        if pred_irregular:
            detected_types.append(GT_IRREGULAR)
        detected_label = ", ".join(detected_types) if detected_types else GT_NORMAL

        delivered_vol, actual_dt, delay_min = sched_lookup.get(key_dt, (0.0, pd.NaT, 0.0))

        rows.append({
            "Locality": loc,
            "Scheduled_Date": sdate,
            "Scheduled_Time": gt_row["Scheduled_Time"],
            "Scheduled_DateTime": sdt,
            "Actual_Delivery_Time": actual_dt,
            "Expected_Liters": float(gt_row["Expected_Liters"]),
            "Delivered_Liters": delivered_vol,
            "Delay_Minutes": delay_min,
            "Ground_Truth_Anomaly": gt_is_anom,
            "Ground_Truth_Type": gt_row["Ground_Truth_Type"],
            "Predicted_Missed": pred_missed,
            "Predicted_Short_Volume": pred_short,
            "Predicted_Irregular": pred_irregular,
            "Predicted_Anomaly": pred_any,
            "Detected_Type": detected_label,
            "Outcome": outcome,
            "Notes": irregular_reasons.get(key_dt, gt_row.get("Injection_Note", "")),
        })

    results_df = pd.DataFrame(rows)

    tp = int((results_df["Outcome"] == OUTCOME_TP).sum())
    fp = int((results_df["Outcome"] == OUTCOME_FP).sum())
    fn = int((results_df["Outcome"] == OUTCOME_FN).sum())
    metrics = compute_classification_metrics(tp, fp, fn)
    metrics["total_records"] = int(len(results_df))
    metrics["tn"] = int((results_df["Outcome"] == OUTCOME_TN).sum())

    # Per-category breakdown (for transparency; overall TP/FP/FN counts each record once)
    cat_rows = []
    for cat_name in [GT_MISSED, GT_SHORT, GT_IRREGULAR]:
        injected_sub = results_df.loc[results_df["Ground_Truth_Type"] == cat_name]
        injected_count = int(len(injected_sub))
        if cat_name == GT_MISSED:
            pred_col = "Predicted_Missed"
        elif cat_name == GT_SHORT:
            pred_col = "Predicted_Short_Volume"
        else:
            pred_col = "Predicted_Irregular"
        cat_tp = int(injected_sub[pred_col].sum())
        cat_fn = injected_count - cat_tp
        cat_fp = int(((results_df["Ground_Truth_Type"] != cat_name) & results_df[pred_col]).sum())
        cat_metrics = compute_classification_metrics(cat_tp, cat_fp, cat_fn)
        cat_rows.append({
            "Category": cat_name,
            "Injected": injected_count,
            "TP": cat_tp,
            "FP": cat_fp,
            "FN": cat_fn,
            "Precision (%)": round(cat_metrics["precision_pct"], 1),
            "Recall (%)": round(cat_metrics["recall_pct"], 1),
        })
    category_summary_df = pd.DataFrame(cat_rows)

    # Sort so TP, FP, FN appear cleanly at the top for inspection
    outcome_order = {OUTCOME_FN: 0, OUTCOME_FP: 1, OUTCOME_TP: 2, OUTCOME_TN: 3}
    results_df["_order"] = results_df["Outcome"].map(outcome_order)
    results_df = results_df.sort_values(
        ["_order", "Scheduled_DateTime", "Locality"],
        ascending=[True, False, True],
    ).drop(columns=["_order"]).reset_index(drop=True)

    return results_df, metrics, category_summary_df


def run_default_synthetic_evaluation(seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, object], pd.DataFrame]:
    """Convenience runner using the deterministic 200-record / 20-anomaly benchmark."""
    ref_time = pd.Timestamp("2026-12-18 23:00")
    scheduled_df, actual_df, ground_truth_df = generate_synthetic_evaluation_dataset(
        seed=seed,
        reference_time=ref_time,
    )
    return evaluate_anomaly_detection(
        scheduled_df,
        actual_df,
        ground_truth_df,
        current_time=ref_time,
    )

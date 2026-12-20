"""Integration layer for the Smart Water Alert & Response Centre (R2 Req 6 — Stage 2).

Connects JalTrace AI's existing R2 detection/forecast modules to `alert_engine.py`
without modifying any detector module or `alert_engine.py`.

Features:
- Dedicated persistent SQLite alert DB (`data/jaltrace_alerts.db`).
- Safe, idempotent scan runner (`run_alert_scan`) handling missing/invalid inputs.
- 30-second auto-scan throttle helper (`should_run_auto_scan`).
- Multi-field filtering & text search across alert ID and description.
- Command-centre KPI calculation.
- Lifecycle action wrappers enforcing mandatory remarks for action and resolution.

Note: Provides persistent in-app alerts only; does not send email or SMS.
"""

import os
import time
from typing import Dict, Iterable, List, Optional, Sequence
import pandas as pd

from alert_engine import (
    ALERT_SLA_SECONDS,
    ALERT_TYPE_FORECAST,
    ALERT_TYPE_IRREGULAR,
    ALERT_TYPE_MISSED,
    ALERT_TYPE_SHORT_VOLUME,
    DEFAULT_SEVERITY_CONFIG,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    STATUS_ACKNOWLEDGED,
    STATUS_ACTION_TAKEN,
    STATUS_NEW,
    STATUS_RESOLVED,
    AlertStore,
    SeverityConfig,
    build_all_alerts,
    to_utc_iso,
    utc_now,
    verify_sla_compliance,
)

# Dedicated persistent SQLite alert database (separate from any other app data)
APP_ALERT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "jaltrace_alerts.db",
)

# Safe auto-scan interval while the Streamlit Alert Centre is actively open (<= 30s)
AUTO_SCAN_INTERVAL_SECONDS = 30

ALERT_TYPE_LABELS = {
    ALERT_TYPE_MISSED: "Missed Delivery",
    ALERT_TYPE_SHORT_VOLUME: "Short-Volume",
    ALERT_TYPE_IRREGULAR: "Irregular Schedule",
    ALERT_TYPE_FORECAST: "Forecast Shortage",
}


def get_alert_store(db_path: str = APP_ALERT_DB_PATH) -> AlertStore:
    """Create parent directory if needed and return a persistent AlertStore."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    return AlertStore(db_path=db_path)


def should_run_auto_scan(
    last_scan_at: Optional[str],
    interval_seconds: float = AUTO_SCAN_INTERVAL_SECONDS,
    now=None,
) -> bool:
    """Return True if no scan has run yet or interval_seconds have elapsed."""
    if not last_scan_at:
        return True
    try:
        last_dt = pd.to_datetime(last_scan_at, errors="coerce", utc=True)
        now_dt = pd.to_datetime(to_utc_iso(now), errors="coerce", utc=True)
        if pd.isna(last_dt) or pd.isna(now_dt):
            return True
        elapsed = (now_dt - last_dt).total_seconds()
        return elapsed >= float(interval_seconds)
    except Exception:
        return True


def _safe_dataframe(obj) -> Optional[pd.DataFrame]:
    """Return obj if it is a non-empty DataFrame, otherwise None."""
    if obj is None or not isinstance(obj, pd.DataFrame) or obj.empty:
        return None
    return obj


def run_alert_scan(
    store: AlertStore,
    schedule_eval_df: Optional[pd.DataFrame] = None,
    short_eval_df: Optional[pd.DataFrame] = None,
    irregular_eval_df: Optional[pd.DataFrame] = None,
    forecast_df: Optional[pd.DataFrame] = None,
    detected_at=None,
    created_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
    min_forecast_risk: str = SEVERITY_MODERATE,
    actor: str = "AutoScanner",
) -> Dict[str, object]:
    """Execute one idempotent alert scan across all four R2 detection outputs.

    Safely tolerates missing, empty, or malformed detector DataFrames without
    crashing. Uses real UTC timestamps to measure alert-generation latency.
    """
    start_perf = time.perf_counter()
    det_iso = to_utc_iso(detected_at) if detected_at is not None else to_utc_iso(utc_now())
    scan_errors: List[str] = []

    try:
        payloads = build_all_alerts(
            schedule_eval_df=_safe_dataframe(schedule_eval_df),
            short_eval_df=_safe_dataframe(short_eval_df),
            irregular_eval_df=_safe_dataframe(irregular_eval_df),
            forecast_df=_safe_dataframe(forecast_df),
            detected_at=det_iso,
            severity_config=severity_config,
            min_forecast_risk=min_forecast_risk,
        )
    except Exception as exc:
        payloads = []
        scan_errors.append(f"Alert build error: {exc}")

    # Stamp creation time right before persisting so latency reflects actual processing time
    cre_iso = to_utc_iso(created_at) if created_at is not None else to_utc_iso(utc_now())
    ingest_result = store.ingest_alerts(payloads, created_at=cre_iso, actor=actor)
    all_errors = scan_errors + list(ingest_result.get("errors", []))

    by_type = {
        ALERT_TYPE_MISSED: 0,
        ALERT_TYPE_SHORT_VOLUME: 0,
        ALERT_TYPE_IRREGULAR: 0,
        ALERT_TYPE_FORECAST: 0,
    }
    for p in payloads:
        atype = p.get("alert_type")
        if atype in by_type:
            by_type[atype] += 1

    duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
    sla_summary = verify_sla_compliance(store.list_alerts(), sla_seconds=ALERT_SLA_SECONDS)

    return {
        "scan_timestamp": cre_iso,
        "detected_at": det_iso,
        "duration_ms": duration_ms,
        "total_detected": ingest_result["total_received"],
        "created_count": ingest_result["created_count"],
        "duplicate_count": ingest_result["duplicate_count"],
        "error_count": len(all_errors),
        "errors": all_errors,
        "by_type": by_type,
        "sla_summary": sla_summary,
    }


def filter_alerts(
    alerts: Iterable[Dict[str, object]],
    localities: Optional[Sequence[str]] = None,
    alert_types: Optional[Sequence[str]] = None,
    severities: Optional[Sequence[str]] = None,
    statuses: Optional[Sequence[str]] = None,
    search_query: str = "",
) -> List[Dict[str, object]]:
    """Filter alerts in memory by locality, type, severity, status, and search query."""
    loc_set = {str(x).strip().casefold() for x in localities} if localities else None
    type_set = {str(x).strip().upper() for x in alert_types} if alert_types else None
    sev_set = {str(x).strip().casefold() for x in severities} if severities else None
    stat_set = {str(x).strip().upper() for x in statuses} if statuses else None
    query = str(search_query or "").strip().casefold()

    filtered: List[Dict[str, object]] = []
    for alert in alerts:
        if loc_set is not None and str(alert.get("locality", "")).strip().casefold() not in loc_set:
            continue
        if type_set is not None and str(alert.get("alert_type", "")).strip().upper() not in type_set:
            continue
        if sev_set is not None and str(alert.get("severity", "")).strip().casefold() not in sev_set:
            continue
        if stat_set is not None and str(alert.get("status", "")).strip().upper() not in stat_set:
            continue
        if query:
            aid = str(alert.get("alert_id", "")).casefold()
            desc = str(alert.get("description", "")).casefold()
            if query not in aid and query not in desc:
                continue
        filtered.append(alert)
    return filtered


def compute_command_centre_kpis(alerts: Iterable[Dict[str, object]]) -> Dict[str, object]:
    """Compute top-level KPI metrics for the Smart Water Alert & Response Centre."""
    alert_list = list(alerts)
    active_statuses = {STATUS_NEW, STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN}

    active = [a for a in alert_list if a.get("status") in active_statuses]
    critical_active = sum(1 for a in active if a.get("severity") == SEVERITY_CRITICAL)
    high_active = sum(1 for a in active if a.get("severity") == SEVERITY_HIGH)
    awaiting_ack = sum(1 for a in alert_list if a.get("status") == STATUS_NEW)
    action_taken = sum(1 for a in alert_list if a.get("status") == STATUS_ACTION_TAKEN)
    resolved = sum(1 for a in alert_list if a.get("status") == STATUS_RESOLVED)
    sla = verify_sla_compliance(alert_list, sla_seconds=ALERT_SLA_SECONDS)

    sla_pct = (sla["within_sla_count"] / sla["total_alerts"] * 100.0) if sla["total_alerts"] > 0 else 100.0

    return {
        "total_alerts": len(alert_list),
        "total_active": len(active),
        "critical_active": critical_active,
        "high_active": high_active,
        "awaiting_ack": awaiting_ack,
        "action_taken": action_taken,
        "resolved": resolved,
        "within_sla": sla["within_sla_count"],
        "exceeded_sla": sla["exceeded_sla_count"],
        "sla_compliance_pct": sla_pct,
        "avg_latency_seconds": sla["avg_latency_seconds"],
        "max_latency_seconds": sla["max_latency_seconds"],
        "all_within_sla": sla["all_within_sla"],
    }


def acknowledge_alert_action(
    store: AlertStore,
    alert_id: str,
    actor: str = "Water Supply Officer",
    remarks: str = "",
) -> Dict[str, object]:
    """Acknowledge a NEW alert through the alert engine."""
    return store.acknowledge_alert(alert_id, actor=actor, remarks=remarks or "Alert acknowledged")


def record_alert_action(
    store: AlertStore,
    alert_id: str,
    remarks: str,
    actor: str = "Water Supply Officer",
) -> Dict[str, object]:
    """Record response action with mandatory remarks."""
    clean = str(remarks or "").strip()
    if not clean:
        raise ValueError("Action remarks are required.")
    return store.record_action(alert_id, remarks=clean, actor=actor)


def resolve_alert_action(
    store: AlertStore,
    alert_id: str,
    remarks: str,
    actor: str = "Water Supply Officer",
) -> Dict[str, object]:
    """Resolve an active alert with mandatory resolution remarks."""
    clean = str(remarks or "").strip()
    if not clean:
        raise ValueError("Resolution remarks are required.")
    return store.resolve_alert(alert_id, remarks=clean, actor=actor)


def alerts_to_dataframe(alerts: Iterable[Dict[str, object]]) -> pd.DataFrame:
    """Convert alert dictionaries into a flat DataFrame suitable for charts and CSV export."""
    rows = []
    for a in alerts:
        rows.append({
            "Alert ID": a.get("alert_id"),
            "Locality": a.get("locality"),
            "Alert Type": ALERT_TYPE_LABELS.get(a.get("alert_type"), a.get("alert_type")),
            "Raw Type": a.get("alert_type"),
            "Severity": a.get("severity"),
            "Status": a.get("status"),
            "Description": a.get("description"),
            "Recommended Action": a.get("recommended_action"),
            "Detected At (UTC)": a.get("detected_at"),
            "Created At (UTC)": a.get("created_at"),
            "Acknowledged At (UTC)": a.get("acknowledged_at"),
            "Action Taken At (UTC)": a.get("action_taken_at"),
            "Resolved At (UTC)": a.get("resolved_at"),
            "Latency (s)": round(float(a.get("latency_seconds", 0.0)), 3),
            "Within 120s SLA": "Yes" if a.get("within_sla") else "No",
            "Response Remarks": a.get("response_remarks") or "",
        })
    return pd.DataFrame(rows)

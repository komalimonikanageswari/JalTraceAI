"""Human-friendly presentation and formatting helpers for JalTrace AI.

Strictly presentation-layer only:
- Converts UTC timestamps to Indian Standard Time (Asia/Kolkata) for display
  without changing stored UTC database values or SLA calculations.
- Maps internal status, action, severity, alert-type, actor, and evidence keys
  into clear, plain-language labels suitable for local water officials,
  residents, and hackathon judges.
- Handles missing, None, NaT, or invalid values safely without raising errors.
"""

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import pandas as pd

# Timezone-aware IST conversion (uses IANA Asia/Kolkata; safe fixed fallback if tzdata missing)
try:
    IST_TZ = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")

# Human-friendly status mappings (display only — internal values remain unchanged)
STATUS_LABELS: Dict[str, str] = {
    "NEW": "New Alert",
    "ACKNOWLEDGED": "Acknowledged",
    "ACTION_TAKEN": "Action Taken",
    "RESOLVED": "Resolved",
}

# Human-friendly audit action mappings
ACTION_LABELS: Dict[str, str] = {
    "CREATE": "Alert Created",
    "CREATED": "Alert Created",
    "ACKNOWLEDGE": "Alert Acknowledged",
    "ACKNOWLEDGED": "Alert Acknowledged",
    "ACTION_TAKEN": "Action Recorded",
    "RESOLVE": "Alert Resolved",
    "RESOLVED": "Alert Resolved",
}

# Human-friendly severity / risk mappings
SEVERITY_LABELS: Dict[str, str] = {
    "Critical": "Immediate Attention Required",
    "High": "High Priority",
    "Moderate": "Needs Attention",
    "Low": "Informational",
}

# Human-friendly alert type mappings
ALERT_TYPE_DISPLAY_LABELS: Dict[str, str] = {
    "MISSED_DELIVERY": "Missed Delivery",
    "SHORT_VOLUME": "Short-Volume Delivery",
    "IRREGULAR_SCHEDULE": "Irregular Delivery Schedule",
    "FORECAST_SHORTAGE": "Forecasted Water Shortage",
}

# Human-friendly delivery / volume / schedule status labels
DELIVERY_STATUS_LABELS: Dict[str, str] = {
    "MISSED DELIVERY": "Missed Delivery",
    "Scheduled (Not Due)": "Upcoming (Not Due Yet)",
    "Completed": "Delivered On Time",
    "Completed (Late)": "Delivered Late",
    "SHORT DELIVERY": "Short Delivery",
    "Exact Delivery": "Delivered in Full",
    "Over-Delivery": "Extra Water Delivered",
    "IRREGULAR SCHEDULE": "Unusual Timing or Gap",
    "Normal Schedule": "Normal Schedule",
    "Insufficient History": "Not Enough History Yet",
}

# Human-friendly ground-truth / evaluation outcome labels
EVAL_OUTCOME_LABELS: Dict[str, str] = {
    "True Positive (TP)": "Correctly Detected Anomaly",
    "False Positive (FP)": "False Alert",
    "False Negative (FN)": "Missed Anomaly",
    "True Negative (TN)": "Correctly Identified Normal Delivery",
}

# Readable field labels and formatting categories for evidence dictionaries
EVIDENCE_FIELD_CONFIG: Dict[str, Tuple[str, str]] = {
    "locality": ("Area", "text"),
    "scheduled_date": ("Scheduled date", "date"),
    "scheduled_time": ("Scheduled time", "time"),
    "scheduled_datetime": ("Scheduled date and time", "local_dt"),
    "actual_delivery_time": ("Actual delivery time", "local_dt"),
    "delivery_date": ("Delivery date", "date"),
    "forecast_date": ("Forecast date", "date"),
    "expected_volume_liters": ("Expected water supply", "liters"),
    "expected_liters": ("Expected water supply", "liters"),
    "delivered_volume_liters": ("Actual water delivered", "liters"),
    "actual_liters": ("Actual water delivered", "liters"),
    "shortage_liters": ("Water shortage", "liters"),
    "shortage_percentage": ("Shortage percentage", "percent"),
    "forecast_demand_liters": ("Expected water demand", "liters"),
    "forecast_available_liters": ("Expected available water", "liters"),
    "forecast_shortage_liters": ("Expected water shortage", "liters"),
    "forecast_shortage_percentage": ("Shortage percentage", "percent"),
    "deviation_minutes": ("Timing difference", "signed_minutes"),
    "baseline_deviation_minutes": ("Usual timing difference", "signed_minutes"),
    "gap_hours": ("Time since previous delivery", "hours"),
    "baseline_gap_hours": ("Usual interval between deliveries", "hours"),
    "delivery_status": ("Delivery status", "delivery_status"),
    "volume_status": ("Delivery status", "delivery_status"),
    "risk_level": ("Shortage risk", "severity"),
    "detection_reason": ("Why it was flagged", "text"),
}


def _is_missing(value: Any) -> bool:
    """Return True for None, NaN, NaT, empty strings, and placeholder tokens."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().casefold() in {"", "nan", "none", "nat", "null"}:
        return True
    return False


def _format_12h_time(dt_obj: datetime) -> str:
    """Format time as '4:41 AM' without a leading zero (portable across platforms)."""
    hour_12 = dt_obj.hour % 12 or 12
    ampm = "AM" if dt_obj.hour < 12 else "PM"
    return f"{hour_12}:{dt_obj.minute:02d} {ampm}"


def convert_utc_to_ist(value: Any) -> Optional[datetime]:
    """Convert a UTC timestamp (or ISO string / naive UTC datetime) to Asia/Kolkata."""
    if _is_missing(value):
        return None
    try:
        if isinstance(value, datetime):
            dt_utc = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        elif isinstance(value, pd.Timestamp):
            dt_utc = value.tz_localize("UTC").to_pydatetime() if value.tzinfo is None else value.tz_convert("UTC").to_pydatetime()
        else:
            parsed = pd.to_datetime(value, errors="coerce", utc=True)
            if pd.isna(parsed):
                return None
            dt_utc = parsed.to_pydatetime()
        return dt_utc.astimezone(IST_TZ)
    except Exception:
        return None


def format_ist_datetime(value: Any, fallback: str = "Not recorded") -> str:
    """Format a UTC timestamp as Indian Standard Time, e.g. '19 Dec 2026, 4:41 AM IST'."""
    ist_dt = convert_utc_to_ist(value)
    if ist_dt is None:
        return fallback
    return f"{ist_dt.day} {ist_dt.strftime('%b %Y')}, {_format_12h_time(ist_dt)} IST"


def format_readable_date(value: Any, fallback: str = "Not available") -> str:
    """Format a calendar date as e.g. '12 December 2026' without timezone shift."""
    if _is_missing(value):
        return fallback
    try:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return fallback
        return f"{parsed.day} {parsed.strftime('%B %Y')}"
    except Exception:
        return fallback


def format_local_datetime(value: Any, fallback: str = "Not recorded") -> str:
    """Format a local schedule/delivery timestamp as '12 Dec 2026, 7:30 AM'."""
    if _is_missing(value):
        return fallback
    try:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return fallback
        dt = parsed.to_pydatetime()
        return f"{dt.day} {dt.strftime('%b %Y')}, {_format_12h_time(dt)}"
    except Exception:
        return fallback


def format_clock_time(value: Any, fallback: str = "Not available") -> str:
    """Format a 24-hour 'HH:MM' string into friendly 12-hour time, e.g. '7:30 AM'."""
    if _is_missing(value):
        return fallback
    text = str(value).strip()
    match = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?$", text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            hour_12 = hour % 12 or 12
            ampm = "AM" if hour < 12 else "PM"
            return f"{hour_12}:{minute:02d} {ampm}"
    return text


def format_friendly_status(status: Any) -> str:
    """Map internal alert lifecycle status constants to plain English labels."""
    if _is_missing(status):
        return "—"
    key = str(status).strip().upper()
    return STATUS_LABELS.get(key, str(status).replace("_", " ").title())


def format_friendly_action(action: Any) -> str:
    """Map internal audit action names to readable phrases."""
    if _is_missing(action):
        return "Status Updated"
    key = str(action).strip().upper()
    return ACTION_LABELS.get(key, str(action).replace("_", " ").title())


def format_friendly_severity(severity: Any) -> str:
    """Map internal severity/risk tiers to consistent plain-language labels."""
    if _is_missing(severity):
        return "Informational"
    text = str(severity).strip()
    return SEVERITY_LABELS.get(text, text)


def format_friendly_alert_type(alert_type: Any) -> str:
    """Map internal alert type constants to readable names."""
    if _is_missing(alert_type):
        return "General Alert"
    key = str(alert_type).strip().upper()
    return ALERT_TYPE_DISPLAY_LABELS.get(key, str(alert_type).replace("_", " ").title())


def format_friendly_delivery_status(status: Any) -> str:
    """Map delivery, volume, and schedule status strings to readable labels."""
    if _is_missing(status):
        return "Not available"
    text = str(status).strip()
    return DELIVERY_STATUS_LABELS.get(text, text)


def format_friendly_outcome(outcome: Any) -> str:
    """Map anomaly evaluation outcome codes to plain-language descriptions."""
    if _is_missing(outcome):
        return "Not available"
    text = str(outcome).strip()
    return EVAL_OUTCOME_LABELS.get(text, text)


def format_friendly_actor(actor: Any) -> str:
    """Display honest, readable 'Updated By' labels without implying login exists."""
    if _is_missing(actor):
        return "System — Unrecorded User"
    text = str(actor).strip()
    lower = text.casefold()
    if lower in {"alertengine", "alert engine", "autoscanner", "auto scanner", "system"}:
        return "System — Automatic Alert Generation"
    if lower in {"manualscan", "manual scan"}:
        return "Demo Operator — Manual Scan"
    if lower in {"water supply officer", "operator", "demo operator"}:
        return "Demo Operator — Manual Demo Action"
    if lower.startswith("system —") or lower.startswith("demo operator —"):
        return text
    return f"Demo Operator — {text}"


def format_friendly_remarks(remarks: Any, action: Any = None) -> str:
    """Turn technical auto-generated remarks into plain operational language."""
    if _is_missing(remarks):
        return "No remarks recorded."
    text = str(remarks).strip()
    # Translate engine's internal creation audit note cleanly
    match = re.match(r"^Alert generated \(latency=([\d.]+)s,\s*within_sla=(True|False)\)$", text)
    if match:
        latency = float(match.group(1))
        within = match.group(2) == "True"
        timing = format_duration_friendly(latency)
        if within:
            return f"Automatic alert raised in {timing} (within the 2-minute target)."
        return f"Automatic alert raised in {timing} (exceeded the 2-minute target)."
    if text == "Alert acknowledged":
        return "Alert reviewed and acknowledged."
    return text


def format_duration_friendly(seconds: Any) -> str:
    """Format a duration in seconds cleanly for non-technical readers."""
    if _is_missing(seconds):
        return "Not available"
    try:
        sec = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "Not available"
    if sec < 1.0:
        return f"{sec:.2f} seconds"
    if sec < 60.0:
        return f"{sec:.1f} seconds"
    mins = int(sec // 60)
    rem = int(round(sec % 60))
    if rem == 60:
        mins += 1
        rem = 0
    min_word = "minute" if mins == 1 else "minutes"
    sec_word = "second" if rem == 1 else "seconds"
    return f"{mins} {min_word} {rem} {sec_word}" if rem else f"{mins} {min_word}"


def format_liters(value: Any) -> str:
    """Format water volume in litres with commas and clear unit."""
    if _is_missing(value):
        return "Not available"
    try:
        num = float(value)
        if not math.isfinite(num):
            return "Not available"
        return f"{num:,.0f} litres"
    except (TypeError, ValueError):
        return "Not available"


def format_evidence_items(
    evidence: Any,
    locality: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """Convert raw evidence dict into human-readable (label, value) pairs."""
    items: List[Tuple[str, str]] = []
    if not isinstance(evidence, dict):
        if not _is_missing(evidence):
            items.append(("Details", str(evidence)))
        return items

    seen_area = False
    for key, raw_val in evidence.items():
        if _is_missing(raw_val):
            continue
        if key in EVIDENCE_FIELD_CONFIG:
            label, kind = EVIDENCE_FIELD_CONFIG[key]
            if key == "locality":
                seen_area = True
            if kind == "liters":
                formatted = format_liters(raw_val)
            elif kind == "percent":
                try:
                    formatted = f"{float(raw_val):.1f}%"
                except (TypeError, ValueError):
                    formatted = str(raw_val)
            elif kind == "date":
                formatted = format_readable_date(raw_val)
            elif kind == "time":
                formatted = format_clock_time(raw_val)
            elif kind == "local_dt":
                formatted = format_local_datetime(raw_val)
            elif kind == "signed_minutes":
                try:
                    mins = float(raw_val)
                    if mins > 0:
                        formatted = f"{abs(mins):.0f} minutes late"
                    elif mins < 0:
                        formatted = f"{abs(mins):.0f} minutes early"
                    else:
                        formatted = "On time"
                except (TypeError, ValueError):
                    formatted = str(raw_val)
            elif kind == "hours":
                try:
                    formatted = f"{float(raw_val):.1f} hours"
                except (TypeError, ValueError):
                    formatted = str(raw_val)
            elif kind == "delivery_status":
                formatted = format_friendly_delivery_status(raw_val)
            elif kind == "severity":
                formatted = format_friendly_severity(raw_val)
            else:
                formatted = str(raw_val)
        else:
            label = str(key).replace("_", " ").capitalize()
            formatted = str(raw_val)
        items.append((label, formatted))

    if locality and not seen_area and not _is_missing(locality):
        items.append(("Area", str(locality).strip()))
    return items


def format_audit_history_df(history_rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw audit-history rows into a chronological, human-friendly DataFrame."""
    columns = [
        "Date and Time",
        "Action Performed",
        "Previous Status",
        "Current Status",
        "Updated By",
        "Official's Remarks",
    ]
    rows_list = list(history_rows or [])
    if not rows_list:
        return pd.DataFrame(columns=columns)

    # Sort chronologically by timestamp (preserving original order when equal/missing)
    def _sort_key(item: Tuple[int, Dict[str, Any]]):
        idx, rec = item
        ist_dt = convert_utc_to_ist(rec.get("timestamp"))
        return (0 if ist_dt is not None else 1, ist_dt.timestamp() if ist_dt is not None else 0.0, idx)

    ordered = [rec for _, rec in sorted(enumerate(rows_list), key=_sort_key)]

    formatted_rows = []
    for rec in ordered:
        prev_raw = rec.get("from_status")
        formatted_rows.append({
            "Date and Time": format_ist_datetime(rec.get("timestamp"), fallback="Time not recorded"),
            "Action Performed": format_friendly_action(rec.get("action")),
            "Previous Status": format_friendly_status(prev_raw) if not _is_missing(prev_raw) else "—",
            "Current Status": format_friendly_status(rec.get("to_status")),
            "Updated By": format_friendly_actor(rec.get("actor")),
            "Official's Remarks": format_friendly_remarks(rec.get("remarks"), action=rec.get("action")),
        })
    return pd.DataFrame(formatted_rows, columns=columns)

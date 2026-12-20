"""Smart Water Alert Engine for JalTrace AI (R2 Requirement 6 — Stage 1).

Provides persistent in-app alert generation, severity classification,
deduplication, SQLite storage, alert lifecycle management, audit history,
and 2-minute (120-second) alert-generation latency tracking.

Important note:
- Uses persistent SQLite storage for in-app notifications only.
- Does NOT claim delivery to offline officials via email, SMS, or external APIs.
- Has zero Streamlit dependency so it can be imported and unit-tested directly.
- Keeps alert-building logic (pure functions) separate from SQLite persistence
  (`AlertStore`).
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple
import uuid
import numpy as np
import pandas as pd

# Default persistent SQLite database path inside the repository
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jaltrace_alerts.db")

# Canonical alert types matching the existing JalTrace AI R2 modules
ALERT_TYPE_MISSED = "MISSED_DELIVERY"
ALERT_TYPE_SHORT_VOLUME = "SHORT_VOLUME"
ALERT_TYPE_IRREGULAR = "IRREGULAR_SCHEDULE"
ALERT_TYPE_FORECAST = "FORECAST_SHORTAGE"

VALID_ALERT_TYPES = (
    ALERT_TYPE_MISSED,
    ALERT_TYPE_SHORT_VOLUME,
    ALERT_TYPE_IRREGULAR,
    ALERT_TYPE_FORECAST,
)

# Canonical severity levels (lowest to highest priority)
SEVERITY_LOW = "Low"
SEVERITY_MODERATE = "Moderate"
SEVERITY_HIGH = "High"
SEVERITY_CRITICAL = "Critical"

VALID_SEVERITIES = (SEVERITY_CRITICAL, SEVERITY_HIGH, SEVERITY_MODERATE, SEVERITY_LOW)
SEVERITY_RANK = {
    SEVERITY_CRITICAL: 4,
    SEVERITY_HIGH: 3,
    SEVERITY_MODERATE: 2,
    SEVERITY_LOW: 1,
}

# Alert lifecycle statuses
STATUS_NEW = "NEW"
STATUS_ACKNOWLEDGED = "ACKNOWLEDGED"
STATUS_ACTION_TAKEN = "ACTION_TAKEN"
STATUS_RESOLVED = "RESOLVED"

VALID_STATUSES = (STATUS_NEW, STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN, STATUS_RESOLVED)
ACTIVE_STATUSES = (STATUS_NEW, STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN)

# Allowed lifecycle transitions (RESOLVED is terminal)
ALLOWED_TRANSITIONS = {
    STATUS_NEW: {STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN, STATUS_RESOLVED},
    STATUS_ACKNOWLEDGED: {STATUS_ACTION_TAKEN, STATUS_RESOLVED},
    STATUS_ACTION_TAKEN: {STATUS_ACTION_TAKEN, STATUS_RESOLVED},
    STATUS_RESOLVED: set(),
}

# Two-minute alert-generation SLA requirement
ALERT_SLA_SECONDS = 120.0


@dataclass(frozen=True)
class SeverityConfig:
    """Configurable thresholds for transparent, explainable severity assignment."""

    # Missed delivery volume thresholds (litres)
    missed_critical_liters: float = 12000.0
    missed_high_liters: float = 8000.0

    # Short-volume percentage thresholds (aligned with shortage_forecast.py tiers)
    short_critical_pct: float = 25.0
    short_high_pct: float = 15.0
    short_moderate_pct: float = 5.0

    # Irregular schedule deviation (minutes) and gap (hours) thresholds
    irregular_critical_minutes: float = 180.0
    irregular_high_minutes: float = 120.0
    irregular_moderate_minutes: float = 60.0
    irregular_critical_gap_hours: float = 48.0
    irregular_high_gap_hours: float = 36.0
    irregular_moderate_gap_hours: float = 30.0

    # Forecast shortage percentage thresholds (aligned with shortage_forecast.py tiers)
    forecast_critical_pct: float = 25.0
    forecast_high_pct: float = 15.0
    forecast_moderate_pct: float = 5.0


DEFAULT_SEVERITY_CONFIG = SeverityConfig()


# --------------------------------------------------
# TIMESTAMP & LATENCY HELPERS (UTC CONSISTENTLY)
# --------------------------------------------------

def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def to_utc_iso(value=None) -> str:
    """Convert a datetime/Timestamp/ISO string to a normalized UTC ISO-8601 string."""
    if value is None:
        return utc_now().isoformat(timespec="milliseconds")
    if isinstance(value, str):
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            raise ValueError(f"Invalid timestamp string: {value!r}")
        dt = parsed.to_pydatetime()
    elif isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Timestamp cannot be NaT")
        dt = value.tz_localize("UTC").to_pydatetime() if value.tzinfo is None else value.tz_convert("UTC").to_pydatetime()
    elif isinstance(value, datetime):
        dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    else:
        raise ValueError(f"Unsupported timestamp type: {type(value).__name__}")
    return dt.isoformat(timespec="milliseconds")


def _parse_utc_datetime(iso_str: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware datetime."""
    parsed = pd.to_datetime(iso_str, errors="coerce", utc=True)
    if pd.isna(parsed):
        raise ValueError(f"Invalid UTC timestamp: {iso_str!r}")
    return parsed.to_pydatetime()


def calculate_latency_seconds(detected_at, created_at) -> float:
    """Calculate alert-generation latency in seconds between detection and creation."""
    det_dt = _parse_utc_datetime(to_utc_iso(detected_at))
    cre_dt = _parse_utc_datetime(to_utc_iso(created_at))
    return max(0.0, (cre_dt - det_dt).total_seconds())


def is_within_sla(latency_seconds: float, sla_seconds: float = ALERT_SLA_SECONDS) -> bool:
    """Return True if alert-generation latency is within the 120-second SLA."""
    if latency_seconds is None or not np.isfinite(latency_seconds):
        return False
    return 0.0 <= float(latency_seconds) <= float(sla_seconds)


def verify_sla_compliance(
    alerts: Iterable[Dict[str, object]],
    sla_seconds: float = ALERT_SLA_SECONDS,
) -> Dict[str, object]:
    """Summarize 2-minute alert-generation SLA compliance across a collection of alerts."""
    alert_list = list(alerts)
    if not alert_list:
        return {
            "total_alerts": 0,
            "within_sla_count": 0,
            "exceeded_sla_count": 0,
            "max_latency_seconds": 0.0,
            "avg_latency_seconds": 0.0,
            "sla_seconds": float(sla_seconds),
            "all_within_sla": True,
        }

    latencies = [float(a.get("latency_seconds", 0.0)) for a in alert_list]
    within_count = sum(1 for lat in latencies if is_within_sla(lat, sla_seconds))
    exceeded_count = len(latencies) - within_count
    return {
        "total_alerts": len(latencies),
        "within_sla_count": within_count,
        "exceeded_sla_count": exceeded_count,
        "max_latency_seconds": max(latencies),
        "avg_latency_seconds": sum(latencies) / len(latencies),
        "sla_seconds": float(sla_seconds),
        "all_within_sla": exceeded_count == 0,
    }


# --------------------------------------------------
# SEVERITY & DEDUPLICATION HELPERS
# --------------------------------------------------

def build_dedup_key(alert_type: str, locality: str, incident_key: str) -> str:
    """Generate a stable SHA-256 deduplication key for a specific incident."""
    norm_type = str(alert_type).strip().upper()
    norm_loc = str(locality).strip().casefold()
    norm_inc = str(incident_key).strip().casefold()
    raw = f"{norm_type}|{norm_loc}|{norm_inc}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _generate_alert_id(created_at_iso: str) -> str:
    """Generate a unique human-readable alert identifier."""
    date_part = created_at_iso[:10].replace("-", "")
    return f"ALT-{date_part}-{uuid.uuid4().hex[:8].upper()}"


def classify_missed_severity(
    expected_liters: float,
    config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> str:
    """Classify severity for a missed tanker delivery based on expected water volume."""
    vol = float(expected_liters) if expected_liters is not None and np.isfinite(expected_liters) else 0.0
    if vol >= config.missed_critical_liters:
        return SEVERITY_CRITICAL
    if vol >= config.missed_high_liters:
        return SEVERITY_HIGH
    return SEVERITY_MODERATE


def classify_short_volume_severity(
    shortage_pct: float,
    config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> str:
    """Classify severity for a short-volume delivery based on shortage percentage."""
    pct = max(0.0, float(shortage_pct)) if shortage_pct is not None and np.isfinite(shortage_pct) else 0.0
    if pct >= config.short_critical_pct:
        return SEVERITY_CRITICAL
    if pct >= config.short_high_pct:
        return SEVERITY_HIGH
    if pct >= config.short_moderate_pct:
        return SEVERITY_MODERATE
    return SEVERITY_LOW


def classify_irregular_severity(
    deviation_minutes: Optional[float] = None,
    gap_hours: Optional[float] = None,
    config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> str:
    """Classify severity for an irregular schedule event from deviation or gap."""
    abs_dev = (
        abs(float(deviation_minutes))
        if deviation_minutes is not None and np.isfinite(deviation_minutes)
        else 0.0
    )
    gap = float(gap_hours) if gap_hours is not None and np.isfinite(gap_hours) else 0.0

    if abs_dev >= config.irregular_critical_minutes or gap >= config.irregular_critical_gap_hours:
        return SEVERITY_CRITICAL
    if abs_dev >= config.irregular_high_minutes or gap >= config.irregular_high_gap_hours:
        return SEVERITY_HIGH
    if abs_dev >= config.irregular_moderate_minutes or gap >= config.irregular_moderate_gap_hours:
        return SEVERITY_MODERATE
    return SEVERITY_MODERATE if gap > 0 else SEVERITY_LOW


def classify_forecast_severity(
    shortage_pct: float,
    config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> str:
    """Classify severity for a forecasted shortage based on shortage percentage."""
    pct = max(0.0, float(shortage_pct)) if shortage_pct is not None and np.isfinite(shortage_pct) else 0.0
    if pct >= config.forecast_critical_pct:
        return SEVERITY_CRITICAL
    if pct >= config.forecast_high_pct:
        return SEVERITY_HIGH
    if pct >= config.forecast_moderate_pct:
        return SEVERITY_MODERATE
    return SEVERITY_LOW


def _clean_text(value, default: str = "") -> str:
    """Normalize a value into a trimmed string safely."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    text = str(value).strip()
    return default if text.casefold() in {"", "nan", "none", "nat", "null"} else text


def _safe_float(value) -> Optional[float]:
    """Convert value to a finite float or return None."""
    try:
        num = float(value)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------
# PURE ALERT BUILDERS (NO DATABASE SIDE EFFECTS)
# --------------------------------------------------

def build_missed_delivery_alerts(
    schedule_eval_df: Optional[pd.DataFrame],
    detected_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> List[Dict[str, object]]:
    """Convert missed delivery rows from missed_delivery.py into alert payloads."""
    if schedule_eval_df is None or not isinstance(schedule_eval_df, pd.DataFrame) or schedule_eval_df.empty:
        return []
    if "Is_Missed" not in schedule_eval_df.columns or "Locality" not in schedule_eval_df.columns:
        return []

    det_iso = to_utc_iso(detected_at)
    missed = schedule_eval_df.loc[schedule_eval_df["Is_Missed"].fillna(False).astype(bool)]
    alerts: List[Dict[str, object]] = []

    for _, row in missed.iterrows():
        locality = _clean_text(row.get("Locality"))
        if not locality:
            continue
        sched_dt = pd.to_datetime(row.get("Scheduled_DateTime"), errors="coerce")
        sched_date = _clean_text(row.get("Scheduled_Date"))
        sched_time = _clean_text(row.get("Scheduled_Time"))
        incident_slot = sched_dt.strftime("%Y-%m-%dT%H:%M") if pd.notna(sched_dt) else f"{sched_date}T{sched_time}"
        if incident_slot == "T":
            continue

        expected_vol = _safe_float(row.get("Expected_Volume_Liters")) or 0.0
        shortage_vol = _safe_float(row.get("Shortage_Liters")) or expected_vol
        severity = classify_missed_severity(expected_vol, severity_config)

        alerts.append({
            "dedup_key": build_dedup_key(ALERT_TYPE_MISSED, locality, incident_slot),
            "locality": locality,
            "alert_type": ALERT_TYPE_MISSED,
            "severity": severity,
            "description": (
                f"Missed water tanker delivery in {locality} scheduled for "
                f"{sched_date} {sched_time} ({expected_vol:,.0f} L expected)."
            ),
            "evidence": {
                "scheduled_date": sched_date,
                "scheduled_time": sched_time,
                "expected_volume_liters": round(expected_vol, 2),
                "delivered_volume_liters": 0.0,
                "shortage_liters": round(shortage_vol, 2),
                "delivery_status": _clean_text(row.get("Delivery_Status"), "MISSED DELIVERY"),
            },
            "recommended_action": (
                f"Dispatch verification team or backup tanker to {locality} immediately "
                "and confirm tanker log status with the operator."
            ),
            "detected_at": det_iso,
        })
    return alerts


def build_short_volume_alerts(
    short_eval_df: Optional[pd.DataFrame],
    detected_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> List[Dict[str, object]]:
    """Convert short-volume rows from short_volume.py into alert payloads."""
    if short_eval_df is None or not isinstance(short_eval_df, pd.DataFrame) or short_eval_df.empty:
        return []
    if "Is_Short_Volume" not in short_eval_df.columns or "Locality" not in short_eval_df.columns:
        return []

    det_iso = to_utc_iso(detected_at)
    short_rows = short_eval_df.loc[short_eval_df["Is_Short_Volume"].fillna(False).astype(bool)]
    alerts: List[Dict[str, object]] = []

    for _, row in short_rows.iterrows():
        locality = _clean_text(row.get("Locality"))
        delivery_date = _clean_text(row.get("Delivery_Date"))
        if not locality or not delivery_date:
            continue

        expected = _safe_float(row.get("Expected_Liters")) or 0.0
        actual = _safe_float(row.get("Actual_Liters")) or 0.0
        shortage = _safe_float(row.get("Shortage_Liters")) or max(0.0, expected - actual)
        shortage_pct = _safe_float(row.get("Shortage_Percentage")) or 0.0
        severity = classify_short_volume_severity(shortage_pct, severity_config)

        alerts.append({
            "dedup_key": build_dedup_key(ALERT_TYPE_SHORT_VOLUME, locality, delivery_date),
            "locality": locality,
            "alert_type": ALERT_TYPE_SHORT_VOLUME,
            "severity": severity,
            "description": (
                f"Short-volume delivery in {locality} on {delivery_date}: "
                f"{actual:,.0f} L delivered vs {expected:,.0f} L expected "
                f"({shortage:,.0f} L short, {shortage_pct:.1f}%)."
            ),
            "evidence": {
                "delivery_date": delivery_date,
                "expected_liters": round(expected, 2),
                "actual_liters": round(actual, 2),
                "shortage_liters": round(shortage, 2),
                "shortage_percentage": round(shortage_pct, 2),
                "volume_status": _clean_text(row.get("Volume_Status"), "SHORT DELIVERY"),
            },
            "recommended_action": (
                f"Verify tanker meter reading for {locality} ({delivery_date}) and "
                f"schedule supplemental supply of ~{shortage:,.0f} L if shortage persists."
            ),
            "detected_at": det_iso,
        })
    return alerts


def build_irregular_schedule_alerts(
    irregular_eval_df: Optional[pd.DataFrame],
    detected_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
) -> List[Dict[str, object]]:
    """Convert irregular schedule rows from irregular_schedule.py into alert payloads."""
    if irregular_eval_df is None or not isinstance(irregular_eval_df, pd.DataFrame) or irregular_eval_df.empty:
        return []
    if "Is_Irregular" not in irregular_eval_df.columns or "Locality" not in irregular_eval_df.columns:
        return []

    det_iso = to_utc_iso(detected_at)
    irreg_rows = irregular_eval_df.loc[irregular_eval_df["Is_Irregular"].fillna(False).astype(bool)]
    alerts: List[Dict[str, object]] = []

    for _, row in irreg_rows.iterrows():
        locality = _clean_text(row.get("Locality"))
        actual_dt = pd.to_datetime(row.get("Actual_Delivery_Time"), errors="coerce")
        sched_dt = pd.to_datetime(row.get("Scheduled_DateTime"), errors="coerce")
        incident_dt = actual_dt if pd.notna(actual_dt) else sched_dt
        if not locality or pd.isna(incident_dt):
            continue

        incident_slot = incident_dt.strftime("%Y-%m-%dT%H:%M")
        deviation_min = _safe_float(row.get("Deviation_Minutes"))
        gap_hours = _safe_float(row.get("Gap_Hours"))
        reason = _clean_text(row.get("Detection_Reason"), "Irregular delivery schedule detected")
        severity = classify_irregular_severity(deviation_min, gap_hours, severity_config)

        alerts.append({
            "dedup_key": build_dedup_key(ALERT_TYPE_IRREGULAR, locality, incident_slot),
            "locality": locality,
            "alert_type": ALERT_TYPE_IRREGULAR,
            "severity": severity,
            "description": (
                f"Irregular delivery schedule detected in {locality} at "
                f"{incident_dt.strftime('%Y-%m-%d %H:%M')}: {reason}"
            ),
            "evidence": {
                "scheduled_datetime": sched_dt.strftime("%Y-%m-%d %H:%M") if pd.notna(sched_dt) else None,
                "actual_delivery_time": actual_dt.strftime("%Y-%m-%d %H:%M") if pd.notna(actual_dt) else None,
                "deviation_minutes": round(deviation_min, 2) if deviation_min is not None else None,
                "gap_hours": round(gap_hours, 2) if gap_hours is not None else None,
                "baseline_deviation_minutes": _safe_float(row.get("Baseline_Deviation_Minutes")),
                "baseline_gap_hours": _safe_float(row.get("Baseline_Gap_Hours")),
                "detection_reason": reason,
            },
            "recommended_action": (
                f"Review route logs and tanker dispatch timing for {locality} to address "
                "recurring delays or schedule gaps."
            ),
            "detected_at": det_iso,
        })
    return alerts


def build_forecast_shortage_alerts(
    forecast_df: Optional[pd.DataFrame],
    detected_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
    min_risk_level: str = SEVERITY_MODERATE,
) -> List[Dict[str, object]]:
    """Convert forecasted shortage rows from shortage_forecast.py into alert payloads."""
    if forecast_df is None or not isinstance(forecast_df, pd.DataFrame) or forecast_df.empty:
        return []
    required = {"Locality", "Forecast_Date", "Forecast_Shortage_Liters", "Forecast_Shortage_Percentage"}
    if not required.issubset(forecast_df.columns):
        return []

    det_iso = to_utc_iso(detected_at)
    min_rank = SEVERITY_RANK.get(min_risk_level, SEVERITY_RANK[SEVERITY_MODERATE])
    alerts: List[Dict[str, object]] = []

    for _, row in forecast_df.iterrows():
        locality = _clean_text(row.get("Locality"))
        fcast_dt = pd.to_datetime(row.get("Forecast_Date"), errors="coerce")
        if not locality or pd.isna(fcast_dt):
            continue

        fcast_date_str = fcast_dt.strftime("%Y-%m-%d")
        demand = _safe_float(row.get("Forecast_Demand_Liters")) or 0.0
        available = _safe_float(row.get("Forecast_Available_Liters")) or 0.0
        shortage = _safe_float(row.get("Forecast_Shortage_Liters")) or 0.0
        shortage_pct = _safe_float(row.get("Forecast_Shortage_Percentage")) or 0.0
        if shortage <= 0:
            continue

        severity = classify_forecast_severity(shortage_pct, severity_config)
        if SEVERITY_RANK[severity] < min_rank:
            continue

        alerts.append({
            "dedup_key": build_dedup_key(ALERT_TYPE_FORECAST, locality, fcast_date_str),
            "locality": locality,
            "alert_type": ALERT_TYPE_FORECAST,
            "severity": severity,
            "description": (
                f"Forecasted {severity.lower()}-risk water shortage in {locality} on "
                f"{fcast_date_str}: predicted shortage of {shortage:,.0f} L "
                f"({shortage_pct:.1f}% of {demand:,.0f} L demand)."
            ),
            "evidence": {
                "forecast_date": fcast_date_str,
                "forecast_demand_liters": round(demand, 2),
                "forecast_available_liters": round(available, 2),
                "forecast_shortage_liters": round(shortage, 2),
                "forecast_shortage_percentage": round(shortage_pct, 2),
                "risk_level": _clean_text(row.get("Risk_Level"), severity),
            },
            "recommended_action": (
                f"Pre-plan additional tanker capacity (~{shortage:,.0f} L) for {locality} "
                f"prior to {fcast_date_str}."
            ),
            "detected_at": det_iso,
        })
    return alerts


def build_all_alerts(
    schedule_eval_df: Optional[pd.DataFrame] = None,
    short_eval_df: Optional[pd.DataFrame] = None,
    irregular_eval_df: Optional[pd.DataFrame] = None,
    forecast_df: Optional[pd.DataFrame] = None,
    detected_at=None,
    severity_config: SeverityConfig = DEFAULT_SEVERITY_CONFIG,
    min_forecast_risk: str = SEVERITY_MODERATE,
) -> List[Dict[str, object]]:
    """Build combined alert payloads from all four JalTrace AI R2 data sources."""
    det_iso = to_utc_iso(detected_at)
    alerts: List[Dict[str, object]] = []
    alerts.extend(build_missed_delivery_alerts(schedule_eval_df, det_iso, severity_config))
    alerts.extend(build_short_volume_alerts(short_eval_df, det_iso, severity_config))
    alerts.extend(build_irregular_schedule_alerts(irregular_eval_df, det_iso, severity_config))
    alerts.extend(
        build_forecast_shortage_alerts(forecast_df, det_iso, severity_config, min_risk_level=min_forecast_risk)
    )
    return alerts


# --------------------------------------------------
# PERSISTENT SQLITE STORAGE & LIFECYCLE MANAGEMENT
# --------------------------------------------------

class AlertStore:
    """SQLite-backed persistent alert store with lifecycle and full audit trail."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        if not db_path or not isinstance(db_path, str):
            raise ValueError("db_path must be a non-empty file path string")
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self):
        """Open a transactional SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create alerts and audit history tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    dedup_key TEXT NOT NULL,
                    locality TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    description TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT,
                    action_taken_at TEXT,
                    resolved_at TEXT,
                    updated_at TEXT NOT NULL,
                    response_remarks TEXT,
                    latency_seconds REAL NOT NULL,
                    within_sla INTEGER NOT NULL,
                    CHECK (severity IN ('Critical', 'High', 'Moderate', 'Low')),
                    CHECK (status IN ('NEW', 'ACKNOWLEDGED', 'ACTION_TAKEN', 'RESOLVED'))
                )
            """)
            # Partial unique index enforces at most ONE active alert per incident key
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_active_dedup
                ON alerts (dedup_key)
                WHERE status IN ('NEW', 'ACKNOWLEDGED', 'ACTION_TAKEN')
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_alerts_filters
                ON alerts (locality, alert_type, severity, status)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alert_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    remarks TEXT,
                    actor TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_audit_alert_id
                ON alert_audit_log (alert_id, timestamp)
            """)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, object]:
        """Convert a SQLite Row into a typed alert dictionary."""
        raw_evidence = row["evidence"]
        try:
            evidence = json.loads(raw_evidence) if raw_evidence else {}
        except (TypeError, json.JSONDecodeError):
            evidence = {"raw": str(raw_evidence)}

        return {
            "alert_id": row["alert_id"],
            "dedup_key": row["dedup_key"],
            "locality": row["locality"],
            "alert_type": row["alert_type"],
            "severity": row["severity"],
            "description": row["description"],
            "evidence": evidence,
            "recommended_action": row["recommended_action"],
            "status": row["status"],
            "detected_at": row["detected_at"],
            "created_at": row["created_at"],
            "acknowledged_at": row["acknowledged_at"],
            "action_taken_at": row["action_taken_at"],
            "resolved_at": row["resolved_at"],
            "updated_at": row["updated_at"],
            "response_remarks": row["response_remarks"],
            "latency_seconds": float(row["latency_seconds"]),
            "within_sla": bool(row["within_sla"]),
        }

    def create_alert(
        self,
        alert_data: Dict[str, object],
        created_at=None,
        actor: str = "AlertEngine",
    ) -> Tuple[Dict[str, object], bool]:
        """Persist a new alert if no active alert exists for the same dedup_key.

        Returns (alert_dict, created_flag):
        - (new_alert, True) when newly inserted.
        - (existing_active_alert, False) when duplicate active alert already exists.
        """
        if not isinstance(alert_data, dict):
            raise ValueError("alert_data must be a dictionary")

        locality = _clean_text(alert_data.get("locality"))
        alert_type = _clean_text(alert_data.get("alert_type")).upper()
        severity = _clean_text(alert_data.get("severity"))
        description = _clean_text(alert_data.get("description"))
        recommended_action = _clean_text(alert_data.get("recommended_action"))
        dedup_key = _clean_text(alert_data.get("dedup_key"))

        if not locality:
            raise ValueError("locality is required")
        if alert_type not in VALID_ALERT_TYPES:
            raise ValueError(f"Invalid alert_type: {alert_type!r}. Expected one of {VALID_ALERT_TYPES}")
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity: {severity!r}. Expected one of {VALID_SEVERITIES}")
        if not description:
            raise ValueError("description is required")
        if not recommended_action:
            raise ValueError("recommended_action is required")
        if not dedup_key:
            raise ValueError("dedup_key is required")

        evidence_obj = alert_data.get("evidence", {})
        if not isinstance(evidence_obj, (dict, list)):
            evidence_obj = {"value": str(evidence_obj)}
        evidence_json = json.dumps(evidence_obj, default=str, sort_keys=True)

        created_iso = to_utc_iso(created_at)
        detected_iso = to_utc_iso(alert_data.get("detected_at", created_iso))
        latency_sec = calculate_latency_seconds(detected_iso, created_iso)
        within_sla = 1 if is_within_sla(latency_sec) else 0
        alert_id = _generate_alert_id(created_iso)
        actor_clean = _clean_text(actor, "AlertEngine")

        with self._connect() as conn:
            # Check for existing active alert sharing the same incident key
            existing = conn.execute(
                """
                SELECT * FROM alerts
                WHERE dedup_key = ? AND status IN ('NEW', 'ACKNOWLEDGED', 'ACTION_TAKEN')
                LIMIT 1
                """,
                (dedup_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_dict(existing), False

            try:
                conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, dedup_key, locality, alert_type, severity,
                        description, evidence, recommended_action, status,
                        detected_at, created_at, acknowledged_at, action_taken_at,
                        resolved_at, updated_at, response_remarks, latency_seconds, within_sla
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, NULL, ?, ?)
                    """,
                    (
                        alert_id,
                        dedup_key,
                        locality,
                        alert_type,
                        severity,
                        description,
                        evidence_json,
                        recommended_action,
                        STATUS_NEW,
                        detected_iso,
                        created_iso,
                        created_iso,
                        latency_sec,
                        within_sla,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO alert_audit_log (
                        alert_id, action, from_status, to_status, remarks, actor, timestamp
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?)
                    """,
                    (
                        alert_id,
                        "CREATED",
                        STATUS_NEW,
                        f"Alert generated (latency={latency_sec:.3f}s, within_sla={bool(within_sla)})",
                        actor_clean,
                        created_iso,
                    ),
                )
            except sqlite3.IntegrityError:
                # Concurrent insert protection via the partial unique index
                row = conn.execute(
                    """
                    SELECT * FROM alerts
                    WHERE dedup_key = ? AND status IN ('NEW', 'ACKNOWLEDGED', 'ACTION_TAKEN')
                    LIMIT 1
                    """,
                    (dedup_key,),
                ).fetchone()
                if row is not None:
                    return self._row_to_dict(row), False
                raise

            inserted = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            return self._row_to_dict(inserted), True

    def ingest_alerts(
        self,
        alerts: Iterable[Dict[str, object]],
        created_at=None,
        actor: str = "AlertEngine",
    ) -> Dict[str, object]:
        """Batch-persist alerts while deduplicating active incidents and collecting errors."""
        created_list: List[Dict[str, object]] = []
        skipped_ids: List[str] = []
        errors: List[str] = []
        total_received = 0
        batch_ts = to_utc_iso(created_at)

        for item in alerts:
            total_received += 1
            try:
                alert_dict, was_created = self.create_alert(item, created_at=batch_ts, actor=actor)
                if was_created:
                    created_list.append(alert_dict)
                else:
                    skipped_ids.append(str(alert_dict["alert_id"]))
            except Exception as exc:
                errors.append(str(exc))

        return {
            "total_received": total_received,
            "created_count": len(created_list),
            "duplicate_count": len(skipped_ids),
            "error_count": len(errors),
            "created": created_list,
            "duplicate_alert_ids": skipped_ids,
            "errors": errors,
        }

    def get_alert(self, alert_id: str) -> Optional[Dict[str, object]]:
        """Retrieve a single alert by its unique alert_id."""
        if not alert_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (str(alert_id).strip(),)
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_alerts(
        self,
        locality: Optional[str] = None,
        alert_type: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Dict[str, object]]:
        """List alerts with optional filtering by locality, type, severity, and status."""
        clauses: List[str] = []
        params: List[object] = []

        if locality is not None and _clean_text(locality):
            clauses.append("LOWER(locality) = LOWER(?)")
            params.append(_clean_text(locality))
        if alert_type is not None and _clean_text(alert_type):
            clauses.append("UPPER(alert_type) = UPPER(?)")
            params.append(_clean_text(alert_type))
        if severity is not None and _clean_text(severity):
            clauses.append("LOWER(severity) = LOWER(?)")
            params.append(_clean_text(severity))
        if status is not None and _clean_text(status):
            clauses.append("UPPER(status) = UPPER(?)")
            params.append(_clean_text(status))
        elif active_only:
            clauses.append("status IN ('NEW', 'ACKNOWLEDGED', 'ACTION_TAKEN')")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM alerts
            {where_sql}
            ORDER BY
                CASE severity
                    WHEN 'Critical' THEN 1
                    WHEN 'High' THEN 2
                    WHEN 'Moderate' THEN 3
                    ELSE 4
                END ASC,
                created_at DESC,
                alert_id DESC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def _transition_status(
        self,
        alert_id: str,
        target_status: str,
        action: str,
        actor: str = "Water Supply Officer",
        remarks: Optional[str] = None,
        timestamp=None,
    ) -> Dict[str, object]:
        """Validate and apply a lifecycle status change with audit logging."""
        aid = _clean_text(alert_id)
        if not aid:
            raise ValueError("alert_id is required")
        ts_iso = to_utc_iso(timestamp)
        actor_clean = _clean_text(actor, "Water Supply Officer")
        remarks_clean = _clean_text(remarks, "")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (aid,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Alert not found: {aid}")

            current_status = row["status"]
            allowed = ALLOWED_TRANSITIONS.get(current_status, set())
            if target_status not in allowed:
                raise ValueError(
                    f"Cannot transition alert {aid} from {current_status} to {target_status}"
                )

            updates = ["status = ?", "updated_at = ?"]
            params: List[object] = [target_status, ts_iso]

            if target_status == STATUS_ACKNOWLEDGED and row["acknowledged_at"] is None:
                updates.append("acknowledged_at = ?")
                params.append(ts_iso)
            elif target_status == STATUS_ACTION_TAKEN:
                updates.append("action_taken_at = ?")
                params.append(ts_iso)
            elif target_status == STATUS_RESOLVED:
                updates.append("resolved_at = ?")
                params.append(ts_iso)

            if remarks_clean:
                updates.append("response_remarks = ?")
                params.append(remarks_clean)

            params.append(aid)
            conn.execute(
                f"UPDATE alerts SET {', '.join(updates)} WHERE alert_id = ?",
                params,
            )
            conn.execute(
                """
                INSERT INTO alert_audit_log (
                    alert_id, action, from_status, to_status, remarks, actor, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, action, current_status, target_status, remarks_clean, actor_clean, ts_iso),
            )
            updated = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (aid,)
            ).fetchone()
            return self._row_to_dict(updated)

    def acknowledge_alert(
        self,
        alert_id: str,
        actor: str = "Water Supply Officer",
        remarks: Optional[str] = None,
        timestamp=None,
    ) -> Dict[str, object]:
        """Transition a NEW alert to ACKNOWLEDGED and record an audit entry."""
        return self._transition_status(
            alert_id,
            STATUS_ACKNOWLEDGED,
            action="ACKNOWLEDGED",
            actor=actor,
            remarks=remarks,
            timestamp=timestamp,
        )

    def record_action(
        self,
        alert_id: str,
        remarks: str,
        actor: str = "Water Supply Officer",
        timestamp=None,
    ) -> Dict[str, object]:
        """Record a response action with mandatory remarks (status -> ACTION_TAKEN)."""
        if not _clean_text(remarks):
            raise ValueError("remarks are required when recording an action")
        return self._transition_status(
            alert_id,
            STATUS_ACTION_TAKEN,
            action="ACTION_TAKEN",
            actor=actor,
            remarks=remarks,
            timestamp=timestamp,
        )

    def resolve_alert(
        self,
        alert_id: str,
        remarks: Optional[str] = None,
        actor: str = "Water Supply Officer",
        timestamp=None,
    ) -> Dict[str, object]:
        """Transition an active alert to RESOLVED and record an audit entry."""
        return self._transition_status(
            alert_id,
            STATUS_RESOLVED,
            action="RESOLVED",
            actor=actor,
            remarks=remarks,
            timestamp=timestamp,
        )

    def get_audit_history(self, alert_id: str) -> List[Dict[str, object]]:
        """Return the complete chronological audit trail for a given alert_id."""
        aid = _clean_text(alert_id)
        if not aid:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, alert_id, action, from_status, to_status, remarks, actor, timestamp
                FROM alert_audit_log
                WHERE alert_id = ?
                ORDER BY id ASC
                """,
                (aid,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_sla_summary(self, sla_seconds: float = ALERT_SLA_SECONDS) -> Dict[str, object]:
        """Compute 2-minute alert-generation SLA compliance across stored alerts."""
        return verify_sla_compliance(self.list_alerts(), sla_seconds=sla_seconds)

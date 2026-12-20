"""R1 Delivery Logging backend for JalTrace AI (HackWithAditya 2026 Phase-2).

Implements all four R1 requirements with persistent SQLite storage strictly
isolated from the R2 alert database (`data/jaltrace_r1_deliveries.db`):

1. QR-based delivery logging at household / drop-point level with automatic UTC
   timestamp, manual volume validation, unique delivery ID, and duplicate guard.
2. One-tap resident confirmation & automatic 2-hour (7,200s) overdue flagging
   without ever mutating the stored delivery timestamp.
3. Optional flow sensor reading validation, clearly distinguished from manually
   entered delivered volume (software prototype — no live hardware claims).
4. Area-wise and household-wise delivery history and KPI summaries.

Uses synthetic demo households linked to the existing 10 JalTrace AI localities.
Has zero Streamlit dependency so it can be unit-tested directly.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import math
import os
import sqlite3
from typing import Dict, Iterable, List, Optional, Tuple
import uuid
import pandas as pd

from qr_utils import build_qr_payload, parse_qr_payload

# Dedicated R1 persistent SQLite database (separate from R2 alert database)
DEFAULT_R1_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "jaltrace_r1_deliveries.db",
)

# Canonical R1 delivery confirmation statuses
STATUS_PENDING = "PENDING_CONFIRMATION"
STATUS_CONFIRMED = "CONFIRMED"
STATUS_OVERDUE = "UNCONFIRMED_OVERDUE"

STATUS_DISPLAY_LABELS = {
    STATUS_PENDING: "Pending Confirmation",
    STATUS_CONFIRMED: "Confirmed",
    STATUS_OVERDUE: "Unconfirmed / Overdue",
}

# Validation and overdue constants
OVERDUE_THRESHOLD_SECONDS = 7200.0  # 2 hours
MAX_MANUAL_VOLUME_LITERS = 50000.0
MAX_SENSOR_VOLUME_LITERS = 60000.0

# Existing JalTrace AI localities (reused from the main dataset)
EXISTING_LOCALITIES = [
    "Green Park",
    "Lake View",
    "Hill Top",
    "Old Town",
    "East Colony",
    "West Colony",
    "River Side",
    "Sunrise Nagar",
    "Market Area",
    "Central Ward",
]

# Short codes for readable synthetic household / drop-point IDs
LOCALITY_CODES = {
    "Green Park": "GP",
    "Lake View": "LV",
    "Hill Top": "HT",
    "Old Town": "OT",
    "East Colony": "EC",
    "West Colony": "WC",
    "River Side": "RS",
    "Sunrise Nagar": "SN",
    "Market Area": "MA",
    "Central Ward": "CW",
}


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def to_utc_iso(value=None) -> str:
    """Convert a datetime/Timestamp/ISO string to a UTC ISO-8601 string."""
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


def _parse_utc(value) -> datetime:
    """Parse a timestamp value into a timezone-aware UTC datetime."""
    parsed = pd.to_datetime(to_utc_iso(value), errors="coerce", utc=True)
    return parsed.to_pydatetime()


def _generate_delivery_id(delivered_at_iso: str) -> str:
    """Generate a unique human-readable delivery reference ID."""
    date_part = delivered_at_iso[:10].replace("-", "")
    return f"DEL-{date_part}-{uuid.uuid4().hex[:8].upper()}"


def _build_delivery_dedup_key(household_id: str, event_key: str) -> str:
    """Build a stable SHA-256 deduplication key for a delivery event."""
    raw = f"R1_DELIVERY|{str(household_id).strip().casefold()}|{str(event_key).strip().casefold()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def validate_manual_volume(value) -> float:
    """Validate operator-entered delivered water volume in litres."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError("Delivered water volume must be a valid number in litres.")
    if not math.isfinite(num):
        raise ValueError("Delivered water volume must be a finite number.")
    if num <= 0:
        raise ValueError("Delivered water volume must be greater than 0 litres.")
    if num > MAX_MANUAL_VOLUME_LITERS:
        raise ValueError(f"Delivered water volume cannot exceed {MAX_MANUAL_VOLUME_LITERS:,.0f} litres.")
    return round(num, 2)


def validate_optional_sensor_reading(value) -> Optional[float]:
    """Validate an optional flow sensor reading (None/blank allowed)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError("Flow sensor reading must be a valid number in litres.")
    if not math.isfinite(num):
        raise ValueError("Flow sensor reading must be a finite number.")
    if num < 0:
        raise ValueError("Flow sensor reading cannot be negative.")
    if num > MAX_SENSOR_VOLUME_LITERS:
        raise ValueError(f"Flow sensor reading cannot exceed {MAX_SENSOR_VOLUME_LITERS:,.0f} litres.")
    return round(num, 2)


def format_r1_status(status: Optional[str]) -> str:
    """Return human-friendly label for an R1 delivery status code."""
    return STATUS_DISPLAY_LABELS.get(str(status or "").strip().upper(), "Unknown")


def evaluate_delivery_status(
    delivery: Dict[str, object],
    reference_time=None,
    overdue_seconds: float = OVERDUE_THRESHOLD_SECONDS,
) -> Dict[str, object]:
    """Compute effective delivery status and elapsed time without altering stored timestamps."""
    stored_status = str(delivery.get("status", STATUS_PENDING)).strip().upper()
    delivered_dt = _parse_utc(delivery["delivered_at"])
    ref_dt = _parse_utc(reference_time) if reference_time is not None else utc_now()
    elapsed_seconds = max(0.0, (ref_dt - delivered_dt).total_seconds())

    if stored_status == STATUS_CONFIRMED or delivery.get("confirmed_at"):
        effective_status = STATUS_CONFIRMED
        is_overdue = False
        remaining_seconds = 0.0
    elif elapsed_seconds >= float(overdue_seconds):
        effective_status = STATUS_OVERDUE
        is_overdue = True
        remaining_seconds = 0.0
    else:
        effective_status = STATUS_PENDING
        is_overdue = False
        remaining_seconds = max(0.0, float(overdue_seconds) - elapsed_seconds)

    entered = float(delivery.get("entered_volume_liters", 0.0))
    sensor = delivery.get("sensor_reading_liters")
    variance = round(float(sensor) - entered, 2) if sensor is not None else None

    enriched = dict(delivery)
    enriched["effective_status"] = effective_status
    enriched["effective_status_label"] = format_r1_status(effective_status)
    enriched["elapsed_seconds"] = round(elapsed_seconds, 2)
    enriched["remaining_seconds"] = round(remaining_seconds, 2)
    enriched["is_overdue"] = is_overdue
    enriched["volume_variance_liters"] = variance
    return enriched


def build_synthetic_households(localities: Optional[Iterable[str]] = None) -> List[Dict[str, object]]:
    """Build deterministic synthetic demo households / drop points per locality."""
    locs = list(localities) if localities else list(EXISTING_LOCALITIES)
    households: List[Dict[str, object]] = []
    for idx, loc in enumerate(sorted(set(locs)), start=1):
        code = LOCALITY_CODES.get(loc, f"A{idx:02d}")
        for num, point_name, resident in [
            (1, "Drop Point A", f"Demo Household {code}-1"),
            (2, "Drop Point B", f"Demo Household {code}-2"),
        ]:
            hid = f"HH-{code}-{num:03d}"
            households.append({
                "household_id": hid,
                "locality": loc,
                "display_name": f"{loc} — {point_name}",
                "resident_label": resident,
                "qr_payload": build_qr_payload(hid, loc),
                "is_demo": 1,
            })
    return households


class DeliveryLogStore:
    """SQLite persistent store for R1 QR-logged tanker deliveries and confirmations."""

    def __init__(
        self,
        db_path: str = DEFAULT_R1_DB_PATH,
        seed_demo_households: bool = True,
    ):
        if not db_path or not isinstance(db_path, str):
            raise ValueError("db_path must be a non-empty file path string.")
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self.initialize_schema()
        if seed_demo_households:
            self.ensure_demo_households()

    @contextmanager
    def _connect(self):
        """Open a safe transactional SQLite connection with foreign keys enabled."""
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
        """Create isolated R1 tables and indexes automatically."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS households (
                    household_id TEXT PRIMARY KEY,
                    locality TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    resident_label TEXT NOT NULL,
                    qr_payload TEXT NOT NULL UNIQUE,
                    is_demo INTEGER NOT NULL DEFAULT 1
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS r1_deliveries (
                    delivery_id TEXT PRIMARY KEY,
                    dedup_key TEXT NOT NULL UNIQUE,
                    household_id TEXT NOT NULL,
                    locality TEXT NOT NULL,
                    qr_payload TEXT NOT NULL,
                    operator_label TEXT NOT NULL,
                    entered_volume_liters REAL NOT NULL,
                    sensor_reading_liters REAL,
                    sensor_attached INTEGER NOT NULL DEFAULT 0,
                    delivered_at TEXT NOT NULL,
                    confirmed_at TEXT,
                    confirmed_by TEXT,
                    status TEXT NOT NULL,
                    notes TEXT,
                    CHECK (entered_volume_liters > 0),
                    CHECK (sensor_reading_liters IS NULL OR sensor_reading_liters >= 0),
                    CHECK (status IN ('PENDING_CONFIRMATION', 'CONFIRMED', 'UNCONFIRMED_OVERDUE')),
                    FOREIGN KEY (household_id) REFERENCES households(household_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_r1_deliveries_lookup
                ON r1_deliveries (locality, household_id, delivered_at)
            """)

    def ensure_demo_households(self, localities: Optional[Iterable[str]] = None) -> int:
        """Seed synthetic demo household QR points idempotently."""
        households = build_synthetic_households(localities)
        inserted = 0
        with self._connect() as conn:
            for hh in households:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO households (
                        household_id, locality, display_name, resident_label, qr_payload, is_demo
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hh["household_id"],
                        hh["locality"],
                        hh["display_name"],
                        hh["resident_label"],
                        hh["qr_payload"],
                        hh["is_demo"],
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def list_households(self, locality: Optional[str] = None) -> List[Dict[str, object]]:
        """List registered delivery points / households."""
        with self._connect() as conn:
            if locality and str(locality).strip():
                rows = conn.execute(
                    "SELECT * FROM households WHERE LOWER(locality) = LOWER(?) ORDER BY household_id ASC",
                    (str(locality).strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM households ORDER BY locality ASC, household_id ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_household(self, household_id: str) -> Optional[Dict[str, object]]:
        """Retrieve a household by household_id."""
        hid = str(household_id or "").strip()
        if not hid:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM households WHERE household_id = ?", (hid,)
            ).fetchone()
            return dict(row) if row is not None else None

    @staticmethod
    def _row_to_delivery(row: sqlite3.Row) -> Dict[str, object]:
        return {
            "delivery_id": row["delivery_id"],
            "dedup_key": row["dedup_key"],
            "household_id": row["household_id"],
            "locality": row["locality"],
            "qr_payload": row["qr_payload"],
            "operator_label": row["operator_label"],
            "entered_volume_liters": float(row["entered_volume_liters"]),
            "sensor_reading_liters": (
                float(row["sensor_reading_liters"]) if row["sensor_reading_liters"] is not None else None
            ),
            "sensor_attached": bool(row["sensor_attached"]),
            "delivered_at": row["delivered_at"],
            "confirmed_at": row["confirmed_at"],
            "confirmed_by": row["confirmed_by"],
            "status": row["status"],
            "notes": row["notes"] or "",
            "display_name": row["display_name"] if "display_name" in row.keys() else "",
            "resident_label": row["resident_label"] if "resident_label" in row.keys() else "",
        }

    def log_delivery(
        self,
        qr_payload: str,
        entered_volume_liters,
        sensor_reading_liters=None,
        operator_label: str = "Demo Tanker Operator",
        notes: str = "",
        delivered_at=None,
        event_key: Optional[str] = None,
    ) -> Tuple[Dict[str, object], bool]:
        """Validate QR & volume and persist a new tanker drop.

        Returns (delivery_dict, created_flag). Duplicate submissions sharing the
        same household and event_key (defaults to UTC minute bucket) return
        (existing_delivery, False) instead of inserting a duplicate row.
        """
        parsed = parse_qr_payload(qr_payload)
        household = self.get_household(parsed["household_id"])
        if household is None:
            raise ValueError(f"Unknown delivery point ID in QR code: {parsed['household_id']}")
        if household["locality"].strip().casefold() != parsed["locality"].strip().casefold():
            raise ValueError("QR code area does not match the registered delivery point.")

        entered_vol = validate_manual_volume(entered_volume_liters)
        sensor_vol = validate_optional_sensor_reading(sensor_reading_liters)
        sensor_attached = 1 if sensor_vol is not None else 0

        delivered_iso = to_utc_iso(delivered_at)
        dedup_event = str(event_key).strip() if event_key and str(event_key).strip() else delivered_iso[:16]
        dedup_key = _build_delivery_dedup_key(household["household_id"], dedup_event)
        delivery_id = _generate_delivery_id(delivered_iso)
        operator_clean = str(operator_label or "").strip() or "Demo Tanker Operator"
        notes_clean = str(notes or "").strip()

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT d.*, h.display_name, h.resident_label
                FROM r1_deliveries d
                JOIN households h ON d.household_id = h.household_id
                WHERE d.dedup_key = ?
                LIMIT 1
                """,
                (dedup_key,),
            ).fetchone()
            if existing is not None:
                return evaluate_delivery_status(self._row_to_delivery(existing)), False

            conn.execute(
                """
                INSERT INTO r1_deliveries (
                    delivery_id, dedup_key, household_id, locality, qr_payload,
                    operator_label, entered_volume_liters, sensor_reading_liters,
                    sensor_attached, delivered_at, confirmed_at, confirmed_by, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    delivery_id,
                    dedup_key,
                    household["household_id"],
                    household["locality"],
                    parsed["payload"],
                    operator_clean,
                    entered_vol,
                    sensor_vol,
                    sensor_attached,
                    delivered_iso,
                    STATUS_PENDING,
                    notes_clean,
                ),
            )
            inserted = conn.execute(
                """
                SELECT d.*, h.display_name, h.resident_label
                FROM r1_deliveries d
                JOIN households h ON d.household_id = h.household_id
                WHERE d.delivery_id = ?
                """,
                (delivery_id,),
            ).fetchone()
            return evaluate_delivery_status(self._row_to_delivery(inserted)), True

    def confirm_delivery(
        self,
        delivery_id: str,
        household_id: str,
        confirmed_by: Optional[str] = None,
        confirmed_at=None,
    ) -> Dict[str, object]:
        """One-tap resident confirmation of a logged water delivery."""
        did = str(delivery_id or "").strip()
        hid = str(household_id or "").strip()
        if not did or not hid:
            raise ValueError("Both delivery_id and household_id are required.")

        conf_iso = to_utc_iso(confirmed_at)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, h.display_name, h.resident_label
                FROM r1_deliveries d
                JOIN households h ON d.household_id = h.household_id
                WHERE d.delivery_id = ?
                """,
                (did,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Delivery record not found: {did}")
            if row["household_id"] != hid:
                raise ValueError("Only the matching household can confirm receipt of this delivery.")
            if row["status"] == STATUS_CONFIRMED or row["confirmed_at"] is not None:
                raise ValueError(f"Delivery {did} has already been confirmed.")

            confirmer = str(confirmed_by or "").strip() or row["resident_label"]
            conn.execute(
                """
                UPDATE r1_deliveries
                SET status = ?, confirmed_at = ?, confirmed_by = ?
                WHERE delivery_id = ?
                """,
                (STATUS_CONFIRMED, conf_iso, confirmer, did),
            )
            updated = conn.execute(
                """
                SELECT d.*, h.display_name, h.resident_label
                FROM r1_deliveries d
                JOIN households h ON d.household_id = h.household_id
                WHERE d.delivery_id = ?
                """,
                (did,),
            ).fetchone()
            return evaluate_delivery_status(self._row_to_delivery(updated), reference_time=conf_iso)

    def refresh_overdue_statuses(
        self,
        reference_time=None,
        overdue_seconds: float = OVERDUE_THRESHOLD_SECONDS,
    ) -> int:
        """Persist UNCONFIRMED_OVERDUE status for unconfirmed deliveries past 2 hours.

        Does NOT modify stored `delivered_at` timestamps.
        """
        ref_dt = _parse_utc(reference_time) if reference_time is not None else utc_now()
        updated_count = 0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT delivery_id, delivered_at FROM r1_deliveries
                WHERE status = ? AND confirmed_at IS NULL
                """,
                (STATUS_PENDING,),
            ).fetchall()
            for r in rows:
                del_dt = _parse_utc(r["delivered_at"])
                if (ref_dt - del_dt).total_seconds() >= float(overdue_seconds):
                    conn.execute(
                        "UPDATE r1_deliveries SET status = ? WHERE delivery_id = ?",
                        (STATUS_OVERDUE, r["delivery_id"]),
                    )
                    updated_count += 1
        return updated_count

    def get_delivery(
        self,
        delivery_id: str,
        reference_time=None,
    ) -> Optional[Dict[str, object]]:
        """Retrieve a single delivery record enriched with effective overdue status."""
        did = str(delivery_id or "").strip()
        if not did:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, h.display_name, h.resident_label
                FROM r1_deliveries d
                JOIN households h ON d.household_id = h.household_id
                WHERE d.delivery_id = ?
                """,
                (did,),
            ).fetchone()
            if row is None:
                return None
            return evaluate_delivery_status(self._row_to_delivery(row), reference_time=reference_time)

    def list_deliveries(
        self,
        locality: Optional[str] = None,
        household_id: Optional[str] = None,
        date_filter: Optional[str] = None,
        status: Optional[str] = None,
        reference_time=None,
    ) -> List[Dict[str, object]]:
        """List R1 deliveries with optional area, household, date, and effective-status filters."""
        clauses: List[str] = []
        params: List[object] = []

        if locality and str(locality).strip():
            clauses.append("LOWER(d.locality) = LOWER(?)")
            params.append(str(locality).strip())
        if household_id and str(household_id).strip():
            clauses.append("d.household_id = ?")
            params.append(str(household_id).strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT d.*, h.display_name, h.resident_label
            FROM r1_deliveries d
            JOIN households h ON d.household_id = h.household_id
            {where_sql}
            ORDER BY d.delivered_at DESC, d.delivery_id DESC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: List[Dict[str, object]] = []
        target_date = None
        if date_filter is not None and str(date_filter).strip():
            parsed_d = pd.to_datetime(str(date_filter).strip(), errors="coerce")
            if pd.notna(parsed_d):
                target_date = parsed_d.strftime("%Y-%m-%d")

        target_status = str(status).strip().upper() if status and str(status).strip() else None

        for r in rows:
            item = evaluate_delivery_status(self._row_to_delivery(r), reference_time=reference_time)
            if target_date is not None:
                # Match calendar date in IST (Asia/Kolkata) or UTC prefix safely
                from ui_formatters import convert_utc_to_ist
                ist_dt = convert_utc_to_ist(item["delivered_at"])
                item_date = ist_dt.strftime("%Y-%m-%d") if ist_dt else str(item["delivered_at"])[:10]
                if item_date != target_date and str(item["delivered_at"])[:10] != target_date:
                    continue
            if target_status is not None and item["effective_status"] != target_status:
                continue
            results.append(item)

        return results


def compute_r1_kpis(deliveries: Iterable[Dict[str, object]]) -> Dict[str, object]:
    """Compute summary metrics for R1 delivery history."""
    items = list(deliveries)
    confirmed = sum(1 for d in items if d.get("effective_status") == STATUS_CONFIRMED)
    pending = sum(1 for d in items if d.get("effective_status") == STATUS_PENDING)
    overdue = sum(1 for d in items if d.get("effective_status") == STATUS_OVERDUE)
    total_vol = sum(float(d.get("entered_volume_liters", 0.0)) for d in items)
    sensor_count = sum(1 for d in items if d.get("sensor_attached"))
    areas_served = len({str(d.get("locality")) for d in items if d.get("locality")})
    households_served = len({str(d.get("household_id")) for d in items if d.get("household_id")})
    return {
        "total_deliveries": len(items),
        "confirmed_count": confirmed,
        "pending_count": pending,
        "overdue_count": overdue,
        "total_entered_liters": round(total_vol, 2),
        "sensor_attached_count": sensor_count,
        "areas_served": areas_served,
        "households_served": households_served,
    }


def get_area_history_summary(deliveries: Iterable[Dict[str, object]]) -> pd.DataFrame:
    """Aggregate R1 delivery history per area/locality."""
    items = list(deliveries)
    if not items:
        return pd.DataFrame(columns=[
            "Area", "Total Deliveries", "Confirmed", "Pending Confirmation",
            "Unconfirmed / Overdue", "Total Volume (litres)", "Sensor Readings Attached",
        ])
    df = pd.DataFrame(items)
    rows = []
    for loc, grp in df.groupby("locality", sort=True):
        rows.append({
            "Area": loc,
            "Total Deliveries": int(len(grp)),
            "Confirmed": int((grp["effective_status"] == STATUS_CONFIRMED).sum()),
            "Pending Confirmation": int((grp["effective_status"] == STATUS_PENDING).sum()),
            "Unconfirmed / Overdue": int((grp["effective_status"] == STATUS_OVERDUE).sum()),
            "Total Volume (litres)": round(float(grp["entered_volume_liters"].sum()), 1),
            "Sensor Readings Attached": int(grp["sensor_attached"].sum()),
        })
    return pd.DataFrame(rows).sort_values("Total Deliveries", ascending=False).reset_index(drop=True)


def get_household_history_summary(deliveries: Iterable[Dict[str, object]]) -> pd.DataFrame:
    """Aggregate R1 delivery history per household / drop point."""
    items = list(deliveries)
    if not items:
        return pd.DataFrame(columns=[
            "Household / Drop Point", "Household ID", "Area", "Total Deliveries",
            "Confirmed", "Pending Confirmation", "Unconfirmed / Overdue",
            "Total Volume (litres)", "Sensor Readings Attached",
        ])
    df = pd.DataFrame(items)
    rows = []
    for hid, grp in df.groupby("household_id", sort=True):
        rows.append({
            "Household / Drop Point": grp["display_name"].iloc[0] or hid,
            "Household ID": hid,
            "Area": grp["locality"].iloc[0],
            "Total Deliveries": int(len(grp)),
            "Confirmed": int((grp["effective_status"] == STATUS_CONFIRMED).sum()),
            "Pending Confirmation": int((grp["effective_status"] == STATUS_PENDING).sum()),
            "Unconfirmed / Overdue": int((grp["effective_status"] == STATUS_OVERDUE).sum()),
            "Total Volume (litres)": round(float(grp["entered_volume_liters"].sum()), 1),
            "Sensor Readings Attached": int(grp["sensor_attached"].sum()),
        })
    return pd.DataFrame(rows).sort_values(["Area", "Household ID"]).reset_index(drop=True)

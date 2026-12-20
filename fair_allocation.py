"""R3 Fair Allocation Dashboard, Equity Index, Complaints Lifecycle & Monthly PDF Report.

Implements all four R3 requirements for JalTrace AI with zero Streamlit
dependency so every calculation, SQLite operation, and PDF export can be
unit-tested directly:
1. Litres per person per day (LPCD) per household vs need.
2. Area Equity Index (0-1) computation with highlighting for areas < 0.7.
3. Water complaints lifecycle tracking from RAISED to CLOSED with dates.
4. Monthly PDF report summarising deliveries, shortages, equity, and complaints per area.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import os
import sqlite3
from typing import Any, Dict, Iterable, List, Optional
import uuid
import numpy as np
import pandas as pd

from auth_rbac import validate_choice, validate_positive_float, validate_text_input
from delivery_logging import EXISTING_LOCALITIES, build_synthetic_households

DEFAULT_R3_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "jaltrace_r3_allocation.db",
)

DEFAULT_NEED_LPCD = 55.0  # Jal Jeevan Mission standard (55 L/person/day)
EQUITY_THRESHOLD = 0.70

COMPLAINT_STATUS_RAISED = "RAISED"
COMPLAINT_STATUS_IN_PROGRESS = "IN_PROGRESS"
COMPLAINT_STATUS_RESOLVED = "RESOLVED"
COMPLAINT_STATUS_CLOSED = "CLOSED"

VALID_COMPLAINT_STATUSES = (
    COMPLAINT_STATUS_RAISED,
    COMPLAINT_STATUS_IN_PROGRESS,
    COMPLAINT_STATUS_RESOLVED,
    COMPLAINT_STATUS_CLOSED,
)

VALID_COMPLAINT_CATEGORIES = (
    "Shortage",
    "Missed Delivery",
    "Irregular Timing",
    "Contamination",
    "Other",
)

VALID_COMPLAINT_SEVERITIES = ("Low", "Moderate", "High", "Critical")


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def compute_gini(values: Iterable[float]) -> float:
    """Compute Gini coefficient in [0.0, 1.0] for non-negative values."""
    arr = np.asarray([max(0.0, float(v)) for v in values], dtype=float)
    if arr.size == 0 or np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1)
    gini = (2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


class FairAllocationStore:
    """Persistent SQLite store for R3 household allocation profiles and water complaints."""

    def __init__(
        self,
        db_path: str = DEFAULT_R3_DB_PATH,
        seed_demo_data: bool = True,
    ):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self.initialize_schema()
        if seed_demo_data:
            self.ensure_demo_households()
            self.ensure_demo_complaints()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS household_profiles (
                    household_id TEXT PRIMARY KEY,
                    locality TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    household_size INTEGER NOT NULL CHECK (household_size >= 1),
                    need_lpcd REAL NOT NULL DEFAULT 55.0 CHECK (need_lpcd > 0),
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS water_complaints (
                    complaint_id TEXT PRIMARY KEY,
                    locality TEXT NOT NULL,
                    household_id TEXT,
                    raised_by TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    raised_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    resolved_at TEXT,
                    closed_at TEXT,
                    resolution_notes TEXT,
                    assigned_to TEXT,
                    CHECK (status IN ('RAISED', 'IN_PROGRESS', 'RESOLVED', 'CLOSED'))
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_complaints_locality_status
                ON water_complaints (locality, status, raised_at DESC)
            """)

    def ensure_demo_households(self) -> int:
        """Seed household profiles matching the 20 R1 synthetic households."""
        synth = build_synthetic_households(EXISTING_LOCALITIES)
        # Deterministic household sizes (3 to 7 members)
        sizes = [4, 6, 5, 3, 7, 4, 5, 6, 4, 5]
        inserted = 0
        now_iso = utc_now_iso()
        with self._connect() as conn:
            for idx, hh in enumerate(synth):
                exists = conn.execute(
                    "SELECT household_id FROM household_profiles WHERE household_id = ?",
                    (hh["household_id"],),
                ).fetchone()
                if not exists:
                    hh_size = sizes[idx % len(sizes)]
                    conn.execute(
                        """
                        INSERT INTO household_profiles (household_id, locality, display_name, household_size, need_lpcd, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (hh["household_id"], hh["locality"], hh["display_name"], hh_size, DEFAULT_NEED_LPCD, now_iso),
                    )
                    inserted += 1
        return inserted

    def list_household_profiles(self, locality: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM household_profiles"
        params: List[Any] = []
        if locality and locality != "All":
            query += " WHERE locality = ?"
            params.append(locality)
        query += " ORDER BY locality, household_id"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def update_household_need(self, household_id: str, household_size: int, need_lpcd: float) -> Dict[str, Any]:
        size_val = int(validate_positive_float(household_size, "household_size", max_value=50))
        lpcd_val = validate_positive_float(need_lpcd, "need_lpcd", max_value=500.0)
        now_iso = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM household_profiles WHERE household_id = ?",
                (household_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Household '{household_id}' not found.")
            conn.execute(
                """
                UPDATE household_profiles
                SET household_size = ?, need_lpcd = ?, updated_at = ?
                WHERE household_id = ?
                """,
                (size_val, lpcd_val, now_iso, household_id),
            )
            updated = conn.execute(
                "SELECT * FROM household_profiles WHERE household_id = ?",
                (household_id,),
            ).fetchone()
        return dict(updated)

    def ensure_demo_complaints(self) -> int:
        """Seed realistic water complaints across localities with full lifecycle dates."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM water_complaints").fetchone()[0]
            if count > 0:
                return 0

        now = datetime.now(timezone.utc)
        demo_rows = [
            {
                "complaint_id": "CMP-20261210-A101",
                "locality": "Hill Top",
                "household_id": "HH-HT-001",
                "raised_by": "resident1",
                "category": "Shortage",
                "description": "Morning tanker delivered less than half of daily allocation for 3 days.",
                "severity": "Critical",
                "status": COMPLAINT_STATUS_RAISED,
                "raised_at": (now - timedelta(days=2)).isoformat(timespec="milliseconds"),
                "updated_at": (now - timedelta(days=2)).isoformat(timespec="milliseconds"),
                "resolved_at": None,
                "closed_at": None,
                "resolution_notes": None,
                "assigned_to": None,
            },
            {
                "complaint_id": "CMP-20261209-B202",
                "locality": "Old Town",
                "household_id": "HH-OT-002",
                "raised_by": "resident1",
                "category": "Missed Delivery",
                "description": "Evening water tanker did not arrive at Drop Point B.",
                "severity": "High",
                "status": COMPLAINT_STATUS_IN_PROGRESS,
                "raised_at": (now - timedelta(days=4)).isoformat(timespec="milliseconds"),
                "updated_at": (now - timedelta(days=3)).isoformat(timespec="milliseconds"),
                "resolved_at": None,
                "closed_at": None,
                "resolution_notes": "Backup tanker dispatched to Old Town.",
                "assigned_to": "official1",
            },
            {
                "complaint_id": "CMP-20261205-C303",
                "locality": "East Colony",
                "household_id": "HH-EC-001",
                "raised_by": "resident1",
                "category": "Irregular Timing",
                "description": "Tanker arrived 3 hours late causing queue congestion.",
                "severity": "Moderate",
                "status": COMPLAINT_STATUS_RESOLVED,
                "raised_at": (now - timedelta(days=8)).isoformat(timespec="milliseconds"),
                "updated_at": (now - timedelta(days=6)).isoformat(timespec="milliseconds"),
                "resolved_at": (now - timedelta(days=6)).isoformat(timespec="milliseconds"),
                "closed_at": None,
                "resolution_notes": "Route schedule adjusted and operator notified.",
                "assigned_to": "official1",
            },
            {
                "complaint_id": "CMP-20261202-D404",
                "locality": "Green Park",
                "household_id": "HH-GP-001",
                "raised_by": "resident1",
                "category": "Shortage",
                "description": "Low pressure at Drop Point A valve.",
                "severity": "Low",
                "status": COMPLAINT_STATUS_CLOSED,
                "raised_at": (now - timedelta(days=14)).isoformat(timespec="milliseconds"),
                "updated_at": (now - timedelta(days=11)).isoformat(timespec="milliseconds"),
                "resolved_at": (now - timedelta(days=12)).isoformat(timespec="milliseconds"),
                "closed_at": (now - timedelta(days=11)).isoformat(timespec="milliseconds"),
                "resolution_notes": "Valve repaired and confirmed by resident.",
                "assigned_to": "official1",
            },
            {
                "complaint_id": "CMP-20261204-E505",
                "locality": "River Side",
                "household_id": "HH-RS-002",
                "raised_by": "resident1",
                "category": "Contamination",
                "description": "Turbid water reported in first 100L of tanker discharge.",
                "severity": "High",
                "status": COMPLAINT_STATUS_CLOSED,
                "raised_at": (now - timedelta(days=10)).isoformat(timespec="milliseconds"),
                "updated_at": (now - timedelta(days=8)).isoformat(timespec="milliseconds"),
                "resolved_at": (now - timedelta(days=9)).isoformat(timespec="milliseconds"),
                "closed_at": (now - timedelta(days=8)).isoformat(timespec="milliseconds"),
                "resolution_notes": "Tanker flushed and chlorination verified.",
                "assigned_to": "official1",
            },
        ]

        with self._connect() as conn:
            for item in demo_rows:
                conn.execute(
                    """
                    INSERT INTO water_complaints (
                        complaint_id, locality, household_id, raised_by, category,
                        description, severity, status, raised_at, updated_at,
                        resolved_at, closed_at, resolution_notes, assigned_to
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["complaint_id"],
                        item["locality"],
                        item["household_id"],
                        item["raised_by"],
                        item["category"],
                        item["description"],
                        item["severity"],
                        item["status"],
                        item["raised_at"],
                        item["updated_at"],
                        item["resolved_at"],
                        item["closed_at"],
                        item["resolution_notes"],
                        item["assigned_to"],
                    ),
                )
        return len(demo_rows)

    def raise_complaint(
        self,
        locality: str,
        raised_by: str,
        category: str,
        description: str,
        severity: str = "Moderate",
        household_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        loc = validate_text_input(locality, "locality", min_len=2, max_len=80)
        cat = validate_choice(category, VALID_COMPLAINT_CATEGORIES, "category")
        sev = validate_choice(severity, VALID_COMPLAINT_SEVERITIES, "severity")
        desc = validate_text_input(description, "description", min_len=5, max_len=500)
        actor = validate_text_input(raised_by, "raised_by", min_len=2, max_len=64)

        now_iso = utc_now_iso()
        cid = f"CMP-{now_iso[:10].replace('-', '')}-{uuid.uuid4().hex[:6].upper()}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO water_complaints (
                    complaint_id, locality, household_id, raised_by, category,
                    description, severity, status, raised_at, updated_at,
                    resolved_at, closed_at, resolution_notes, assigned_to
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)
                """,
                (cid, loc, household_id, actor, cat, desc, sev, COMPLAINT_STATUS_RAISED, now_iso, now_iso),
            )
            row = conn.execute("SELECT * FROM water_complaints WHERE complaint_id = ?", (cid,)).fetchone()
        return dict(row)

    def update_complaint_status(
        self,
        complaint_id: str,
        new_status: str,
        resolution_notes: Optional[str] = None,
        assigned_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        status_val = validate_choice(new_status, VALID_COMPLAINT_STATUSES, "status")
        notes = validate_text_input(resolution_notes, "resolution_notes", min_len=3, max_len=500) if resolution_notes else None
        now_iso = utc_now_iso()

        with self._connect() as conn:
            row = conn.execute("SELECT * FROM water_complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
            if not row:
                raise ValueError(f"Complaint '{complaint_id}' not found.")

            resolved_at = row["resolved_at"]
            closed_at = row["closed_at"]
            if status_val == COMPLAINT_STATUS_RESOLVED and not resolved_at:
                resolved_at = now_iso
            elif status_val == COMPLAINT_STATUS_CLOSED:
                if not resolved_at:
                    resolved_at = now_iso
                if not closed_at:
                    closed_at = now_iso

            conn.execute(
                """
                UPDATE water_complaints
                SET status = ?, updated_at = ?, resolved_at = ?, closed_at = ?,
                    resolution_notes = COALESCE(?, resolution_notes),
                    assigned_to = COALESCE(?, assigned_to)
                WHERE complaint_id = ?
                """,
                (status_val, now_iso, resolved_at, closed_at, notes, assigned_to, complaint_id),
            )
            updated = conn.execute("SELECT * FROM water_complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
        return dict(updated)

    def list_complaints(
        self,
        locality: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM water_complaints WHERE 1=1"
        params: List[Any] = []
        if locality and locality != "All":
            query += " AND locality = ?"
            params.append(locality)
        if status and status != "All":
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY raised_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def compute_household_allocation(
    supply_df: pd.DataFrame,
    households: List[Dict[str, Any]],
    r1_deliveries: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Compute Litres Per Person Per Day (LPCD) per household vs need.

    Combines real R1 household deliveries (when present) with locality-level
    daily supply records so the dashboard works end-to-end with live R1 logs
    and/or CSV/simulated supply data.
    """
    if not households:
        return pd.DataFrame(columns=[
            "household_id", "locality", "display_name", "household_size",
            "need_lpcd", "daily_need_liters", "delivered_liters_per_day",
            "delivered_lpcd", "lpcd_gap", "fulfillment_pct", "allocation_status", "data_source",
        ])

    # Aggregate R1 deliveries per household if available
    r1_by_hh: Dict[str, List[float]] = {}
    if r1_deliveries:
        for d in r1_deliveries:
            hid = d.get("household_id")
            vol = float(d.get("entered_volume_liters") or 0.0)
            if hid and vol > 0:
                r1_by_hh.setdefault(hid, []).append(vol)

    # Aggregate locality supply fulfillment from supply_df
    loc_stats: Dict[str, Dict[str, float]] = {}
    if supply_df is not None and not supply_df.empty:
        grouped = supply_df.groupby("Locality", as_index=False).agg(
            planned_mean=("Planned_Liters", "mean"),
            delivered_mean=("Delivered_Liters", "mean"),
        )
        for _, row in grouped.iterrows():
            planned = float(row["planned_mean"] or 1.0)
            delivered = float(row["delivered_mean"] or 0.0)
            loc_stats[str(row["Locality"])] = {
                "ratio": delivered / max(planned, 1.0),
                "delivered_mean": delivered,
            }

    # Count households per locality to apportion locality supply proportionally
    hh_per_loc: Dict[str, int] = {}
    for hh in households:
        loc = str(hh["locality"])
        hh_per_loc[loc] = hh_per_loc.get(loc, 0) + 1

    records: List[Dict[str, Any]] = []
    for idx, hh in enumerate(households):
        hid = str(hh["household_id"])
        loc = str(hh["locality"])
        size = max(1, int(hh.get("household_size", 4)))
        need_lpcd = float(hh.get("need_lpcd", DEFAULT_NEED_LPCD))
        daily_need_l = round(size * need_lpcd, 1)

        if hid in r1_by_hh:
            delivered_l_day = round(float(np.mean(r1_by_hh[hid])), 1)
            source = "R1 Live Log"
        else:
            ratio = loc_stats.get(loc, {}).get("ratio", 0.90)
            # Slight deterministic per-household variation around locality ratio
            variation = 0.94 if (idx % 2 == 0) else 1.03
            delivered_l_day = round(daily_need_l * ratio * variation, 1)
            source = "Locality Supply"

        delivered_lpcd = round(delivered_l_day / size, 1)
        lpcd_gap = round(delivered_lpcd - need_lpcd, 1)
        fulfillment_pct = round(min(150.0, (delivered_lpcd / max(need_lpcd, 0.1)) * 100.0), 1)

        if delivered_lpcd >= need_lpcd * 0.95:
            status = "Adequate"
        elif delivered_lpcd >= need_lpcd * 0.70:
            status = "Below Need"
        else:
            status = "Critical"

        records.append({
            "household_id": hid,
            "locality": loc,
            "display_name": hh.get("display_name", hid),
            "household_size": size,
            "need_lpcd": need_lpcd,
            "daily_need_liters": daily_need_l,
            "delivered_liters_per_day": delivered_l_day,
            "delivered_lpcd": delivered_lpcd,
            "lpcd_gap": lpcd_gap,
            "fulfillment_pct": fulfillment_pct,
            "allocation_status": status,
            "data_source": source,
        })

    return pd.DataFrame(records)


def compute_area_equity_index(
    supply_df: pd.DataFrame,
    household_alloc_df: Optional[pd.DataFrame] = None,
    threshold: float = EQUITY_THRESHOLD,
) -> pd.DataFrame:
    """Compute an Equity Index (0-1) per area and flag areas below threshold (0.7).

    Equity Index = clamp(Adequacy * Equality, 0, 1), where:
      - Adequacy = min(1.0, total_delivered / total_planned)
      - Equality = 1.0 - Gini(daily_delivered_liters_in_area)
    """
    if supply_df is None or supply_df.empty:
        return pd.DataFrame(columns=[
            "Locality", "Total_Planned_L", "Total_Delivered_L", "Total_Shortage_L",
            "Avg_Fulfillment_Pct", "Adequacy_Score", "Equality_Score",
            "Equity_Index", "Below_Threshold", "Recommended_Extra_L_Day",
        ])

    rows: List[Dict[str, Any]] = []
    for loc, grp in supply_df.groupby("Locality"):
        total_planned = float(grp["Planned_Liters"].sum())
        total_delivered = float(grp["Delivered_Liters"].sum())
        total_shortage = float((grp["Planned_Liters"] - grp["Delivered_Liters"]).clip(lower=0).sum())
        num_days = max(1, len(grp))

        adequacy = min(1.0, total_delivered / max(total_planned, 1.0))
        gini = compute_gini(grp["Delivered_Liters"].tolist())
        equality = 1.0 - gini

        # Incorporate household LPCD spread if available for this locality
        if household_alloc_df is not None and not household_alloc_df.empty:
            hh_loc = household_alloc_df[household_alloc_df["locality"] == loc]
            if not hh_loc.empty:
                hh_gini = compute_gini(hh_loc["delivered_lpcd"].tolist())
                equality = 0.7 * equality + 0.3 * (1.0 - hh_gini)

        equity_idx = round(max(0.0, min(1.0, adequacy * equality)), 3)
        avg_fulfill = round(min(100.0, (total_delivered / max(total_planned, 1.0)) * 100.0), 1)
        extra_l_day = round(max(0.0, (total_planned - total_delivered) / num_days), 1)

        rows.append({
            "Locality": str(loc),
            "Total_Planned_L": int(round(total_planned)),
            "Total_Delivered_L": int(round(total_delivered)),
            "Total_Shortage_L": int(round(total_shortage)),
            "Avg_Fulfillment_Pct": avg_fulfill,
            "Adequacy_Score": round(adequacy, 3),
            "Equality_Score": round(equality, 3),
            "Equity_Index": equity_idx,
            "Below_Threshold": bool(equity_idx < threshold),
            "Recommended_Extra_L_Day": extra_l_day,
        })

    out = pd.DataFrame(rows).sort_values("Equity_Index", ascending=True).reset_index(drop=True)
    return out


def _pdf_escape(text: str) -> str:
    """Escape characters for PDF literal strings."""
    ascii_text = text.encode("latin-1", errors="replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_simple_pdf(pages_lines: List[List[str]]) -> bytes:
    """Generate a valid, zero-dependency multi-page PDF 1.4 document."""
    objects: List[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica), 4: Bold Font (Helvetica-Bold)
    # Page objects start at index 5 (each page = 2 objects: Page + Content stream)
    num_pages = max(1, len(pages_lines))
    page_ids = [5 + i * 2 for i in range(num_pages)]

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [ {kids_str} ] /Count {num_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    for i, lines in enumerate(pages_lines):
        page_obj_id = 5 + i * 2
        content_obj_id = page_obj_id + 1

        stream_cmds = ["BT", "/F2 14 Tf", "45 760 Td"]
        for line_idx, line in enumerate(lines):
            if line_idx == 0:
                stream_cmds.append(f"({_pdf_escape(line)}) Tj")
                stream_cmds.append("/F1 9.5 Tf")
                stream_cmds.append("0 -20 Td")
            else:
                stream_cmds.append(f"({_pdf_escape(line)}) Tj")
                stream_cmds.append("0 -14 Td")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_obj)

    # Assemble PDF with accurate byte offsets in xref table
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_num, obj_body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(obj_body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def generate_monthly_pdf_report(
    month_label: str,
    supply_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    complaints: List[Dict[str, Any]],
) -> bytes:
    """Generate a monthly PDF report summarising deliveries, shortages, equity, and complaints per area."""
    # Filter supply_df to selected month if Date column matches, otherwise use all available
    month_df = supply_df.copy()
    if not month_df.empty and "Date" in month_df.columns:
        dates = pd.to_datetime(month_df["Date"], errors="coerce")
        filtered = month_df[dates.dt.strftime("%Y-%m") == month_label]
        if not filtered.empty:
            month_df = filtered

    # Complaints summary per locality
    comp_by_loc: Dict[str, Dict[str, int]] = {}
    for c in complaints:
        loc = str(c.get("locality", "Unknown"))
        bucket = comp_by_loc.setdefault(loc, {"total": 0, "open": 0, "closed": 0})
        bucket["total"] += 1
        if c.get("status") in (COMPLAINT_STATUS_CLOSED, COMPLAINT_STATUS_RESOLVED):
            bucket["closed"] += 1
        else:
            bucket["open"] += 1

    total_planned = int(month_df["Planned_Liters"].sum()) if not month_df.empty else 0
    total_delivered = int(month_df["Delivered_Liters"].sum()) if not month_df.empty else 0
    total_shortage = int((month_df["Planned_Liters"] - month_df["Delivered_Liters"]).clip(lower=0).sum()) if not month_df.empty else 0
    flagged_areas = equity_df[equity_df["Below_Threshold"]]["Locality"].tolist() if not equity_df.empty else []

    lines: List[str] = [
        f"JalTrace AI - Monthly Fair Allocation Report ({month_label})",
        f"Generated UTC: {utc_now_iso()}",
        "-" * 88,
        "EXECUTIVE SUMMARY",
        f"Total Planned Supply: {total_planned:,} L | Total Delivered: {total_delivered:,} L | Total Shortage: {total_shortage:,} L",
        f"Total Complaints Logged: {len(complaints)} | Areas Below Equity Threshold (0.70): {len(flagged_areas)}",
        f"Flagged Areas (<0.70): {', '.join(flagged_areas) if flagged_areas else 'None'}",
        "-" * 88,
        "AREA-WISE DELIVERIES, SHORTAGES, EQUITY & COMPLAINTS",
        f"{'Area':<16} {'Planned(L)':>11} {'Delivered(L)':>12} {'Shortage(L)':>11} {'Equity':>7} {'Flag':>6} {'Cmp(Open/Cls)':>14}",
        "-" * 88,
    ]

    if not equity_df.empty:
        for _, row in equity_df.iterrows():
            loc = str(row["Locality"])
            c_stats = comp_by_loc.get(loc, {"total": 0, "open": 0, "closed": 0})
            flag = "LOW!" if row["Below_Threshold"] else "OK"
            cmp_str = f"{c_stats['total']} ({c_stats['open']}/{c_stats['closed']})"
            lines.append(
                f"{loc[:15]:<16} {int(row['Total_Planned_L']):>11,} {int(row['Total_Delivered_L']):>12,} "
                f"{int(row['Total_Shortage_L']):>11,} {float(row['Equity_Index']):>7.3f} {flag:>6} {cmp_str:>14}"
            )
    else:
        lines.append("No area supply records available for this period.")

    lines.append("-" * 88)
    lines.append("RECENT WATER COMPLAINTS LIFECYCLE")
    for c in complaints[:12]:
        raised = str(c.get("raised_at", ""))[:10]
        closed = str(c.get("closed_at") or "-")[:10]
        lines.append(
            f"[{c.get('status')}] {c.get('complaint_id')} | {c.get('locality')} | {c.get('category')} | Raised: {raised} | Closed: {closed}"
        )

    # Split into pages of ~44 lines each
    page_size = 44
    pages = [lines[i:i + page_size] for i in range(0, len(lines), page_size)] or [lines]
    return _build_simple_pdf(pages)

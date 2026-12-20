"""Unit tests for JalTrace AI Smart Water Alert Engine (R2 Req 6 — Stage 1).

All tests use isolated temporary SQLite databases via tempfile.TemporaryDirectory()
and never create, touch, or delete the real application database.
"""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
import pandas as pd

from alert_engine import (
    ALERT_SLA_SECONDS,
    ALERT_TYPE_FORECAST,
    ALERT_TYPE_IRREGULAR,
    ALERT_TYPE_MISSED,
    ALERT_TYPE_SHORT_VOLUME,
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
    build_dedup_key,
    build_forecast_shortage_alerts,
    build_irregular_schedule_alerts,
    build_missed_delivery_alerts,
    build_short_volume_alerts,
    calculate_latency_seconds,
    classify_forecast_severity,
    classify_irregular_severity,
    classify_missed_severity,
    classify_short_volume_severity,
    is_within_sla,
    verify_sla_compliance,
)


def _sample_alert(
    locality="Hill Top",
    alert_type=ALERT_TYPE_MISSED,
    severity=SEVERITY_CRITICAL,
    incident_key="2026-12-18T07:30",
    detected_at=None,
):
    return {
        "dedup_key": build_dedup_key(alert_type, locality, incident_key),
        "locality": locality,
        "alert_type": alert_type,
        "severity": severity,
        "description": f"{alert_type} detected in {locality} ({incident_key}).",
        "evidence": {"incident_key": incident_key, "expected_liters": 12000},
        "recommended_action": f"Verify water supply in {locality}.",
        "detected_at": detected_at or "2026-12-18T10:00:00+00:00",
    }


class TestAlertEngine(unittest.TestCase):
    """Comprehensive unit tests covering all Stage 1 AlertEngine requirements."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_alerts.db")
        self.store = AlertStore(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_01_alert_creation(self):
        """Alert creation assigns unique ID, stores all fields, UTC timestamps, and NEW status."""
        payload = _sample_alert()
        alert, created = self.store.create_alert(payload, created_at="2026-12-18T10:00:15+00:00")

        self.assertTrue(created)
        self.assertTrue(alert["alert_id"].startswith("ALT-20261218-"))
        self.assertEqual(alert["locality"], "Hill Top")
        self.assertEqual(alert["alert_type"], ALERT_TYPE_MISSED)
        self.assertEqual(alert["severity"], SEVERITY_CRITICAL)
        self.assertEqual(alert["status"], STATUS_NEW)
        self.assertEqual(alert["evidence"]["expected_liters"], 12000)
        self.assertTrue(alert["detected_at"].endswith("+00:00"))
        self.assertTrue(alert["created_at"].endswith("+00:00"))
        self.assertAlmostEqual(alert["latency_seconds"], 15.0, places=3)
        self.assertTrue(alert["within_sla"])

    def test_02_sqlite_persistence_across_reopen(self):
        """Alerts and audit history must persist after closing and reopening the SQLite DB."""
        alert, _ = self.store.create_alert(_sample_alert(), created_at="2026-12-18T10:00:05+00:00")
        alert_id = alert["alert_id"]
        self.store.acknowledge_alert(alert_id, actor="Engineer A", remarks="Checking", timestamp="2026-12-18T10:01:00+00:00")

        # Open a brand-new AlertStore instance pointing to the same database file
        reopened = AlertStore(self.db_path)
        loaded = reopened.get_alert(alert_id)
        history = reopened.get_audit_history(alert_id)

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["alert_id"], alert_id)
        self.assertEqual(loaded["status"], STATUS_ACKNOWLEDGED)
        self.assertEqual(loaded["response_remarks"], "Checking")
        self.assertEqual(len(history), 2)
        self.assertEqual([h["action"] for h in history], ["CREATED", "ACKNOWLEDGED"])

    def test_03_duplicate_active_alert_prevention(self):
        """Duplicate active incidents must not create duplicate alerts across active statuses."""
        payload = _sample_alert(incident_key="2026-12-18T07:30")
        first, created1 = self.store.create_alert(payload, created_at="2026-12-18T10:00:05+00:00")
        dup1, created2 = self.store.create_alert(payload, created_at="2026-12-18T10:00:10+00:00")

        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(first["alert_id"], dup1["alert_id"])

        # Still deduplicated after moving to ACKNOWLEDGED and ACTION_TAKEN
        self.store.acknowledge_alert(first["alert_id"])
        dup2, created3 = self.store.create_alert(payload, created_at="2026-12-18T10:02:00+00:00")
        self.assertFalse(created3)
        self.assertEqual(first["alert_id"], dup2["alert_id"])

        self.store.record_action(first["alert_id"], remarks="Backup tanker dispatched")
        batch = self.store.ingest_alerts([payload])
        self.assertEqual(batch["created_count"], 0)
        self.assertEqual(batch["duplicate_count"], 1)
        self.assertEqual(len(self.store.list_alerts()), 1)

    def test_04_different_incidents_create_separate_alerts(self):
        """Distinct dates, localities, or alert types must each create their own alert."""
        a1 = _sample_alert(locality="Hill Top", alert_type=ALERT_TYPE_MISSED, incident_key="2026-12-18T07:30")
        a2 = _sample_alert(locality="Hill Top", alert_type=ALERT_TYPE_MISSED, incident_key="2026-12-19T07:30")
        a3 = _sample_alert(locality="Old Town", alert_type=ALERT_TYPE_MISSED, incident_key="2026-12-18T07:30")
        a4 = _sample_alert(locality="Hill Top", alert_type=ALERT_TYPE_SHORT_VOLUME, incident_key="2026-12-18")

        summary = self.store.ingest_alerts([a1, a2, a3, a4])
        self.assertEqual(summary["created_count"], 4)
        self.assertEqual(summary["duplicate_count"], 0)
        self.assertEqual(summary["error_count"], 0)
        ids = [a["alert_id"] for a in self.store.list_alerts()]
        self.assertEqual(len(set(ids)), 4)

    def test_05_severity_classification_and_config(self):
        """Verify clear, explainable, and configurable severity rules."""
        self.assertEqual(classify_missed_severity(13000), SEVERITY_CRITICAL)
        self.assertEqual(classify_missed_severity(9000), SEVERITY_HIGH)
        self.assertEqual(classify_missed_severity(5000), SEVERITY_MODERATE)

        self.assertEqual(classify_short_volume_severity(30.0), SEVERITY_CRITICAL)
        self.assertEqual(classify_short_volume_severity(18.0), SEVERITY_HIGH)
        self.assertEqual(classify_short_volume_severity(8.0), SEVERITY_MODERATE)
        self.assertEqual(classify_short_volume_severity(2.0), SEVERITY_LOW)

        self.assertEqual(classify_irregular_severity(deviation_minutes=190), SEVERITY_CRITICAL)
        self.assertEqual(classify_irregular_severity(gap_hours=48.0), SEVERITY_CRITICAL)
        self.assertEqual(classify_irregular_severity(deviation_minutes=-130), SEVERITY_HIGH)
        self.assertEqual(classify_irregular_severity(deviation_minutes=70), SEVERITY_MODERATE)
        self.assertEqual(classify_irregular_severity(deviation_minutes=10, gap_hours=0), SEVERITY_LOW)

        self.assertEqual(classify_forecast_severity(26.0), SEVERITY_CRITICAL)
        self.assertEqual(classify_forecast_severity(16.0), SEVERITY_HIGH)
        self.assertEqual(classify_forecast_severity(6.0), SEVERITY_MODERATE)
        self.assertEqual(classify_forecast_severity(1.0), SEVERITY_LOW)

        # Custom configurable thresholds
        custom = SeverityConfig(missed_critical_liters=5000.0)
        self.assertEqual(classify_missed_severity(6000.0, custom), SEVERITY_CRITICAL)

    def test_06_acknowledgement(self):
        """Acknowledging a NEW alert updates status, timestamp, and remarks."""
        alert, _ = self.store.create_alert(_sample_alert(), created_at="2026-12-18T10:00:00+00:00")
        ack = self.store.acknowledge_alert(
            alert["alert_id"],
            actor="Ward Officer",
            remarks="Acknowledged, contacting driver",
            timestamp="2026-12-18T10:01:30+00:00",
        )
        self.assertEqual(ack["status"], STATUS_ACKNOWLEDGED)
        self.assertIsNotNone(ack["acknowledged_at"])
        self.assertEqual(ack["response_remarks"], "Acknowledged, contacting driver")

    def test_07_action_taken_with_remarks(self):
        """Recording action transitions to ACTION_TAKEN, mandates remarks, and allows follow-ups."""
        alert, _ = self.store.create_alert(_sample_alert(), created_at="2026-12-18T10:00:00+00:00")
        aid = alert["alert_id"]

        with self.assertRaises(ValueError):
            self.store.record_action(aid, remarks="   ")

        acted = self.store.record_action(
            aid,
            remarks="Dispatched backup tanker #4",
            actor="Depot Manager",
            timestamp="2026-12-18T10:05:00+00:00",
        )
        self.assertEqual(acted["status"], STATUS_ACTION_TAKEN)
        self.assertIsNotNone(acted["action_taken_at"])
        self.assertEqual(acted["response_remarks"], "Dispatched backup tanker #4")

        # Additional action note allowed while in ACTION_TAKEN
        acted2 = self.store.record_action(
            aid,
            remarks="Tanker #4 reached locality",
            actor="Depot Manager",
            timestamp="2026-12-18T10:30:00+00:00",
        )
        self.assertEqual(acted2["status"], STATUS_ACTION_TAKEN)
        self.assertEqual(acted2["response_remarks"], "Tanker #4 reached locality")

    def test_08_resolution_and_terminal_guard(self):
        """Resolving sets resolved_at and prevents invalid subsequent transitions."""
        alert, _ = self.store.create_alert(_sample_alert(), created_at="2026-12-18T10:00:00+00:00")
        aid = alert["alert_id"]

        resolved = self.store.resolve_alert(
            aid,
            remarks="Water delivered and confirmed",
            actor="Ward Officer",
            timestamp="2026-12-18T11:00:00+00:00",
        )
        self.assertEqual(resolved["status"], STATUS_RESOLVED)
        self.assertIsNotNone(resolved["resolved_at"])

        with self.assertRaises(ValueError):
            self.store.acknowledge_alert(aid)
        with self.assertRaises(ValueError):
            self.store.resolve_alert(aid)

    def test_09_complete_audit_history(self):
        """Every lifecycle status change must be preserved chronologically in audit history."""
        alert, _ = self.store.create_alert(_sample_alert(), created_at="2026-12-18T10:00:02+00:00")
        aid = alert["alert_id"]
        self.store.acknowledge_alert(aid, actor="Officer A", remarks="Seen", timestamp="2026-12-18T10:01:00+00:00")
        self.store.record_action(aid, actor="Officer B", remarks="Tanker sent", timestamp="2026-12-18T10:10:00+00:00")
        self.store.resolve_alert(aid, actor="Officer C", remarks="Verified", timestamp="2026-12-18T10:45:00+00:00")

        history = self.store.get_audit_history(aid)
        self.assertEqual(len(history), 4)
        self.assertEqual(
            [(h["action"], h["from_status"], h["to_status"], h["actor"]) for h in history],
            [
                ("CREATED", None, STATUS_NEW, "AlertEngine"),
                ("ACKNOWLEDGED", STATUS_NEW, STATUS_ACKNOWLEDGED, "Officer A"),
                ("ACTION_TAKEN", STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN, "Officer B"),
                ("RESOLVED", STATUS_ACTION_TAKEN, STATUS_RESOLVED, "Officer C"),
            ],
        )
        self.assertEqual(history[1]["remarks"], "Seen")
        self.assertEqual(history[2]["remarks"], "Tanker sent")
        self.assertEqual(history[3]["remarks"], "Verified")

    def test_10_alert_filtering(self):
        """Filtering by locality, type, severity, status, and active_only must work accurately."""
        a1, _ = self.store.create_alert(
            _sample_alert(locality="Hill Top", alert_type=ALERT_TYPE_MISSED, severity=SEVERITY_CRITICAL, incident_key="k1")
        )
        a2, _ = self.store.create_alert(
            _sample_alert(locality="Old Town", alert_type=ALERT_TYPE_SHORT_VOLUME, severity=SEVERITY_HIGH, incident_key="k2")
        )
        a3, _ = self.store.create_alert(
            _sample_alert(locality="Green Park", alert_type=ALERT_TYPE_FORECAST, severity=SEVERITY_MODERATE, incident_key="k3")
        )
        self.store.resolve_alert(a3["alert_id"], remarks="Handled")

        self.assertEqual(len(self.store.list_alerts(locality="hill top")), 1)
        self.assertEqual(len(self.store.list_alerts(alert_type=ALERT_TYPE_SHORT_VOLUME)), 1)
        self.assertEqual(len(self.store.list_alerts(severity=SEVERITY_CRITICAL)), 1)
        self.assertEqual(len(self.store.list_alerts(status=STATUS_RESOLVED)), 1)
        self.assertEqual(len(self.store.list_alerts(active_only=True)), 2)
        self.assertEqual(
            self.store.list_alerts(locality="Old Town", severity=SEVERITY_HIGH)[0]["alert_id"],
            a2["alert_id"],
        )

    def test_11_timestamp_latency_and_two_minute_sla(self):
        """Verify latency calculation and 120-second SLA compliance reporting."""
        det = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
        on_time = det + timedelta(seconds=119.5)
        boundary = det + timedelta(seconds=ALERT_SLA_SECONDS)
        late = det + timedelta(seconds=125.0)

        self.assertAlmostEqual(calculate_latency_seconds(det, on_time), 119.5, places=3)
        self.assertTrue(is_within_sla(calculate_latency_seconds(det, boundary)))
        self.assertFalse(is_within_sla(calculate_latency_seconds(det, late)))

        self.store.create_alert(_sample_alert(incident_key="fast", detected_at=det), created_at=on_time)
        self.store.create_alert(_sample_alert(incident_key="slow", detected_at=det), created_at=late)

        sla = self.store.get_sla_summary()
        self.assertEqual(sla["total_alerts"], 2)
        self.assertEqual(sla["within_sla_count"], 1)
        self.assertEqual(sla["exceeded_sla_count"], 1)
        self.assertFalse(sla["all_within_sla"])
        self.assertAlmostEqual(sla["max_latency_seconds"], 125.0, places=3)
        self.assertAlmostEqual(sla["avg_latency_seconds"], 122.25, places=3)

        # Empty SLA summary
        empty_sla = verify_sla_compliance([])
        self.assertEqual(empty_sla["total_alerts"], 0)
        self.assertTrue(empty_sla["all_within_sla"])

    def test_12_invalid_input_handling(self):
        """Invalid payloads, bad timestamps, missing alerts, and empty DataFrames fail safely."""
        with self.assertRaises(ValueError):
            self.store.create_alert("not-a-dict")

        bad_type = _sample_alert(alert_type="UNKNOWN_TYPE")
        with self.assertRaises(ValueError):
            self.store.create_alert(bad_type)

        bad_sev = _sample_alert(severity="EXTREME")
        with self.assertRaises(ValueError):
            self.store.create_alert(bad_sev)

        bad_ts = _sample_alert(detected_at="not-a-timestamp")
        with self.assertRaises(ValueError):
            self.store.create_alert(bad_ts)

        missing_loc = _sample_alert(locality="   ")
        with self.assertRaises(ValueError):
            self.store.create_alert(missing_loc)

        with self.assertRaises(KeyError):
            self.store.acknowledge_alert("ALT-DOES-NOT-EXIST")

        self.assertIsNone(self.store.get_alert("ALT-DOES-NOT-EXIST"))
        self.assertEqual(self.store.get_audit_history(""), [])

        # Builders gracefully accept None / empty DataFrames
        self.assertEqual(build_missed_delivery_alerts(None), [])
        self.assertEqual(build_short_volume_alerts(pd.DataFrame()), [])
        self.assertEqual(build_irregular_schedule_alerts(pd.DataFrame()), [])
        self.assertEqual(build_forecast_shortage_alerts(None), [])

    def test_13_database_isolation_and_module_builders_integration(self):
        """Two temporary DBs stay completely isolated, and all 4 builders convert cleanly."""
        other_db = os.path.join(self._tmpdir.name, "other_alerts.db")
        other_store = AlertStore(other_db)

        sched_eval = pd.DataFrame([{
            "Locality": "Hill Top",
            "Scheduled_Date": "2026-12-18",
            "Scheduled_Time": "07:30",
            "Scheduled_DateTime": pd.Timestamp("2026-12-18 07:30"),
            "Expected_Volume_Liters": 12500.0,
            "Shortage_Liters": 12500.0,
            "Delivery_Status": "MISSED DELIVERY",
            "Is_Missed": True,
        }])
        short_eval = pd.DataFrame([{
            "Locality": "Old Town",
            "Delivery_Date": "2026-12-18",
            "Expected_Liters": 10000.0,
            "Actual_Liters": 7000.0,
            "Shortage_Liters": 3000.0,
            "Shortage_Percentage": 30.0,
            "Volume_Status": "SHORT DELIVERY",
            "Is_Short_Volume": True,
        }])
        irreg_eval = pd.DataFrame([{
            "Locality": "East Colony",
            "Scheduled_DateTime": pd.Timestamp("2026-12-18 09:30"),
            "Actual_Delivery_Time": pd.Timestamp("2026-12-18 12:30"),
            "Deviation_Minutes": 180.0,
            "Gap_Hours": 27.0,
            "Baseline_Deviation_Minutes": 20.0,
            "Baseline_Gap_Hours": 24.0,
            "Is_Irregular": True,
            "Detection_Reason": "Substantially late",
        }])
        fcast_df = pd.DataFrame([{
            "Locality": "West Colony",
            "Forecast_Date": pd.Timestamp("2026-12-20"),
            "Forecast_Demand_Liters": 11000.0,
            "Forecast_Available_Liters": 8000.0,
            "Forecast_Shortage_Liters": 3000.0,
            "Forecast_Shortage_Percentage": 27.27,
            "Risk_Level": "Critical",
        }])

        det_time = utc_now() if "utc_now" in globals() else datetime.now(timezone.utc)
        payloads = build_all_alerts(sched_eval, short_eval, irreg_eval, fcast_df, detected_at=det_time)
        self.assertEqual(len(payloads), 4)

        result = self.store.ingest_alerts(payloads, created_at=det_time + timedelta(seconds=1))
        self.assertEqual(result["created_count"], 4)
        self.assertEqual(len(self.store.list_alerts()), 4)
        self.assertEqual(len(other_store.list_alerts()), 0)
        self.assertTrue(self.store.get_sla_summary()["all_within_sla"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

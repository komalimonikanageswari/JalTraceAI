"""Integration tests for Smart Water Alert & Response Centre (R2 Req 6 — Stage 2).

All tests use isolated temporary SQLite databases via tempfile.TemporaryDirectory()
and never create, touch, or modify the real application alert database
(`data/jaltrace_alerts.db`).
"""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
import pandas as pd

from alert_engine import (
    ALERT_TYPE_FORECAST,
    ALERT_TYPE_IRREGULAR,
    ALERT_TYPE_MISSED,
    ALERT_TYPE_SHORT_VOLUME,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MODERATE,
    STATUS_ACKNOWLEDGED,
    STATUS_ACTION_TAKEN,
    STATUS_NEW,
    STATUS_RESOLVED,
)
from alert_integration import (
    APP_ALERT_DB_PATH,
    AUTO_SCAN_INTERVAL_SECONDS,
    acknowledge_alert_action,
    alerts_to_dataframe,
    compute_command_centre_kpis,
    filter_alerts,
    get_alert_store,
    record_alert_action,
    resolve_alert_action,
    run_alert_scan,
    should_run_auto_scan,
)
from irregular_schedule import detect_irregular_schedules
from missed_delivery import evaluate_delivery_schedule
from short_volume import detect_short_volumes
from shortage_forecast import forecast_shortages


def _build_detector_outputs():
    """Produce genuine outputs from all four existing R2 detector/forecast modules."""
    sched_rows = []
    actual_rows = []
    start = pd.Timestamp("2026-12-01")
    for i in range(8):
        d = (start + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        # Hill Top: missed on day 6 -> creates missed alert AND 48h gap on day 7
        sched_rows.append({"Locality": "Hill Top", "Scheduled_Date": d, "Scheduled_Time": "07:30", "Planned_Liters": 12500})
        if i != 5:
            actual_rows.append({
                "Locality": "Hill Top",
                "Date": d,
                "Actual_Delivery_Time": f"{d} 07:40",
                "Delivered_Liters": 12500,
            })

        # Old Town: short-volume on day 7 (6500 / 10000 = 35% short)
        sched_rows.append({"Locality": "Old Town", "Scheduled_Date": d, "Scheduled_Time": "08:30", "Planned_Liters": 10000})
        actual_rows.append({
            "Locality": "Old Town",
            "Date": d,
            "Actual_Delivery_Time": f"{d} 08:35",
            "Delivered_Liters": 6500 if i == 6 else 10000,
        })

        # East Colony: substantially late on day 7 (+190 min)
        sched_rows.append({"Locality": "East Colony", "Scheduled_Date": d, "Scheduled_Time": "09:30", "Planned_Liters": 10000})
        delay = 190 if i == 6 else 10
        actual_rows.append({
            "Locality": "East Colony",
            "Date": d,
            "Actual_Delivery_Time": str(pd.Timestamp(f"{d} 09:30") + pd.Timedelta(minutes=delay)),
            "Delivered_Liters": 10000,
        })

    sched_df = pd.DataFrame(sched_rows)
    actual_df = pd.DataFrame(actual_rows)
    eval_df = evaluate_delivery_schedule(sched_df, actual_df, current_time=pd.Timestamp("2026-12-09 12:00"))
    short_df = detect_short_volumes(eval_df)
    irreg_df = detect_irregular_schedules(eval_df)

    # Forecast input: West Colony consistently short (7000 / 10000 = 30% -> Critical forecast)
    fcast_hist = pd.DataFrame({
        "Date": pd.date_range("2026-12-01", periods=8),
        "Locality": ["West Colony"] * 8,
        "Planned_Liters": [10000] * 8,
        "Delivered_Liters": [7000] * 8,
    })
    fcast_df = forecast_shortages(fcast_hist)
    return eval_df, short_df, irreg_df, fcast_df


class TestAlertIntegration(unittest.TestCase):
    """Integration tests verifying Stage 2 orchestration, SLA, workflow, and safety."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "nested", "test_jaltrace_alerts.db")
        self.store = get_alert_store(self.db_path)
        self.app_db_existed_before = os.path.exists(APP_ALERT_DB_PATH)

    def tearDown(self):
        self._tmpdir.cleanup()
        # Confirm tests never created the real application alert DB
        if not self.app_db_existed_before:
            self.assertFalse(os.path.exists(APP_ALERT_DB_PATH))

    def test_01_all_four_categories_generate_alerts_with_evidence(self):
        """Each of the 4 R2 modules must generate persistent alerts with evidence & actions."""
        eval_df, short_df, irreg_df, fcast_df = _build_detector_outputs()
        det = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
        cre = det + timedelta(seconds=2)

        res = run_alert_scan(
            self.store,
            schedule_eval_df=eval_df,
            short_eval_df=short_df,
            irregular_eval_df=irreg_df,
            forecast_df=fcast_df,
            detected_at=det,
            created_at=cre,
        )

        self.assertEqual(res["error_count"], 0)
        self.assertGreater(res["created_count"], 0)
        self.assertEqual(res["by_type"][ALERT_TYPE_MISSED], 1)
        self.assertEqual(res["by_type"][ALERT_TYPE_SHORT_VOLUME], 1)
        self.assertGreaterEqual(res["by_type"][ALERT_TYPE_IRREGULAR], 1)
        self.assertEqual(res["by_type"][ALERT_TYPE_FORECAST], 7)

        all_alerts = self.store.list_alerts()
        types_present = {a["alert_type"] for a in all_alerts}
        self.assertEqual(
            types_present,
            {ALERT_TYPE_MISSED, ALERT_TYPE_SHORT_VOLUME, ALERT_TYPE_IRREGULAR, ALERT_TYPE_FORECAST},
        )
        for alert in all_alerts:
            self.assertIsInstance(alert["evidence"], dict)
            self.assertTrue(len(alert["evidence"]) > 0)
            self.assertTrue(len(alert["recommended_action"].strip()) > 0)

    def test_02_repeated_scans_do_not_duplicate_active_alerts(self):
        """Repeated scans on unchanged detector outputs must create 0 duplicate active alerts."""
        eval_df, short_df, irreg_df, fcast_df = _build_detector_outputs()
        scan1 = run_alert_scan(self.store, eval_df, short_df, irreg_df, fcast_df)
        scan2 = run_alert_scan(self.store, eval_df, short_df, irreg_df, fcast_df)

        self.assertGreater(scan1["created_count"], 0)
        self.assertEqual(scan2["created_count"], 0)
        self.assertEqual(scan2["duplicate_count"], scan1["created_count"])
        self.assertEqual(len(self.store.list_alerts()), scan1["created_count"])

    def test_03_resolved_incident_can_reoccur_and_regenerate(self):
        """When an alert is resolved, the partial unique index allows re-generation on recurrence."""
        eval_df, _, _, _ = _build_detector_outputs()
        run_alert_scan(self.store, schedule_eval_df=eval_df)
        missed = self.store.list_alerts(alert_type=ALERT_TYPE_MISSED)
        self.assertEqual(len(missed), 1)
        first_id = missed[0]["alert_id"]

        resolve_alert_action(self.store, first_id, remarks="Closed initial report", actor="Officer A")
        res2 = run_alert_scan(self.store, schedule_eval_df=eval_df)
        self.assertEqual(res2["created_count"], 1)
        missed_after = self.store.list_alerts(alert_type=ALERT_TYPE_MISSED)
        self.assertEqual(len(missed_after), 2)
        self.assertEqual(sum(1 for a in missed_after if a["status"] == STATUS_RESOLVED), 1)
        self.assertEqual(sum(1 for a in missed_after if a["status"] == STATUS_NEW), 1)

    def test_04_lifecycle_mandatory_remarks_and_audit_history(self):
        """Lifecycle wrappers enforce mandatory remarks and preserve full audit trail."""
        eval_df, _, _, _ = _build_detector_outputs()
        run_alert_scan(self.store, schedule_eval_df=eval_df)
        aid = self.store.list_alerts(alert_type=ALERT_TYPE_MISSED)[0]["alert_id"]

        # Mandatory remarks enforced for action & resolve
        with self.assertRaises(ValueError):
            record_alert_action(self.store, aid, remarks="   ", actor="Officer")
        with self.assertRaises(ValueError):
            resolve_alert_action(self.store, aid, remarks="", actor="Officer")

        ack = acknowledge_alert_action(self.store, aid, actor="Engineer 1", remarks="Investigating")
        self.assertEqual(ack["status"], STATUS_ACKNOWLEDGED)

        acted = record_alert_action(self.store, aid, remarks="Backup tanker #2 sent", actor="Engineer 2")
        self.assertEqual(acted["status"], STATUS_ACTION_TAKEN)

        resolved = resolve_alert_action(self.store, aid, remarks="Supply restored", actor="Engineer 3")
        self.assertEqual(resolved["status"], STATUS_RESOLVED)

        # Terminal resolved state cannot be reopened
        with self.assertRaises(ValueError):
            acknowledge_alert_action(self.store, aid, actor="Engineer 1")

        history = self.store.get_audit_history(aid)
        self.assertEqual(
            [h["action"] for h in history],
            ["CREATED", "ACKNOWLEDGED", "ACTION_TAKEN", "RESOLVED"],
        )
        self.assertEqual(history[2]["remarks"], "Backup tanker #2 sent")
        self.assertEqual(history[3]["remarks"], "Supply restored")

    def test_05_sla_calculation_uses_actual_timestamps(self):
        """SLA latency must reflect actual detected_at vs created_at UTC timestamps."""
        eval_df, _, _, _ = _build_detector_outputs()
        det = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
        cre_ok = det + timedelta(seconds=45)
        res = run_alert_scan(self.store, schedule_eval_df=eval_df, detected_at=det, created_at=cre_ok)
        alert = self.store.list_alerts()[0]

        self.assertAlmostEqual(alert["latency_seconds"], 45.0, places=3)
        self.assertTrue(alert["within_sla"])
        self.assertTrue(res["sla_summary"]["all_within_sla"])

        # Add an over-SLA scan into a separate temp store
        slow_db = os.path.join(self._tmpdir.name, "slow.db")
        slow_store = get_alert_store(slow_db)
        cre_late = det + timedelta(seconds=150)
        slow_res = run_alert_scan(slow_store, schedule_eval_df=eval_df, detected_at=det, created_at=cre_late)
        self.assertFalse(slow_res["sla_summary"]["all_within_sla"])
        self.assertEqual(slow_res["sla_summary"]["exceeded_sla_count"], 1)

    def test_06_invalid_or_missing_detector_data_safe(self):
        """Missing, None, empty, or malformed detector outputs must not crash scan."""
        res = run_alert_scan(
            self.store,
            schedule_eval_df=None,
            short_eval_df=pd.DataFrame(),
            irregular_eval_df="not-a-dataframe",
            forecast_df=pd.DataFrame({"bad": [1, 2]}),
        )
        self.assertEqual(res["created_count"], 0)
        self.assertEqual(res["error_count"], 0)
        self.assertEqual(len(self.store.list_alerts()), 0)

    def test_07_throttle_filter_search_kpis_and_export(self):
        """Verify 30s auto-scan throttle, multi-filter + search, KPIs, and flat CSV export."""
        t0 = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(should_run_auto_scan(None, now=t0))
        self.assertFalse(should_run_auto_scan(t0.isoformat(), interval_seconds=AUTO_SCAN_INTERVAL_SECONDS, now=t0 + timedelta(seconds=15)))
        self.assertTrue(should_run_auto_scan(t0.isoformat(), interval_seconds=AUTO_SCAN_INTERVAL_SECONDS, now=t0 + timedelta(seconds=30)))

        eval_df, short_df, irreg_df, fcast_df = _build_detector_outputs()
        run_alert_scan(self.store, eval_df, short_df, irreg_df, fcast_df)
        all_alerts = self.store.list_alerts()

        kpis = compute_command_centre_kpis(all_alerts)
        self.assertEqual(kpis["total_active"], len(all_alerts))
        self.assertEqual(kpis["awaiting_ack"], len(all_alerts))
        self.assertEqual(kpis["resolved"], 0)
        self.assertGreater(kpis["critical_active"], 0)

        # Search by ID & description
        target_id = all_alerts[0]["alert_id"]
        self.assertEqual(len(filter_alerts(all_alerts, search_query=target_id)), 1)
        self.assertGreaterEqual(len(filter_alerts(all_alerts, localities=["Hill Top"])), 1)
        self.assertGreaterEqual(len(filter_alerts(all_alerts, alert_types=[ALERT_TYPE_SHORT_VOLUME])), 1)
        self.assertGreaterEqual(len(filter_alerts(all_alerts, severities=[SEVERITY_CRITICAL])), 1)

        # Flat export DataFrame contains expected columns
        flat_df = alerts_to_dataframe(all_alerts)
        self.assertEqual(len(flat_df), len(all_alerts))
        self.assertIn("Alert ID", flat_df.columns)
        self.assertIn("Within 120s SLA", flat_df.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)

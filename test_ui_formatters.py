"""Unit tests for JalTrace AI human-friendly presentation helpers."""

import os
import tempfile
import unittest
from datetime import datetime, timezone
import pandas as pd

from alert_engine import ALERT_TYPE_MISSED, SEVERITY_CRITICAL, AlertStore, build_dedup_key
from ui_formatters import (
    format_audit_history_df,
    format_clock_time,
    format_evidence_items,
    format_friendly_action,
    format_friendly_actor,
    format_friendly_alert_type,
    format_friendly_outcome,
    format_friendly_remarks,
    format_friendly_severity,
    format_friendly_status,
    format_ist_datetime,
    format_readable_date,
)


class TestUIFormatters(unittest.TestCase):
    """Tests for IST conversion, friendly labels, audit history, and safety."""

    def test_utc_to_ist_known_timestamp(self):
        """2026-12-18T23:11:27 UTC must convert to '19 Dec 2026, 4:41 AM IST'."""
        self.assertEqual(format_ist_datetime("2026-12-18T23:11:27+00:00"), "19 Dec 2026, 4:41 AM IST")
        self.assertEqual(format_ist_datetime("2026-12-18T23:11:27Z"), "19 Dec 2026, 4:41 AM IST")
        self.assertEqual(
            format_ist_datetime(datetime(2026, 12, 18, 23, 11, 27, tzinfo=timezone.utc)),
            "19 Dec 2026, 4:41 AM IST",
        )
        # Readable calendar date formatting
        self.assertEqual(format_readable_date("2026-12-12"), "12 December 2026")
        self.assertEqual(format_clock_time("07:30"), "7:30 AM")
        self.assertEqual(format_clock_time("15:05"), "3:05 PM")

    def test_missing_and_invalid_values_do_not_crash(self):
        """Missing, NaT, or invalid timestamps and actor names return safe fallbacks."""
        for bad in (None, "", "not-a-timestamp", pd.NaT, float("nan")):
            self.assertEqual(format_ist_datetime(bad), "Not recorded")
            self.assertEqual(format_readable_date(bad), "Not available")

        self.assertEqual(format_friendly_actor(None), "System — Unrecorded User")
        self.assertEqual(format_friendly_actor(""), "System — Unrecorded User")
        self.assertEqual(format_friendly_status(None), "—")
        self.assertEqual(format_friendly_remarks(None), "No remarks recorded.")

    def test_friendly_labels_mapping(self):
        """Verify consistent human-friendly status, action, severity, type, and actor labels."""
        self.assertEqual(format_friendly_status("NEW"), "New Alert")
        self.assertEqual(format_friendly_status("ACKNOWLEDGED"), "Acknowledged")
        self.assertEqual(format_friendly_status("ACTION_TAKEN"), "Action Taken")
        self.assertEqual(format_friendly_status("RESOLVED"), "Resolved")

        self.assertEqual(format_friendly_action("CREATE"), "Alert Created")
        self.assertEqual(format_friendly_action("CREATED"), "Alert Created")
        self.assertEqual(format_friendly_action("ACKNOWLEDGE"), "Alert Acknowledged")
        self.assertEqual(format_friendly_action("ACTION_TAKEN"), "Action Recorded")
        self.assertEqual(format_friendly_action("RESOLVE"), "Alert Resolved")

        self.assertEqual(format_friendly_severity("Critical"), "Immediate Attention Required")
        self.assertEqual(format_friendly_severity("High"), "High Priority")
        self.assertEqual(format_friendly_severity("Moderate"), "Needs Attention")
        self.assertEqual(format_friendly_severity("Low"), "Informational")

        self.assertEqual(format_friendly_alert_type("MISSED_DELIVERY"), "Missed Delivery")
        self.assertEqual(format_friendly_alert_type("SHORT_VOLUME"), "Short-Volume Delivery")
        self.assertEqual(format_friendly_alert_type("IRREGULAR_SCHEDULE"), "Irregular Delivery Schedule")
        self.assertEqual(format_friendly_alert_type("FORECAST_SHORTAGE"), "Forecasted Water Shortage")

        self.assertEqual(format_friendly_actor("AutoScanner"), "System — Automatic Alert Generation")
        self.assertEqual(format_friendly_actor("AlertEngine"), "System — Automatic Alert Generation")
        self.assertEqual(format_friendly_actor("ManualScan"), "Demo Operator — Manual Scan")
        self.assertEqual(format_friendly_outcome("True Positive (TP)"), "Correctly Detected Anomaly")
        self.assertEqual(format_friendly_outcome("False Positive (FP)"), "False Alert")
        self.assertEqual(format_friendly_outcome("False Negative (FN)"), "Missed Anomaly")
        self.assertEqual(format_friendly_outcome("True Negative (TN)"), "Correctly Identified Normal Delivery")

    def test_readable_evidence_items(self):
        """Evidence dictionary must render as clear label/value pairs with units."""
        ev = {
            "actual_liters": 8854,
            "expected_liters": 9605,
            "shortage_liters": 751,
            "shortage_percentage": 7.82,
            "delivery_date": "2026-12-12",
        }
        items = dict(format_evidence_items(ev, locality="Central Ward"))
        self.assertEqual(items["Actual water delivered"], "8,854 litres")
        self.assertEqual(items["Expected water supply"], "9,605 litres")
        self.assertEqual(items["Water shortage"], "751 litres")
        self.assertEqual(items["Shortage percentage"], "7.8%")
        self.assertEqual(items["Delivery date"], "12 December 2026")
        self.assertEqual(items["Area"], "Central Ward")

    def test_audit_history_friendly_labels_order_and_db_preservation(self):
        """Audit DataFrame uses friendly labels in chronological order while DB keeps UTC."""
        raw_unordered = [
            {
                "action": "ACKNOWLEDGED",
                "from_status": "NEW",
                "to_status": "ACKNOWLEDGED",
                "actor": "Water Supply Officer",
                "remarks": "Checking tanker log",
                "timestamp": "2026-12-18T23:12:00+00:00",
            },
            {
                "action": "CREATED",
                "from_status": None,
                "to_status": "NEW",
                "actor": "AutoScanner",
                "remarks": "Alert generated (latency=0.400s, within_sla=True)",
                "timestamp": "2026-12-18T23:11:27+00:00",
            },
            {
                "action": "RESOLVED",
                "from_status": "ACKNOWLEDGED",
                "to_status": "RESOLVED",
                "actor": None,
                "remarks": "Supply restored",
                "timestamp": None,
            },
        ]
        df = format_audit_history_df(raw_unordered)
        self.assertEqual(
            list(df.columns),
            [
                "Date and Time",
                "Action Performed",
                "Previous Status",
                "Current Status",
                "Updated By",
                "Official's Remarks",
            ],
        )
        # Chronological order: CREATED (23:11:27) before ACKNOWLEDGED (23:12:00), missing timestamp last
        self.assertEqual(list(df["Action Performed"]), ["Alert Created", "Alert Acknowledged", "Alert Resolved"])
        self.assertEqual(df.loc[0, "Date and Time"], "19 Dec 2026, 4:41 AM IST")
        self.assertEqual(df.loc[0, "Previous Status"], "—")
        self.assertEqual(df.loc[0, "Current Status"], "New Alert")
        self.assertEqual(df.loc[0, "Updated By"], "System — Automatic Alert Generation")
        self.assertIn("within the 2-minute target", df.loc[0, "Official's Remarks"])
        self.assertEqual(df.loc[2, "Date and Time"], "Time not recorded")
        self.assertEqual(df.loc[2, "Updated By"], "System — Unrecorded User")

        # Verify SQLite still stores UTC timestamps & SLA fields untouched
        with tempfile.TemporaryDirectory() as tmp:
            store = AlertStore(os.path.join(tmp, "t.db"))
            alert, created = store.create_alert(
                {
                    "dedup_key": build_dedup_key(ALERT_TYPE_MISSED, "Hill Top", "2026-12-18T07:30"),
                    "locality": "Hill Top",
                    "alert_type": ALERT_TYPE_MISSED,
                    "severity": SEVERITY_CRITICAL,
                    "description": "Missed delivery in Hill Top",
                    "evidence": {"expected_volume_liters": 12000},
                    "recommended_action": "Verify delivery",
                    "detected_at": "2026-12-18T23:11:00+00:00",
                },
                created_at="2026-12-18T23:11:27+00:00",
            )
            self.assertTrue(created)
            self.assertEqual(alert["status"], "NEW")
            self.assertTrue(alert["created_at"].endswith("+00:00"))
            self.assertAlmostEqual(alert["latency_seconds"], 27.0, places=3)
            self.assertTrue(alert["within_sla"])
            self.assertEqual(format_ist_datetime(alert["created_at"]), "19 Dec 2026, 4:41 AM IST")


if __name__ == "__main__":
    unittest.main(verbosity=2)

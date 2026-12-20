"""Unit tests for JalTrace AI Irregular Schedule Detection (R2 - Requirement 3)."""

import unittest
import numpy as np
import pandas as pd

from irregular_schedule import (
    STATUS_INSUFFICIENT,
    STATUS_IRREGULAR,
    STATUS_NORMAL,
    detect_irregular_schedules,
    get_irregular_schedules,
    summarize_irregular_schedules,
)
from missed_delivery import (
    STATUS_MISSED,
    STATUS_PENDING,
    evaluate_delivery_schedule,
)


def _make_daily_records(locality, start_date, time_str, delays, delivered=10000):
    """Helper to build realistic consecutive daily delivery records for tests."""
    rows = []
    start = pd.Timestamp(start_date)
    for idx, delay in enumerate(delays):
        sched = pd.Timestamp(f"{(start + pd.Timedelta(days=idx)).strftime('%Y-%m-%d')} {time_str}")
        actual = sched + pd.Timedelta(minutes=delay)
        rows.append({
            "Locality": locality,
            "Scheduled_DateTime": sched,
            "Actual_Delivery_Time": actual,
            "Delivered_Volume_Liters": delivered,
            "Delay_Minutes": max(0, delay),
        })
    return pd.DataFrame(rows)


class TestIrregularScheduleDetection(unittest.TestCase):
    """Test suite covering irregular gaps, early/late deviations, and edge cases."""

    def test_1_normal_variations_not_flagged(self):
        """Regular daily deliveries with minor jitter must NOT be flagged as irregular."""
        df = _make_daily_records(
            "Green Park",
            "2026-12-01",
            "06:00",
            delays=[10, 25, 15, 35, 20, 45, 30, 50],
        )
        evaluated = detect_irregular_schedules(df)
        irregular = get_irregular_schedules(df)

        self.assertEqual(len(evaluated), 8)
        self.assertTrue((evaluated["Schedule_Status"] == STATUS_NORMAL).all())
        self.assertTrue(irregular.empty)

    def test_2_unusual_long_gap_detected(self):
        """A 48-hour gap in a normally 24-hour daily schedule MUST be flagged."""
        rows = []
        dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-07"]
        for d in dates:
            sched = pd.Timestamp(f"{d} 08:00")
            rows.append({
                "Locality": "Hill Top",
                "Scheduled_DateTime": sched,
                "Actual_Delivery_Time": sched + pd.Timedelta(minutes=10),
                "Delivered_Volume_Liters": 10000,
            })
        df = pd.DataFrame(rows)

        irregular = get_irregular_schedules(df)
        self.assertEqual(len(irregular), 1)
        row = irregular.iloc[0]
        self.assertEqual(row["Locality"], "Hill Top")
        self.assertEqual(row["Actual_Delivery_Time"], pd.Timestamp("2026-12-07 08:10"))
        self.assertAlmostEqual(row["Gap_Hours"], 48.0, places=2)
        self.assertIn("gap", row["Detection_Reason"].lower())

    def test_3_unusual_short_gap_detected(self):
        """A sudden short 6-hour gap in a normally 24-hour schedule MUST be flagged."""
        df = _make_daily_records("Lake View", "2026-12-01", "08:00", delays=[0, 0, 0, 0, 0])
        extra = pd.DataFrame([{
            "Locality": "Lake View",
            "Scheduled_DateTime": pd.Timestamp("2026-12-05 14:00"),
            "Actual_Delivery_Time": pd.Timestamp("2026-12-05 14:00"),
            "Delivered_Volume_Liters": 10000,
        }])
        combined = pd.concat([df, extra], ignore_index=True)

        irregular = get_irregular_schedules(combined)
        self.assertEqual(len(irregular), 1)
        self.assertAlmostEqual(irregular.iloc[0]["Gap_Hours"], 6.0, places=2)
        self.assertIn("short gap", irregular.iloc[0]["Detection_Reason"].lower())

    def test_4_substantially_late_delivery_detected(self):
        """A delivery arriving far later than the area's normal pattern MUST be flagged."""
        df = _make_daily_records(
            "Old Town",
            "2026-12-01",
            "08:30",
            delays=[15, 20, 10, 25, 18, 22, 165],
        )
        irregular = get_irregular_schedules(df)

        self.assertEqual(len(irregular), 1)
        row = irregular.iloc[0]
        self.assertEqual(row["Locality"], "Old Town")
        self.assertAlmostEqual(row["Deviation_Minutes"], 165.0, places=2)
        self.assertIn("late", row["Detection_Reason"].lower())

    def test_5_substantially_early_delivery_detected(self):
        """A delivery arriving far earlier than normal MUST be flagged even if Delay_Minutes is 0."""
        df = _make_daily_records(
            "East Colony",
            "2026-12-01",
            "09:30",
            delays=[10, 15, 12, 18, 14, 16, -95],
        )
        irregular = get_irregular_schedules(df)

        self.assertEqual(len(irregular), 1)
        row = irregular.iloc[0]
        self.assertEqual(row["Locality"], "East Colony")
        self.assertAlmostEqual(row["Deviation_Minutes"], -95.0, places=2)
        self.assertIn("early", row["Detection_Reason"].lower())

    def test_6_multiple_areas_evaluated_independently(self):
        """Each area must be compared against its own baseline schedule interval."""
        # Area A: normal 24-hour daily schedule (all steady)
        area_a = _make_daily_records("Green Park", "2026-12-01", "06:00", delays=[5, 10, 8, 12, 7, 9])

        # Area B: normal 72-hour (every 3 days) schedule -> must NOT be flagged against Area A
        rows_b = []
        start = pd.Timestamp("2026-12-01 10:00")
        for i in range(6):
            sched = start + pd.Timedelta(days=i * 3)
            rows_b.append({
                "Locality": "Central Ward",
                "Scheduled_DateTime": sched,
                "Actual_Delivery_Time": sched + pd.Timedelta(minutes=15),
                "Delivered_Volume_Liters": 12000,
            })
        area_b = pd.DataFrame(rows_b)

        # Area C: normal 24-hour schedule with one large late spike (+180 min)
        area_c = _make_daily_records("River Side", "2026-12-01", "11:30", delays=[10, 12, 15, 10, 11, 180])

        combined = pd.concat([area_a, area_b, area_c], ignore_index=True)
        irregular = get_irregular_schedules(combined)
        summary = summarize_irregular_schedules(irregular)

        self.assertEqual(len(irregular), 1)
        self.assertEqual(irregular.iloc[0]["Locality"], "River Side")
        self.assertEqual(summary["total_irregular_events"], 1)
        self.assertEqual(summary["affected_areas"], 1)
        self.assertAlmostEqual(summary["average_deviation_minutes"], 180.0, places=2)

    def test_7_insufficient_history_not_flagged(self):
        """Areas with fewer than 5 deliveries must be marked Insufficient History, not irregular."""
        df = _make_daily_records("Market Area", "2026-12-01", "15:00", delays=[10, 200, 15])
        evaluated = detect_irregular_schedules(df)
        irregular = get_irregular_schedules(df)

        self.assertEqual(len(evaluated), 3)
        self.assertTrue((evaluated["Schedule_Status"] == STATUS_INSUFFICIENT).all())
        self.assertTrue(irregular.empty)
        summary = summarize_irregular_schedules(irregular)
        self.assertIsNone(summary["average_deviation_minutes"])

    def test_8_duplicates_missing_invalid_and_excluded_records(self):
        """Duplicates, invalid rows, zero volume, missed, and pending slots must be handled safely."""
        self.assertTrue(get_irregular_schedules(None).empty)
        self.assertTrue(get_irregular_schedules(pd.DataFrame()).empty)
        self.assertTrue(get_irregular_schedules(pd.DataFrame({"Locality": ["A"]})).empty)

        base = _make_daily_records("West Colony", "2026-12-01", "10:30", delays=[10, 12, 8, 14, 11, 10])
        # Duplicate an existing valid delivery (must NOT create a 0-hour short gap!)
        dup = base.iloc[[2]].copy()
        dup["Locality"] = "  west colony "
        # Add invalid/excluded records
        bad = pd.DataFrame([
            {"Locality": None, "Scheduled_DateTime": "2026-12-08 10:30", "Actual_Delivery_Time": "2026-12-08 10:40", "Delivered_Volume_Liters": 10000},
            {"Locality": "West Colony", "Scheduled_DateTime": "2026-12-08 10:30", "Actual_Delivery_Time": "not-a-date", "Delivered_Volume_Liters": 10000},
            {"Locality": "West Colony", "Scheduled_DateTime": "2026-12-08 10:30", "Actual_Delivery_Time": "2026-12-08 10:40", "Delivered_Volume_Liters": 0},
            {"Locality": "West Colony", "Scheduled_DateTime": "2026-12-09 10:30", "Actual_Delivery_Time": "2026-12-09 10:40", "Delivered_Volume_Liters": 10000, "Delivery_Status": STATUS_MISSED, "Is_Missed": True},
            {"Locality": "West Colony", "Scheduled_DateTime": "2026-12-10 10:30", "Actual_Delivery_Time": "2026-12-10 10:40", "Delivered_Volume_Liters": 10000, "Delivery_Status": STATUS_PENDING, "Is_Missed": False},
        ])
        combined = pd.concat([base, dup, bad], ignore_index=True)

        evaluated = detect_irregular_schedules(combined)
        irregular = get_irregular_schedules(combined)

        self.assertEqual(len(evaluated), 6)
        self.assertTrue(irregular.empty)

    def test_9_integration_with_missed_delivery_output(self):
        """Missed/pending slots from evaluate_delivery_schedule are excluded from irregular results."""
        scheduled_rows = []
        actual_rows = []
        start = pd.Timestamp("2026-12-01")
        for i in range(7):
            d = (start + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            scheduled_rows.append({"Locality": "Hill Top", "Scheduled_Date": d, "Scheduled_Time": "07:30", "Planned_Liters": 10000})
            if i == 4:
                continue  # Day 5 missed -> creates 48h gap on Day 6!
            delay = 10
            actual_rows.append({
                "Locality": "Hill Top",
                "Date": d,
                "Actual_Delivery_Time": f"{d} 07:{30 + delay:02d}",
                "Delivered_Liters": 10000,
            })
        # Add future not-yet-due slot
        scheduled_rows.append({"Locality": "Hill Top", "Scheduled_Date": "2026-12-09", "Scheduled_Time": "07:30", "Planned_Liters": 10000})

        eval_df = evaluate_delivery_schedule(
            pd.DataFrame(scheduled_rows),
            pd.DataFrame(actual_rows),
            current_time=pd.Timestamp("2026-12-08 12:00"),
        )
        evaluated_irreg = detect_irregular_schedules(eval_df)
        irregular = get_irregular_schedules(eval_df)

        # Only the 6 actually delivered records are evaluated (missed day 5 and pending day 9 excluded)
        self.assertEqual(len(evaluated_irreg), 6)
        # Day 6 experienced a 48h gap because Day 5 was missed
        self.assertEqual(len(irregular), 1)
        self.assertEqual(irregular.iloc[0]["Actual_Delivery_Time"], pd.Timestamp("2026-12-06 07:40"))
        self.assertAlmostEqual(irregular.iloc[0]["Gap_Hours"], 48.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

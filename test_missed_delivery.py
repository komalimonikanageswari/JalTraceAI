"""Unit tests for JalTrace AI Missed Delivery Detection (R2 - Requirement 1)."""

import unittest
import numpy as np
import pandas as pd

from missed_delivery import (
    STATUS_COMPLETED,
    STATUS_COMPLETED_LATE,
    STATUS_MISSED,
    STATUS_PENDING,
    build_schedule_and_actual_from_df,
    evaluate_delivery_schedule,
    get_missed_deliveries,
)


class TestMissedDeliveryDetection(unittest.TestCase):
    """Test suite covering all required missed-delivery scenarios and edge cases."""

    def test_1_delivery_completed_successfully_not_missed(self):
        """Delivery completed on time must NOT be marked as missed."""
        scheduled = pd.DataFrame([{
            "Locality": "Green Park",
            "Scheduled_Date": "2026-12-18",
            "Scheduled_Time": "08:00",
            "Planned_Liters": 10000,
        }])
        actual = pd.DataFrame([{
            "Locality": "Green Park",
            "Date": "2026-12-18",
            "Actual_Delivery_Time": "2026-12-18 07:55",
            "Delivered_Liters": 10000,
            "Delay_Minutes": 0,
        }])
        current_time = pd.Timestamp("2026-12-18 12:00")

        evaluated = evaluate_delivery_schedule(scheduled, actual, current_time=current_time)
        missed = get_missed_deliveries(scheduled, actual, current_time=current_time)

        self.assertEqual(len(evaluated), 1)
        self.assertEqual(evaluated.loc[0, "Delivery_Status"], STATUS_COMPLETED)
        self.assertFalse(bool(evaluated.loc[0, "Is_Missed"]))
        self.assertEqual(evaluated.loc[0, "Shortage_Liters"], 0.0)
        self.assertTrue(missed.empty)

    def test_2_delivery_not_completed_after_scheduled_time_is_missed(self):
        """Unrecorded delivery past its scheduled time MUST be marked MISSED DELIVERY."""
        scheduled = pd.DataFrame([{
            "Locality": "Hill Top",
            "Scheduled_Date": "2026-12-18",
            "Scheduled_Time": "07:30",
            "Planned_Liters": 12500,
        }])
        actual = pd.DataFrame(columns=["Locality", "Date", "Delivered_Liters"])
        current_time = pd.Timestamp("2026-12-18 09:00")

        missed = get_missed_deliveries(scheduled, actual, current_time=current_time)

        self.assertEqual(len(missed), 1)
        row = missed.iloc[0]
        self.assertEqual(row["Locality"], "Hill Top")
        self.assertEqual(row["Scheduled_Date"], "2026-12-18")
        self.assertEqual(row["Scheduled_Time"], "07:30")
        self.assertEqual(row["Expected_Volume_Liters"], 12500.0)
        self.assertEqual(row["Delivery_Status"], STATUS_MISSED)
        self.assertEqual(row["Shortage_Liters"], 12500.0)
        self.assertTrue(bool(row["Is_Missed"]))

    def test_3_delivery_not_yet_due_not_missed(self):
        """Delivery before or at its scheduled time must NOT be marked missed."""
        scheduled = pd.DataFrame([
            {
                "Locality": "Lake View",
                "Scheduled_Date": "2026-12-19",
                "Scheduled_Time": "14:00",
                "Planned_Liters": 9500,
            },
            {
                "Locality": "Central Ward",
                "Scheduled_Date": "2026-12-19",
                "Scheduled_Time": "10:00",
                "Planned_Liters": 11000,
            },
        ])
        actual = pd.DataFrame(columns=["Locality", "Date", "Delivered_Liters"])
        # Exact match for Central Ward (10:00) and strictly before Lake View (14:00)
        current_time = pd.Timestamp("2026-12-19 10:00")

        evaluated = evaluate_delivery_schedule(scheduled, actual, current_time=current_time)
        missed = get_missed_deliveries(scheduled, actual, current_time=current_time)

        self.assertEqual(len(evaluated), 2)
        self.assertTrue((evaluated["Delivery_Status"] == STATUS_PENDING).all())
        self.assertTrue((evaluated["Shortage_Liters"] == 0.0).all())
        self.assertTrue(missed.empty)

    def test_4_delivery_completed_late_not_missed(self):
        """Late recorded deliveries (same day, via Delay_Minutes, or cross-midnight) are NOT missed."""
        scheduled = pd.DataFrame([
            {
                "Locality": "Old Town",
                "Scheduled_Date": "2026-12-18",
                "Scheduled_Time": "08:30",
                "Planned_Liters": 10000,
            },
            {
                "Locality": "East Colony",
                "Scheduled_Date": "2026-12-18",
                "Scheduled_Time": "09:30",
                "Planned_Liters": 9000,
            },
            {
                "Locality": "Market Area",
                "Scheduled_Date": "2026-12-18",
                "Scheduled_Time": "22:00",
                "Planned_Liters": 8000,
            },
        ])
        actual = pd.DataFrame([
            # Late on same day with explicit Actual_Delivery_Time
            {
                "Locality": "Old Town",
                "Date": "2026-12-18",
                "Actual_Delivery_Time": "2026-12-18 11:45",
                "Delivered_Liters": 9800,
                "Delay_Minutes": 195,
            },
            # Late represented only via Delay_Minutes (no Actual_Delivery_Time)
            {
                "Locality": "East Colony",
                "Date": "2026-12-18",
                "Actual_Delivery_Time": pd.NaT,
                "Delivered_Liters": 9000,
                "Delay_Minutes": 75,
            },
            # Late delivery arriving after midnight linked by Scheduled_DateTime
            {
                "Locality": "Market Area",
                "Date": "2026-12-19",
                "Scheduled_DateTime": "2026-12-18 22:00",
                "Actual_Delivery_Time": "2026-12-19 01:15",
                "Delivered_Liters": 8000,
                "Delay_Minutes": 195,
            },
        ])
        current_time = pd.Timestamp("2026-12-19 06:00")

        evaluated = evaluate_delivery_schedule(scheduled, actual, current_time=current_time)
        missed = get_missed_deliveries(scheduled, actual, current_time=current_time)

        self.assertEqual(len(evaluated), 3)
        self.assertTrue((evaluated["Delivery_Status"] == STATUS_COMPLETED_LATE).all())
        self.assertFalse(evaluated["Is_Missed"].any())
        self.assertTrue(missed.empty)
        old_town_row = evaluated.loc[evaluated["Locality"] == "Old Town"].iloc[0]
        self.assertEqual(old_town_row["Shortage_Liters"], 200.0)

    def test_5_multiple_areas_with_different_delivery_schedules(self):
        """Evaluate multiple areas with distinct delivery times at one reference timestamp."""
        scheduled = pd.DataFrame([
            {"Locality": "Green Park", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "06:00", "Planned_Liters": 10000},
            {"Locality": "Hill Top", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "07:30", "Planned_Liters": 12000},
            {"Locality": "Old Town", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "08:30", "Planned_Liters": 11000},
            {"Locality": "West Colony", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "10:00", "Planned_Liters": 9500},
            {"Locality": "Central Ward", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "17:00", "Planned_Liters": 13000},
        ])
        actual = pd.DataFrame([
            # Green Park: completed on time
            {"Locality": "Green Park", "Date": "2026-12-19", "Actual_Delivery_Time": "2026-12-19 06:00", "Delivered_Liters": 10000},
            # Old Town: completed late
            {"Locality": "Old Town", "Date": "2026-12-19", "Actual_Delivery_Time": "2026-12-19 09:45", "Delivered_Liters": 11000},
            # Hill Top: missing (past due -> MISSED)
            # West Colony: missing (past due -> MISSED)
            # Central Ward: missing (not yet due -> PENDING)
        ])
        current_time = pd.Timestamp("2026-12-19 12:00")

        evaluated = evaluate_delivery_schedule(scheduled, actual, current_time=current_time)
        status_by_area = dict(zip(evaluated["Locality"], evaluated["Delivery_Status"]))
        missed = get_missed_deliveries(scheduled, actual, current_time=current_time)

        self.assertEqual(status_by_area["Green Park"], STATUS_COMPLETED)
        self.assertEqual(status_by_area["Hill Top"], STATUS_MISSED)
        self.assertEqual(status_by_area["Old Town"], STATUS_COMPLETED_LATE)
        self.assertEqual(status_by_area["West Colony"], STATUS_MISSED)
        self.assertEqual(status_by_area["Central Ward"], STATUS_PENDING)
        self.assertEqual(len(missed), 2)
        self.assertEqual(set(missed["Locality"]), {"Hill Top", "West Colony"})
        self.assertEqual(missed["Shortage_Liters"].sum(), 21500.0)

    def test_duplicate_schedule_and_area_normalization(self):
        """Duplicate schedule records and case/whitespace variations must not duplicate alerts."""
        scheduled = pd.DataFrame([
            {"Locality": "Hill Top", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "07:30", "Planned_Liters": 12000},
            {"Locality": "  hill top ", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "07:30", "Planned_Liters": 12000},
            {"Locality": "River Side", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "11:30", "Planned_Liters": 9000},
        ])
        actual = pd.DataFrame([
            # Case/whitespace mismatch should still match River Side cleanly
            {"Locality": "  river side", "Date": "2026-12-18", "Delivered_Liters": 9000},
        ])
        missed = get_missed_deliveries(scheduled, actual, current_time=pd.Timestamp("2026-12-18 18:00"))

        self.assertEqual(len(missed), 1)
        self.assertEqual(missed.iloc[0]["Locality"], "Hill Top")

    def test_missing_values_and_invalid_records_handled_safely(self):
        """Missing, NaN, zero-volume, or malformed rows must not crash or falsely mark completed."""
        self.assertTrue(get_missed_deliveries(None, None).empty)
        self.assertTrue(get_missed_deliveries(pd.DataFrame(), pd.DataFrame()).empty)

        scheduled = pd.DataFrame([
            # Valid missed delivery
            {"Locality": "East Colony", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "09:30", "Planned_Liters": 10000},
            # Invalid: missing area
            {"Locality": None, "Scheduled_Date": "2026-12-18", "Scheduled_Time": "09:30", "Planned_Liters": 10000},
            # Invalid: bad date
            {"Locality": "Old Town", "Scheduled_Date": "not-a-date", "Scheduled_Time": "09:30", "Planned_Liters": 10000},
            # Invalid: NaN planned liters
            {"Locality": "Lake View", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "09:30", "Planned_Liters": np.nan},
            # Invalid: negative planned liters
            {"Locality": "West Colony", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "09:30", "Planned_Liters": -500},
        ])
        actual = pd.DataFrame([
            # Zero delivered liters must NOT count as a completed delivery
            {"Locality": "East Colony", "Date": "2026-12-18", "Delivered_Liters": 0},
            # NaN delivered liters must NOT count as a completed delivery
            {"Locality": "East Colony", "Date": "2026-12-18", "Delivered_Liters": np.nan},
        ])
        missed = get_missed_deliveries(scheduled, actual, current_time=pd.Timestamp("2026-12-18 12:00"))

        self.assertEqual(len(missed), 1)
        self.assertEqual(missed.iloc[0]["Locality"], "East Colony")
        self.assertEqual(missed.iloc[0]["Shortage_Liters"], 10000.0)

    def test_multiple_slots_same_area_same_day(self):
        """One actual delivery for an area with two same-day slots should fulfill only one slot."""
        scheduled = pd.DataFrame([
            {"Locality": "Sunrise Nagar", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "07:00", "Planned_Liters": 8000},
            {"Locality": "Sunrise Nagar", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "17:00", "Planned_Liters": 8000},
        ])
        actual = pd.DataFrame([
            {"Locality": "Sunrise Nagar", "Date": "2026-12-18", "Actual_Delivery_Time": "2026-12-18 07:05", "Delivered_Liters": 8000},
        ])
        missed = get_missed_deliveries(scheduled, actual, current_time=pd.Timestamp("2026-12-18 20:00"))

        self.assertEqual(len(missed), 1)
        self.assertEqual(missed.iloc[0]["Scheduled_Time"], "17:00")

    def test_synthetic_demo_builder_produces_all_statuses_without_duplicates(self):
        """Verify build_schedule_and_actual_from_df integrates cleanly with app.py schema."""
        ref_time = pd.Timestamp("2026-12-19 03:30")
        dates = pd.date_range(end=ref_time.normalize(), periods=10)
        rows = []
        for d in dates:
            for loc in ["Hill Top", "Old Town", "East Colony", "West Colony", "River Side", "Green Park"]:
                rows.append({
                    "Date": d,
                    "Locality": loc,
                    "Planned_Liters": 10000,
                    "Delivered_Liters": 9500,
                    "Delay_Minutes": 0 if loc == "Green Park" else 35,
                })
        base_df = pd.DataFrame(rows)

        sched_df, actual_df = build_schedule_and_actual_from_df(
            base_df,
            use_synthetic_demo=True,
            reference_time=ref_time,
        )
        evaluated = evaluate_delivery_schedule(sched_df, actual_df, current_time=ref_time)
        statuses = set(evaluated["Delivery_Status"].unique())

        self.assertIn(STATUS_MISSED, statuses)
        self.assertIn(STATUS_PENDING, statuses)
        self.assertIn(STATUS_COMPLETED, statuses)
        self.assertIn(STATUS_COMPLETED_LATE, statuses)
        # Ensure zero duplicate (Locality, Scheduled_DateTime) pairs
        dupes = evaluated.duplicated(subset=["Locality", "Scheduled_DateTime"]).sum()
        self.assertEqual(int(dupes), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

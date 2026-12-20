"""Unit tests for JalTrace AI Short-Volume Detection (R2 - Requirement 2)."""

import unittest
import numpy as np
import pandas as pd

from missed_delivery import (
    STATUS_MISSED,
    STATUS_PENDING,
    evaluate_delivery_schedule,
)
from short_volume import (
    STATUS_EXACT,
    STATUS_OVER,
    STATUS_SHORT,
    detect_short_volumes,
    get_short_deliveries,
    summarize_short_volumes,
)


class TestShortVolumeDetection(unittest.TestCase):
    """Test suite covering short-volume detection rules and edge cases."""

    def test_1_normal_short_delivery(self):
        """Delivery below expected volume must be marked SHORT DELIVERY with accurate shortage."""
        df = pd.DataFrame([{
            "Locality": "Hill Top",
            "Delivery_Date": "2026-12-18",
            "Expected_Liters": 10000,
            "Actual_Liters": 7500,
        }])

        evaluated = detect_short_volumes(df)
        short = get_short_deliveries(df)

        self.assertEqual(len(evaluated), 1)
        self.assertEqual(len(short), 1)
        row = short.iloc[0]
        self.assertEqual(row["Locality"], "Hill Top")
        self.assertEqual(row["Delivery_Date"], "2026-12-18")
        self.assertEqual(row["Expected_Liters"], 10000.0)
        self.assertEqual(row["Actual_Liters"], 7500.0)
        self.assertEqual(row["Shortage_Liters"], 2500.0)
        self.assertAlmostEqual(row["Shortage_Percentage"], 25.0, places=4)
        self.assertEqual(row["Volume_Status"], STATUS_SHORT)
        self.assertTrue(bool(row["Is_Short_Volume"]))

    def test_2_exact_delivery_not_short(self):
        """Fully delivered quantity must NOT be classified as short."""
        df = pd.DataFrame([{
            "Locality": "Green Park",
            "Delivery_Date": "2026-12-18",
            "Expected_Liters": 12000,
            "Actual_Liters": 12000,
        }])

        evaluated = detect_short_volumes(df)
        short = get_short_deliveries(df)

        self.assertEqual(len(evaluated), 1)
        self.assertEqual(evaluated.loc[0, "Volume_Status"], STATUS_EXACT)
        self.assertFalse(bool(evaluated.loc[0, "Is_Short_Volume"]))
        self.assertEqual(evaluated.loc[0, "Shortage_Liters"], 0.0)
        self.assertEqual(evaluated.loc[0, "Shortage_Percentage"], 0.0)
        self.assertTrue(short.empty)

    def test_3_over_delivery_not_short(self):
        """Over-delivered quantity must NOT be classified as short."""
        df = pd.DataFrame([{
            "Locality": "Lake View",
            "Delivery_Date": "2026-12-18",
            "Expected_Liters": 9000,
            "Actual_Liters": 9600,
        }])

        evaluated = detect_short_volumes(df)
        short = get_short_deliveries(df)

        self.assertEqual(len(evaluated), 1)
        self.assertEqual(evaluated.loc[0, "Volume_Status"], STATUS_OVER)
        self.assertFalse(bool(evaluated.loc[0, "Is_Short_Volume"]))
        self.assertEqual(evaluated.loc[0, "Shortage_Liters"], 0.0)
        self.assertEqual(evaluated.loc[0, "Shortage_Percentage"], 0.0)
        self.assertTrue(short.empty)

    def test_4_missed_and_zero_deliveries_not_short(self):
        """Missed deliveries, pending slots, and zero-litre records must NOT be short."""
        df = pd.DataFrame([
            # Zero actual litres without upstream status
            {
                "Locality": "Old Town",
                "Delivery_Date": "2026-12-18",
                "Expected_Liters": 10000,
                "Actual_Liters": 0,
                "Delivery_Status": "Completed",
                "Is_Missed": False,
            },
            # Explicitly flagged missed delivery
            {
                "Locality": "East Colony",
                "Delivery_Date": "2026-12-18",
                "Expected_Liters": 11000,
                "Actual_Liters": 0,
                "Delivery_Status": STATUS_MISSED,
                "Is_Missed": True,
            },
            # Missed flag set even if positive number were erroneously present
            {
                "Locality": "West Colony",
                "Delivery_Date": "2026-12-18",
                "Expected_Liters": 9500,
                "Actual_Liters": 5000,
                "Delivery_Status": STATUS_MISSED,
                "Is_Missed": True,
            },
            # Upcoming not-yet-due delivery
            {
                "Locality": "River Side",
                "Delivery_Date": "2026-12-20",
                "Expected_Liters": 8500,
                "Actual_Liters": 0,
                "Delivery_Status": STATUS_PENDING,
                "Is_Missed": False,
            },
        ])

        evaluated = detect_short_volumes(df)
        short = get_short_deliveries(df)

        self.assertTrue(evaluated.empty)
        self.assertTrue(short.empty)
        summary = summarize_short_volumes(short)
        self.assertEqual(summary["total_short_deliveries"], 0)
        self.assertEqual(summary["total_shortage_liters"], 0.0)
        self.assertEqual(summary["affected_areas"], 0)
        self.assertEqual(summary["average_shortage_percentage"], 0.0)

    def test_5_multiple_areas_and_summary_kpis(self):
        """Evaluate multiple areas and verify exact KPI aggregation."""
        df = pd.DataFrame([
            # Short: 2000 L / 10000 L = 20%
            {"Locality": "Hill Top", "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": 8000},
            # Short: 4000 L / 10000 L = 40% (same area, second short delivery)
            {"Locality": "Hill Top", "Delivery_Date": "2026-12-17", "Expected_Liters": 10000, "Actual_Liters": 6000},
            # Short: 1500 L / 15000 L = 10%
            {"Locality": "Old Town", "Delivery_Date": "2026-12-18", "Expected_Liters": 15000, "Actual_Liters": 13500},
            # Exact (excluded from short summary)
            {"Locality": "Green Park", "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": 10000},
            # Over-delivery (excluded from short summary)
            {"Locality": "Lake View", "Delivery_Date": "2026-12-18", "Expected_Liters": 9000, "Actual_Liters": 9500},
            # Missed/zero (excluded from short summary)
            {"Locality": "East Colony", "Delivery_Date": "2026-12-18", "Expected_Liters": 11000, "Actual_Liters": 0, "Is_Missed": True},
        ])

        short = get_short_deliveries(df)
        summary = summarize_short_volumes(short)

        self.assertEqual(len(short), 3)
        self.assertEqual(set(short["Locality"]), {"Hill Top", "Old Town"})
        self.assertEqual(summary["total_short_deliveries"], 3)
        self.assertEqual(summary["total_shortage_liters"], 7500.0)
        self.assertEqual(summary["affected_areas"], 2)
        self.assertAlmostEqual(summary["average_shortage_percentage"], (20.0 + 40.0 + 10.0) / 3.0, places=4)

    def test_6_invalid_and_missing_values_handled_safely(self):
        """Missing, non-numeric, infinite, negative, zero expected, and bad dates must not crash."""
        self.assertTrue(get_short_deliveries(None).empty)
        self.assertTrue(get_short_deliveries(pd.DataFrame()).empty)
        self.assertTrue(get_short_deliveries(pd.DataFrame({"Locality": ["A"]})).empty)

        df = pd.DataFrame([
            # Valid short delivery (should survive)
            {"Locality": "Central Ward", "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": 8500},
            # Missing area
            {"Locality": None, "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": 8000},
            # Invalid date
            {"Locality": "Old Town", "Delivery_Date": "invalid-date", "Expected_Liters": 10000, "Actual_Liters": 8000},
            # Zero expected litres
            {"Locality": "Hill Top", "Delivery_Date": "2026-12-18", "Expected_Liters": 0, "Actual_Liters": 500},
            # Negative expected litres
            {"Locality": "Lake View", "Delivery_Date": "2026-12-18", "Expected_Liters": -1000, "Actual_Liters": 500},
            # Negative actual litres
            {"Locality": "East Colony", "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": -200},
            # NaN expected / actual
            {"Locality": "West Colony", "Delivery_Date": "2026-12-18", "Expected_Liters": np.nan, "Actual_Liters": 5000},
            {"Locality": "River Side", "Delivery_Date": "2026-12-18", "Expected_Liters": 10000, "Actual_Liters": np.nan},
            # Non-numeric strings and infinities
            {"Locality": "Market Area", "Delivery_Date": "2026-12-18", "Expected_Liters": "abc", "Actual_Liters": 5000},
            {"Locality": "Sunrise Nagar", "Delivery_Date": "2026-12-18", "Expected_Liters": np.inf, "Actual_Liters": 5000},
        ])

        short = get_short_deliveries(df)
        self.assertEqual(len(short), 1)
        row = short.iloc[0]
        self.assertEqual(row["Locality"], "Central Ward")
        self.assertEqual(row["Shortage_Liters"], 1500.0)
        self.assertAlmostEqual(row["Shortage_Percentage"], 15.0, places=4)

    def test_integration_with_missed_delivery_output(self):
        """Ensure missed deliveries from evaluate_delivery_schedule are never double-counted as short."""
        scheduled = pd.DataFrame([
            {"Locality": "Hill Top", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "07:30", "Planned_Liters": 10000},
            {"Locality": "Old Town", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:30", "Planned_Liters": 10000},
            {"Locality": "Green Park", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "06:00", "Planned_Liters": 10000},
            {"Locality": "Central Ward", "Scheduled_Date": "2026-12-19", "Scheduled_Time": "17:00", "Planned_Liters": 10000},
        ])
        actual = pd.DataFrame([
            # Old Town delivered short (should be SHORT DELIVERY)
            {"Locality": "Old Town", "Date": "2026-12-18", "Actual_Delivery_Time": "2026-12-18 09:00", "Delivered_Liters": 7000},
            # Green Park delivered in full (should NOT be short)
            {"Locality": "Green Park", "Date": "2026-12-18", "Actual_Delivery_Time": "2026-12-18 06:00", "Delivered_Liters": 10500},
            # Hill Top missing (MISSED), Central Ward future (PENDING)
        ])
        eval_df = evaluate_delivery_schedule(
            scheduled,
            actual,
            current_time=pd.Timestamp("2026-12-19 10:00"),
        )
        short = get_short_deliveries(eval_df)

        self.assertEqual(len(short), 1)
        self.assertEqual(short.iloc[0]["Locality"], "Old Town")
        self.assertEqual(short.iloc[0]["Shortage_Liters"], 3000.0)
        self.assertAlmostEqual(short.iloc[0]["Shortage_Percentage"], 30.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

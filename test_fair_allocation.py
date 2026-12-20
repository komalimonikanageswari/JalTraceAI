"""Unit and integration tests for R3 Fair Allocation Dashboard & PDF Report."""

import os
import tempfile
import unittest
import pandas as pd

from fair_allocation import (
    COMPLAINT_STATUS_CLOSED,
    COMPLAINT_STATUS_IN_PROGRESS,
    COMPLAINT_STATUS_RAISED,
    COMPLAINT_STATUS_RESOLVED,
    EQUITY_THRESHOLD,
    FairAllocationStore,
    compute_area_equity_index,
    compute_household_allocation,
    generate_monthly_pdf_report,
)


class TestR3FairAllocation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_r3.db")
        self.store = FairAllocationStore(db_path=self.db_path, seed_demo_data=True)

        self.supply_df = pd.DataFrame([
            {"Date": "2026-12-01", "Locality": "Green Park", "Planned_Liters": 10000, "Delivered_Liters": 9800},
            {"Date": "2026-12-02", "Locality": "Green Park", "Planned_Liters": 10000, "Delivered_Liters": 9900},
            {"Date": "2026-12-01", "Locality": "Hill Top", "Planned_Liters": 10000, "Delivered_Liters": 4200},
            {"Date": "2026-12-02", "Locality": "Hill Top", "Planned_Liters": 10000, "Delivered_Liters": 6500},
        ])

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_1_household_lpcd_vs_need_and_r1_integration(self):
        households = self.store.list_household_profiles()
        self.assertGreaterEqual(len(households), 20)

        r1_deliveries = [
            {"household_id": "HH-GP-001", "entered_volume_liters": 300.0},
        ]
        hh_df = compute_household_allocation(self.supply_df, households, r1_deliveries=r1_deliveries)
        self.assertIn("delivered_lpcd", hh_df.columns)
        self.assertIn("need_lpcd", hh_df.columns)

        gp1 = hh_df[hh_df["household_id"] == "HH-GP-001"].iloc[0]
        self.assertEqual(gp1["data_source"], "R1 Live Log")
        self.assertAlmostEqual(gp1["delivered_lpcd"], round(300.0 / gp1["household_size"], 1))

        updated = self.store.update_household_need("HH-GP-001", household_size=5, need_lpcd=60.0)
        self.assertEqual(updated["household_size"], 5)
        self.assertEqual(updated["need_lpcd"], 60.0)

    def test_2_area_equity_index_highlights_below_0_7(self):
        households = self.store.list_household_profiles()
        hh_df = compute_household_allocation(self.supply_df, households)
        eq_df = compute_area_equity_index(self.supply_df, hh_df, threshold=EQUITY_THRESHOLD)

        gp = eq_df[eq_df["Locality"] == "Green Park"].iloc[0]
        ht = eq_df[eq_df["Locality"] == "Hill Top"].iloc[0]

        self.assertGreaterEqual(gp["Equity_Index"], 0.7)
        self.assertFalse(bool(gp["Below_Threshold"]))
        self.assertLess(ht["Equity_Index"], 0.7)
        self.assertTrue(bool(ht["Below_Threshold"]))
        self.assertGreaterEqual(ht["Equity_Index"], 0.0)
        self.assertLessEqual(gp["Equity_Index"], 1.0)

    def test_3_complaints_lifecycle_raised_to_closed_with_dates(self):
        raised = self.store.raise_complaint(
            locality="Hill Top",
            raised_by="resident1",
            category="Shortage",
            description="No morning tanker arrived at Drop Point A.",
            severity="High",
            household_id="HH-HT-001",
        )
        self.assertEqual(raised["status"], COMPLAINT_STATUS_RAISED)
        self.assertIsNotNone(raised["raised_at"])
        self.assertIsNone(raised["closed_at"])

        in_prog = self.store.update_complaint_status(
            raised["complaint_id"],
            COMPLAINT_STATUS_IN_PROGRESS,
            resolution_notes="Dispatching backup tanker.",
            assigned_to="official1",
        )
        self.assertEqual(in_prog["status"], COMPLAINT_STATUS_IN_PROGRESS)

        resolved = self.store.update_complaint_status(
            raised["complaint_id"],
            COMPLAINT_STATUS_RESOLVED,
            resolution_notes="Tanker delivered 2000L.",
            assigned_to="official1",
        )
        self.assertEqual(resolved["status"], COMPLAINT_STATUS_RESOLVED)
        self.assertIsNotNone(resolved["resolved_at"])

        closed = self.store.update_complaint_status(
            raised["complaint_id"],
            COMPLAINT_STATUS_CLOSED,
            resolution_notes="Confirmed by resident.",
            assigned_to="official1",
        )
        self.assertEqual(closed["status"], COMPLAINT_STATUS_CLOSED)
        self.assertIsNotNone(closed["closed_at"])

    def test_4_monthly_pdf_report_generation(self):
        households = self.store.list_household_profiles()
        hh_df = compute_household_allocation(self.supply_df, households)
        eq_df = compute_area_equity_index(self.supply_df, hh_df)
        complaints = self.store.list_complaints()

        pdf_bytes = generate_monthly_pdf_report("2026-12", self.supply_df, eq_df, complaints)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf_bytes)
        self.assertIn(b"JalTrace AI - Monthly Fair Allocation Report \\(2026-12\\)", pdf_bytes)
        self.assertIn(b"Hill Top", pdf_bytes)


if __name__ == "__main__":
    unittest.main()

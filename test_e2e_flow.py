"""End-to-End Integration Test walking through the full JalTrace AI Phase-2 flow (R1 -> R2 -> R3 -> R4 -> R5)."""

import os
import tempfile
import unittest
import pandas as pd

from auth_rbac import SecurityStore, SlidingWindowRateLimiter
from delivery_logging import DeliveryLogStore, STATUS_CONFIRMED
from fair_allocation import (
    COMPLAINT_STATUS_CLOSED,
    FairAllocationStore,
    compute_area_equity_index,
    compute_household_allocation,
    generate_monthly_pdf_report,
)
from i18n_r5 import build_spoken_summary, get_onboarding_steps


class TestEndToEndMainUserFlow(unittest.TestCase):
    def test_full_phase2_user_journey(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            r1_db = os.path.join(tmpdir, "r1.db")
            r3_db = os.path.join(tmpdir, "r3.db")
            r4_db = os.path.join(tmpdir, "r4.db")
            env_path = os.path.join(tmpdir, ".env")
            with open(env_path, "w", encoding="utf-8") as fh:
                fh.write("JALTRACE_SECRET_KEY=e2e-integration-secret-key-999\n")

            r1_store = DeliveryLogStore(db_path=r1_db, seed_demo_households=True)
            r3_store = FairAllocationStore(db_path=r3_db, seed_demo_data=True)
            sec_store = SecurityStore(db_path=r4_db, env_path=env_path, seed_demo_users=True)
            limiter = SlidingWindowRateLimiter()

            # 1. Tanker Operator logs in and logs a QR delivery (R1 + R4)
            operator = sec_store.authenticate_user("operator1", "Operator@123", rate_limiter=limiter)["user"]
            households = r1_store.list_households(locality="Hill Top")
            target_hh = households[0]

            log_res = sec_store.execute_protected_action(
                user=operator,
                action="log_delivery",
                resource=f"deliveries/{target_hh['household_id']}",
                handler=lambda: r1_store.log_delivery(
                    qr_payload=target_hh["qr_payload"],
                    entered_volume_liters=250.0,
                    operator_label=operator["username"],
                    sensor_reading_liters=248.0,
                ),
                rate_limiter=limiter,
            )
            self.assertTrue(log_res["ok"])
            delivery_record, _created = log_res["data"]
            delivery_id = delivery_record["delivery_id"]

            # 2. Resident logs in, confirms delivery, raises a complaint, and checks Telugu summary (R1 + R3 + R4 + R5)
            resident = sec_store.authenticate_user("resident1", "Resident@123", rate_limiter=limiter)["user"]
            confirm_res = sec_store.execute_protected_action(
                user=resident,
                action="confirm_delivery",
                resource=f"deliveries/{delivery_id}/confirm",
                handler=lambda: r1_store.confirm_delivery(
                    delivery_id=delivery_id,
                    household_id=target_hh["household_id"],
                    confirmed_by=resident["username"],
                ),
                rate_limiter=limiter,
            )
            self.assertTrue(confirm_res["ok"])
            self.assertEqual(confirm_res["data"]["status"], STATUS_CONFIRMED)

            cmp_res = sec_store.execute_protected_action(
                user=resident,
                action="raise_complaint",
                resource="complaints/Hill Top",
                handler=lambda: r3_store.raise_complaint(
                    locality="Hill Top",
                    raised_by=resident["username"],
                    category="Shortage",
                    description="Evening pressure was low after tanker drop.",
                    severity="High",
                    household_id=target_hh["household_id"],
                ),
                rate_limiter=limiter,
            )
            self.assertTrue(cmp_res["ok"])
            complaint_id = cmp_res["data"]["complaint_id"]

            # R5: Telugu onboarding & voice summary
            te_steps = get_onboarding_steps("te")
            self.assertEqual(len(te_steps), 5)
            te_voice = build_spoken_summary("te", avg_lpcd=45.0, low_equity_count=1, open_complaints=2, flagged_areas=["Hill Top"])
            self.assertIn("45.0", te_voice)

            # 3. Official logs in, computes equity, closes complaint, and generates monthly PDF (R3 + R4)
            official = sec_store.authenticate_user("official1", "Official@123", rate_limiter=limiter)["user"]
            supply_df = pd.DataFrame([
                {"Date": "2026-12-01", "Locality": "Hill Top", "Planned_Liters": 10000, "Delivered_Liters": 5000},
                {"Date": "2026-12-01", "Locality": "Green Park", "Planned_Liters": 10000, "Delivered_Liters": 9800},
            ])
            hh_alloc = compute_household_allocation(supply_df, r3_store.list_household_profiles(), r1_deliveries=r1_store.list_deliveries())
            eq_df = compute_area_equity_index(supply_df, hh_alloc)
            self.assertTrue(bool(eq_df[eq_df["Locality"] == "Hill Top"].iloc[0]["Below_Threshold"]))

            close_res = sec_store.execute_protected_action(
                user=official,
                action="update_complaint",
                resource=f"complaints/{complaint_id}",
                handler=lambda: r3_store.update_complaint_status(
                    complaint_id=complaint_id,
                    new_status=COMPLAINT_STATUS_CLOSED,
                    resolution_notes="Extra tanker dispatched and verified.",
                    assigned_to=official["username"],
                ),
                rate_limiter=limiter,
            )
            self.assertTrue(close_res["ok"])
            self.assertIsNotNone(close_res["data"]["closed_at"])

            pdf_res = sec_store.execute_protected_action(
                user=official,
                action="export_pdf_report",
                resource="reports/2026-12",
                handler=lambda: generate_monthly_pdf_report("2026-12", supply_df, eq_df, r3_store.list_complaints()),
                rate_limiter=limiter,
            )
            self.assertTrue(pdf_res["ok"])
            self.assertTrue(pdf_res["data"].startswith(b"%PDF-1.4"))

            # 4. Admin logs in and verifies audit trail captured the full end-to-end flow (R4)
            admin = sec_store.authenticate_user("admin1", "Admin@123", rate_limiter=limiter)["user"]
            audit_entries = sec_store.list_audit_logs(admin, limit=50)
            recorded_actions = {row["action"] for row in audit_entries}
            for expected_action in ("LOGIN_SUCCESS", "LOG_DELIVERY", "CONFIRM_DELIVERY", "RAISE_COMPLAINT", "UPDATE_COMPLAINT", "EXPORT_PDF_REPORT"):
                self.assertIn(expected_action, recorded_actions)


if __name__ == "__main__":
    unittest.main()

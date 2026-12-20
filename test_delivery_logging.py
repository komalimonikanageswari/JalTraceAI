"""Unit tests for JalTrace AI R1 – Delivery Logging (HackWithAditya 2026 Phase-2).

All tests use isolated temporary SQLite databases via tempfile.TemporaryDirectory()
and never create, touch, or modify either `data/jaltrace_r1_deliveries.db` or
the R2 alert database `data/jaltrace_alerts.db`.
"""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from delivery_logging import (
    DEFAULT_R1_DB_PATH,
    OVERDUE_THRESHOLD_SECONDS,
    STATUS_CONFIRMED,
    STATUS_OVERDUE,
    STATUS_PENDING,
    DeliveryLogStore,
    compute_r1_kpis,
    evaluate_delivery_status,
    get_area_history_summary,
    get_household_history_summary,
)
from qr_utils import (
    build_qr_payload,
    decode_and_parse_qr,
    decode_qr_from_bytes,
    generate_qr_png_bytes,
    parse_qr_payload,
)


class TestR1DeliveryLogging(unittest.TestCase):
    """Test suite verifying all four R1 requirements and edge cases."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_r1_deliveries.db")
        self.store = DeliveryLogStore(self.db_path, seed_demo_households=True)
        self.hh_gp_1 = self.store.get_household("HH-GP-001")
        self.hh_ht_1 = self.store.get_household("HH-HT-001")
        self.r1_db_existed = os.path.exists(DEFAULT_R1_DB_PATH)

    def tearDown(self):
        self._tmpdir.cleanup()
        if not self.r1_db_existed:
            self.assertFalse(os.path.exists(DEFAULT_R1_DB_PATH))

    def test_1_qr_generation_and_valid_invalid_decoding(self):
        """Real QR generation + OpenCV decoding must succeed for valid payloads and reject invalid ones."""
        payload = build_qr_payload("HH-GP-001", "Green Park")
        png_bytes = generate_qr_png_bytes(payload)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))

        decoded = decode_and_parse_qr(png_bytes)
        self.assertTrue(decoded["valid"])
        self.assertEqual(decoded["household_id"], "HH-GP-001")
        self.assertEqual(decoded["locality"], "Green Park")

        # Foreign non-JalTrace QR must decode text but fail JalTrace validation
        foreign_png = generate_qr_png_bytes("https://example.com/not-jaltrace")
        self.assertEqual(decode_qr_from_bytes(foreign_png), "https://example.com/not-jaltrace")
        foreign_result = decode_and_parse_qr(foreign_png)
        self.assertFalse(foreign_result["valid"])

        # Empty / corrupted bytes handled safely
        self.assertIsNone(decode_qr_from_bytes(b""))
        self.assertIsNone(decode_qr_from_bytes(b"not-an-image"))
        self.assertFalse(decode_and_parse_qr(b"garbage")["valid"])

        # Malformed payloads rejected
        with self.assertRaises(ValueError):
            parse_qr_payload("INVALID|v1|HH-1")

    def test_2_delivery_creation_and_volume_validation(self):
        """Valid deliveries persist with unique reference ID; invalid volumes/QRs are rejected."""
        ts = datetime(2026, 12, 19, 3, 0, 0, tzinfo=timezone.utc)
        delivery, created = self.store.log_delivery(
            qr_payload=self.hh_gp_1["qr_payload"],
            entered_volume_liters=2500,
            operator_label="Test Operator",
            notes="Morning drop",
            delivered_at=ts,
        )
        self.assertTrue(created)
        self.assertTrue(delivery["delivery_id"].startswith("DEL-20261219-"))
        self.assertEqual(delivery["locality"], "Green Park")
        self.assertEqual(delivery["household_id"], "HH-GP-001")
        self.assertEqual(delivery["entered_volume_liters"], 2500.0)
        self.assertIsNone(delivery["sensor_reading_liters"])
        self.assertFalse(delivery["sensor_attached"])
        self.assertEqual(delivery["effective_status"], STATUS_PENDING)
        self.assertTrue(delivery["delivered_at"].endswith("+00:00"))

        # Reject invalid volumes
        for bad_vol in (0, -100, "abc", float("nan"), float("inf"), 60000):
            with self.assertRaises(ValueError):
                self.store.log_delivery(self.hh_gp_1["qr_payload"], bad_vol)

        # Reject unknown household QR and area mismatch
        unknown_qr = build_qr_payload("HH-UNKNOWN-999", "Green Park")
        with self.assertRaises(ValueError):
            self.store.log_delivery(unknown_qr, 1000)

        mismatched_qr = build_qr_payload("HH-GP-001", "Hill Top")
        with self.assertRaises(ValueError):
            self.store.log_delivery(mismatched_qr, 1000)

    def test_3_duplicate_delivery_prevention(self):
        """Repeated submission for same household & event window must not create duplicate rows."""
        ts = datetime(2026, 12, 19, 4, 15, 10, tzinfo=timezone.utc)
        first, c1 = self.store.log_delivery(self.hh_gp_1["qr_payload"], 2000, delivered_at=ts)
        dup, c2 = self.store.log_delivery(
            self.hh_gp_1["qr_payload"],
            2000,
            delivered_at=ts + timedelta(seconds=20),
        )
        self.assertTrue(c1)
        self.assertFalse(c2)
        self.assertEqual(first["delivery_id"], dup["delivery_id"])

        # Different event window (2 minutes later) creates a distinct delivery
        second, c3 = self.store.log_delivery(
            self.hh_gp_1["qr_payload"],
            1500,
            delivered_at=ts + timedelta(minutes=2),
        )
        self.assertTrue(c3)
        self.assertNotEqual(first["delivery_id"], second["delivery_id"])
        self.assertEqual(len(self.store.list_deliveries()), 2)

    def test_4_resident_confirmation(self):
        """Matching household can confirm receipt in one tap; wrong household and double confirm fail."""
        t0 = datetime(2026, 12, 19, 4, 0, 0, tzinfo=timezone.utc)
        d, _ = self.store.log_delivery(self.hh_gp_1["qr_payload"], 1800, delivered_at=t0)
        did = d["delivery_id"]

        # Wrong household cannot confirm
        with self.assertRaises(ValueError):
            self.store.confirm_delivery(did, household_id="HH-HT-001")

        # Matching household confirms
        conf = self.store.confirm_delivery(
            did,
            household_id="HH-GP-001",
            confirmed_by="Demo Household GP-1",
            confirmed_at=t0 + timedelta(minutes=12),
        )
        self.assertEqual(conf["status"], STATUS_CONFIRMED)
        self.assertEqual(conf["effective_status"], STATUS_CONFIRMED)
        self.assertIsNotNone(conf["confirmed_at"])
        self.assertEqual(conf["confirmed_by"], "Demo Household GP-1")

        # Second confirmation rejected
        with self.assertRaises(ValueError):
            self.store.confirm_delivery(did, household_id="HH-GP-001")

    def test_5_two_hour_overdue_calculation(self):
        """Unconfirmed deliveries turn Unconfirmed / Overdue strictly after 2 hours without mutating delivered_at."""
        t0 = datetime(2026, 12, 19, 2, 0, 0, tzinfo=timezone.utc)
        d, _ = self.store.log_delivery(self.hh_ht_1["qr_payload"], 3000, delivered_at=t0)
        original_ts = d["delivered_at"]

        just_before = evaluate_delivery_status(d, reference_time=t0 + timedelta(seconds=OVERDUE_THRESHOLD_SECONDS - 1))
        self.assertEqual(just_before["effective_status"], STATUS_PENDING)
        self.assertFalse(just_before["is_overdue"])

        at_limit = evaluate_delivery_status(d, reference_time=t0 + timedelta(seconds=OVERDUE_THRESHOLD_SECONDS))
        self.assertEqual(at_limit["effective_status"], STATUS_OVERDUE)
        self.assertTrue(at_limit["is_overdue"])
        self.assertEqual(at_limit["delivered_at"], original_ts)

        # Persisting overdue transitions keeps delivered_at untouched
        updated_cnt = self.store.refresh_overdue_statuses(reference_time=t0 + timedelta(hours=2, minutes=10))
        self.assertEqual(updated_cnt, 1)
        stored = self.store.get_delivery(d["delivery_id"], reference_time=t0 + timedelta(hours=2, minutes=10))
        self.assertEqual(stored["status"], STATUS_OVERDUE)
        self.assertEqual(stored["delivered_at"], original_ts)

        # Late confirmation still allowed on an overdue delivery
        late_conf = self.store.confirm_delivery(
            d["delivery_id"],
            household_id="HH-HT-001",
            confirmed_at=t0 + timedelta(hours=3),
        )
        self.assertEqual(late_conf["effective_status"], STATUS_CONFIRMED)

    def test_6_optional_sensor_reading_validation(self):
        """Optional flow sensor reading stores separately, computes variance, and validates range."""
        t0 = datetime(2026, 12, 19, 5, 0, 0, tzinfo=timezone.utc)
        # Blank string treated as no sensor attached
        no_sensor, _ = self.store.log_delivery(
            self.hh_gp_1["qr_payload"],
            2000,
            sensor_reading_liters="   ",
            delivered_at=t0,
        )
        self.assertIsNone(no_sensor["sensor_reading_liters"])
        self.assertFalse(no_sensor["sensor_attached"])
        self.assertIsNone(no_sensor["volume_variance_liters"])

        # Valid sensor reading stored separately from manual volume
        with_sensor, _ = self.store.log_delivery(
            self.hh_gp_1["qr_payload"],
            2000,
            sensor_reading_liters=1920,
            delivered_at=t0 + timedelta(minutes=5),
        )
        self.assertEqual(with_sensor["entered_volume_liters"], 2000.0)
        self.assertEqual(with_sensor["sensor_reading_liters"], 1920.0)
        self.assertTrue(with_sensor["sensor_attached"])
        self.assertEqual(with_sensor["volume_variance_liters"], -80.0)

        # Invalid sensor values rejected
        for bad_sensor in (-5, "bad", float("nan"), float("inf"), 70000):
            with self.assertRaises(ValueError):
                self.store.log_delivery(
                    self.hh_gp_1["qr_payload"],
                    2000,
                    sensor_reading_liters=bad_sensor,
                    delivered_at=t0 + timedelta(minutes=10),
                )

    def test_7_area_and_household_history_summaries(self):
        """Filtering and area/household summaries must reflect exact records and statuses."""
        t0 = datetime(2026, 12, 19, 1, 0, 0, tzinfo=timezone.utc)
        d1, _ = self.store.log_delivery(self.hh_gp_1["qr_payload"], 2000, sensor_reading_liters=1990, delivered_at=t0)
        self.store.confirm_delivery(d1["delivery_id"], "HH-GP-001", confirmed_at=t0 + timedelta(minutes=15))
        self.store.log_delivery(self.hh_ht_1["qr_payload"], 3500, delivered_at=t0 + timedelta(minutes=5))
        hh_gp_2 = self.store.get_household("HH-GP-002")
        self.store.log_delivery(hh_gp_2["qr_payload"], 1500, delivered_at=t0 + timedelta(hours=3))

        ref = t0 + timedelta(hours=3, minutes=10)
        all_items = self.store.list_deliveries(reference_time=ref)
        kpis = compute_r1_kpis(all_items)
        self.assertEqual(kpis["total_deliveries"], 3)
        self.assertEqual(kpis["confirmed_count"], 1)
        self.assertEqual(kpis["pending_count"], 1)
        self.assertEqual(kpis["overdue_count"], 1)
        self.assertEqual(kpis["sensor_attached_count"], 1)
        self.assertEqual(kpis["areas_served"], 2)
        self.assertEqual(kpis["households_served"], 3)

        # Area/household/status filters
        self.assertEqual(len(self.store.list_deliveries(locality="Green Park", reference_time=ref)), 2)
        self.assertEqual(len(self.store.list_deliveries(household_id="HH-HT-001", reference_time=ref)), 1)
        self.assertEqual(len(self.store.list_deliveries(status=STATUS_OVERDUE, reference_time=ref)), 1)

        area_sum = get_area_history_summary(all_items)
        hh_sum = get_household_history_summary(all_items)
        self.assertEqual(len(area_sum), 2)
        self.assertEqual(len(hh_sum), 3)

    def test_8_sqlite_persistence_across_reopen(self):
        """Logged deliveries, sensor readings, and confirmations must persist after reopening DB."""
        t0 = datetime(2026, 12, 19, 4, 0, 0, tzinfo=timezone.utc)
        d, _ = self.store.log_delivery(
            self.hh_gp_1["qr_payload"],
            2200,
            sensor_reading_liters=2180,
            notes="Persistent test drop",
            delivered_at=t0,
        )
        self.store.confirm_delivery(d["delivery_id"], "HH-GP-001", confirmed_at=t0 + timedelta(minutes=20))

        reopened = DeliveryLogStore(self.db_path, seed_demo_households=False)
        self.assertEqual(len(reopened.list_households()), 20)
        loaded = reopened.get_delivery(d["delivery_id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["entered_volume_liters"], 2200.0)
        self.assertEqual(loaded["sensor_reading_liters"], 2180.0)
        self.assertEqual(loaded["effective_status"], STATUS_CONFIRMED)
        self.assertEqual(loaded["notes"], "Persistent test drop")


if __name__ == "__main__":
    unittest.main(verbosity=2)

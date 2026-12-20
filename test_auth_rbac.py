"""Unit and integration tests for R4 RBAC, Validation, Rate Limiting & Audit Trail."""

import os
import tempfile
import unittest

from auth_rbac import (
    AuthenticationError,
    ForbiddenError,
    ROLE_ADMIN,
    ROLE_OFFICIAL,
    ROLE_RESIDENT,
    ROLE_TANKER_OPERATOR,
    SecurityStore,
    SlidingWindowRateLimiter,
    get_allowed_pages,
    hash_password,
    sanitize_record,
    verify_password,
)


class TestR4SecurityAndRBAC(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_r4.db")
        self.env_path = os.path.join(self.tmpdir.name, ".env")
        with open(self.env_path, "w", encoding="utf-8") as fh:
            fh.write("JALTRACE_SECRET_KEY=unit-test-secret-key-123456\n")
            fh.write("JALTRACE_RATE_LIMIT_MAX_AUTH=3\n")
            fh.write("JALTRACE_RATE_LIMIT_MAX_API=4\n")
            fh.write("JALTRACE_RATE_LIMIT_WINDOW_SEC=60\n")

        self.store = SecurityStore(db_path=self.db_path, env_path=self.env_path, seed_demo_users=True)
        self.limiter = SlidingWindowRateLimiter()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_1_login_all_roles_and_403_enforcement(self):
        res_resident = self.store.authenticate_user("resident1", "Resident@123")["user"]
        res_operator = self.store.authenticate_user("operator1", "Operator@123")["user"]
        res_official = self.store.authenticate_user("official1", "Official@123")["user"]
        res_admin = self.store.authenticate_user("admin1", "Admin@123")["user"]

        self.assertEqual(res_resident["role"], ROLE_RESIDENT)
        self.assertEqual(res_operator["role"], ROLE_TANKER_OPERATOR)
        self.assertEqual(res_official["role"], ROLE_OFFICIAL)
        self.assertEqual(res_admin["role"], ROLE_ADMIN)

        # Resident can confirm delivery (200), cannot log delivery (403)
        ok_confirm = self.store.execute_protected_action(
            res_resident, "confirm_delivery", "delivery/1", lambda: {"confirmed": True}
        )
        self.assertEqual(ok_confirm["status_code"], 200)

        denied_log = self.store.execute_protected_action(
            res_resident, "log_delivery", "delivery/1", lambda: {"logged": True}
        )
        self.assertEqual(denied_log["status_code"], 403)
        self.assertFalse(denied_log["ok"])

        # Tanker operator can log delivery (200), cannot close complaints (403)
        ok_log = self.store.execute_protected_action(
            res_operator, "log_delivery", "delivery/2", lambda: {"logged": True}
        )
        self.assertEqual(ok_log["status_code"], 200)

        denied_cmp = self.store.execute_protected_action(
            res_operator, "update_complaint", "complaints/1", lambda: {"closed": True}
        )
        self.assertEqual(denied_cmp["status_code"], 403)

    def test_2_input_validation_and_rate_limiting_429(self):
        # Invalid credentials raise AuthenticationError (401)
        with self.assertRaises(AuthenticationError):
            self.store.authenticate_user("resident1", "WrongPass123", rate_limiter=self.limiter)

        # Remaining 2 auth attempts hit the limit of 3 -> 4th returns 429
        with self.assertRaises(AuthenticationError):
            self.store.authenticate_user("resident1", "WrongPass123", rate_limiter=self.limiter)
        with self.assertRaises(AuthenticationError):
            self.store.authenticate_user("resident1", "WrongPass123", rate_limiter=self.limiter)

        from auth_rbac import RateLimitExceededError
        with self.assertRaises(RateLimitExceededError) as ctx:
            self.store.authenticate_user("resident1", "Resident@123", rate_limiter=self.limiter)
        self.assertEqual(ctx.exception.status_code, 429)

        # API rate limit returns 429 cleanly without crashing
        official = self.store.authenticate_user("official1", "Official@123")["user"]
        for _ in range(4):
            res = self.store.execute_protected_action(
                official, "view_dashboard", "test/ep", lambda: {"ok": 1}, rate_limiter=self.limiter, endpoint="test/ep"
            )
            self.assertEqual(res["status_code"], 200)

        over = self.store.execute_protected_action(
            official, "view_dashboard", "test/ep", lambda: {"ok": 1}, rate_limiter=self.limiter, endpoint="test/ep"
        )
        self.assertEqual(over["status_code"], 429)
        self.assertFalse(over["ok"])

    def test_3_password_hashing_and_sensitive_data_redaction(self):
        hashed = hash_password("MySecret@99")
        self.assertTrue(hashed.startswith("pbkdf2_sha256$"))
        self.assertNotIn("MySecret@99", hashed)
        self.assertTrue(verify_password("MySecret@99", hashed))
        self.assertFalse(verify_password("WrongPass", hashed))

        users = self.store.list_users()
        for u in users:
            self.assertNotIn("password_hash", u)
            self.assertNotIn("password", u)

        sanitized = sanitize_record({
            "username": "admin1",
            "password_hash": "secret",
            "session_token": "tok",
            "dedup_key": "abc",
            "nested": {"secret_key": "xyz", "ok": True},
        })
        self.assertNotIn("password_hash", sanitized)
        self.assertNotIn("session_token", sanitized)
        self.assertNotIn("dedup_key", sanitized)
        self.assertNotIn("secret_key", sanitized["nested"])
        self.assertTrue(sanitized["nested"]["ok"])

    def test_4_audit_logs_admin_only(self):
        resident = self.store.authenticate_user("resident1", "Resident@123")["user"]
        admin = self.store.authenticate_user("admin1", "Admin@123")["user"]

        # Trigger a 403 action so it is audited
        self.store.execute_protected_action(
            resident, "export_pdf_report", "reports/2026-12", lambda: b"pdf"
        )

        # Non-admin cannot view audit logs (403)
        with self.assertRaises(ForbiddenError) as ctx:
            self.store.list_audit_logs(resident)
        self.assertEqual(ctx.exception.status_code, 403)

        # Admin can view audit logs and sees LOGIN_SUCCESS + ACCESS_DENIED_403
        logs = self.store.list_audit_logs(admin)
        actions = {entry["action"] for entry in logs}
        self.assertIn("LOGIN_SUCCESS", actions)
        self.assertIn("ACCESS_DENIED_403", actions)

    def test_5_role_based_navigation_pages(self):
        resident_pages = get_allowed_pages(ROLE_RESIDENT)
        operator_pages = get_allowed_pages(ROLE_TANKER_OPERATOR)
        official_pages = get_allowed_pages(ROLE_OFFICIAL)
        admin_pages = get_allowed_pages(ROLE_ADMIN)

        self.assertEqual(resident_pages, [
            "Overview Dashboard",
            "Delivery Logging (QR)",
            "Fair Allocation Dashboard (R3)",
        ])
        self.assertEqual(operator_pages, [
            "Delivery Logging (QR)",
            "Water Supply Records",
        ])

        self.assertIn("Alert & Response Centre", official_pages)
        self.assertIn("Fair Allocation Dashboard (R3)", official_pages)
        self.assertNotIn("Security & Audit Centre (R4)", official_pages)

        self.assertIn("Security & Audit Centre (R4)", admin_pages)
        self.assertGreater(len(admin_pages), len(official_pages))


if __name__ == "__main__":
    unittest.main()

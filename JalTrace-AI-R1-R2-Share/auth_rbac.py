"""R4 Role-Based Access Control, Input Validation, Rate Limiting, and Audit Trail.

Implements all four R4 security requirements for JalTrace AI with zero
Streamlit dependency so every control can be unit-tested directly:
1. Role-based login & authorization (`resident`, `tanker_operator`, `official`,
   `admin`) returning HTTP-equivalent 403 Forbidden for unauthorized actions.
2. Strict input validation (400) and sliding-window rate limiting (429) with
   safe error handling so errors never crash the app.
3. Delivery & user data protection: salted PBKDF2-SHA256 password hashing,
   secrets loaded only from `.env`, and sensitive field redaction in responses/logs.
4. Persistent SQLite audit trail (`data/jaltrace_r4_security.db`) recording user,
   timestamp, action, status code, and sanitized details, viewable by `admin`.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


DEFAULT_R4_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "jaltrace_r4_security.db",
)
DEFAULT_ENV_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".env",
)

# Canonical R4 roles
ROLE_RESIDENT = "resident"
ROLE_TANKER_OPERATOR = "tanker_operator"
ROLE_OFFICIAL = "official"
ROLE_ADMIN = "admin"

VALID_ROLES = (
    ROLE_RESIDENT,
    ROLE_TANKER_OPERATOR,
    ROLE_OFFICIAL,
    ROLE_ADMIN,
)

ROLE_DISPLAY_NAMES = {
    ROLE_RESIDENT: "Resident",
    ROLE_TANKER_OPERATOR: "Tanker Operator",
    ROLE_OFFICIAL: "Official",
    ROLE_ADMIN: "Admin",
}

# Action -> allowed roles matrix
ROLE_PERMISSIONS: Dict[str, Tuple[str, ...]] = {
    "view_dashboard": VALID_ROLES,
    "view_allocation": VALID_ROLES,
    "confirm_delivery": (ROLE_RESIDENT, ROLE_ADMIN),
    "log_delivery": (ROLE_TANKER_OPERATOR, ROLE_ADMIN),
    "raise_complaint": (ROLE_RESIDENT, ROLE_OFFICIAL, ROLE_ADMIN),
    "update_complaint": (ROLE_OFFICIAL, ROLE_ADMIN),
    "manage_alerts": (ROLE_OFFICIAL, ROLE_ADMIN),
    "update_household_need": (ROLE_OFFICIAL, ROLE_ADMIN),
    "export_pdf_report": (ROLE_OFFICIAL, ROLE_ADMIN),
    "view_audit_logs": (ROLE_ADMIN,),
    "manage_users": (ROLE_ADMIN,),
}

ALL_NAV_PAGES: Tuple[str, ...] = (
    "Overview Dashboard",
    "Delivery Logging (QR)",
    "Water Supply Records",
    "Alert & Response Centre",
    "Missed Deliveries",
    "Short-Volume Detection",
    "Irregular Schedule Detection",
    "Synthetic Anomaly Evaluation",
    "7-Day Shortage Forecast",
    "Fair Allocation Dashboard (R3)",
    "Security & Audit Centre (R4)",
)

ROLE_ALLOWED_PAGES: Dict[str, Tuple[str, ...]] = {
    ROLE_RESIDENT: (
        "Overview Dashboard",
        "Delivery Logging (QR)",
        "Fair Allocation Dashboard (R3)",
    ),
    ROLE_TANKER_OPERATOR: (
        "Delivery Logging (QR)",
        "Water Supply Records",
    ),
    ROLE_OFFICIAL: (
        "Overview Dashboard",
        "Alert & Response Centre",
        "Missed Deliveries",
        "Short-Volume Detection",
        "Irregular Schedule Detection",
        "Synthetic Anomaly Evaluation",
        "7-Day Shortage Forecast",
        "Fair Allocation Dashboard (R3)",
    ),
    ROLE_ADMIN: ALL_NAV_PAGES,
}


def get_allowed_pages(role: Optional[str]) -> List[str]:
    """Return the ordered list of sidebar navigation pages permitted for `role`."""
    return list(ROLE_ALLOWED_PAGES.get(role or "", ("Overview Dashboard",)))

SENSITIVE_FIELDS = frozenset({
    "password",
    "password_hash",
    "salt",
    "secret",
    "secret_key",
    "token",
    "session_token",
    "dedup_key",
    "api_key",
    "auth_header",
})

PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
UNSAFE_TEXT_RE = re.compile(r"<\s*script|javascript:", re.IGNORECASE)


class SecurityError(Exception):
    """Base structured security/API exception carrying an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)
        self.details = details or {}


class ValidationError(SecurityError):
    """Raised when user input fails validation (HTTP 400)."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=400, details=details)


class AuthenticationError(SecurityError):
    """Raised when login or token verification fails (HTTP 401)."""

    def __init__(self, message: str = "Invalid credentials or expired session."):
        super().__init__(message, status_code=401)


class ForbiddenError(SecurityError):
    """Raised when a role lacks permission for an action (HTTP 403)."""

    def __init__(self, message: str = "Forbidden: insufficient role permissions."):
        super().__init__(message, status_code=403)


class RateLimitExceededError(SecurityError):
    """Raised when an actor exceeds the endpoint rate limit (HTTP 429)."""

    def __init__(self, retry_after_seconds: int = 60, message: Optional[str] = None):
        msg = message or f"Too Many Requests: rate limit exceeded. Retry after {retry_after_seconds}s."
        super().__init__(msg, status_code=429, details={"retry_after_seconds": retry_after_seconds})
        self.retry_after_seconds = int(retry_after_seconds)


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def load_env_config(env_path: str = DEFAULT_ENV_PATH) -> Dict[str, str]:
    """Load key=value secrets from `.env` without overriding os.environ.

    If `.env` is absent (e.g., isolated test runner), falls back to an
    ephemeral in-memory secret key rather than a hardcoded static secret.
    """
    loaded: Dict[str, str] = {}
    if env_path and os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    loaded[key] = val
                    os.environ.setdefault(key, val)

    secret = os.environ.get("JALTRACE_SECRET_KEY") or loaded.get("JALTRACE_SECRET_KEY")
    if not secret:
        secret = secrets.token_hex(32)
        os.environ["JALTRACE_SECRET_KEY"] = secret

    return {
        "JALTRACE_SECRET_KEY": secret,
        "JALTRACE_SESSION_TTL_SECONDS": os.environ.get("JALTRACE_SESSION_TTL_SECONDS", "3600"),
        "JALTRACE_RATE_LIMIT_WINDOW_SEC": os.environ.get("JALTRACE_RATE_LIMIT_WINDOW_SEC", "60"),
        "JALTRACE_RATE_LIMIT_MAX_AUTH": os.environ.get("JALTRACE_RATE_LIMIT_MAX_AUTH", "5"),
        "JALTRACE_RATE_LIMIT_MAX_API": os.environ.get("JALTRACE_RATE_LIMIT_MAX_API", "15"),
    }


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password using salted PBKDF2-SHA256 (`pbkdf2_sha256$iters$salt$hash`)."""
    if not isinstance(password, str) or len(password) < 6:
        raise ValidationError("Password must be at least 6 characters long.")
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_bytes.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-SHA256 hash."""
    if not password or not stored_hash or "$" not in stored_hash:
        return False
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt_bytes = bytes.fromhex(salt_hex)
        expected_bytes = bytes.fromhex(hash_hex)
        actual_bytes = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, iterations)
        return hmac.compare_digest(actual_bytes, expected_bytes)
    except Exception:
        return False


def create_session_token(username: str, role: str, secret_key: str, ttl_seconds: int = 3600) -> str:
    """Create an HMAC-SHA256 signed session token containing username, role, and expiry."""
    exp = int(time.time()) + max(60, int(ttl_seconds))
    payload = f"{username}|{role}|{exp}"
    sig = hmac.new(secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}|{sig}"


def verify_session_token(token: str, secret_key: str) -> Dict[str, Any]:
    """Verify an HMAC-SHA256 signed session token and return claims."""
    if not token or not isinstance(token, str) or token.count("|") != 3:
        raise AuthenticationError("Malformed session token.")
    username, role, exp_str, sig = token.split("|", 3)
    payload = f"{username}|{role}|{exp_str}"
    expected_sig = hmac.new(secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise AuthenticationError("Invalid session signature.")
    try:
        exp = int(exp_str)
    except ValueError as exc:
        raise AuthenticationError("Invalid session expiry.") from exc
    if time.time() > exp:
        raise AuthenticationError("Session expired. Please log in again.")
    if role not in VALID_ROLES:
        raise AuthenticationError("Invalid role in session token.")
    return {"username": username, "role": role, "exp": exp}


def sanitize_record(data: Any) -> Any:
    """Recursively redact sensitive fields from dicts/lists before API responses or logs."""
    if isinstance(data, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in data.items():
            if str(k).lower() in SENSITIVE_FIELDS:
                continue
            cleaned[k] = sanitize_record(v)
        return cleaned
    if isinstance(data, list):
        return [sanitize_record(item) for item in data]
    return data


def validate_username(username: Any) -> str:
    """Validate username format (3-32 chars, alphanumeric/._-)."""
    if not isinstance(username, str) or not USERNAME_RE.match(username.strip()):
        raise ValidationError("Username must be 3-32 characters (letters, digits, ., _, -).")
    return username.strip()


def validate_password_input(password: Any) -> str:
    """Validate non-empty password string within reasonable bounds."""
    if not isinstance(password, str) or len(password) < 6 or len(password) > 128:
        raise ValidationError("Password must be between 6 and 128 characters.")
    return password


def validate_text_input(value: Any, field_name: str, min_len: int = 3, max_len: int = 500) -> str:
    """Validate and sanitize user-supplied text fields."""
    if not isinstance(value, str):
        raise ValidationError(f"{field_name} must be a text string.")
    cleaned = value.strip()
    if len(cleaned) < min_len or len(cleaned) > max_len:
        raise ValidationError(f"{field_name} must be between {min_len} and {max_len} characters.")
    if UNSAFE_TEXT_RE.search(cleaned):
        raise ValidationError(f"{field_name} contains disallowed script content.")
    return cleaned


def validate_positive_float(value: Any, field_name: str, max_value: float = 100000.0) -> float:
    """Validate a finite positive numeric input."""
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid number.") from exc
    if not (0 < num <= max_value):
        raise ValidationError(f"{field_name} must be > 0 and <= {max_value}.")
    return round(num, 2)


def validate_choice(value: Any, allowed: Iterable[str], field_name: str) -> str:
    """Validate that a value belongs to an allowed set."""
    allowed_list = list(allowed)
    if value not in allowed_list:
        raise ValidationError(f"Invalid {field_name}: {value!r}. Allowed: {', '.join(allowed_list)}.")
    return str(value)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter returning 429 when exceeded."""

    def __init__(self, time_fn: Optional[Callable[[], float]] = None):
        self._lock = threading.Lock()
        self._events: Dict[Tuple[str, str], List[float]] = {}
        self._time_fn = time_fn or time.monotonic

    def check_and_consume(
        self,
        actor_key: str,
        endpoint: str,
        max_requests: int,
        window_seconds: int,
    ) -> Dict[str, int]:
        """Record a request and raise RateLimitExceededError (429) if limit exceeded."""
        now = float(self._time_fn())
        window = max(1, int(window_seconds))
        limit = max(1, int(max_requests))
        bucket_key = (str(actor_key or "anonymous"), str(endpoint))

        with self._lock:
            timestamps = [t for t in self._events.get(bucket_key, []) if now - t < window]
            if len(timestamps) >= limit:
                oldest = timestamps[0]
                retry_after = max(1, int(window - (now - oldest)) + 1)
                self._events[bucket_key] = timestamps
                raise RateLimitExceededError(retry_after_seconds=retry_after)
            timestamps.append(now)
            self._events[bucket_key] = timestamps
            return {"remaining": limit - len(timestamps), "limit": limit, "window_seconds": window}

    def reset(self, actor_key: Optional[str] = None) -> None:
        """Clear rate-limit counters (all or for a specific actor)."""
        with self._lock:
            if actor_key is None:
                self._events.clear()
            else:
                keys = [k for k in self._events if k[0] == actor_key]
                for k in keys:
                    del self._events[k]


def check_role_permission(user: Optional[Dict[str, Any]], action: str) -> None:
    """Verify user is authenticated and authorized for `action`, else raise 401/403."""
    if not user or not isinstance(user, dict) or not user.get("role"):
        raise AuthenticationError("Authentication required.")
    role = user.get("role")
    if role not in VALID_ROLES:
        raise ForbiddenError(f"Unknown role: {role!r}.")
    allowed = ROLE_PERMISSIONS.get(action)
    if allowed is None:
        raise ForbiddenError(f"Unknown protected action: {action!r}.")
    if role not in allowed:
        raise ForbiddenError(
            f"Forbidden (403): role '{ROLE_DISPLAY_NAMES.get(role, role)}' cannot perform '{action}'."
        )


class SecurityStore:
    """SQLite store for R4 users (hashed passwords) and critical action audit logs."""

    def __init__(
        self,
        db_path: str = DEFAULT_R4_DB_PATH,
        env_path: str = DEFAULT_ENV_PATH,
        seed_demo_users: bool = True,
    ):
        self.db_path = db_path
        self.config = load_env_config(env_path)
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self.initialize_schema()
        if seed_demo_users:
            self.ensure_demo_users()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    locality TEXT,
                    household_id TEXT,
                    password_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    CHECK (role IN ('resident', 'tanker_operator', 'official', 'admin'))
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    details TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_audit_logs_time
                ON audit_logs (timestamp_utc DESC)
            """)

    def create_user(
        self,
        username: str,
        password: str,
        role: str,
        display_name: Optional[str] = None,
        locality: Optional[str] = None,
        household_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        uname = validate_username(username)
        pwd = validate_password_input(password)
        valid_role = validate_choice(role, VALID_ROLES, "role")
        dname = validate_text_input(display_name or uname, "display_name", min_len=2, max_len=80)
        pwd_hash = hash_password(pwd)
        now_iso = utc_now_iso()

        with self._connect() as conn:
            existing = conn.execute("SELECT username FROM users WHERE username = ?", (uname,)).fetchone()
            if existing:
                raise ValidationError(f"User '{uname}' already exists.")
            conn.execute(
                """
                INSERT INTO users (username, display_name, role, locality, household_id, password_hash, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (uname, dname, valid_role, locality, household_id, pwd_hash, now_iso),
            )
        return sanitize_record({
            "username": uname,
            "display_name": dname,
            "role": valid_role,
            "locality": locality,
            "household_id": household_id,
            "created_at": now_iso,
        })

    def ensure_demo_users(self) -> int:
        """Seed the 4 canonical R4 role accounts with hashed passwords if missing."""
        demo_accounts = [
            ("resident1", "Resident@123", ROLE_RESIDENT, "Ananya (Green Park Resident)", "Green Park", "HH-GP-001"),
            ("operator1", "Operator@123", ROLE_TANKER_OPERATOR, "Raju (Tanker Operator)", "Hill Top", None),
            ("official1", "Official@123", ROLE_OFFICIAL, "Meena (Water Board Official)", None, None),
            ("admin1", "Admin@123", ROLE_ADMIN, "System Administrator", None, None),
        ]
        inserted = 0
        with self._connect() as conn:
            for uname, pwd, role, dname, loc, hid in demo_accounts:
                row = conn.execute("SELECT username FROM users WHERE username = ?", (uname,)).fetchone()
                if not row:
                    conn.execute(
                        """
                        INSERT INTO users (username, display_name, role, locality, household_id, password_hash, is_active, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (uname, dname, role, loc, hid, hash_password(pwd), utc_now_iso()),
                    )
                    inserted += 1
        return inserted

    def list_users(self) -> List[Dict[str, Any]]:
        """Return sanitized user directory (password_hash never exposed)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT username, display_name, role, locality, household_id, is_active, created_at FROM users ORDER BY role, username"
            ).fetchall()
        return [sanitize_record(dict(r)) for r in rows]

    def write_audit_log(
        self,
        username: str,
        role: str,
        action: str,
        resource: str,
        status_code: int,
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Write a critical action or security event to the persistent audit log."""
        audit_id = f"AUD-{uuid.uuid4().hex[:10].upper()}"
        safe_details = json.dumps(sanitize_record(details or {}), default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (audit_id, timestamp_utc, username, role, action, resource, status_code, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (audit_id, utc_now_iso(), str(username or "anonymous"), str(role or "none"), action, resource, int(status_code), safe_details),
            )
        return audit_id

    def list_audit_logs(
        self,
        actor_user: Optional[Dict[str, Any]],
        limit: int = 200,
        role_filter: Optional[str] = None,
        action_filter: Optional[str] = None,
        status_filter: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return audit log entries. Strictly restricted to `admin` role (403 otherwise)."""
        try:
            check_role_permission(actor_user, "view_audit_logs")
        except SecurityError as exc:
            self.write_audit_log(
                username=(actor_user or {}).get("username", "anonymous"),
                role=(actor_user or {}).get("role", "none"),
                action="ACCESS_DENIED_403",
                resource="audit_logs",
                status_code=exc.status_code,
                details={"reason": exc.message},
            )
            raise

        query = "SELECT audit_id, timestamp_utc, username, role, action, resource, status_code, details FROM audit_logs WHERE 1=1"
        params: List[Any] = []
        if role_filter and role_filter != "All":
            query += " AND role = ?"
            params.append(role_filter)
        if action_filter and action_filter != "All":
            query += " AND action = ?"
            params.append(action_filter)
        if status_filter is not None:
            query += " AND status_code = ?"
            params.append(int(status_filter))
        query += " ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def authenticate_user(
        self,
        username: str,
        password: str,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    ) -> Dict[str, Any]:
        """Authenticate a user with rate limiting, input validation, and audit logging."""
        actor_key = str(username or "anonymous").strip().lower()
        if rate_limiter is not None:
            max_auth = int(self.config.get("JALTRACE_RATE_LIMIT_MAX_AUTH", "5"))
            win_sec = int(self.config.get("JALTRACE_RATE_LIMIT_WINDOW_SEC", "60"))
            try:
                rate_limiter.check_and_consume(actor_key, "auth/login", max_auth, win_sec)
            except RateLimitExceededError as exc:
                self.write_audit_log(
                    username=actor_key,
                    role="unknown",
                    action="RATE_LIMIT_EXCEEDED_429",
                    resource="auth/login",
                    status_code=429,
                    details={"retry_after_seconds": exc.retry_after_seconds},
                )
                raise

        uname = validate_username(username)
        pwd = validate_password_input(password)

        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ? AND is_active = 1", (uname,)).fetchone()

        if not row or not verify_password(pwd, row["password_hash"]):
            self.write_audit_log(
                username=uname,
                role=row["role"] if row else "unknown",
                action="LOGIN_FAILED",
                resource="auth/login",
                status_code=401,
                details={"reason": "Invalid username or password"},
            )
            raise AuthenticationError("Invalid username or password.")

        ttl = int(self.config.get("JALTRACE_SESSION_TTL_SECONDS", "3600"))
        token = create_session_token(row["username"], row["role"], self.config["JALTRACE_SECRET_KEY"], ttl_seconds=ttl)
        user_info = sanitize_record(dict(row))
        self.write_audit_log(
            username=row["username"],
            role=row["role"],
            action="LOGIN_SUCCESS",
            resource="auth/login",
            status_code=200,
            details={"display_name": row["display_name"]},
        )
        return {"user": user_info, "session_token": token}

    def execute_protected_action(
        self,
        user: Optional[Dict[str, Any]],
        action: str,
        resource: str,
        handler: Callable[[], Any],
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        endpoint: Optional[str] = None,
        max_requests: Optional[int] = None,
        window_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute a protected action with rate limiting, RBAC (403), validation (400), and audit log."""
        uname = (user or {}).get("username", "anonymous")
        role = (user or {}).get("role", "none")
        ep = endpoint or f"api/{action}"

        try:
            if rate_limiter is not None:
                limit = max_requests if max_requests is not None else int(self.config.get("JALTRACE_RATE_LIMIT_MAX_API", "15"))
                win = window_seconds if window_seconds is not None else int(self.config.get("JALTRACE_RATE_LIMIT_WINDOW_SEC", "60"))
                rate_limiter.check_and_consume(uname, ep, limit, win)

            check_role_permission(user, action)
            result = handler()
            self.write_audit_log(
                username=uname,
                role=role,
                action=action.upper(),
                resource=resource,
                status_code=200,
                details={"outcome": "success"},
            )
            return {"ok": True, "status_code": 200, "data": sanitize_record(result), "error": None}

        except RateLimitExceededError as exc:
            self.write_audit_log(
                username=uname,
                role=role,
                action="RATE_LIMIT_EXCEEDED_429",
                resource=ep,
                status_code=429,
                details={"retry_after_seconds": exc.retry_after_seconds},
            )
            return {"ok": False, "status_code": 429, "data": None, "error": exc.message}

        except ForbiddenError as exc:
            self.write_audit_log(
                username=uname,
                role=role,
                action="ACCESS_DENIED_403",
                resource=resource,
                status_code=403,
                details={"attempted_action": action, "reason": exc.message},
            )
            return {"ok": False, "status_code": 403, "data": None, "error": exc.message}

        except AuthenticationError as exc:
            return {"ok": False, "status_code": 401, "data": None, "error": exc.message}

        except ValidationError as exc:
            self.write_audit_log(
                username=uname,
                role=role,
                action="VALIDATION_ERROR_400",
                resource=resource,
                status_code=400,
                details={"attempted_action": action, "reason": exc.message},
            )
            return {"ok": False, "status_code": 400, "data": None, "error": exc.message}

        except Exception as exc:
            # Never crash the app or leak internal stack traces
            self.write_audit_log(
                username=uname,
                role=role,
                action="INTERNAL_ERROR_500",
                resource=resource,
                status_code=500,
                details={"attempted_action": action, "error_type": type(exc).__name__},
            )
            return {"ok": False, "status_code": 500, "data": None, "error": "Operation failed safely. Please check inputs."}

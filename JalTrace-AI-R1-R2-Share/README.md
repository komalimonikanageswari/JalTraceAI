# JalTrace AI – Phase-2 Complete Platform (R1–R5 & NFR)

## Project Overview

JalTrace AI is an AI-powered community water distribution monitoring platform designed to log tanker deliveries, detect anomalies and shortages, ensure fair allocation, enforce role-based security, and support Telugu/Hindi accessibility.

## Features Implemented (R1–R5 & NFR)

- **R1 – Delivery Logging**: QR-based tanker drop logging, optional flow sensor readings, one-tap resident confirmation, 2-hour overdue flagging, and area/household history (`delivery_logging.py`, `r1_ui.py`).
- **R2 – Anomaly & Shortage Detection**: Missed delivery detection, short-volume detection, irregular schedule detection, synthetic anomaly evaluation, 7-day shortage forecasting, and automated alert engine (`missed_delivery.py`, `short_volume.py`, `irregular_schedule.py`, `anomaly_evaluation.py`, `shortage_forecast.py`, `alert_engine.py`).
- **R3 – Fair Allocation Dashboard**: Household LPCD vs need (55 LPCD benchmark), Area Equity Index (0–1) highlighting areas `< 0.70`, water complaints lifecycle (`RAISED` → `CLOSED` with dates), and monthly PDF report export (`fair_allocation.py`, `r3_ui.py`).
- **R4 – Role-Based Access & Data Protection**: Login for `resident`, `tanker_operator`, `official`, and `admin` with 403 enforcement, input validation (400), sliding-window rate limiting (429), salted PBKDF2-SHA256 password hashing, `.env` secrets, sensitive field redaction, and admin-only audit logs (`auth_rbac.py`, `r4_ui.py`).
- **R5 – Multilingual & Accessible Web App**: English, Telugu (`te-IN`), and Hindi (`hi-IN`) UI switch, Web Speech API voice alert readout, 360px mobile-friendly layout without horizontal scrolling, and replayable 5-step onboarding (`i18n_r5.py`, `r5_ui.py`).
- **NFR – Performance, Automated Tests & One-Command Setup**: `< 2s` dashboard pipeline benchmark, `>= 60%` test coverage runner, E2E integration test, `./start.sh`, and Docker Compose setup.

## One-Command Setup

### Option A: Local Start Script
```bash
chmod +x start.sh
./start.sh
```

### Option B: Docker Compose
```bash
docker compose up --build
```

Then open **http://localhost:8501** in your browser.

### Demo Role Credentials
| Role | Username | Password |
| :--- | :--- | :--- |
| Resident | `resident1` | `Resident@123` |
| Tanker Operator | `operator1` | `Operator@123` |
| Official | `official1` | `Official@123` |
| Admin | `admin1` | `Admin@123` |

## Environment Variables (`.env`)
Copy `.env.example` to `.env`:
- `JALTRACE_SECRET_KEY`: HMAC-SHA256 signing key for session tokens
- `JALTRACE_SESSION_TTL_SECONDS`: Session lifetime in seconds (default `3600`)
- `JALTRACE_RATE_LIMIT_WINDOW_SEC`: Sliding rate-limit window in seconds (default `60`)
- `JALTRACE_RATE_LIMIT_MAX_AUTH`: Max login attempts per window (default `5`)
- `JALTRACE_RATE_LIMIT_MAX_API`: Max API actions per window (default `15`)

## Automated Tests & Performance Benchmark

Run the full test suite with coverage report (`>= 60%`):
```bash
python3 run_tests.py
```

Run the end-to-end integration test:
```bash
python3 -m unittest test_e2e_flow.py -v
```

Run the performance benchmark (`< 2.0s`):
```bash
python3 benchmark_performance.py
```

"""NFR Performance Benchmark Script for JalTrace AI.

Verifies that core dashboard data processing, R2 anomaly/forecast pipelines,
R3 fair allocation + PDF generation, and R4 RBAC checks complete under 2.0s.
"""

import os
import tempfile
import time
import urllib.request
import numpy as np
import pandas as pd

from auth_rbac import SecurityStore, SlidingWindowRateLimiter
from fair_allocation import (
    FairAllocationStore,
    compute_area_equity_index,
    compute_household_allocation,
    generate_monthly_pdf_report,
)
from irregular_schedule import detect_irregular_schedules
from missed_delivery import build_schedule_and_actual_from_df, evaluate_delivery_schedule
from short_volume import detect_short_volumes
from shortage_forecast import forecast_shortages

THRESHOLD_SECONDS = 2.0


def build_benchmark_supply_df() -> pd.DataFrame:
    np.random.seed(42)
    localities = [
        "Green Park", "Lake View", "Hill Top", "Old Town", "East Colony",
        "West Colony", "River Side", "Sunrise Nagar", "Market Area", "Central Ward",
    ]
    rows = []
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30)
    for date in dates:
        for loc in localities:
            planned = int(np.random.randint(8000, 15000))
            delivered = int(planned * np.random.uniform(0.65, 1.05))
            rows.append({
                "Date": date,
                "Locality": loc,
                "Planned_Liters": planned,
                "Delivered_Liters": delivered,
                "Delay_Minutes": int(np.random.randint(0, 120)),
            })
    return pd.DataFrame(rows)


def run_benchmark() -> int:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_benchmark_supply_df()
        now_ts = pd.Timestamp.now()
        sched, actual = build_schedule_and_actual_from_df(df, use_synthetic_demo=True, reference_time=now_ts)
        sched_eval = evaluate_delivery_schedule(sched, actual, current_time=now_ts)
        _short_eval = detect_short_volumes(sched_eval)
        _irreg_eval = detect_irregular_schedules(sched_eval)
        _forecast = forecast_shortages(df, horizon_days=7, min_history_days=14)

        r3_store = FairAllocationStore(db_path=os.path.join(tmpdir, "r3.db"), seed_demo_data=True)
        sec_store = SecurityStore(db_path=os.path.join(tmpdir, "r4.db"), seed_demo_users=True)
        limiter = SlidingWindowRateLimiter()
        _admin = sec_store.authenticate_user("admin1", "Admin@123", rate_limiter=limiter)["user"]

        hh_alloc = compute_household_allocation(df, r3_store.list_household_profiles())
        eq_df = compute_area_equity_index(df, hh_alloc)
        _pdf = generate_monthly_pdf_report("2026-12", df, eq_df, r3_store.list_complaints())

    elapsed = time.perf_counter() - start
    print(f"Core Dashboard & Analytics Pipeline Load Time: {elapsed:.3f}s (Target: < {THRESHOLD_SECONDS:.1f}s)")

    # Optional live HTTP check if Streamlit is running on localhost:8501
    try:
        http_start = time.perf_counter()
        with urllib.request.urlopen("http://localhost:8501", timeout=2.0) as resp:
            status = resp.status
        http_elapsed = time.perf_counter() - http_start
        print(f"Live Streamlit HTTP GET http://localhost:8501 -> {status} in {http_elapsed:.3f}s")
    except Exception:
        print("Live Streamlit server not probed (run `streamlit run app.py` to test HTTP latency).")

    if elapsed >= THRESHOLD_SECONDS:
        print("FAIL: Dashboard pipeline exceeded 2.0s threshold.")
        return 1
    print("PASS: Dashboard loads under 2 seconds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_benchmark())

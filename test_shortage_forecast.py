"""Unit tests for JalTrace AI 7-Day Shortage Forecasting (R2 - Requirement 5)."""

import unittest
import numpy as np
import pandas as pd

from shortage_forecast import (
    OUTPUT_COLUMNS,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MODERATE,
    classify_risk,
    forecast_shortages,
    get_ineligible_localities,
    summarize_forecast,
)


def _make_history(locality, start_date, days, planned_list, delivered_list):
    """Helper to build historical daily records for a single locality."""
    dates = pd.date_range(start=start_date, periods=days)
    return pd.DataFrame({
        "Date": dates,
        "Locality": [locality] * days,
        "Planned_Liters": planned_list,
        "Delivered_Liters": delivered_list,
    })


class TestShortageForecast(unittest.TestCase):
    """Test suite verifying 7-day forecasting logic, safety, and determinism."""

    def test_1_exactly_seven_forecast_days_per_eligible_locality(self):
        """Every eligible locality must receive exactly 7 consecutive future forecast days."""
        hist_a = _make_history("Green Park", "2026-12-01", 10, [10000] * 10, [9000] * 10)
        hist_b = _make_history("Hill Top", "2026-12-05", 8, [12000] * 8, [8000] * 8)
        hist = pd.concat([hist_a, hist_b], ignore_index=True)

        forecast = forecast_shortages(hist)

        self.assertEqual(list(forecast.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(forecast), 14)

        for loc, last_hist in [("Green Park", pd.Timestamp("2026-12-10")), ("Hill Top", pd.Timestamp("2026-12-12"))]:
            sub = forecast.loc[forecast["Locality"] == loc].sort_values("Forecast_Date")
            self.assertEqual(len(sub), 7)
            expected_dates = [last_hist + pd.Timedelta(days=i) for i in range(1, 8)]
            self.assertEqual(list(sub["Forecast_Date"]), expected_dates)

    def test_2_correct_shortage_calculation(self):
        """Constant daily history must yield exact demand, available, shortage, and percentage."""
        hist = _make_history("Old Town", "2026-12-01", 10, [10000] * 10, [7500] * 10)
        forecast = forecast_shortages(hist)

        self.assertEqual(len(forecast), 7)
        self.assertTrue((forecast["Forecast_Demand_Liters"] == 10000.0).all())
        self.assertTrue((forecast["Forecast_Available_Liters"] == 7500.0).all())
        self.assertTrue((forecast["Forecast_Shortage_Liters"] == 2500.0).all())
        self.assertTrue((forecast["Forecast_Shortage_Percentage"] == 25.0).all())
        self.assertTrue((forecast["Risk_Level"] == RISK_CRITICAL).all())

    def test_3_no_negative_shortage_values(self):
        """When available water exceeds demand, shortage litres and percentage must be 0.0."""
        hist = _make_history("Lake View", "2026-12-01", 10, [10000] * 10, [11500] * 10)
        forecast = forecast_shortages(hist)

        self.assertEqual(len(forecast), 7)
        self.assertTrue((forecast["Forecast_Shortage_Liters"] == 0.0).all())
        self.assertTrue((forecast["Forecast_Shortage_Percentage"] == 0.0).all())
        self.assertTrue((forecast["Forecast_Demand_Liters"] >= 0.0).all())
        self.assertTrue((forecast["Forecast_Available_Liters"] >= 0.0).all())
        self.assertTrue((forecast["Risk_Level"] == RISK_LOW).all())

    def test_4_correct_risk_classification_boundaries(self):
        """Verify consistent risk thresholds across all boundaries and invalid inputs."""
        self.assertEqual(classify_risk(0.0), RISK_LOW)
        self.assertEqual(classify_risk(4.99), RISK_LOW)
        self.assertEqual(classify_risk(5.0), RISK_MODERATE)
        self.assertEqual(classify_risk(14.99), RISK_MODERATE)
        self.assertEqual(classify_risk(15.0), RISK_HIGH)
        self.assertEqual(classify_risk(24.99), RISK_HIGH)
        self.assertEqual(classify_risk(25.0), RISK_CRITICAL)
        self.assertEqual(classify_risk(60.0), RISK_CRITICAL)
        # Edge/invalid inputs default safely to Low
        self.assertEqual(classify_risk(-5.0), RISK_LOW)
        self.assertEqual(classify_risk(np.nan), RISK_LOW)
        self.assertEqual(classify_risk(None), RISK_LOW)

    def test_5_insufficient_history_handling(self):
        """Localities with fewer than 5 valid daily records must be skipped safely."""
        short_hist = _make_history("West Colony", "2026-12-01", 4, [10000] * 4, [7000] * 4)
        valid_hist = _make_history("East Colony", "2026-12-01", 5, [10000] * 5, [8000] * 5)
        combined = pd.concat([short_hist, valid_hist], ignore_index=True)

        forecast = forecast_shortages(combined)
        ineligible = get_ineligible_localities(combined)

        self.assertEqual(set(forecast["Locality"].unique()), {"East Colony"})
        self.assertEqual(len(forecast), 7)
        self.assertEqual(ineligible, [("West Colony", 4)])

    def test_6_missing_and_invalid_values_handled_safely(self):
        """Missing, NaN, infinite, negative, malformed dates, and blank areas must not crash."""
        self.assertTrue(forecast_shortages(None).empty)
        self.assertTrue(forecast_shortages(pd.DataFrame()).empty)
        self.assertTrue(forecast_shortages(pd.DataFrame({"Locality": ["A"]})).empty)

        valid = _make_history("River Side", "2026-12-01", 7, [10000] * 7, [9000] * 7)
        # Add invalid rows plus a duplicate same-day split delivery that sums cleanly
        bad = pd.DataFrame([
            {"Date": "not-a-date", "Locality": "River Side", "Planned_Liters": 5000, "Delivered_Liters": 4000},
            {"Date": "2026-12-08", "Locality": None, "Planned_Liters": 5000, "Delivered_Liters": 4000},
            {"Date": "2026-12-08", "Locality": "River Side", "Planned_Liters": np.nan, "Delivered_Liters": 4000},
            {"Date": "2026-12-08", "Locality": "River Side", "Planned_Liters": -1000, "Delivered_Liters": 4000},
            {"Date": "2026-12-08", "Locality": "River Side", "Planned_Liters": 10000, "Delivered_Liters": -500},
            {"Date": "2026-12-08", "Locality": "River Side", "Planned_Liters": np.inf, "Delivered_Liters": 4000},
            {"Date": "2026-12-08", "Locality": "River Side", "Planned_Liters": "bad", "Delivered_Liters": 4000},
        ])
        combined = pd.concat([valid, bad], ignore_index=True)

        forecast = forecast_shortages(combined)
        self.assertEqual(len(forecast), 7)
        self.assertTrue((forecast["Forecast_Demand_Liters"] == 10000.0).all())
        self.assertTrue((forecast["Forecast_Available_Liters"] == 9000.0).all())
        self.assertTrue((forecast["Forecast_Shortage_Liters"] == 1000.0).all())
        self.assertTrue((forecast["Forecast_Shortage_Percentage"] == 10.0).all())
        self.assertTrue((forecast["Risk_Level"] == RISK_MODERATE).all())

    def test_7_multiple_localities_handled_independently(self):
        """Each locality must get independent demand, shortage, and risk summaries."""
        surplus = _make_history("Green Park", "2026-12-01", 10, [10000] * 10, [10500] * 10)
        moderate = _make_history("Central Ward", "2026-12-01", 10, [10000] * 10, [9000] * 10)
        high = _make_history("Sunrise Nagar", "2026-12-01", 10, [10000] * 10, [8000] * 10)
        critical = _make_history("Hill Top", "2026-12-01", 10, [10000] * 10, [6500] * 10)
        combined = pd.concat([surplus, moderate, high, critical], ignore_index=True)

        forecast = forecast_shortages(combined)
        area_summary, kpis = summarize_forecast(forecast)
        risk_by_area = dict(zip(area_summary["Locality"], area_summary["Risk_Level"]))

        self.assertEqual(risk_by_area["Green Park"], RISK_LOW)
        self.assertEqual(risk_by_area["Central Ward"], RISK_MODERATE)
        self.assertEqual(risk_by_area["Sunrise Nagar"], RISK_HIGH)
        self.assertEqual(risk_by_area["Hill Top"], RISK_CRITICAL)
        self.assertEqual(kpis["localities_forecasted"], 4)
        self.assertEqual(kpis["localities_at_risk"], 3)
        self.assertEqual(kpis["total_demand"], 280000.0)
        # 7 days * (0 + 1000 + 2000 + 3500) = 45,500 L
        self.assertEqual(kpis["total_shortage"], 45500.0)

    def test_8_deterministic_output_for_identical_inputs(self):
        """Identical inputs must produce byte-for-byte identical forecasts and KPIs."""
        rng = np.random.default_rng(7)
        planned = rng.integers(9000, 14000, size=15).tolist()
        delivered = [int(p * rng.uniform(0.7, 1.05)) for p in planned]
        hist = _make_history("Market Area", "2026-12-01", 15, planned, delivered)

        f1 = forecast_shortages(hist)
        f2 = forecast_shortages(hist.copy())
        s1, k1 = summarize_forecast(f1)
        s2, k2 = summarize_forecast(f2)

        pd.testing.assert_frame_equal(f1, f2)
        pd.testing.assert_frame_equal(s1, s2)
        self.assertEqual(k1, k2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

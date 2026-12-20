"""Unit tests for JalTrace AI Synthetic Anomaly Evaluation (R2 - Requirement 4)."""

import unittest
import pandas as pd

from anomaly_evaluation import (
    GT_IRREGULAR,
    GT_MISSED,
    GT_NORMAL,
    GT_SHORT,
    OUTCOME_FN,
    OUTCOME_FP,
    OUTCOME_TN,
    OUTCOME_TP,
    PRECISION_THRESHOLD_PCT,
    RECALL_THRESHOLD_PCT,
    TOTAL_INJECTED_ANOMALIES,
    compute_classification_metrics,
    evaluate_anomaly_detection,
    generate_synthetic_evaluation_dataset,
    run_default_synthetic_evaluation,
)


class TestSyntheticAnomalyEvaluation(unittest.TestCase):
    """Test suite verifying evaluation fairness, metrics, and threshold compliance."""

    def test_1_exactly_20_unique_anomalies_injected(self):
        """Dataset must contain exactly 20 distinct injected anomalies across all 3 categories."""
        sched_df, actual_df, gt_df = generate_synthetic_evaluation_dataset(seed=42)

        self.assertEqual(len(sched_df), 200)
        self.assertEqual(len(gt_df), 200)
        self.assertEqual(int(gt_df["Ground_Truth_Anomaly"].sum()), TOTAL_INJECTED_ANOMALIES)
        self.assertEqual(gt_df.duplicated(subset=["Locality", "Scheduled_DateTime"]).sum(), 0)

        counts = gt_df["Ground_Truth_Type"].value_counts()
        self.assertEqual(int(counts.get(GT_MISSED, 0)), 4)
        self.assertEqual(int(counts.get(GT_SHORT, 0)), 8)
        self.assertEqual(int(counts.get(GT_IRREGULAR, 0)), 8)
        self.assertEqual(int(counts.get(GT_NORMAL, 0)), 180)
        # 4 missed deliveries omitted from actual_df -> 196 recorded deliveries
        self.assertEqual(len(actual_df), 196)

    def test_2_ground_truth_labels_consistent_and_isolated(self):
        """Detector inputs must not contain ground-truth labels, and normal rows stay False."""
        sched_df, actual_df, gt_df = generate_synthetic_evaluation_dataset(seed=42)

        forbidden_cols = {"Ground_Truth_Anomaly", "Ground_Truth_Type", "Injection_Note"}
        self.assertTrue(forbidden_cols.isdisjoint(set(sched_df.columns)))
        self.assertTrue(forbidden_cols.isdisjoint(set(actual_df.columns)))

        normal_rows = gt_df.loc[gt_df["Ground_Truth_Type"] == GT_NORMAL]
        anom_rows = gt_df.loc[gt_df["Ground_Truth_Type"] != GT_NORMAL]
        self.assertFalse(normal_rows["Ground_Truth_Anomaly"].any())
        self.assertTrue(anom_rows["Ground_Truth_Anomaly"].all())

    def test_3_evaluation_is_reproducible(self):
        """Same seed must produce identical results and metrics across runs."""
        res1, m1, cat1 = run_default_synthetic_evaluation(seed=42)
        res2, m2, cat2 = run_default_synthetic_evaluation(seed=42)

        self.assertEqual(m1, m2)
        pd.testing.assert_frame_equal(res1, res2)
        pd.testing.assert_frame_equal(cat1, cat2)

    def test_4_precision_and_recall_formulas_and_zero_denominators(self):
        """Precision/recall formulas must be exact and handle zero denominators safely."""
        m = compute_classification_metrics(tp=16, fp=4, fn=4)
        self.assertAlmostEqual(m["precision"], 0.8, places=6)
        self.assertAlmostEqual(m["recall"], 0.8, places=6)
        self.assertAlmostEqual(m["precision_pct"], 80.0, places=4)
        self.assertAlmostEqual(m["recall_pct"], 80.0, places=4)
        self.assertTrue(m["passes_both"])

        # Zero denominators must return 0.0 without ZeroDivisionError
        z_all = compute_classification_metrics(tp=0, fp=0, fn=0)
        self.assertEqual(z_all["precision"], 0.0)
        self.assertEqual(z_all["recall"], 0.0)
        self.assertFalse(z_all["passes_both"])

        z_prec = compute_classification_metrics(tp=0, fp=0, fn=5)
        self.assertEqual(z_prec["precision"], 0.0)
        self.assertEqual(z_prec["recall"], 0.0)

        z_rec = compute_classification_metrics(tp=0, fp=5, fn=0)
        self.assertEqual(z_rec["precision"], 0.0)
        self.assertEqual(z_rec["recall"], 0.0)

    def test_5_tp_fp_fn_tn_classification_on_known_mini_case(self):
        """Verify TP, FP, FN, and TN classification on a controlled 4-slot mini dataset."""
        ref_time = pd.Timestamp("2026-12-18 20:00")
        scheduled = pd.DataFrame([
            # TP: labeled Missed and actually missing
            {"Locality": "Area A", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Planned_Liters": 10000},
            # FP: labeled Normal but actually delivered short
            {"Locality": "Area B", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Planned_Liters": 10000},
            # FN: labeled Short-Volume but actually delivered in full
            {"Locality": "Area C", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Planned_Liters": 10000},
            # TN: labeled Normal and delivered in full
            {"Locality": "Area D", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Planned_Liters": 10000},
        ])
        actual = pd.DataFrame([
            {"Locality": "Area B", "Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Actual_Delivery_Time": pd.Timestamp("2026-12-18 08:05"), "Delivered_Liters": 7000, "Delay_Minutes": 5},
            {"Locality": "Area C", "Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Actual_Delivery_Time": pd.Timestamp("2026-12-18 08:00"), "Delivered_Liters": 10000, "Delay_Minutes": 0},
            {"Locality": "Area D", "Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Actual_Delivery_Time": pd.Timestamp("2026-12-18 08:02"), "Delivered_Liters": 10200, "Delay_Minutes": 2},
        ])
        gt = pd.DataFrame([
            {"Locality": "Area A", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Expected_Liters": 10000.0, "Ground_Truth_Anomaly": True, "Ground_Truth_Type": GT_MISSED, "Injection_Note": "missed"},
            {"Locality": "Area B", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Expected_Liters": 10000.0, "Ground_Truth_Anomaly": False, "Ground_Truth_Type": GT_NORMAL, "Injection_Note": "normal"},
            {"Locality": "Area C", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Expected_Liters": 10000.0, "Ground_Truth_Anomaly": True, "Ground_Truth_Type": GT_SHORT, "Injection_Note": "short"},
            {"Locality": "Area D", "Scheduled_Date": "2026-12-18", "Scheduled_Time": "08:00", "Scheduled_DateTime": pd.Timestamp("2026-12-18 08:00"), "Expected_Liters": 10000.0, "Ground_Truth_Anomaly": False, "Ground_Truth_Type": GT_NORMAL, "Injection_Note": "normal"},
        ])

        res, metrics, _ = evaluate_anomaly_detection(scheduled, actual, gt, current_time=ref_time)
        outcomes = dict(zip(res["Locality"], res["Outcome"]))

        self.assertEqual(outcomes["Area A"], OUTCOME_TP)
        self.assertEqual(outcomes["Area B"], OUTCOME_FP)
        self.assertEqual(outcomes["Area C"], OUTCOME_FN)
        self.assertEqual(outcomes["Area D"], OUTCOME_TN)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertAlmostEqual(metrics["precision_pct"], 50.0, places=4)
        self.assertAlmostEqual(metrics["recall_pct"], 50.0, places=4)
        self.assertFalse(metrics["passes_both"])

    def test_6_detectors_integrate_and_single_count_per_record(self):
        """All three existing detectors must integrate cleanly with zero double-counting."""
        res, metrics, cat_df = run_default_synthetic_evaluation(seed=42)

        self.assertEqual(len(res), 200)
        self.assertEqual(metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"], 200)
        self.assertEqual(metrics["tp"] + metrics["fn"], TOTAL_INJECTED_ANOMALIES)
        self.assertEqual(metrics["total_detected"], metrics["tp"] + metrics["fp"])
        self.assertEqual(int(cat_df["Injected"].sum()), TOTAL_INJECTED_ANOMALIES)
        self.assertEqual(int(cat_df["TP"].sum()), 20)

    def test_7_official_precision_and_recall_thresholds_met(self):
        """Both Precision and Recall must reach at least 80% on the 20-anomaly benchmark."""
        _, metrics, _ = run_default_synthetic_evaluation(seed=42)

        self.assertGreaterEqual(metrics["precision_pct"], PRECISION_THRESHOLD_PCT)
        self.assertGreaterEqual(metrics["recall_pct"], RECALL_THRESHOLD_PCT)
        self.assertTrue(metrics["passes_precision"])
        self.assertTrue(metrics["passes_recall"])
        self.assertTrue(metrics["passes_both"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

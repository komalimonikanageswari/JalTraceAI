"""One-command NFR Test & Coverage Runner for JalTrace AI Phase-2."""

import ast
import os
import sys
import trace
import unittest

PHASE2_LOGIC_MODULES = (
    "auth_rbac.py",
    "fair_allocation.py",
    "i18n_r5.py",
    "missed_delivery.py",
    "short_volume.py",
    "irregular_schedule.py",
    "shortage_forecast.py",
    "alert_engine.py",
    "alert_integration.py",
    "ui_formatters.py",
)

TEST_MODULES = [
    "test_fair_allocation",
    "test_auth_rbac",
    "test_i18n_r5",
    "test_e2e_flow",
    "test_missed_delivery",
    "test_short_volume",
    "test_irregular_schedule",
    "test_anomaly_evaluation",
    "test_shortage_forecast",
    "test_alert_engine",
    "test_alert_integration",
    "test_ui_formatters",
]


def _executable_lines(filepath: str) -> set:
    with open(filepath, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=filepath)
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # Skip docstrings
            lines.add(node.lineno)
    return lines


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(TEST_MODULES)
    runner = unittest.TextTestRunner(verbosity=2)

    tracer = trace.Trace(count=True, trace=False)
    result = tracer.runfunc(runner.run, suite)
    results = tracer.results()

    print("\n--- Phase-2 Backend/Logic Coverage Summary ---")
    total_exec = 0
    total_hit = 0
    for mod in PHASE2_LOGIC_MODULES:
        abs_path = os.path.abspath(os.path.join(root, mod))
        if not os.path.exists(abs_path):
            continue
        exec_lines = _executable_lines(abs_path)
        hit_lines = {lineno for (fname, lineno), cnt in results.counts.items() if os.path.abspath(fname) == abs_path and cnt > 0}
        covered = len(exec_lines & hit_lines)
        total = max(1, len(exec_lines))
        pct = (covered / total) * 100.0
        total_exec += len(exec_lines)
        total_hit += covered
        print(f"  {mod:<24} {covered:>4}/{len(exec_lines):<4} ({pct:5.1f}%)")

    overall_pct = (total_hit / max(1, total_exec)) * 100.0
    print(f"  {'TOTAL':<24} {total_hit:>4}/{total_exec:<4} ({overall_pct:5.1f}%)")

    if not result.wasSuccessful():
        return 1
    if overall_pct < 60.0:
        print(f"FAIL: Coverage {overall_pct:.1f}% is below 60% target.")
        return 1
    print(f"PASS: All tests passed with {overall_pct:.1f}% coverage (>= 60%).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

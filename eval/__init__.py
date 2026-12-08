"""Evaluation framework (DESIGN.md §4.9, milestone M5).

``eval.run_eval`` scores a live pipeline run against the datagen-registered
gold set (``eval/gold/``) and writes Markdown + JSON reports to
``eval/reports/``. ``eval.metrics`` holds the pure comparison/aggregation
functions (no DB, no network) so the metric logic is unit-testable offline.
"""

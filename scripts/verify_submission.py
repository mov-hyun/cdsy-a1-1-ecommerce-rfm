"""Verify executable evidence and reconcile RFM with an independent CSV/Decimal calculation."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import DataAnalyzer


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    tests = unittest.TextTestRunner(verbosity=1).run(suite)
    assert tests.wasSuccessful(), "Pipeline tests failed"
    data = ROOT / "data/sample"
    provenance = json.loads((data / "provenance.json").read_text())
    for name, expected in provenance["sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name
    notebook = nbformat.read(ROOT / "notebooks/analysis_report.ipynb", as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
    assert all(cell.outputs for cell in cells)
    assert not any(output.output_type == "error" for cell in cells for output in cell.outputs)
    images = sum("image/png" in output.get("data", {}) for cell in cells for output in cell.outputs)
    assert images >= 6
    assert all("execution" in cell.metadata for cell in cells)

    analyzer = DataAnalyzer(data / "purchases.csv.gz", data / "images.npz")
    analyzer.load_data()
    assert analyzer.df.shape == (provenance["rows"], provenance["columns"])
    assert len(analyzer.df) >= 1000 and analyzer.df.shape[1] >= 8
    analyzer.add_features()
    rfm = analyzer.calculate_rfm()
    assert len(rfm.segment.unique()) >= 4
    amounts = defaultdict(Decimal)
    days = defaultdict(set)
    with gzip.open(data / "purchases.csv.gz", "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            customer = row["customer_id"]
            amounts[customer] += Decimal(row["amount_usd"])
            days[customer].add(row["order_date"])
    assert set(rfm.index) == set(amounts)
    for customer, amount in amounts.items():
        assert abs(rfm.loc[customer, "monetary"] - float(amount)) < 0.00001
        assert rfm.loc[customer, "frequency"] == len(days[customer])

    report = json.loads((ROOT / "reports/metrics.json").read_text())
    assert report["rows"] == len(analyzer.df)
    assert report["image_rows"] == int(analyzer.df.image_mean.notna().sum())
    assert abs(report["total_amount"] - float(sum(amounts.values()))) < 0.00001
    assert sum(group["customers"] for group in report["segments"]) == len(rfm)
    for name in ("histogram", "boxplot", "segments", "heatmap", "scatter", "monthly"):
        assert (ROOT / f"reports/figures/{name}.png").stat().st_size > 1000
    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_tests_passed": tests.testsRun,
        "executed_code_cells": len(cells),
        "notebook_error_outputs": 0,
        "notebook_image_outputs": images,
        "input_sha256_verified": True,
        "purchase_rows": len(analyzer.df),
        "customers": len(rfm),
        "segments": len(rfm.segment.unique()),
        "rfm_decimal_totals_and_distinct_days_verified": True,
        "total_amount_usd": str(sum(amounts.values())),
        "external_ai_evaluation": "not rerun",
    }
    (ROOT / "reports/verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""실행 결과를 검증하고 CSV와 Decimal로 독립 계산한 값과 RFM을 대조한다."""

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
    """테스트, 입력 파일, 노트북 실행 기록과 보고서 수치를 확인하고 결과를 저장한다."""
    # 기본 테스트를 먼저 통과해야 제출 산출물 검증을 진행한다.
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    tests = unittest.TextTestRunner(verbosity=1).run(suite)
    assert tests.wasSuccessful(), "Pipeline tests failed"
    data = ROOT / "data/sample"
    provenance = json.loads((data / "provenance.json").read_text())
    # 기록된 해시와 비교해 검증에 사용한 입력 파일이 바뀌지 않았는지 확인한다.
    for name, expected in provenance["sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name
    # 노트북을 재실행하지 않고 저장된 셀 순서, 오류 및 그림 출력 기록을 확인한다.
    notebook = nbformat.read(ROOT / "notebooks/analysis_report.ipynb", as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
    assert all(cell.outputs for cell in cells)
    assert not any(output.output_type == "error" for cell in cells for output in cell.outputs)
    images = sum("image/png" in output.get("data", {}) for cell in cells for output in cell.outputs)
    assert images >= 6
    assert all("execution" in cell.metadata for cell in cells)

    # 제출 데이터로 분석을 다시 계산해 명세의 크기와 세그먼트 구성을 확인한다.
    analyzer = DataAnalyzer(data / "purchases.csv.gz", data / "images.npz")
    analyzer.load_data()
    assert analyzer.df.shape == (provenance["rows"], provenance["columns"])
    assert len(analyzer.df) >= 1000 and analyzer.df.shape[1] >= 8
    analyzer.add_features()
    rfm = analyzer.calculate_rfm()
    assert len(rfm.segment.unique()) >= 4
    # 분석 코드와 독립적으로 금액을 Decimal로 합산하고 고객별 구매일 수를 센다.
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

    # 보고서의 기본 집계값을 재계산 결과와 대조하고 그림 파일의 존재 여부를 확인한다.
    report = json.loads((ROOT / "reports/metrics.json").read_text())
    assert report["rows"] == len(analyzer.df)
    assert report["image_rows"] == int(analyzer.df.image_mean.notna().sum())
    assert abs(report["total_amount"] - float(sum(amounts.values()))) < 0.00001
    assert sum(group["customers"] for group in report["segments"]) == len(rfm)
    for name in ("histogram", "boxplot", "segments", "heatmap", "scatter", "monthly"):
        assert (ROOT / f"reports/figures/{name}.png").stat().st_size > 1000
    # 통과한 검증 범위와 집계값을 JSON 증빙으로 남긴다.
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

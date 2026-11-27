"""Guard purchase-day frequency, money totals, imputation and masked image statistics."""

from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from src.pipeline import DataAnalyzer
from scripts.prepare_sample import prepare_sample


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.csv = self.root / "purchases.csv"
        self.images = self.root / "images.npz"
        self.frame = pd.DataFrame({
            "customer_id": ["a", "a", "a", "b"],
            "order_date": ["2022-01-01", "2022-01-01", "2022-01-03", "2022-01-04"],
            "article_id": ["001", "002", "001", "002"],
            "product_name": ["AB", None, "AB", "ABCD"],
            "category": ["Home", "Home", "Home", "Home"],
            "unit_price_usd": [1.25, 2.5, 3.0, 5.0],
            "quantity": [2, 1, 1, 2],
            "amount_usd": [2.5, 2.5, 3.0, 10.0],
            "image_key": ["one", None, "one", "one"],
        })
        self.frame.to_csv(self.csv, index=False)
        pixels = np.array([[[[0, 0, 0], [255, 255, 255]],
                             [[90, 90, 90], [90, 90, 90]]]], dtype=np.uint8)
        mask = np.array([[[[True], [True]], [[False], [False]]]])
        np.savez_compressed(self.images, pixels=pixels, valid_mask=mask, image_keys=["one"])

    def analyzer(self):
        analyzer = DataAnalyzer(self.csv, self.images)
        analyzer.load_data()
        return analyzer

    def test_load_preserves_product_ids_and_parses_dates(self):
        analyzer = self.analyzer()
        self.assertEqual(analyzer.df.loc[0, "article_id"], "001")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(analyzer.df.order_date))

    def test_load_rejects_invalid_amount_and_date(self):
        for column, invalid in [("amount_usd", -1), ("order_date", "invalid")]:
            broken = self.frame.copy()
            broken.loc[0, column] = invalid
            broken.to_csv(self.csv, index=False)
            with self.assertRaises(ValueError):
                self.analyzer()

    def test_vectorized_images_ignore_padding_and_preserve_missing(self):
        analyzer = self.analyzer()
        analyzer.add_features()
        self.assertAlmostEqual(analyzer.df.loc[0, "image_mean"], 0.5)
        self.assertAlmostEqual(analyzer.df.loc[0, "image_std"], 0.5)
        self.assertTrue(pd.isna(analyzer.df.loc[1, "image_mean"]))
        self.assertEqual(analyzer.df.loc[3, "name_length"], 4)
        self.assertTrue(pd.isna(analyzer.df.loc[1, "name_length"]))

    def test_group_median_imputation_uses_global_fallback_and_records_flag(self):
        for method in ("handle_missing", "handle_missing_values"):
            with self.subTest(method=method):
                analyzer = self.analyzer()
                analyzer.add_features()
                analyzer.df.loc[1, "category"] = "No known names"
                report = getattr(analyzer, method)("name_length", "category", "median")
                self.assertEqual(analyzer.df.loc[1, "name_length"], 2)
                self.assertTrue(analyzer.df.loc[1, "name_length_imputed"])
                self.assertEqual(report["before"], 1)
                self.assertEqual(report["after"], 0)

    def test_iqr_threshold_detects_extreme_without_mutating_money(self):
        analyzer = self.analyzer()
        before = analyzer.df.amount_usd.copy()
        detected = analyzer.detect_outliers("amount_usd", threshold=1.5)
        self.assertEqual(detected.index.tolist(), [3])
        pd.testing.assert_series_equal(before, analyzer.df.amount_usd)
        with self.assertRaises(ValueError):
            analyzer.detect_outliers("amount_usd", threshold=-1)

    def test_rfm_counts_purchase_days_and_filters_future_records(self):
        result = self.analyzer().calculate_rfm(reference_date="2022-01-03")
        self.assertEqual(result.index.tolist(), ["a"])
        self.assertEqual(result.loc["a", "recency"], 0)
        self.assertEqual(result.loc["a", "frequency"], 2)
        self.assertEqual(result.loc["a", "monetary"], 8)

    def test_equal_rfm_values_get_equal_scores_independent_of_row_order(self):
        analyzer = self.analyzer()
        tied = analyzer.df.iloc[[0]].copy()
        tied.loc[:, "customer_id"] = "c"
        analyzer.df = pd.concat([analyzer.df, tied.assign(order_date=pd.Timestamp("2022-01-01"))], ignore_index=True)
        result = analyzer.calculate_rfm(reference_date="2022-01-04")
        reordered = analyzer.df.sample(frac=1, random_state=7)
        analyzer.df = reordered
        pd.testing.assert_frame_equal(result.sort_index(), analyzer.calculate_rfm("2022-01-04").sort_index())
        self.assertEqual(result.loc["b", "frequency_score"], result.loc["c", "frequency_score"])

    def test_rfm_rejects_empty_history(self):
        with self.assertRaises(ValueError):
            self.analyzer().calculate_rfm("2020-01-01")

    def test_preparation_converts_grayscale_and_excludes_truncated_customer(self):
        (self.root / "gray.pgm").write_bytes(b"P5\n2 2\n255\n" + bytes([0, 255, 64, 128]))
        raw = self.frame.rename(columns={"image_key": "image_path"})
        raw["image_path"] = "gray.pgm"
        raw.to_csv(self.root / "purchases.csv", index=False)
        pd.DataFrame({"article_id": ["001", "002"], "image_path": ["gray.pgm", "gray.pgm"],
                      "source_url": ["https://example.com/image", "https://example.com/image"]}).to_csv(
                          self.root / "image_sources.csv", index=False)
        output = self.root / "out"
        with redirect_stdout(StringIO()):
            prepare_sample(self.root, output, stride=1)
        sample = pd.read_csv(output / "purchases.csv.gz")
        self.assertEqual(sample.customer_id.unique().tolist(), ["a"])
        with np.load(output / "images.npz") as images:
            self.assertEqual(images["pixels"].shape, (1, 2, 2, 3))
            self.assertEqual(images["pixels"][0, 1, 0].tolist(), [64, 64, 64])


if __name__ == "__main__":
    unittest.main()

"""Reusable preprocessing and RFM analysis for the supplied purchase sample."""

from pathlib import Path

import numpy as np
import pandas as pd


class DataAnalyzer:
    """Keep preprocessing decisions explicit while sharing one validated dataframe."""

    def __init__(self, data_path, image_path):
        self.data_path = Path(data_path)
        self.image_path = Path(image_path)
        self.df = None
        self.rfm = None

    def load_data(self):
        """Load a CSV/CSV.gz, preserve IDs, and reject invalid dates or purchase amounts."""
        identifiers = {key: "string" for key in (
            "customer_id", "article_id", "product_name", "category", "image_key"
        )}
        frame = pd.read_csv(self.data_path, dtype=identifiers)
        required = set(identifiers) | {"order_date", "unit_price_usd", "quantity", "amount_usd"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if frame.empty or frame[["customer_id", "article_id", "order_date"]].isna().any().any():
            raise ValueError("Purchase history and its identifiers must be populated")
        frame["order_date"] = pd.to_datetime(frame["order_date"], format="%Y-%m-%d", errors="raise").dt.normalize()
        for column in ("unit_price_usd", "quantity", "amount_usd"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not np.isfinite(frame[column]).all() or (frame[column] <= 0).any():
                raise ValueError(f"{column} must contain positive finite numbers")
        if not np.allclose(frame.amount_usd, frame.unit_price_usd * frame.quantity, atol=0.011, rtol=0):
            raise ValueError("Purchase amounts disagree with unit price times quantity")
        self.df = frame
        return self.df

    def add_features(self):
        """Map real image statistics and nullable name lengths back onto purchase rows."""
        self.df["name_length"] = self.df.product_name.str.len().astype("Float64")
        with np.load(self.image_path, allow_pickle=False) as archive:
            pixels = archive["pixels"]
            mask = archive["valid_mask"]
            keys = archive["image_keys"]
        if (pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8
                or mask.shape != pixels.shape[:-1] + (1,) or mask.dtype != np.bool_
                or len(keys) != len(pixels) or len(np.unique(keys)) != len(keys)
                or not mask.any(axis=(1, 2, 3)).all()):
            raise ValueError("Image archive must have unique keys, RGB uint8 pixels and valid masks")
        # Padding is masked so background added for batching cannot change image statistics.
        batch = np.where(mask, pixels.astype(np.float32) / 255.0, np.nan)
        features = pd.DataFrame({
            "image_mean": np.nanmean(batch, axis=(1, 2, 3)),
            "image_std": np.nanstd(batch, axis=(1, 2, 3)),
        }, index=keys)
        self.df["image_mean"] = self.df.image_key.map(features.image_mean)
        self.df["image_std"] = self.df.image_key.map(features.image_std)
        if (self.df.image_key.notna() & self.df.image_mean.isna()).any():
            raise ValueError("A declared image key is missing from the image archive")
        return features

    def handle_missing(self, column, group_col, strategy="median"):
        """Impute a numeric feature by group statistic, then global statistic, with a flag."""
        if strategy not in ("median", "mean"):
            raise ValueError("Choose a median or mean group statistic")
        values = pd.to_numeric(self.df[column], errors="raise").astype(float)
        missing = values.isna()
        group_values = values.groupby(self.df[group_col], dropna=False).transform(strategy)
        fallback = getattr(values, strategy)()
        if not np.isfinite(fallback):
            raise ValueError(f"No observed values available for {column}")
        self.df[column] = values.fillna(group_values).fillna(fallback)
        flag = f"{column}_imputed"
        self.df[flag] = self.df.get(flag, False) | missing
        return {"before": int(missing.sum()), "after": int(self.df[column].isna().sum()),
                "strategy": strategy, "group_col": group_col}

    def handle_missing_values(self, column, group_col, strategy="median"):
        """Keep existing callers compatible with the required handle_missing API."""
        return self.handle_missing(column, group_col, strategy=strategy)

    def detect_outliers(self, column, threshold=1.5):
        """Return IQR-flagged rows and their bounds without changing original purchases."""
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("The IQR threshold must be finite and non-negative")
        q1, q3 = self.df[column].quantile([0.25, 0.75])
        if pd.isna(q1) or pd.isna(q3):
            raise ValueError("IQR requires observed numeric values")
        iqr = q3 - q1
        lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        result = self.df.loc[(self.df[column] < lower) | (self.df[column] > upper)].copy()
        result.attrs.update(q1=q1, q3=q3, lower=lower, upper=upper, threshold=threshold)
        return result

    def summary_statistics(self, columns):
        """Return mean, median, sample SD and quartiles for selected numeric features."""
        result = self.df[columns].describe().T
        result["median"] = self.df[columns].median()
        return result[["count", "mean", "median", "std", "min", "25%", "75%", "max"]]

    def calculate_rfm(self, reference_date=None):
        """Score each customer's history through the reference date, using distinct purchase days."""
        reference = pd.Timestamp(reference_date or self.df.order_date.max()).normalize()
        history = self.df.loc[self.df.order_date <= reference]
        if history.empty or pd.isna(reference):
            raise ValueError("No purchase history exists at the reference date")
        grouped = history.groupby("customer_id", sort=True)
        result = grouped.agg(last_purchase=("order_date", "max"),
                             frequency=("order_date", "nunique"),
                             monetary=("amount_usd", "sum"))
        result["recency"] = (reference - result.last_purchase).dt.days
        for column, ascending in (("recency", False), ("frequency", True), ("monetary", True)):
            # Average ranks give tied values the same score, independent of input row order.
            percentile = result[column].rank(method="average", pct=True, ascending=ascending)
            result[f"{column}_score"] = np.ceil(percentile * 4).clip(1, 4).astype(int)
        recent = result.recency_score >= 3
        frequent = result.frequency_score >= 3
        high_value = result.monetary_score >= 3
        result["segment"] = np.select(
            [recent & frequent & high_value, ~recent & frequent, recent & ~frequent, frequent],
            ["VIP", "At Risk", "Recent / Occasional", "Loyal"], default="Dormant",
        )
        result.attrs["reference_date"] = reference.isoformat()
        self.rfm = result
        return result

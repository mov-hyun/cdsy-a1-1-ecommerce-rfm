"""구매 표본의 전처리, 이미지·텍스트 피처 생성, RFM 고객 분석을 담당한다."""

from pathlib import Path

import numpy as np
import pandas as pd


class DataAnalyzer:
    """검증된 구매 데이터를 공유하며 단계별 전처리와 고객 분석을 수행한다."""

    def __init__(self, data_path, image_path):
        self.data_path = Path(data_path)
        self.image_path = Path(image_path)
        self.df = None
        self.rfm = None

    def load_data(self):
        """CSV를 읽어 ID를 보존하고 날짜·금액을 검증한 데이터프레임을 반환한다."""
        # 상품 코드의 앞자리 0과 고객 식별자가 숫자 변환으로 손실되지 않게 한다.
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
        # 잘못된 금액이 RFM에 반영되지 않도록 양수·유한값과 단가×수량을 확인한다.
        for column in ("unit_price_usd", "quantity", "amount_usd"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not np.isfinite(frame[column]).all() or (frame[column] <= 0).any():
                raise ValueError(f"{column} must contain positive finite numbers")
        if not np.allclose(frame.amount_usd, frame.unit_price_usd * frame.quantity, atol=0.011, rtol=0):
            raise ValueError("Purchase amounts disagree with unit price times quantity")
        self.df = frame
        return self.df

    def add_features(self):
        """상품명 길이와 이미지 통계를 구매 행에 연결하고 이미지별 피처 표를 반환한다."""
        # 상품명이 없으면 길이도 결측으로 두어 이후 대치 여부를 추적한다.
        self.df["name_length"] = self.df.product_name.str.len().astype("Float64")
        with np.load(self.image_path, allow_pickle=False) as archive:
            pixels = archive["pixels"]
            mask = archive["valid_mask"]
            keys = archive["image_keys"]
        # 잘못된 축·픽셀 형식·마스크가 통계를 왜곡하지 않도록 입력 배열을 검증한다.
        if (pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8
                or mask.shape != pixels.shape[:-1] + (1,) or mask.dtype != np.bool_
                or len(keys) != len(pixels) or len(np.unique(keys)) != len(keys)
                or not mask.any(axis=(1, 2, 3)).all()):
            raise ValueError("Image archive must have unique keys, RGB uint8 pixels and valid masks")
        # 밝기를 0~1로 정규화하고 크기를 맞추려고 붙인 패딩은 통계에서 제외한다.
        batch = np.where(mask, pixels.astype(np.float32) / 255.0, np.nan)
        # 높이·너비·RGB 축을 한 번에 축약해 이미지별 평균과 표준편차를 구한다.
        features = pd.DataFrame({
            "image_mean": np.nanmean(batch, axis=(1, 2, 3)),
            "image_std": np.nanstd(batch, axis=(1, 2, 3)),
        }, index=keys)
        # 같은 이미지를 여러 번 구매해도 통계는 한 번 계산한 값을 재사용한다.
        self.df["image_mean"] = self.df.image_key.map(features.image_mean)
        self.df["image_std"] = self.df.image_key.map(features.image_std)
        if (self.df.image_key.notna() & self.df.image_mean.isna()).any():
            raise ValueError("A declared image key is missing from the image archive")
        return features

    def handle_missing(self, column, group_col, strategy="median"):
        """그룹 통계와 전체 통계로 수치 결측을 대치하고 처리 건수·방식을 반환한다."""
        if strategy not in ("median", "mean"):
            raise ValueError("Choose a median or mean group statistic")
        values = pd.to_numeric(self.df[column], errors="raise").astype(float)
        missing = values.isna()
        # 같은 카테고리의 통계를 우선 사용하고 관측값이 없는 그룹은 전체 통계로 보완한다.
        group_values = values.groupby(self.df[group_col], dropna=False).transform(strategy)
        fallback = getattr(values, strategy)()
        if not np.isfinite(fallback):
            raise ValueError(f"No observed values available for {column}")
        self.df[column] = values.fillna(group_values).fillna(fallback)
        # 반복 호출해도 이전 대치 기록을 잃지 않도록 기존 플래그와 합친다.
        flag = f"{column}_imputed"
        self.df[flag] = self.df.get(flag, False) | missing
        return {"before": int(missing.sum()), "after": int(self.df[column].isna().sum()),
                "strategy": strategy, "group_col": group_col}

    def handle_missing_values(self, column, group_col, strategy="median"):
        """기존 메서드 이름으로 호출해도 과제의 handle_missing API에 위임한다."""
        return self.handle_missing(column, group_col, strategy=strategy)

    def detect_outliers(self, column, threshold=1.5):
        """원본 구매액을 보존한 채 IQR 경계 밖 행과 경계값 메타데이터를 반환한다."""
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("The IQR threshold must be finite and non-negative")
        q1, q3 = self.df[column].quantile([0.25, 0.75])
        if pd.isna(q1) or pd.isna(q3):
            raise ValueError("IQR requires observed numeric values")
        # 정규분포 가정 없이 사분위 범위로 후보를 표시하며 실제 오류로 단정하지 않는다.
        iqr = q3 - q1
        lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        result = self.df.loc[(self.df[column] < lower) | (self.df[column] > upper)].copy()
        result.attrs.update(q1=q1, q3=q3, lower=lower, upper=upper, threshold=threshold)
        return result

    def summary_statistics(self, columns):
        """선택한 수치 컬럼의 평균·중앙값·표본 표준편차·사분위수 표를 반환한다."""
        result = self.df[columns].describe().T
        result["median"] = self.df[columns].median()
        return result[["count", "mean", "median", "std", "min", "25%", "75%", "max"]]

    def calculate_rfm(self, reference_date=None):
        """기준일까지의 이력으로 고객별 RFM 값·점수·세그먼트 표를 반환한다."""
        reference = pd.Timestamp(reference_date or self.df.order_date.max()).normalize()
        # 보류 기간의 구매가 현재 고객 점수에 섞이지 않도록 기준일 이후를 제외한다.
        history = self.df.loc[self.df.order_date <= reference]
        if history.empty or pd.isna(reference):
            raise ValueError("No purchase history exists at the reference date")
        # 주문 ID가 없으므로 F는 상품 행 수 대신 서로 다른 구매일 수로 정의한다.
        grouped = history.groupby("customer_id", sort=True)
        result = grouped.agg(last_purchase=("order_date", "max"),
                             frequency=("order_date", "nunique"),
                             monetary=("amount_usd", "sum"))
        result["recency"] = (reference - result.last_purchase).dt.days
        for column, ascending in (("recency", False), ("frequency", True), ("monetary", True)):
            # 동점에는 평균 순위를 주며 R은 최근일수록, F·M은 클수록 높은 점수를 준다.
            percentile = result[column].rank(method="average", pct=True, ascending=ascending)
            result[f"{column}_score"] = np.ceil(percentile * 4).clip(1, 4).astype(int)
        recent = result.recency_score >= 3
        frequent = result.frequency_score >= 3
        high_value = result.monetary_score >= 3
        # 여러 조건에 해당하면 먼저 맞는 라벨을 적용하므로 VIP부터 우선 분류한다.
        result["segment"] = np.select(
            [recent & frequent & high_value, ~recent & frequent, recent & ~frequent, frequent],
            ["VIP", "At Risk", "Recent / Occasional", "Loyal"], default="Dormant",
        )
        result.attrs["reference_date"] = reference.isoformat()
        self.rfm = result
        return result

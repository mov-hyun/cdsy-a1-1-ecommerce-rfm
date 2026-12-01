"""확보한 Amazon 시범 데이터를 배포용 CSV와 축소된 실제 RGB 픽셀로 묶는다."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd


def prepare_sample(source, destination, start="2018-01-01", end="2022-12-31", stride=4):
    """분석 기간의 거래와 연결된 이미지를 저장하고 출처 및 무결성 정보를 남긴다."""
    frame = pd.read_csv(source / "purchases.csv", dtype={"customer_id": "string", "article_id": "string"})
    last_customer = frame.customer_id.iloc[-1]
    # 바이트 범위 다운로드로 거래가 중간에 잘린 마지막 고객은 제외한다.
    frame = frame.loc[(frame.customer_id != last_customer) & frame.order_date.between(start, end)].copy()
    frame = frame.rename(columns={"image_path": "image_key"})
    keys = sorted(frame.image_key.dropna().unique())
    if stride < 1 or not keys:
        raise ValueError("A positive stride and linked product images are required")
    # 흑백 이미지는 RGB로 맞추고, 일정 간격으로 픽셀을 추출해 용량을 줄인다.
    arrays = []
    for key in keys:
        image = mpimg.imread(source / key)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Expected an RGB JPEG for {key}")
        arrays.append(image[::stride, ::stride, :])
    # 크기가 다른 이미지를 한 배열에 담되, 패딩은 마스크로 실제 픽셀과 구분한다.
    height = max(image.shape[0] for image in arrays)
    width = max(image.shape[1] for image in arrays)
    pixels = np.zeros((len(arrays), height, width, 3), dtype=np.uint8)
    mask = np.zeros((len(arrays), height, width, 1), dtype=bool)
    for index, image in enumerate(arrays):
        h, w = image.shape[:2]
        pixels[index, :h, :w] = image
        mask[index, :h, :w] = True
    destination.mkdir(parents=True, exist_ok=True)
    # 생성 시각과 원본 파일명을 고정해 같은 CSV의 압축 결과를 재현할 수 있게 한다.
    with (destination / "purchases.csv.gz").open("wb") as file:
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as compressed:
            compressed.write(frame.to_csv(index=False).encode("utf-8"))
    np.savez_compressed(destination / "images.npz", pixels=pixels, valid_mask=mask, image_keys=keys)
    # 샘플에 포함된 이미지의 출처만 함께 배포한다.
    sources = pd.read_csv(source / "image_sources.csv", dtype="string")
    sources.loc[sources.image_path.isin(keys)].rename(columns={"image_path": "image_key"}).to_csv(
        destination / "image_sources.csv", index=False)
    # 표본 추출 조건과 파일 해시를 남겨 입력 데이터의 출처와 변경 여부를 확인한다.
    manifest = {
        "purchases_source": "https://doi.org/10.7910/DVN/YGLYDY",
        "purchases_download": "https://dataverse.harvard.edu/api/access/datafile/7616235?format=original",
        "purchases_license": "CC0-1.0",
        "images_source": "https://amazon-berkeley-objects.s3.amazonaws.com/index.html",
        "images_license": "CC-BY-4.0",
        "image_metadata": "https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz",
        "sampling": "First 33554432 bytes of purchase CSV, excluding the final incomplete customer block",
        "prior_filter": "Positive finite unit price and quantity, with customer, product and purchase date",
        "customer_ids": "Local pseudonyms for original Survey ResponseID, no demographic survey included",
        "customer_excluded": str(last_customer), "start": start, "end": end,
        "image_downsampling_stride": stride,
        "rows": len(frame), "columns": len(frame.columns), "customers": frame.customer_id.nunique(),
        "image_linked_rows": int(frame.image_key.notna().sum()),
        "image_products": frame.loc[frame.image_key.notna(), "article_id"].nunique(),
        "image_arrays": len(keys), "pixel_shape": list(pixels.shape),
        "sha256": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                   for name in ("purchases.csv.gz", "images.npz", "image_sources.csv")},
    }
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare_sample(args.source, args.destination)

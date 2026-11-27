# 제공 데이터 샘플

`purchases.csv.gz`는 Open e-commerce 1.0의 2018-01-01~2022-12-31 편의 표본이다. 고객 가명, 구매일, ASIN, 상품명, 카테고리, 당시 단가(USD), 수량, 금액, 이미지 키를 포함한다. 191,392행·9컬럼, 고객 544명이며 노트북이 직접 읽는다.

## 추출과 한계

2026-11-13에 공식 구매 CSV의 첫 33,554,432바이트(32MiB)를 HTTP Range로 수집했다. 줄 중간에서 잘린 마지막 줄을 버리고, 고객·상품·날짜가 있으며 양수 단가·수량이 있는 행을 보존했다. 고객 식별자는 내부 가명으로 바꿨다. 수집 CSV에서 고객별 행이 한 블록으로 연속됨을 확인했고, 블록 중간에서 끊긴 마지막 고객 `545`를 제외했다. 공개 설명의 관측 기간에 맞춰 2018~2022년만 사용한다. 임의추출·대표표본이라는 보장은 없으며 업로더의 구매 이력 누락도 있을 수 있다. 원본 설문과 인구통계는 포함하지 않는다.

`images.npz`는 ABO 공식 축소 JPG를 `image[::4, ::4]`으로 더 축소한 실제 픽셀이다. 그레이스케일은 RGB 3채널로 반복했다. 고유 이미지 413개를 `pixels` uint8 배열 `(413, 64, 64, 3)`, 패딩 제외용 `valid_mask`, 문자열 `image_keys`로 저장한다. 여러 ASIN이 사진을 공유할 수 있어 연결 상품은 421개다. 연결 거래는 1,111행, 고객은 220명이다. `image_key`는 경로 형식의 배열 참조 키이며 `image_sources.csv`의 공식 URL로 이어진다.

ASIN을 문자열로 보존한다. 주문 ID가 없어 Frequency는 서로 다른 구매일 수로 정의한다. 금액은 당시 단가×수량이며 세금·배송비·취소·반품 차감은 관측하지 못한다.

`provenance.json`에는 출처·변환·기간·차원·SHA-256이 있다. 샘플만으로 노트북을 오프라인 재실행할 수 있다. 원 수집본이 로컬에 있으면 `python scripts/prepare_sample.py data/processed/amazon-pilot data/sample`로 재포장한다.

## 출처와 라이선스

- 구매 데이터는 Berke, A., Calacci, D., Mahari, R., Yabe, T., Larson, K., & Pentland, S.의 **Open e-commerce 1.0**, Harvard Dataverse, CC0 1.0이다. [데이터 DOI 10.7910/DVN/YGLYDY](https://doi.org/10.7910/DVN/YGLYDY), [Scientific Data 11, 491 (2024)](https://www.nature.com/articles/s41597-024-03329-6). 변환은 양수 구매 선별, 기간 필터, 마지막 고객 제외, 가명화, 관련 컬럼 선택과 압축이다.
- 이미지는 Collins, J. et al.의 **ABO: Dataset and Benchmarks for Real-World 3D Object Understanding**, CVPR 2022이다. Amazon.com 제공, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [공식 데이터와 인용 안내](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), [공식 이미지 인덱스](https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz). 변환은 공식 256px 축소본 선택, 4간격 다운샘플링, RGB 변환, 마스크 패딩, NumPy 압축이다.

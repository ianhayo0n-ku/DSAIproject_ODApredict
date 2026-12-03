from pathlib import Path

import pandas as pd


# 스크립트 위치를 기준으로 원자료 폴더를 찾습니다.
raw_dir = Path(__file__).resolve().parent / "data" / "raw"

# 국가 메타데이터에서 지역 정보가 있는 실제 국가 코드만 가져옵니다.
country_meta = pd.read_csv(raw_dir / "wb_country_meta.csv")
country_codes = set(
    country_meta.loc[
        country_meta["Region"].notna() & country_meta["Region"].ne(""),
        "Country Code",
    ]
)

# ODA CSV와 WDI CSV 목록을 만듭니다.
oda_file = raw_dir / "kor_oda_wb.csv"
world_bank_files = [oda_file, *sorted(raw_dir.glob("wdi_*.csv"))]

# 각 세계은행 CSV의 행 수, 열 수, 연도 데이터가 있는 나라 수를 출력합니다.
for csv_file in world_bank_files:
    # 앞의 설명 4줄을 건너뛰고 CSV를 읽습니다.
    data = pd.read_csv(csv_file, skiprows=4)

    # 국가명 및 식별자 열 다음의 연도 열에서 값이 하나라도 있는 행을 찾습니다.
    value_columns = data.columns[4:]
    has_values = data[value_columns].notna().any(axis=1)
    is_country = data["Country Code"].isin(country_codes)
    countries_with_values = data.loc[has_values & is_country, "Country Code"].nunique()

    # 파일별 행 수, 열 수, 값이 있는 나라 수를 출력합니다.
    print(
        f"{csv_file.name}: rows={len(data)}, "
        f"columns={len(data.columns)}, "
        f"countries_with_data={countries_with_values}"
    )

# CEPII Gravity CSV 경로를 확인합니다.
gravity_files = sorted((raw_dir / "cepii").glob("Gravity*.csv"))
if not gravity_files:
    raise FileNotFoundError(f"CEPII Gravity CSV 파일을 찾을 수 없습니다: {raw_dir / 'cepii'}")
gravity_file = gravity_files[0]

# 대용량 파일은 앞의 5행만 읽어 전체 열 이름을 출력합니다.
gravity_sample = pd.read_csv(gravity_file, nrows=5)
print(f"\n{gravity_file.name} column names:")
print(gravity_sample.columns.tolist())

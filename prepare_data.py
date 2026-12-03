from pathlib import Path

import pandas as pd


# 스크립트 위치를 기준으로 원자료와 결과물 폴더를 설정합니다.
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# ODA와 다섯 개 WDI 지표의 입력 파일 및 결과 열 이름을 지정합니다.
INDICATOR_FILES = {
    "oda": "kor_oda_wb.csv",
    "gdp_per_capita": "wdi_gdp_pcap.csv",
    "gdp": "wdi_gdp.csv",
    "population": "wdi_pop.csv",
    "life_expectancy": "wdi_life_exp.csv",
    "trade_gdp": "wdi_trade_gdp.csv",
}
START_YEAR = 2000
END_YEAR = 2020
CEPII_CHUNK_SIZE = 50_000


def read_world_bank_long(csv_path: Path, country_codes: set[str]) -> pd.DataFrame:
    """세계은행 CSV를 국가 코드, 연도, 값의 세로형 표로 변환합니다."""
    # 세계은행 CSV의 설명 4줄을 건너뛰고 읽습니다.
    data = pd.read_csv(
        csv_path,
        skiprows=4,
        dtype={"Country Code": "string"},
    )

    # 맨 끝의 빈 열 등 이름이 Unnamed로 시작하는 열을 제거합니다.
    unnamed_columns = [
        column
        for column in data.columns
        if str(column).startswith("Unnamed:")
    ]
    data = data.drop(columns=unnamed_columns)

    # 연도 형식의 열만 골라 국가별 데이터를 세로형으로 바꿉니다.
    year_columns = [
        column
        for column in data.columns
        if str(column).isdigit() and len(str(column)) == 4
    ]
    long_data = data.melt(
        id_vars=["Country Code"],
        value_vars=year_columns,
        var_name="year",
        value_name="value",
    )

    # 분석에 쓰기 쉽도록 국가 코드, 연도, 값을 표준 타입으로 정리합니다.
    long_data = long_data.rename(columns={"Country Code": "country_code"})
    long_data["country_code"] = long_data["country_code"].astype("string")
    long_data["year"] = pd.to_numeric(long_data["year"], errors="raise").astype(int)
    long_data["value"] = pd.to_numeric(long_data["value"], errors="coerce")

    # 국가 메타데이터에 있는 실제 국가만 남깁니다.
    return long_data.loc[long_data["country_code"].isin(country_codes)].copy()


def left_join_without_row_growth(
    panel: pd.DataFrame,
    additions: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    """국가-연도 키로 left join하고 행 수가 늘지 않았는지 확인합니다."""
    # 병합 전후 행 수를 비교할 수 있도록 현재 행 수를 기록합니다.
    rows_before = len(panel)

    # 국가-연도당 하나의 행만 허용하여 중복 키로 인한 행 증가를 방지합니다.
    merged = panel.merge(
        additions,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one",
    )
    rows_after = len(merged)

    # 병합 전후 행 수와 행 수 증가 여부를 출력합니다.
    print(
        f"{label}: rows_before={rows_before}, "
        f"rows_after={rows_after}, increased={rows_after > rows_before}"
    )
    if rows_after > rows_before:
        raise ValueError(f"{label} 병합 후 행 수가 증가했습니다.")

    return merged


def main() -> None:
    # 결과 폴더를 준비하고, 지역 정보가 있는 실제 국가만 메타데이터에서 가져옵니다.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    country_meta = pd.read_csv(
        RAW_DIR / "wb_country_meta.csv",
        dtype={"Country Code": "string"},
        usecols=["Country Code", "Region", "IncomeGroup"],
    )
    country_meta = country_meta.loc[
        country_meta["Region"].notna()
        & country_meta["Region"].astype("string").str.strip().ne("")
    ].rename(columns={"Country Code": "country_code"})
    country_codes = set(country_meta["country_code"])

    # 지정된 세계은행 CSV 6개를 하나씩 세로형으로 변환합니다.
    indicators = {
        column_name: read_world_bank_long(RAW_DIR / filename, country_codes)
        for column_name, filename in INDICATOR_FILES.items()
    }

    # ODA는 2000~2020년만 남기고, 이 기간에 값이 전혀 없는 나라는 제외합니다.
    oda = indicators["oda"].loc[
        indicators["oda"]["year"].between(START_YEAR, END_YEAR)
    ].copy()
    countries_with_oda = oda.loc[oda["value"].notna(), "country_code"].unique()
    oda = oda.loc[oda["country_code"].isin(countries_with_oda)].copy()

    # ODA 표에 국가의 지역과 소득 그룹을 붙입니다.
    oda = oda.merge(
        country_meta,
        on="country_code",
        how="inner",
        validate="many_to_one",
    )
    panel = oda.rename(columns={"value": "oda"})

    # 나머지 다섯 지표를 ODA 표에 국가-연도 기준 left join합니다.
    for column_name in (
        "gdp_per_capita",
        "gdp",
        "population",
        "life_expectancy",
        "trade_gdp",
    ):
        indicator = indicators[column_name].rename(columns={"value": column_name})
        panel = left_join_without_row_growth(panel, indicator, column_name)

    # CEPII Gravity CSV 경로를 확인하고, 한국 출발 행만 청크 단위로 모읍니다.
    gravity_files = sorted((RAW_DIR / "cepii").glob("Gravity*.csv"))
    if not gravity_files:
        raise FileNotFoundError(f"CEPII Gravity CSV 파일을 찾을 수 없습니다: {RAW_DIR / 'cepii'}")
    gravity_file = gravity_files[0]
    korea_chunks = []
    for chunk in pd.read_csv(
        gravity_file,
        chunksize=CEPII_CHUNK_SIZE,
        low_memory=False,
    ):
        korea_rows = chunk.loc[chunk["iso3_o"].eq("KOR")]
        if not korea_rows.empty:
            korea_chunks.append(korea_rows)
    if not korea_chunks:
        raise ValueError(f"한국 출발 행을 찾을 수 없습니다: {gravity_file}")

    # 한국 출발 CEPII 행 전체를 요청된 CSV로 저장합니다.
    cepii_kor = pd.concat(korea_chunks, ignore_index=True)
    cepii_kor_path = PROCESSED_DIR / "cepii_kor.csv"
    cepii_kor.to_csv(cepii_kor_path, index=False)
    print(f"Saved {cepii_kor_path.relative_to(BASE_DIR)}: rows={len(cepii_kor)}")

    # 거리, 인접 여부, 공용어, FTA, 한국의 수출액 열만 골라 ODA 기간에 맞춥니다.
    cepii_columns = [
        "year",
        "iso3_d",
        "dist",
        "contig",
        "comlang_off",
        "fta_wto",
        "tradeflow_comtrade_o",
    ]
    cepii_features = cepii_kor.loc[
        cepii_kor["year"].between(START_YEAR, END_YEAR),
        cepii_columns,
    ].copy()
    cepii_features = cepii_features.rename(
        columns={"iso3_d": "country_code"}
    )
    cepii_features["country_code"] = cepii_features["country_code"].astype("string")
    cepii_features["year"] = pd.to_numeric(
        cepii_features["year"], errors="raise"
    ).astype(int)

    # 같은 연도·수신국의 중복 행에서 변수 값이 서로 다르면 임의로 합치지 않습니다.
    feature_columns = [
        "dist",
        "contig",
        "comlang_off",
        "fta_wto",
        "tradeflow_comtrade_o",
    ]
    duplicate_values = cepii_features.groupby(
        ["country_code", "year"]
    )[feature_columns].nunique(dropna=True)
    if duplicate_values.gt(1).any().any():
        raise ValueError("CEPII 중복 키에 서로 다른 변수 값이 있습니다.")

    # 값이 충돌하지 않는 중복 행은 변수별 첫 번째 비결측값으로 하나로 합칩니다.
    cepii_features = cepii_features.groupby(
        ["country_code", "year"],
        as_index=False,
    )[feature_columns].first()

    # CEPII 변수도 국가-연도 기준 left join하고 행 수가 증가하지 않았는지 확인합니다.
    panel = left_join_without_row_growth(panel, cepii_features, "cepii")

    # 최종 패널을 저장합니다.
    panel_path = PROCESSED_DIR / "oda_panel.csv"
    panel.to_csv(panel_path, index=False)
    print(f"\nSaved {panel_path.relative_to(BASE_DIR)}: rows={len(panel)}")

    # 열별 결측치 개수를 출력합니다.
    print("\nMissing values by column:")
    print(panel.isna().sum().to_string())

    # ODA 값이 음수인 행과 0인 행의 수를 출력합니다.
    print(f"\nNegative ODA rows: {panel['oda'].lt(0).sum()}")
    print(f"Zero ODA rows: {panel['oda'].eq(0).sum()}")


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd


# 스크립트 위치를 기준으로 입력 파일과 결과 파일 경로를 설정합니다.
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "oda_panel.csv"
CEPII_PATH = PROCESSED_DIR / "cepii_kor.csv"
OUTPUT_PATH = PROCESSED_DIR / "model_table.csv"


def log10_checked(values: pd.Series, column_name: str) -> pd.Series:
    """0 이하 값이 없는지 확인한 뒤 로그10 변환을 수행합니다."""
    # 로그 변환이 정의되지 않는 0 이하의 비결측 값은 명시적으로 알립니다.
    invalid_values = values.notna() & values.le(0)
    if invalid_values.any():
        raise ValueError(f"{column_name}에 0 이하 값이 있어 로그 변환할 수 없습니다.")
    return np.log10(values)


def main() -> None:
    # 분석 패널을 읽고 국가-연도 키가 중복되지 않는지 확인합니다.
    panel = pd.read_csv(PANEL_PATH, dtype={"country_code": "string"})
    if panel.duplicated(["country_code", "year"]).any():
        raise ValueError("oda_panel.csv에 중복 country_code-year 키가 있습니다.")

    # CEPII에서 국가 코드, 연도, 외교적 불일치 변수만 읽습니다.
    diplomacy = pd.read_csv(
        CEPII_PATH,
        usecols=["iso3_d", "year", "diplo_disagreement"],
        dtype={"iso3_d": "string"},
    ).rename(columns={"iso3_d": "country_code"})
    diplomacy["year"] = pd.to_numeric(diplomacy["year"], errors="raise").astype(int)
    diplomacy = diplomacy.loc[
        diplomacy["country_code"].notna()
        & diplomacy["year"].isin(panel["year"].unique())
    ].copy()

    # 같은 국가-연도 중복 행에서 비결측 외교 변수 값이 충돌하는지 확인합니다.
    key_columns = ["country_code", "year"]
    value_counts = diplomacy.groupby(key_columns)["diplo_disagreement"].nunique(
        dropna=True
    )
    if value_counts.gt(1).any():
        raise ValueError("CEPII 중복 키에 서로 다른 diplo_disagreement 값이 있습니다.")

    # 충돌하지 않는 중복 행은 첫 번째 비결측값으로 국가-연도당 하나로 정리합니다.
    diplomacy = diplomacy.groupby(
        key_columns,
        as_index=False,
    )["diplo_disagreement"].first()

    # 외교 변수를 left join하고 병합 전후 행 수를 출력합니다.
    rows_before = len(panel)
    panel = panel.merge(
        diplomacy,
        on=key_columns,
        how="left",
        validate="one_to_one",
    )
    rows_after = len(panel)
    print(
        f"1) 외교 변수 병합: rows_before={rows_before}, "
        f"rows_after={rows_after}"
    )
    if rows_after != rows_before:
        raise ValueError("외교 변수 left join 전후 행 수가 달라졌습니다.")

    # 국가별 연도 순으로 정렬해 필터링 전 ODA 이력 변수를 계산합니다.
    panel = panel.sort_values(key_columns).reset_index(drop=True)
    positive_log_oda = np.log10(panel["oda"].where(panel["oda"].gt(0)))
    history_index = pd.MultiIndex.from_frame(panel[key_columns])
    history_values = pd.Series(positive_log_oda.to_numpy(), index=history_index)
    if history_values.index.has_duplicates:
        raise ValueError("과거 ODA 이력 계산에 중복 국가-연도 키가 있습니다.")

    # 각 행에 대해 동일 국가의 실제 직전 연도 로그 ODA를 조회합니다.
    prior_log_columns = []
    for lag in (1, 2, 3):
        prior_index = pd.MultiIndex.from_arrays(
            [
                panel["country_code"].to_numpy(),
                panel["year"].to_numpy() - lag,
            ],
            names=history_index.names,
        )
        column_name = f"_prior_{lag}_log_oda"
        panel[column_name] = history_values.reindex(prior_index).to_numpy()
        prior_log_columns.append(column_name)

    # 직전 3개 연도 중 양수 ODA가 있었던 연도의 로그 평균을 계산합니다.
    panel["lag1_log_oda"] = panel[prior_log_columns[0]]
    panel["prev3_mean_log_oda"] = panel[prior_log_columns].mean(axis=1)
    panel = panel.drop(columns=prior_log_columns)

    # 2000년부터 직전 연도까지 양수 ODA였던 해의 누적 개수를 계산합니다.
    positive_cumulative = (
        panel["oda"]
        .gt(0)
        .astype("int64")
        .groupby(panel["country_code"], sort=False)
        .cumsum()
    )
    panel["n_prev_years"] = (
        positive_cumulative.groupby(panel["country_code"], sort=False)
        .shift(1, fill_value=0)
        .astype("int64")
    )

    # 양수 ODA 행만 남기고 필터링에서 제외된 행 수를 구분해 출력합니다.
    missing_oda = int(panel["oda"].isna().sum())
    negative_oda = int(panel["oda"].lt(0).sum())
    zero_oda = int(panel["oda"].eq(0).sum())
    model = panel.loc[panel["oda"].gt(0)].copy()
    excluded_rows = len(panel) - len(model)
    print(
        f"3) 양수 ODA 필터: missing={missing_oda}, negative={negative_oda}, "
        f"zero={zero_oda}, excluded_total={excluded_rows}, "
        f"remaining={len(model)}"
    )

    # ODA, 거시경제, 거리, 수출액 로그 변수와 2010년 이후 표시 변수를 만듭니다.
    model["log_oda"] = log10_checked(model["oda"], "oda")
    log_features = {
        "gdp_per_capita": "log_gdp_pc",
        "gdp": "log_gdp",
        "population": "log_pop",
        "dist": "log_dist",
    }
    for source_column, feature_column in log_features.items():
        model[feature_column] = log10_checked(model[source_column], source_column)

    export_values = model["tradeflow_comtrade_o"] * 1000 + 1
    model["log_exports"] = log10_checked(export_values, "tradeflow_comtrade_o * 1000 + 1")
    model["post2010"] = model["year"].ge(2010)

    # 사용하지 않기로 한 무역 비중, 인접 여부, 공용어 열을 결과에서 제외합니다.
    model = model.drop(columns=["trade_gdp", "contig", "comlang_off"])

    # 결과 폴더에 모델 테이블을 저장하고 행 수와 열별 결측 개수를 출력합니다.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model.to_csv(OUTPUT_PATH, index=False)
    print(f"\n6) 저장 완료: {OUTPUT_PATH.relative_to(BASE_DIR)}")
    print(f"행 수: {len(model)}")
    print("열별 결측 개수:")
    print(model.isna().sum().to_string())


if __name__ == "__main__":
    main()

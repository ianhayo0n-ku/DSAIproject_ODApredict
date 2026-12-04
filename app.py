from pathlib import Path
import math
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


# 이 파일이 있는 폴더를 기준으로 데이터와 모델 경로를 구성합니다.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "oda_model.joblib"
MODEL_TABLE_PATH = BASE_DIR / "data" / "processed" / "model_table.csv"
COUNTRY_DATA_PATH = BASE_DIR / "data" / "raw" / "kor_oda_wb.csv"
MODEL_COMPARISON_PATH = BASE_DIR / "results" / "model_comparison.csv"


def load_resources() -> tuple[
    Pipeline,
    list[str],
    pd.DataFrame,
    dict[str, str],
    float,
    tuple[int, int],
]:
    """모델, 입력 변수, 국가명 매핑, 비교표 RMSE를 불러옵니다."""
    # 저장된 모델 패키지를 읽고 딕셔너리 키를 먼저 출력합니다.
    model_package: Any = joblib.load(MODEL_PATH)
    if not isinstance(model_package, dict):
        raise TypeError("저장된 모델 파일의 최상위 값이 딕셔너리가 아닙니다.")
    print(f"모델 패키지 키: {list(model_package.keys())}")

    required_keys = {"pipeline", "features", "train_year_range"}
    missing_keys = required_keys.difference(model_package)
    if missing_keys:
        raise KeyError(f"모델 패키지에 필요한 키가 없습니다: {sorted(missing_keys)}")
    pipeline = model_package["pipeline"]
    features = model_package["features"]
    if not isinstance(pipeline, Pipeline):
        raise TypeError("모델 패키지의 'pipeline' 값이 sklearn Pipeline이 아닙니다.")
    if not isinstance(features, list) or not all(
        isinstance(feature, str) for feature in features
    ):
        raise TypeError("모델 패키지의 'features' 값이 문자열 목록이 아닙니다.")
    train_year_range = model_package["train_year_range"]
    if (
        not isinstance(train_year_range, (tuple, list))
        or len(train_year_range) != 2
        or not all(isinstance(year, int) for year in train_year_range)
    ):
        raise TypeError(
            "모델 패키지의 'train_year_range' 값이 연도 두 개의 목록이 아닙니다."
        )
    train_year_range = (train_year_range[0], train_year_range[1])
    if train_year_range[0] > train_year_range[1]:
        raise ValueError("모델 패키지의 'train_year_range' 순서가 올바르지 않습니다.")

    # 모델 학습에 사용한 변수 목록과 모델 테이블의 열을 확인합니다.
    model_table = pd.read_csv(MODEL_TABLE_PATH)
    required_columns = {"country_code", "year", *features}
    missing_columns = required_columns.difference(model_table.columns)
    if missing_columns:
        raise ValueError(
            f"model_table.csv에 필요한 열이 없습니다: {sorted(missing_columns)}"
        )
    model_table["country_code"] = (
        model_table["country_code"].astype("string").str.strip().str.upper()
    )
    model_table["year"] = pd.to_numeric(model_table["year"], errors="coerce")
    if model_table["year"].isna().any() or model_table["year"].mod(1).ne(0).any():
        raise ValueError("model_table.csv의 year 열에 유효하지 않은 연도가 있습니다.")

    # 원본 파일은 첫 네 줄을 건너뛰고 국가코드에서 국가명으로 매핑합니다.
    country_data = pd.read_csv(
        COUNTRY_DATA_PATH,
        skiprows=4,
        usecols=["Country Code", "Country Name"],
        dtype={"Country Code": "string"},
    )
    country_data = country_data.dropna(subset=["Country Code", "Country Name"])
    country_data["Country Code"] = (
        country_data["Country Code"].str.strip().str.upper()
    )
    country_names = dict(
        zip(country_data["Country Code"], country_data["Country Name"])
    )

    # 비교표에서 RandomForestRegressor의 로그 스케일 시험 RMSE를 읽습니다.
    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    required_comparison_columns = {"model", "test_rmse_log10"}
    missing_comparison_columns = required_comparison_columns.difference(
        comparison.columns
    )
    if missing_comparison_columns:
        raise ValueError(
            "model_comparison.csv에 필요한 열이 없습니다: "
            f"{sorted(missing_comparison_columns)}"
        )
    random_forest_rows = comparison.loc[
        comparison["model"].eq("RandomForestRegressor"),
        "test_rmse_log10",
    ]
    if len(random_forest_rows) != 1 or pd.isna(random_forest_rows.iloc[0]):
        raise ValueError(
            "model_comparison.csv에서 RandomForestRegressor의 "
            "test_rmse_log10 값을 하나 찾지 못했습니다."
        )
    rmse_log10 = float(random_forest_rows.iloc[0])

    return (
        pipeline,
        features,
        model_table,
        country_names,
        rmse_log10,
        train_year_range,
    )


def _find_country_year_row(
    country_code: str,
    year: int,
    model_table: pd.DataFrame,
) -> pd.Series:
    """국가-연도 행을 찾고, 찾지 못한 이유를 담아 오류를 냅니다."""
    normalized_code = country_code.strip().upper()
    country_rows = model_table.loc[
        model_table["country_code"].eq(normalized_code)
    ]
    if country_rows.empty:
        raise ValueError(
            f"국가 코드 '{normalized_code}'가 model_table.csv에 없습니다."
        )

    minimum_year = int(model_table["year"].min())
    maximum_year = int(model_table["year"].max())
    if year < minimum_year or year > maximum_year:
        raise ValueError(
            f"연도 {year}는 전체 데이터 범위 "
            f"{minimum_year}~{maximum_year}년 밖입니다."
        )

    matching_rows = country_rows.loc[country_rows["year"].eq(year)]
    if matching_rows.empty:
        country_years = country_rows["year"].astype(int)
        raise ValueError(
            f"국가 코드 '{normalized_code}'의 {year}년 행이 없습니다. "
            f"해당 국가의 데이터 연도 범위는 "
            f"{country_years.min()}~{country_years.max()}년입니다."
        )
    if len(matching_rows) > 1:
        raise ValueError(
            f"국가 코드 '{normalized_code}'와 {year}년에 해당하는 행이 "
            "여러 개 있습니다."
        )
    return matching_rows.iloc[0]


def predict_log_oda(
    country_code: str,
    year: int,
    pipeline: Pipeline,
    model_table: pd.DataFrame,
    features: list[str],
) -> float:
    """국가코드와 연도로 입력 행을 구성해 log10 ODA를 예측합니다."""
    row = _find_country_year_row(country_code, year, model_table)
    return _predict_row_log_oda(row, pipeline, features)


def _missing_feature_reasons(row: pd.Series, features: list[str]) -> list[str]:
    """누락된 모델 입력 변수와 이해하기 쉬운 결측 사유를 반환합니다."""
    reasons = {
        "log_gdp_pc": "1인당 GDP 자료 없음",
        "log_gdp": "GDP 자료 없음",
        "log_pop": "인구 자료 없음",
        "log_dist": "국가 간 거리 자료 없음",
        "fta_wto": "FTA/WTO 정보 없음",
        "log_exports": "수출 자료 없음",
        "diplo_disagreement": "외교적 거리 자료 없음",
        "lag1_log_oda": "직전 연도 ODA 이력 없음",
        "prev3_mean_log_oda": "이전 3개 연도에 유효한 ODA 이력 없음",
        "life_expectancy": "기대수명 자료 없음",
    }
    return [
        f"{feature} ({reasons.get(feature, '자료 없음')})"
        for feature in features
        if pd.isna(row[feature])
    ]


def _prediction_unavailable_message(
    row: pd.Series,
    features: list[str],
) -> str | None:
    """결측 입력이 있을 때 예측 불가 사유를 문장으로 만듭니다."""
    missing_reasons = _missing_feature_reasons(row, features)
    if not missing_reasons:
        return None
    return f"예측 불가: {', '.join(missing_reasons)}"


def _predict_row_log_oda(
    row: pd.Series,
    pipeline: Pipeline,
    features: list[str],
) -> float:
    """결측 입력을 거부한 뒤 단일 행의 log10 ODA를 예측합니다."""
    unavailable_message = _prediction_unavailable_message(row, features)
    if unavailable_message:
        raise ValueError(unavailable_message)
    model_input = pd.DataFrame(
        [{feature: row[feature] for feature in features}],
        columns=features,
    )
    return float(pipeline.predict(model_input)[0])


def predict_year_log_oda(
    year: int,
    pipeline: Pipeline,
    model_table: pd.DataFrame,
    features: list[str],
) -> pd.Series:
    """해당 연도에서 입력 결측이 없는 수원국의 log10 ODA만 예측합니다."""
    year_rows = model_table.loc[model_table["year"].eq(year)]
    if year_rows.empty:
        raise ValueError(f"{year}년의 수원국 데이터가 없습니다.")
    valid_rows = year_rows.loc[~year_rows[features].isna().any(axis=1)]
    if valid_rows.empty:
        raise ValueError(f"{year}년에 결측이 없는 모델 입력 행이 없습니다.")
    predictions = pipeline.predict(valid_rows[features])
    return pd.Series(predictions, index=valid_rows.index, dtype="float64")


def log_oda_to_dollars(log_oda: float) -> float:
    """log10 ODA 값을 달러 단위로 변환합니다."""
    return 10**log_oda


def format_dollars_in_millions(dollars: float) -> str:
    """달러 값을 '약 N.N백만 달러' 형식으로 표시합니다."""
    return f"약 {dollars / 1_000_000:,.1f}백만 달러"


def prompt_country_code(
    model_table: pd.DataFrame,
    country_names: dict[str, str],
) -> str:
    """국가코드를 입력받고, '목록'이면 이용 가능한 국가를 표시합니다."""
    valid_codes = set(model_table["country_code"].dropna())
    while True:
        country_code = input("국가 코드 입력: ").strip().upper()
        if country_code == "목록":
            print("이용 가능한 국가코드와 국가 이름:")
            for code in sorted(
                valid_codes,
                key=lambda value: (country_names.get(value, value), value),
            ):
                print(f"{code}: {country_names.get(code, code)}")
            continue
        if country_code in valid_codes:
            country_name = country_names.get(country_code, country_code)
            print(f"선택 국가: {country_name} ({country_code})")
            return country_code
        print("model_table.csv에 없는 국가 코드입니다. 다시 입력해 주세요.")


def prompt_year(country_code: str, model_table: pd.DataFrame) -> int:
    """2001~2020 범위에서 해당 국가에 데이터가 있는 연도를 받습니다."""
    while True:
        raw_year = input("연도 입력: ").strip()
        try:
            year = int(raw_year)
        except ValueError:
            print("연도는 숫자로 입력해 주세요.")
            continue

        if year < 2001 or year > 2020:
            print("연도는 2001~2020년 범위에서 입력해 주세요.")
            continue

        try:
            _find_country_year_row(country_code, year, model_table)
        except ValueError as error:
            print(f"{error} 다시 입력해 주세요.")
            continue
        return year


def show_oda_prediction(
    pipeline: Pipeline,
    features: list[str],
    model_table: pd.DataFrame,
    country_names: dict[str, str],
    rmse_log10: float,
) -> None:
    """국가·연도 입력을 받아 최종 모델 예측과 규모 등급을 출력합니다."""
    country_code = prompt_country_code(model_table, country_names)
    year = prompt_year(country_code, model_table)
    row = _find_country_year_row(country_code, year, model_table)

    try:
        log_prediction = predict_log_oda(
            country_code, year, pipeline, model_table, features
        )
    except ValueError as error:
        print(error)
        return
    year_predictions = predict_year_log_oda(year, pipeline, model_table, features)
    percentile_rank = year_predictions.rank(
        method="min", ascending=False, pct=True
    ).loc[row.name]
    if percentile_rank <= 0.1:
        size_grade = "대규모"
    elif percentile_rank <= 0.5:
        size_grade = "중규모"
    else:
        size_grade = "소규모"

    predicted_dollars = log_oda_to_dollars(log_prediction)
    lower_dollars = log_oda_to_dollars(log_prediction - rmse_log10)
    upper_dollars = log_oda_to_dollars(log_prediction + rmse_log10)
    population = log_oda_to_dollars(float(row["log_pop"]))
    per_capita_dollars = predicted_dollars / population

    print("\n예상 ODA 규모")
    print(f"국가: {country_names.get(country_code, country_code)} ({country_code})")
    print(f"연도: {year}년")
    print(f"예측 ODA: {format_dollars_in_millions(predicted_dollars)}")
    print(
        "예측 범위(log10 예측값 ± RMSE): "
        f"{format_dollars_in_millions(lower_dollars)} ~ "
        f"{format_dollars_in_millions(upper_dollars)} "
        "(대략적인 참고 범위이며 통계적 신뢰구간이 아닙니다)"
    )
    print(f"1인당 지원액: 약 {per_capita_dollars:,.2f}달러")
    print(f"해당 연도 전체 수원국 중 규모 등급: {size_grade}")


def _classify_prediction_difference(
    difference_log10: float,
    rmse_log10: float,
) -> str:
    """로그 차이의 크기와 방향을 RMSE 기준으로 판정합니다."""
    absolute_difference = abs(difference_log10)
    if absolute_difference <= 0.5 * rmse_log10:
        return "예측과 비슷"
    if absolute_difference <= rmse_log10:
        if difference_log10 > 0:
            return "예측보다 다소 많음"
        return "예측보다 다소 적음"
    if difference_log10 > 0:
        return "예측보다 이례적으로 많음"
    return "예측보다 이례적으로 적음"


def show_country_comparison(
    pipeline: Pipeline,
    features: list[str],
    model_table: pd.DataFrame,
    country_names: dict[str, str],
    rmse_log10: float,
    train_year_range: tuple[int, int],
) -> None:
    """선택한 국가의 실제·예측 ODA와 시험 연도 판정 요약을 출력합니다."""
    country_code = prompt_country_code(model_table, country_names)
    country_rows = model_table.loc[
        model_table["country_code"].eq(country_code)
    ].sort_values("year")
    required_columns = {"oda", "log_oda"}
    missing_columns = required_columns.difference(country_rows.columns)
    if missing_columns:
        raise ValueError(
            f"model_table.csv에 실제 ODA 열이 없습니다: {sorted(missing_columns)}"
        )
    if country_rows[["oda", "log_oda"]].isna().any().any():
        raise ValueError(
            f"{country_code}의 실제 ODA 또는 log_oda 값이 비어 있습니다."
        )

    output_rows: list[dict[str, str]] = []
    test_verdicts: list[str] = []
    test_unavailable = 0
    train_start, train_end = train_year_range
    for _, row in country_rows.iterrows():
        year = int(row["year"])
        unavailable_message = _prediction_unavailable_message(row, features)
        if unavailable_message:
            if year > train_end:
                test_unavailable += 1
            output_rows.append(
                {
                    "연도": str(year),
                    "실제 ODA": format_dollars_in_millions(float(row["oda"])),
                    "예측 ODA": "예측 불가",
                    "차이(log10)": "예측 불가",
                    "판정": unavailable_message,
                    "구분": "예측 불가",
                }
            )
            continue

        prediction = _predict_row_log_oda(row, pipeline, features)
        difference_log10 = float(row["log_oda"]) - float(prediction)
        verdict = _classify_prediction_difference(
            difference_log10, rmse_log10
        )
        if train_start <= year <= train_end:
            period = "학습 연도"
        elif year > train_end:
            period = "시험 연도"
            test_verdicts.append(verdict)
        else:
            period = "학습 전 연도(참고용)"
        output_rows.append(
            {
                "연도": str(year),
                "실제 ODA": format_dollars_in_millions(float(row["oda"])),
                "예측 ODA": format_dollars_in_millions(
                    log_oda_to_dollars(float(prediction))
                ),
                "차이(log10)": f"{difference_log10:+.4f}",
                "판정": verdict,
                "구분": period,
            }
        )

    country_name = country_names.get(country_code, country_code)
    print(f"\n{country_name} ({country_code}) 연도별 실제·예측 비교")
    print(pd.DataFrame(output_rows).to_string(index=False))

    verdicts = [
        "예측과 비슷",
        "예측보다 다소 많음",
        "예측보다 다소 적음",
        "예측보다 이례적으로 많음",
        "예측보다 이례적으로 적음",
    ]
    print(f"\n시험 연도({train_end + 1}년 이후) 판정 결과")
    print(f"시험 연도 예측 가능 데이터: {len(test_verdicts)}건")
    print(f"시험 연도 예측 불가 데이터: {test_unavailable}건")
    for verdict in verdicts:
        print(f"{verdict}: {test_verdicts.count(verdict)}건")


def prompt_numeric_change(prompt: str, *, is_percentage: bool = False) -> float:
    """유한한 숫자 변화를 입력받고, 비율은 -100% 초과로 제한합니다."""
    while True:
        raw_value = input(prompt).strip()
        try:
            value = float(raw_value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue
        if not math.isfinite(value):
            print("유한한 숫자로 입력해 주세요.")
            continue
        if is_percentage and value <= -100:
            print("비율 변화는 -100%보다 크게 입력해 주세요.")
            continue
        return value


def _has_numeric_values(row: pd.Series, columns: list[str]) -> bool:
    """시나리오 변경에 필요한 값이 모두 숫자로 존재하는지 확인합니다."""
    return all(
        column in row.index
        and pd.notna(row[column])
        and math.isfinite(float(row[column]))
        for column in columns
    )


def show_scenario_analysis(
    pipeline: Pipeline,
    features: list[str],
    model_table: pd.DataFrame,
    country_names: dict[str, str],
) -> None:
    """기준 예측과 선택한 입력 변수 시나리오의 예측 차이를 출력합니다."""
    country_code = prompt_country_code(model_table, country_names)
    year = prompt_year(country_code, model_table)
    row = _find_country_year_row(country_code, year, model_table)
    unavailable_message = _prediction_unavailable_message(row, features)
    if unavailable_message:
        print(unavailable_message)
        print("이 결과는 모델이 학습한 상관관계이며 인과효과가 아닙니다")
        return
    scenario_input = pd.DataFrame(
        [{feature: row[feature] for feature in features}],
        columns=features,
    )
    baseline_log_oda = _predict_row_log_oda(row, pipeline, features)
    baseline_dollars = log_oda_to_dollars(baseline_log_oda)

    country_name = country_names.get(country_code, country_code)
    print(f"\n{country_name} ({country_code}), {year}년")
    print(f"기준 예측 ODA: {format_dollars_in_millions(baseline_dollars)}")

    while True:
        print("\n시나리오 선택")
        print("a) 1인당 GDP와 GDP 변화")
        print("b) 한국과 FTA 체결")
        print("c) 직전 연도 ODA 변화")
        print("d) 외교적 거리 변화")
        choice = input("시나리오(a/b/c/d): ").strip().lower()

        if choice == "a":
            changed_features = ["log_gdp_pc", "log_gdp"]
            if not all(feature in features for feature in changed_features):
                print("모델 입력에 GDP 변수가 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            if not _has_numeric_values(row, changed_features):
                print("해당 국가-연도에 GDP 입력값이 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            percentage = prompt_numeric_change(
                "1인당 GDP와 GDP 변화율(%, 예: 10 또는 -5): ",
                is_percentage=True,
            )
            log_change = math.log10(1 + percentage / 100)
            scenario_input.loc[0, changed_features] += log_change
            scenario_name = f"1인당 GDP와 GDP {percentage:+.1f}%"
            break

        if choice == "b":
            if "fta_wto" not in features:
                print("모델 입력에 fta_wto 변수가 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            scenario_input.loc[0, "fta_wto"] = 1
            scenario_name = "한국과 FTA 체결 (fta_wto=1)"
            break

        if choice == "c":
            changed_features = ["lag1_log_oda", "prev3_mean_log_oda"]
            if not all(feature in features for feature in changed_features):
                print("모델 입력에 직전 ODA 변수가 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            if not _has_numeric_values(row, changed_features):
                print(
                    "해당 국가-연도에 직전 ODA 입력값이 없어 "
                    "이 시나리오를 적용할 수 없습니다."
                )
                continue
            percentage = prompt_numeric_change(
                "직전 연도 ODA 변화율(%, 예: 10 또는 -5): ",
                is_percentage=True,
            )
            log_change = math.log10(1 + percentage / 100)
            scenario_input.loc[0, changed_features] += log_change
            scenario_name = f"직전 연도 ODA {percentage:+.1f}%"
            break

        if choice == "d":
            if "diplo_disagreement" not in features:
                print("모델 입력에 diplo_disagreement 변수가 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            if not _has_numeric_values(row, ["diplo_disagreement"]):
                print("해당 국가-연도에 외교적 거리 입력값이 없어 이 시나리오를 적용할 수 없습니다.")
                continue
            original_distance = float(row["diplo_disagreement"])
            while True:
                distance_change = prompt_numeric_change(
                    "외교적 거리 변화량(예: 0.1 또는 -0.1): "
                )
                if original_distance + distance_change < 0:
                    print("변경 후 외교적 거리는 0 이상이어야 합니다.")
                    continue
                scenario_input.loc[0, "diplo_disagreement"] = (
                    original_distance + distance_change
                )
                break
            scenario_name = f"외교적 거리 {distance_change:+.3f}"
            break

        print("a, b, c 또는 d를 입력해 주세요.")

    scenario_log_oda = float(pipeline.predict(scenario_input)[0])
    scenario_dollars = log_oda_to_dollars(scenario_log_oda)
    change_dollars = scenario_dollars - baseline_dollars
    change_percentage = change_dollars / baseline_dollars * 100

    print(f"\n적용 시나리오: {scenario_name}")
    print(f"변경 후 예측 ODA: {format_dollars_in_millions(scenario_dollars)}")
    print(f"기준 대비 증감액: {change_dollars / 1_000_000:+,.1f}백만 달러")
    print(f"기준 대비 증감률: {change_percentage:+.1f}%")
    print("이 결과는 모델이 학습한 상관관계이며 인과효과가 아닙니다")


def main() -> None:
    # 메뉴에 필요한 모델과 데이터 파일을 시작할 때 불러옵니다.
    (
        pipeline,
        features,
        model_table,
        country_names,
        rmse_log10,
        train_year_range,
    ) = load_resources()
    print(f"RandomForestRegressor 시험 RMSE(log10): {rmse_log10:.4f}")

    # 사용자가 종료를 선택할 때까지 메인 메뉴를 반복합니다.
    while True:
        print("\n메인 메뉴")
        print("1) 예상 ODA 규모 계산")
        print("2) 예측 대비 실제 비교·판정")
        print("3) 시나리오 분석")
        print("0) 종료")
        choice = input("메뉴 번호를 선택하세요: ").strip()

        if choice == "0":
            print("프로그램을 종료합니다.")
            break
        if choice == "1":
            show_oda_prediction(
                pipeline, features, model_table, country_names, rmse_log10
            )
            continue
        if choice == "2":
            show_country_comparison(
                pipeline,
                features,
                model_table,
                country_names,
                rmse_log10,
                train_year_range,
            )
            continue
        if choice == "3":
            show_scenario_analysis(
                pipeline, features, model_table, country_names
            )
            continue
        print("잘못된 입력입니다. 1, 2, 3 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 스크립트 위치를 기준으로 모델 입력과 결과 파일 경로를 설정합니다.
BASE_DIR = Path(__file__).resolve().parent
MODEL_TABLE_PATH = BASE_DIR / "data" / "processed" / "model_table.csv"
RESULTS_PATH = BASE_DIR / "results" / "baseline_results.csv"
TARGET = "log_oda"
CATEGORICAL_FEATURES = ["Region", "IncomeGroup"]

# 현재 정보만 사용하는 변수 세트와 과거 이력을 추가한 변수 세트를 정의합니다.
FEATURE_SETS = {
    "set1_current": [
        "log_gdp_pc",
        "log_gdp",
        "log_pop",
        "life_expectancy",
        "log_dist",
        "fta_wto",
        "log_exports",
        "diplo_disagreement",
        "year",
        "post2010",
        "Region",
        "IncomeGroup",
    ],
    "set2_history": [
        "log_gdp_pc",
        "log_gdp",
        "log_pop",
        "life_expectancy",
        "log_dist",
        "fta_wto",
        "log_exports",
        "diplo_disagreement",
        "year",
        "post2010",
        "Region",
        "IncomeGroup",
        "lag1_log_oda",
        "prev3_mean_log_oda",
        "n_prev_years",
    ],
}


def build_pipeline(
    estimator: LinearRegression | RandomForestRegressor,
    features: list[str],
    scale_numeric: bool,
) -> Pipeline:
    """범주형 변수 인코딩과 수치형 변수 전처리를 포함한 모델 파이프라인을 만듭니다."""
    # 각 변수 세트에서 범주형 열과 수치형 열을 나눕니다.
    categorical = [column for column in features if column in CATEGORICAL_FEATURES]
    numeric = [column for column in features if column not in CATEGORICAL_FEATURES]

    # 선형회귀에는 표준화기를, 랜덤 포레스트에는 원래 수치값을 적용합니다.
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ],
        remainder="drop",
    )

    # 전처리와 회귀 모델을 하나의 파이프라인으로 연결합니다.
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def main() -> None:
    # 모델 테이블을 읽고 두 변수 세트에 필요한 열을 하나의 목록으로 모읍니다.
    data = pd.read_csv(MODEL_TABLE_PATH)
    all_features = list(dict.fromkeys(
        feature
        for features in FEATURE_SETS.values()
        for feature in features
    ))
    required_columns = [TARGET, "oda", *all_features]

    # 공정한 비교를 위해 세트2 변수와 타깃 및 원래 ODA가 모두 존재하는 행만 남깁니다.
    rows_before = len(data)
    complete_data = data.dropna(subset=required_columns).reset_index(drop=True)
    print(
        f"완전 사례 필터: rows_before={rows_before}, "
        f"rows_after={len(complete_data)}, excluded={rows_before - len(complete_data)}"
    )

    # 시간 분할과 무작위 80/20 분할의 학습·시험 행을 각각 준비합니다.
    time_train = np.flatnonzero(complete_data["year"].le(2015).to_numpy())
    time_test = np.flatnonzero(complete_data["year"].ge(2016).to_numpy())
    random_train, random_test = train_test_split(
        np.arange(len(complete_data)),
        test_size=0.2,
        random_state=42,
    )
    splits = {
        "time_2015": (time_train, time_test),
        "random_80_20": (random_train, random_test),
    }

    # 선형회귀와 지정된 설정의 랜덤 포레스트를 모델 목록으로 준비합니다.
    model_factories = {
        "LinearRegression": LinearRegression,
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=300,
            random_state=42,
        ),
    }
    results = []

    # 같은 분할 행을 사용해 변수 세트, 모델, 분할 조합별로 학습하고 평가합니다.
    for split_name, (train_indices, test_indices) in splits.items():
        train_data = complete_data.iloc[train_indices]
        test_data = complete_data.iloc[test_indices]
        y_train = train_data[TARGET]
        y_test = test_data[TARGET]
        original_y_test = test_data["oda"]

        for feature_set_name, features in FEATURE_SETS.items():
            x_train = train_data[features]
            x_test = test_data[features]

            for model_name, model_factory in model_factories.items():
                # 선형회귀에만 StandardScaler를 적용한 파이프라인을 구성합니다.
                pipeline = build_pipeline(
                    estimator=model_factory(),
                    features=features,
                    scale_numeric=model_name == "LinearRegression",
                )
                pipeline.fit(x_train, y_train)
                prediction_log = pipeline.predict(x_test)

                # 로그 스케일 오차와 원래 ODA 스케일 R²를 계산합니다.
                prediction_oda = np.power(10.0, prediction_log)
                results.append(
                    {
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "split": split_name,
                        "n_train": len(train_data),
                        "n_test": len(test_data),
                        "r2_log": r2_score(y_test, prediction_log),
                        "rmse_log10": np.sqrt(
                            mean_squared_error(y_test, prediction_log)
                        ),
                        "mae_log10": mean_absolute_error(y_test, prediction_log),
                        "r2_original_oda": r2_score(
                            original_y_test,
                            prediction_oda,
                        ),
                    }
                )

    # 결과를 변수 세트, 모델, 분할별 표로 출력하고 CSV 파일로 저장합니다.
    results_table = pd.DataFrame(results)
    print("\n변수 세트 × 모델 × 분할 평가 결과:")
    print(results_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_table.to_csv(RESULTS_PATH, index=False)
    print(f"\n저장 완료: {RESULTS_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()

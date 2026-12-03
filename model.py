import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 스크립트 위치를 기준으로 입력 파일과 결과 저장 경로를 설정합니다.
BASE_DIR = Path(__file__).resolve().parent
MODEL_TABLE_PATH = BASE_DIR / "data" / "processed" / "model_table.csv"
RESULTS_PATH = BASE_DIR / "results" / "model_comparison.csv"
MODEL_PATH = BASE_DIR / "models" / "oda_model.joblib"
TARGET = "log_oda"
CATEGORICAL_FEATURES = ["Region", "IncomeGroup"]

# baseline.py의 세트2와 같은 변수를 사용합니다.
FEATURES = [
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
]

# 알고리즘별 후보 모델과 GridSearchCV 탐색 범위를 지정합니다.
MODEL_CONFIGS = [
    ("LinearRegression", LinearRegression(), {}),
    (
        "Ridge",
        Ridge(),
        {"regressor__alpha": [0.001, 0.01, 0.1, 1, 10, 100]},
    ),
    (
        "Lasso",
        Lasso(max_iter=20_000),
        {"regressor__alpha": [0.001, 0.01, 0.1, 1, 10, 100]},
    ),
    (
        "RandomForestRegressor",
        RandomForestRegressor(random_state=42),
        {
            "regressor__n_estimators": [200, 400],
            "regressor__max_depth": [None, 8, 16],
            "regressor__min_samples_leaf": [1, 3, 5],
        },
    ),
    (
        "GradientBoostingRegressor",
        GradientBoostingRegressor(random_state=42),
        {
            "regressor__n_estimators": [200, 400],
            "regressor__learning_rate": [0.03, 0.1],
            "regressor__max_depth": [2, 3, 4],
        },
    ),
]


def build_pipeline(estimator: object) -> Pipeline:
    """범주형 인코딩, 수치형 표준화, 회귀 모델 파이프라인을 만듭니다."""
    # 범주형 열을 제외한 나머지 선택 변수를 수치형으로 분류합니다.
    numeric_features = [
        column for column in FEATURES if column not in CATEGORICAL_FEATURES
    ]

    # 수치형 표준화와 범주형 원-핫 인코딩을 함께 적용합니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    # 전처리와 알고리즘을 하나의 Pipeline으로 연결합니다.
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def main() -> None:
    # 모델 테이블을 읽고 타깃, 세트2 변수, 원래 ODA 열을 완전 사례 기준으로 확인합니다.
    data = pd.read_csv(MODEL_TABLE_PATH)
    required_columns = [TARGET, "oda", *FEATURES]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"필요한 열이 모델 테이블에 없습니다: {missing_columns}")

    # 어떤 열의 결측 때문에 행이 제외되는지 열별로 출력합니다.
    missing_by_reason = data[required_columns].isna().sum()
    print("결측 제외 사유별 행 수 (한 행의 여러 결측은 각 열에 중복 집계):")
    nonzero_reasons = missing_by_reason[missing_by_reason.gt(0)]
    if nonzero_reasons.empty:
        print("결측 없음")
    else:
        print(nonzero_reasons.to_string())

    # 동일한 완전 사례를 쓰기 위해 모든 필수 열이 존재하는 행만 남깁니다.
    rows_before = len(data)
    complete_data = data.dropna(subset=required_columns).reset_index(drop=True)
    print(
        f"완전 사례 행 수: {len(complete_data)} "
        f"(제외 {rows_before - len(complete_data)} / 전체 {rows_before})"
    )

    # 연도 기준 학습·시험 데이터를 나누고 시험 데이터는 이후 평가까지 보류합니다.
    train_data = complete_data.loc[complete_data["year"].le(2015)].copy()
    test_data = complete_data.loc[complete_data["year"].ge(2016)].copy()
    if train_data.empty or test_data.empty:
        raise ValueError("학습 또는 시험 데이터가 비어 있습니다.")
    if train_data["year"].max() > 2015 or test_data["year"].min() < 2016:
        raise ValueError("시간 분할 조건을 만족하지 않습니다.")
    x_train = train_data[FEATURES]
    y_train = train_data[TARGET]

    # 학습 데이터 내부에서 각 검증연도 이전의 모든 연도를 학습에 사용하는 CV를 만듭니다.
    cv_splits = []
    train_years = train_data["year"].to_numpy()
    for validation_year in range(2011, 2016):
        fold_train = np.flatnonzero(train_years < validation_year)
        fold_validation = np.flatnonzero(train_years == validation_year)
        if fold_train.size == 0 or fold_validation.size == 0:
            raise ValueError(f"{validation_year}년 검증 분할에 데이터가 없습니다.")
        cv_splits.append((fold_train, fold_validation))
    print(
        f"시간 분할: 학습 {len(train_data)}행 "
        f"({train_data['year'].min()}~{train_data['year'].max()}), "
        f"시험 {len(test_data)}행 "
        f"({test_data['year'].min()}~{test_data['year'].max()})"
    )
    print("GridSearchCV 확장 윈도우 검증연도: 2011~2015")

    # GridSearchCV로 다섯 알고리즘을 학습 데이터의 시간 순서 검증만으로 튜닝합니다.
    searches = {}
    for model_name, estimator, parameter_grid in MODEL_CONFIGS:
        search = GridSearchCV(
            estimator=build_pipeline(estimator),
            param_grid=parameter_grid,
            scoring="r2",
            cv=cv_splits,
            refit=True,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        searches[model_name] = search
        print(
            f"{model_name}: best_params={search.best_params_}, "
            f"validation_mean_r2={search.best_score_:.4f}"
        )

    # 시험 결과를 확인하기 전에 검증 평균 R²만으로 최종 알고리즘을 선택합니다.
    selected_model_name = max(
        searches,
        key=lambda name: searches[name].best_score_,
    )
    selected_search = searches[selected_model_name]
    print(
        f"\n검증 평균 R² 기준 최종 모델: {selected_model_name} "
        f"({selected_search.best_score_:.4f})"
    )

    # 모델 선택이 끝난 뒤 시험 데이터에서 알고리즘별 최종 지표를 계산합니다.
    x_test = test_data[FEATURES]
    y_test = test_data[TARGET]
    original_y_test = test_data["oda"]
    results = []
    yearly_errors = []
    for model_name, search in searches.items():
        prediction_log = search.best_estimator_.predict(x_test)
        prediction_oda = np.power(10.0, prediction_log)
        results.append(
            {
                "model": model_name,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "validation_mean_r2": search.best_score_,
                "test_r2_log": r2_score(y_test, prediction_log),
                "test_rmse_log10": np.sqrt(
                    mean_squared_error(y_test, prediction_log)
                ),
                "test_mae_log10": mean_absolute_error(y_test, prediction_log),
                "test_r2_original_oda": r2_score(
                    original_y_test,
                    prediction_oda,
                ),
                "n_train": len(train_data),
                "n_test": len(test_data),
            }
        )

        # 원래 ODA 단위에서 실제값-예측값 오차를 시험 연도별로 계산합니다.
        error_data = pd.DataFrame(
            {
                "year": test_data["year"].to_numpy(),
                "actual_minus_predicted_oda": (
                    original_y_test.to_numpy() - prediction_oda
                ),
            }
        )
        for year, yearly_group in error_data.groupby("year"):
            yearly_errors.append(
                {
                    "model": model_name,
                    "year": int(year),
                    "mean_error_oda": yearly_group[
                        "actual_minus_predicted_oda"
                    ].mean(),
                }
            )

    # 알고리즘별 검증·시험 지표를 표로 출력하고 CSV 파일로 저장합니다.
    results_table = pd.DataFrame(results)
    print("\n알고리즘별 비교 결과:")
    print(
        results_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_table.to_csv(RESULTS_PATH, index=False)
    print(f"\n저장 완료: {RESULTS_PATH.relative_to(BASE_DIR)}")

    # 선택된 Pipeline, 변수 목록, 학습 연도 범위를 joblib 딕셔너리로 저장합니다.
    train_year_range = (
        int(train_data["year"].min()),
        int(train_data["year"].max()),
    )
    model_package = {
        "pipeline": selected_search.best_estimator_,
        "model_name": selected_model_name,
        "features": FEATURES.copy(),
        "target": TARGET,
        "train_year_range": train_year_range,
        "best_params": selected_search.best_params_,
        "validation_mean_r2": float(selected_search.best_score_),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, MODEL_PATH)
    print(f"최종 모델 저장 완료: {MODEL_PATH.relative_to(BASE_DIR)}")

    # 시험 구간에서 연도별 평균 ODA 오차를 모델마다 출력합니다.
    yearly_error_table = pd.DataFrame(yearly_errors)
    print("\n시험 구간 연도별 평균 오차 (ODA 원래 값, 실제 - 예측; 현재 US$):")
    print(
        yearly_error_table.pivot(
            index="year",
            columns="model",
            values="mean_error_oda",
        ).to_string(float_format=lambda value: f"{value:,.2f}")
    )

    # 선택된 최적 하이퍼파라미터를 유지한 별도 복제본으로 참고 지표만 계산합니다.
    random_x_train, random_x_test, random_y_train, random_y_test = train_test_split(
        complete_data[FEATURES],
        complete_data[TARGET],
        test_size=0.2,
        random_state=42,
    )
    random_split_model = clone(selected_search.best_estimator_)
    random_split_model.fit(random_x_train, random_y_train)
    random_prediction_log = random_split_model.predict(random_x_test)
    random_r2_log = r2_score(random_y_test, random_prediction_log)
    random_rmse_log = np.sqrt(
        mean_squared_error(random_y_test, random_prediction_log)
    )
    print("\n참고용(공식 지표 아님) 무작위 80/20 분할 시험 결과:")
    print(
        f"모델: {selected_model_name}, "
        f"최적 하이퍼파라미터: {selected_search.best_params_}"
    )
    print(f"로그 R²: {random_r2_log:.4f}, 로그 RMSE: {random_rmse_log:.4f}")


if __name__ == "__main__":
    main()

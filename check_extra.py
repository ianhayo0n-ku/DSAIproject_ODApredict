from pathlib import Path

import numpy as np
import pandas as pd


# 스크립트 위치를 기준으로 분석 패널 파일을 찾습니다.
BASE_DIR = Path(__file__).resolve().parent
PANEL_PATH = BASE_DIR / "data" / "processed" / "oda_panel.csv"


def main() -> None:
    # 준비된 패널 데이터를 읽습니다.
    data = pd.read_csv(PANEL_PATH)

    # 양수, 결측, 음수 ODA 행 수를 차례로 출력합니다.
    print("1) ODA 행 수")
    print(f"oda > 0: {int(data['oda'].gt(0).sum())}")
    print(f"결측: {int(data['oda'].isna().sum())}")
    print(f"음수: {int(data['oda'].lt(0).sum())}")

    # 인접국이거나 공용어를 사용하는 국가 코드를 중복 없이 출력합니다.
    related_countries = sorted(
        data.loc[
            data["contig"].eq(1) | data["comlang_off"].eq(1),
            "country_code",
        ].dropna().unique()
    )
    print("\n2) 인접국 또는 공용어 국가 코드")
    print(related_countries)

    # 거리와 FTA가 결측인 국가별 연도 수를 각각 출력합니다.
    print("\n3) dist, fta_wto 결측 국가와 결측 연도 수")
    for column in ("dist", "fta_wto"):
        missing_years = (
            data.loc[data[column].isna()]
            .groupby("country_code")["year"]
            .nunique()
            .sort_index()
        )
        print(f"{column}:")
        if missing_years.empty:
            print("  결측 국가 없음")
        else:
            print(missing_years.rename("결측 연도 수").to_string())

    # 지정된 각 연도에서 ODA가 가장 큰 5개 행을 출력합니다.
    print("\n4) 연도별 ODA 상위 5개 행")
    for year in (2005, 2006, 2010):
        top_year = (
            data.loc[data["year"].eq(year), ["country_code", "oda"]]
            .nlargest(5, "oda")
            .reset_index(drop=True)
        )
        print(f"{year}년:")
        print(top_year.to_string(index=False))

    # 전체 기간에서 ODA가 가장 큰 10개 국가-연도 행을 출력합니다.
    top_oda = (
        data.loc[:, ["country_code", "year", "oda"]]
        .nlargest(10, "oda")
        .reset_index(drop=True)
    )
    print("\n5) 전체 ODA 상위 10개 행")
    print(top_oda.to_string(index=False))

    # 결측이 아닌 ODA 중 10,000의 배수인 값의 비율을 계산합니다.
    valid_oda = data["oda"].dropna()
    if valid_oda.empty:
        raise ValueError("비율을 계산할 유효한 ODA 값이 없습니다.")
    oda_units = valid_oda / 10_000
    # CSV의 부동소수점 표현 오차만 허용하고 일반적인 반올림은 적용하지 않습니다.
    is_multiple = np.isclose(
        oda_units,
        np.rint(oda_units),
        rtol=0,
        atol=1e-9,
    )
    multiple_count = int(is_multiple.sum())
    multiple_ratio = multiple_count / len(valid_oda)

    # 가장 자주 나타나는 ODA 값 다섯 개와 함께 비율을 출력합니다.
    common_values = valid_oda.value_counts().head(5)
    print("\n6) ODA가 10,000의 배수인 행 비율")
    print(
        f"{multiple_count}/{len(valid_oda)} "
        f"({multiple_ratio:.2%}; 결측 제외)"
    )
    print("가장 흔한 ODA 값 상위 5개 (값: 빈도):")
    print(common_values.to_string())


if __name__ == "__main__":
    main()

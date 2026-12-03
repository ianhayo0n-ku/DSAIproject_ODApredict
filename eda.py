from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 스크립트 위치를 기준으로 입력 파일과 그림 저장 폴더를 설정합니다.
BASE_DIR = Path(__file__).resolve().parent
PANEL_PATH = BASE_DIR / "data" / "processed" / "oda_panel.csv"
FIGURES_DIR = BASE_DIR / "figures"
DPI = 150

# 모든 그림에서 한글 폰트와 마이너스 기호 표시를 설정합니다.
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def save_figure(figure: plt.Figure, filename: str) -> None:
    """그림을 지정한 해상도의 PNG로 저장하고 메모리에서 닫습니다."""
    # 그림을 figures 폴더에 PNG로 저장합니다.
    figure.savefig(FIGURES_DIR / filename, dpi=DPI, format="png", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    # 결과 폴더를 만들고 준비된 ODA 패널을 읽습니다.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(PANEL_PATH)

    # 결측 ODA를 제외한 원래 값의 분포를 히스토그램으로 저장합니다.
    oda_values = data["oda"].dropna()
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.hist(oda_values, bins=40, color="steelblue", edgecolor="white")
    axis.set_title("한국 ODA 원래 값 분포")
    axis.set_xlabel("ODA 순지출 (현재 US$)")
    axis.set_ylabel("관측 수 (행)")
    save_figure(figure, "oda_distribution.png")

    # 0 이하 값을 로그 그림에서 제외하고 제외한 행 수를 제목에 표시합니다.
    nonpositive_count = int((data["oda"].notna() & data["oda"].le(0)).sum())
    positive_oda = data.loc[data["oda"].gt(0), "oda"]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.hist(np.log10(positive_oda), bins=40, color="darkorange", edgecolor="white")
    axis.set_title(f"한국 ODA 로그 분포 (0 이하 제외: {nonpositive_count}행)")
    axis.set_xlabel("log10(ODA 순지출, 현재 US$)")
    axis.set_ylabel("관측 수 (행)")
    save_figure(figure, "oda_log_distribution.png")

    # 연도별 ODA 합계를 계산하고 선 그래프로 저장합니다.
    annual_oda = data.groupby("year")["oda"].sum(min_count=1)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(annual_oda.index, annual_oda.values, marker="o", color="teal")
    axis.set_title("연도별 한국 ODA 총액")
    axis.set_xlabel("연도 (년)")
    axis.set_ylabel("ODA 총액 (현재 US$)")
    axis.grid(True, alpha=0.3)
    save_figure(figure, "annual_oda_total.png")

    # 2000~2020년 누적 ODA가 가장 큰 상위 10개 수원국을 가로 막대로 나타냅니다.
    cumulative_oda = (
        data.loc[data["year"].between(2000, 2020)]
        .groupby("country_code")["oda"]
        .sum(min_count=1)
        .nlargest(10)
        .sort_values()
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(cumulative_oda.index, cumulative_oda.values, color="slateblue")
    axis.set_title("2000~2020 누적 ODA 상위 10개국")
    axis.set_xlabel("누적 ODA 순지출 (현재 US$)")
    axis.set_ylabel("수원국 코드")
    axis.grid(axis="x", alpha=0.3)
    save_figure(figure, "top10_cumulative_oda.png")

    # 2000~2020년 국가별 누적 ODA를 계산하고 양수인 국가만 비율 계산에 사용합니다.
    country_oda = (
        data.loc[data["year"].between(2000, 2020)]
        .groupby("country_code")["oda"]
        .sum(min_count=1)
        .sort_values(ascending=False)
    )
    positive_country_oda = country_oda.loc[country_oda.gt(0)]
    if positive_country_oda.empty:
        raise ValueError("누적 ODA가 양수인 국가가 없어 파이그래프를 만들 수 없습니다.")

    # 상위 10개국은 각각 표시하고 나머지 양수 누적 ODA는 기타로 묶습니다.
    top10_country_oda = positive_country_oda.head(10)
    other_countries_oda = positive_country_oda.iloc[10:].sum()
    pie_values = top10_country_oda.tolist()
    pie_labels = top10_country_oda.index.tolist()
    if other_countries_oda > 0:
        pie_values.append(other_countries_oda)
        pie_labels.append("기타")
    top10_share = top10_country_oda.sum() / positive_country_oda.sum() * 100

    # 국가별 누적 ODA 비중 파이그래프와 상위 10개국 합산 비중을 저장합니다.
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.pie(
        pie_values,
        labels=pie_labels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        labeldistance=1.08,
        pctdistance=0.76,
        textprops={"fontsize": 9},
    )
    axis.set_title("2000~2020 국가별 누적 ODA 비중\n(누적액 양수 국가 기준)")
    axis.axis("equal")
    figure.text(
        0.5,
        0.03,
        f"상위 10개국 합산 비중: {top10_share:.1f}% "
        "(분모: 누적 ODA 양수 국가 합계, 현재 US$)",
        ha="center",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure(figure, "oda_country_share_pie.png")

    # 양수이고 유한한 1인당 GDP와 ODA 관측치만 양쪽 로그축 산점도에 사용합니다.
    scatter_data = data.loc[
        data["gdp_per_capita"].gt(0) & data["oda"].gt(0),
        ["gdp_per_capita", "oda"],
    ].dropna()
    scatter_data = scatter_data.loc[
        np.isfinite(scatter_data["gdp_per_capita"])
        & np.isfinite(scatter_data["oda"])
    ]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.scatter(
        scatter_data["gdp_per_capita"],
        scatter_data["oda"],
        alpha=0.45,
        s=22,
        color="darkgreen",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_title("수원국의 1인당 GDP와 한국 ODA")
    axis.set_xlabel("1인당 GDP (현재 US$/인)")
    axis.set_ylabel("ODA 순지출 (현재 US$)")
    axis.grid(True, which="both", alpha=0.25)
    save_figure(figure, "gdp_per_capita_vs_oda.png")

    # 모든 수치형 변수의 상관계수를 계산하고 단위가 포함된 한글 변수명으로 표시합니다.
    numeric_data = data.select_dtypes(include="number")
    correlation = numeric_data.corr()
    column_labels = {
        "year": "연도\n(년)",
        "oda": "ODA\n(현재 US$)",
        "gdp_per_capita": "1인당 GDP\n(현재 US$/인)",
        "gdp": "GDP\n(현재 US$)",
        "population": "인구\n(명)",
        "life_expectancy": "기대수명\n(년)",
        "trade_gdp": "무역/GDP\n(%)",
        "dist": "거리\n(km)",
        "contig": "인접 여부\n(0/1)",
        "comlang_off": "공용어\n(0/1)",
        "fta_wto": "FTA\n(0/1)",
        "tradeflow_comtrade_o": "한국 수출액\n(천 현재 US$)",
    }
    labels = [column_labels.get(column, column) for column in correlation.columns]

    # 상관계수 행렬을 색상으로 나타내고 각 셀에 수치를 씁니다.
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels(labels)
    axis.set_title("수치형 변수 상관관계")
    axis.set_xlabel("수치형 변수")
    axis.set_ylabel("수치형 변수")
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = correlation.iat[row, column]
            annotation = f"{value:.2f}" if np.isfinite(value) else "결측"
            text_color = "white" if np.isfinite(value) and abs(value) >= 0.55 else "black"
            axis.text(
                column,
                row,
                annotation,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.8)
    colorbar.set_label("상관계수")
    save_figure(figure, "numeric_correlation_heatmap.png")

    # 생성된 그림 파일 목록을 출력합니다.
    print(f"Saved {len(list(FIGURES_DIR.glob('*.png')))} PNG figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

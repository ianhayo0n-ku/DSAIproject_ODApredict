# DSAIproject_ODApredict
한국의 수원국별 연간 양자 ODA(순지출, 현재 US$) 규모를 2001~2020년 데이터로 예측하는 CLI 프로젝트입니다.
## SW 이름
이 SW의 이름은 **ODAcle**입니다. ODA와 Oracle(신탁)을 합친 이름인데요, 신탁과 같이 ODA를 예측하는 이 모델의 기능과 동시에 그럼에도 틀릴 수도 있다는 한계를 내포합니다.

## 데이터 출처
- 한국발 양자 ODA(순지출, 현재 US$): World Bank, 지표 DC.DAC.KORL.CD (원자료: OECD DAC)
  - URL: https://data.worldbank.org/indicator/DC.DAC.KORL.CD
  - 내려받은 날: 2026-12-03 / 라이선스: CC BY-4.0
  - 파일: data/raw/kor_oda_wb.csv, wb_country_meta.csv, wb_indicator_meta.csv

  - 수원국 특성: World Bank WDI (NY.GDP.PCAP.CD, NY.GDP.MKTP.CD, SP.POP.TOTL, SP.DYN.LE00.IN, NE.TRD.GNFS.ZS), 2026-12-03 다운로드, 파일: data/raw/wdi_*.csv
- 한국-수원국 관계 변수: CEPII Gravity (v202211), Etalab 2.0
  - URL: https://www.cepii.fr/cepii/en/bdd_modele/bdd_modele_item.asp?id=8 → CSV 다운로드
  - 용량이 커서 GitHub에는 올리지 않음. 받은 파일을 data/raw/cepii/ 에 직접 넣을 것.

## 폴더 구조

```text
.
├── app.py                       # 사용자용 CLI
├── prepare_data.py              # 원자료 정리 및 ODA 패널 생성
├── build_features.py            # 모델 입력 변수와 model_table 생성
├── model.py                     # 모델 학습·평가 및 저장
├── requirements.txt
├── data/
│   ├── raw/                     # World Bank 원자료
│   │   └── cepii/               # 내려받은 CEPII Gravity 원본 (레포에 없음)
│   └── processed/               # oda_panel.csv, cepii_kor.csv, model_table.csv
├── models/
│   └── oda_model.joblib
├── results/
│   ├── baseline_results.csv
│   └── model_comparison.csv
└── figures/                     # 분석 시각화 결과
```

CEPII Gravity 원본 CSV는 용량이 커서 레포에 포함되지 않습니다. 데이터를 다시 전처리하려면 원본 파일을 내려받아 `data/raw/cepii/`에 넣어야 합니다.

## 설치 방법

Windows PowerShell에서 프로젝트 폴더를 열고 가상 환경을 만든 뒤 의존성을 설치합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

VS Code에서는 `Python: Select Interpreter` 명령으로 `.venv\Scripts\python.exe`를 선택하세요. 설치와 실행은 같은 가상 환경에서 해야 합니다. `.venv` 폴더 자체를 공유하거나 제출할 필요는 없습니다.

## 실행 방법

가상 환경을 활성화한 상태에서 실행합니다.

```powershell
python app.py
```

모델을 다시 학습하고 저장하려면 다음을 실행합니다.

```powershell
python model.py
```

`model.py`는 `data/processed/model_table.csv`를 사용해 모델을 학습하고 `models/oda_model.joblib`, `results/model_comparison.csv`를 갱신합니다. 앱을 실행할 때는 모델, 처리된 데이터, 비교 결과 파일이 준비되어 있어야 합니다.

## 모델 성능 요약

- 최종 모델: `RandomForestRegressor`
- 시간 분할: 학습 2001-2015년, 시험 2016-2020년
- 시험 데이터 580행의 로그 ODA 기준 R²: **0.8383** (약 0.838)
- 같은 시험 데이터의 원래 달러 단위 ODA 기준 R²: 0.7242

시험 성능은 시간 분할 평가의 완전 사례(모델 입력 변수와 타깃에 결측이 없는 데이터)에 대한 값입니다. R² 0.838은 로그 변환한 ODA를 평가한 것이므로 달러 단위 예측 오차가 작다는 뜻과 같지 않으며, 다른 기간이나 국가에 그대로 일반화된다고 보장하지 않습니다. 모델은 관측 데이터의 상관관계를 학습하므로 인과효과를 나타내지 않습니다. `model.py`가 함께 출력하는 무작위 80/20 분할 결과는 참고용이며 공식 성능 지표가 아닙니다.

## CLI 메뉴

1. **예상 ODA 규모 계산**: 국가코드와 연도를 입력하면 예측 ODA, 통계적 신뢰구간이 아닌 RMSE 기반 참고 범위, 1인당 예측액과 해당 연도의 상대적 규모 등급을 보여줍니다.
2. **예측 대비 실제 비교·판정**: 국가별 연도에 대한 실제 ODA와 예측 ODA, 로그 차이 및 판정을 표로 보여주고 시험 연도 판정 건수를 요약합니다.
3. **시나리오 분석**: GDP, 한국과의 FTA, 직전 ODA, 외교적 거리 입력을 바꿨을 때 예측값이 어떻게 달라지는지 비교합니다. 결과는 인과효과가 아닙니다.

모델 입력 변수 중 결측이 있는 국가-연도는 예측하지 않고 결측 변수와 사유를 표시합니다.

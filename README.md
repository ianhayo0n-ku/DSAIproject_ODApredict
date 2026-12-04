# DSAIproject_ODApredict
Predicts ODA size from Korea to a recipient contry

## 데이터 출처
- 한국발 양자 ODA(순지출, 현재 US$): World Bank, 지표 DC.DAC.KORL.CD (원자료: OECD DAC)
  - URL: https://data.worldbank.org/indicator/DC.DAC.KORL.CD
  - 내려받은 날: 2026-12-03 / 라이선스: CC BY-4.0
  - 파일: data/raw/kor_oda_wb.csv, wb_country_meta.csv, wb_indicator_meta.csv

  - 수원국 특성: World Bank WDI (NY.GDP.PCAP.CD, NY.GDP.MKTP.CD, SP.POP.TOTL, SP.DYN.LE00.IN, NE.TRD.GNFS.ZS), 2026-12-03 다운로드, 파일: data/raw/wdi_*.csv
- 한국-수원국 관계 변수: CEPII Gravity (v202211), Etalab 2.0
  - URL: https://www.cepii.fr/cepii/en/bdd_modele/bdd_modele_item.asp?id=8 → CSV 다운로드
  - 용량이 커서 GitHub에는 올리지 않음. 받은 파일을 data/raw/cepii/ 에 직접 넣을 것.

## 실행 환경 설정

가상 환경은 개발 의존성을 프로젝트별로 분리하는 방법이며, 프로그램 배포를 막지 않습니다. `.venv` 폴더 자체를 공유하는 대신 `requirements.txt`를 제공하면 다른 컴퓨터에서도 필요한 패키지를 설치할 수 있습니다.

Windows PowerShell에서 프로젝트 폴더를 연 뒤 아래 명령을 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\app.py
```

`joblib`은 `requirements.txt`에 포함되어 있으므로 별도로 설치할 필요가 없습니다. 설치와 실행에 반드시 같은 Python을 사용하세요. 예를 들어 전역 Python으로 실행하면 `.venv`에만 설치된 `joblib`을 찾지 못할 수 있습니다.

VS Code에서는 `Python: Select Interpreter` 명령을 실행하고 프로젝트의 `.venv\Scripts\python.exe`를 선택합니다. 과제 제출 시에는 `.venv` 폴더 대신 소스 코드, `requirements.txt`, 실행에 필요한 모델·데이터 파일을 포함합니다.

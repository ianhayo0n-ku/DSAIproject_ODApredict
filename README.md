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

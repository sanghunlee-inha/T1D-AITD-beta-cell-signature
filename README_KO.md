# GitHub 공개용 V3 패키지 안내

이 저장소는 T1D–AITD V3 재분석의 공개 재현성 패키지 초안입니다.

핵심 메시지는 다음 네 가지입니다.

- FULL4(DMRTA1–PNOC–GTF2H1–RELL1)는 독립적인 beta-cell source 사이에서 재현성이 높습니다.
- 같은 네 유전자는 fully nested de novo 분석에서 안정적으로 재발견되지 않았습니다.
- frozen thyroid transfer에서는 HRA001684가 역방향, GSE138198이 비유의였습니다.
- IFN–JAK/TYK2–HLA-I 기전축은 biomarker 결과와 별도의 분석 경로입니다.

## 공개 전 반드시 확인할 것

현재 패키지에는 대화/작업공간에서 확보된 코드만 포함되어 있습니다. 논문에 “all custom analysis scripts are available”이라고 쓰려면 아래 원본 코드도 반드시 추가해야 합니다.

1. 최종 C17_50 direction-locked dual-engine 실행 코드
2. Fig. 3의 실제 LINCS scoring / enrichment 원본 분석 코드
3. TYK2 94.4/97.8/90.8%를 계산한 원본 코드
4. T1D Exchange 임상 및 longitudinal Cox/GEE 원본 코드
5. 최종 Fig. 1, Fig. 7, Fig. 8A–F 생성 코드

`docs/RELEASE_CHECKLIST.md`의 모든 항목을 PASS로 만든 뒤 GitHub/Zenodo 공개본으로 사용하는 것을 권장합니다.

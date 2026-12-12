# 결정 기록

형식: 날짜 — 결정 — 이유

- 2026-12-12 — 패키지 이름 epistemic-gate(import epigate) — PyPI에 riskgate가 이미 있음.
- 2026-12-12 — 타당성 게이트 백엔드 MAPIE 1.6 risk_control — leapsim 비교에서 자체 휴리스틱은 5시드 중 2시드 위반, MAPIE는 0.
- 2026-12-12 — 등위회귀를 자체 PAV로 구현(scikit-learn은 테스트 교차검증용 선택 의존) — MAPIE가 sklearn을 끌어오긴 하지만 보정기는 단독으로도 쓰게 함. sklearn IsotonicRegression과 1e-9 이내 일치 확인.
- 2026-12-12 — 효율 최대점은 1-SE 규칙으로 판정 — leapsim E3에서 최대점이 잡음 안에 있었음(효율 0.021–0.024, SE 0.012–0.014). 역U자를 가정하지 않기 위함.
- 2026-12-12 — 보장 검증 기준: 모의 100회에서 위반율 ≤ 0.15(목표 0.10 + 이항 여유) — 로드맵 4주차 종료 조건.
- 2026-12-12 — 라이선스 MIT, 레포 CHML-real/epistemic-gate 비공개로 시작.
- 2026-12-12 — FWER 기본값 bonferroni_holm 유지 — 모의 100회(n=400, α=0.3)에서 holm은 실행 가능 54회·위반 0, fixed_sequence(기본 순서)는 실행 가능 11회·위반 1. 보정 표본 n=2000이면 holm 실행 가능 ≥95회. 실사용 권장: 보정 표본 1,000개 이상.

# 설계

- 목적: SKILL 규칙 3의 세 경계(인식 타당성, 총 계산 효율, 온톨로지 재구조화)를 서로 다른 객체로 분리.
- EpistemicGate: MAPIE BinaryClassificationController(risk="precision", LTT + Holm). 보장: 보정 표본에 대해 확률 ≥ confidence로 수용 집합 정밀도 ≥ 1−α. 가능한 임계값이 없으면 feasible=False, 아무것도 수용하지 않음.
- ScoreCalibrator: 가중 PAV 등위회귀. ecp·sna 점수처럼 확률이 아닌 점수는 반드시 여기를 거친다.
- EfficiencyFrontier: 설정별 시드 효율의 평균·표준오차. 최대값의 1-SE 띠 안에 다른 설정이 있으면 "잡음 안의 최대"로 보고. 양 끝이 모두 띠 밖일 때만 distinct peak.
- OntologyGate: BIC 이득 = Σ(log p_new − log p_old) − penalty·(k/2)·log n. 후보 중 최대 이득(양수일 때만) 선택.

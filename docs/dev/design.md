# 설계

- 목적: SKILL 규칙 3의 세 경계(인식 타당성, 총 계산 효율, 온톨로지 재구조화)를 서로 다른 객체로 분리.
- EpistemicGate: MAPIE BinaryClassificationController(risk="precision", LTT + Holm). 점수 함수와 임계값 격자를 먼저 고정하고 배포 분포의 독립 표본으로 검정한다. 보정 표본 추출에 대해 확률 ≥ confidence로 수용 후보의 모집단 정밀도 ≥ 1−α. 수용 후보는 독립 검증 대상으로 넘기며 확인된 항목만 지식 저장소에 넣는다. 검정을 통과한 임계값이 없으면 feasible=False로 보고하고 유효한 입력을 모두 보류한다.
- ScoreCalibrator: 가중 PAV 등위회귀. ecp·sna 점수처럼 확률이 아닌 점수는 반드시 여기를 거친다.
- EfficiencyFrontier: 설정별 시드 효율의 평균·표준오차. 설정마다 표준오차를 계산할 수 있고 내부 최고점만 1-SE 띠 안에 있을 때 뚜렷한 내부 최고점으로 보고한다. 공통 품질 하한을 지정하면 기준을 충족한 설정만 비교한다.
- OntologyGate: BIC 이득 = Σ(log p_new − log p_old) − penalty·(k/2)·log n. 양의 이득을 가진 유일한 최고 후보를 선택한다. 실제 구조 변경에 앞서 기존 검증 예측의 보존 여부를 별도 평가해 판정에 넘길 수 있다.

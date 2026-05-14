# 구현계획: Regional AIFS + 자동미분 4D-Var 위성자료동화

## 0. 원칙

목표는 ECMWF AIFS/Anemoi 철학을 지역규모로 낮춰 구현하는 것이다. 로컬 맥북
24 GB RAM에서는 완전한 AIFS 재현이 아니라, 작고 검증 가능한 원형을 만든 뒤
자료, 그래프, 모델, 학습 루프를 Anemoi 구성요소로 단계적으로 교체한다.

## 1. 1단계: 로컬 합성자료 원형

- 제한영역 격자: 예를 들어 한반도-북서태평양 32 x 48 또는 64 x 96.
- 상태변수: `z500, t850, q700, u850, v850, t2m, mslp`부터 시작.
- 예측모델: 격자점을 노드로 보고 동서남북 이웃과 메시지 전달을 수행하는
  GraphCast/AIFS 계열의 축소형 모델.
- 검증: 합성 시간발전 자료에서 one-step 및 short-rollout RMSE 확인.

실행 코드:

```bash
python -m kim_da.experiments.train_toy --ny 32 --nx 48 --steps 100
```

## 2. 2단계: Anemoi 자료/그래프 연결

- `anemoi-datasets`: ERA5 또는 국지 분석장을 Anemoi training-ready dataset으로 생성.
- `anemoi-graphs`: 제한영역 격자, 경계 halo, stretched-grid 또는 nested-grid 그래프 생성.
- `anemoi-training`: 현재 PyTorch 학습 루프의 설정값을 Hydra 기반 recipe로 이전.
- 초기 로컬 실험에서는 Anemoi 설치 없이도 돌아가는 독립 원형을 유지한다.

## 3. 3단계: 지역 AIFS 학습

- 입력: 과거 2개 시각의 분석장.
- 출력: 6시간 뒤 분석장 또는 증분.
- 손실: 다변수 가중 MSE + 경계완화 손실 + rollout consistency.
- 경계조건: 전구 ERA5/IFS/AIFS 또는 지역모델 경계장을 별도 forcing 채널로 입력.

## 4. 4단계: 위성 관측 연산자

- AMSU-A/MHS: 온도/수증기 연직 weighting function을 갖는 마이크로파 밝기온도 연산자.
- IASI-like: 다채널 적외 연직 weighting function 및 지표/구름 민감도 항 추가.
- 실제 RTTOV/CRTM은 운영 단계에서 붙이고, 원형은 PyTorch 미분가능 연산자로 시작.

실행 코드:

```bash
python -m kim_da.experiments.assimilate_toy --ny 32 --nx 48 --outer-steps 80
```

## 5. 5단계: 자동미분 4D-Var

목적함수:

```text
J(x0) = 0.5 ||x0 - xb||^2_B + 0.5 sum_t ||H_t(M_0,t(x0)) - y_t||^2_R
```

여기서 `M`은 regional AIFS 예측모델, `H`는 위성 관측 연산자이다. PyTorch
autograd가 `H(M(x0))` 전체의 기울기를 계산한다.

## 6. 6단계: 연구 확장

- 실제 ERA5/LDAPS/KIM 분석장으로 학습자료 교체.
- AMSU-A/MHS/IASI BUFR 또는 NetCDF 전처리.
- bias correction, thinning, QC, cloud screening 추가.
- background-error covariance를 단순 대각에서 diffusion/correlation operator로 확장.
- Anemoi inference로 forecast cycle 자동화.


# Regional AIFS and Autograd 4D-Var Project Assessment

작성일: 2026-08-04

## 요약

이 프로젝트는 Claude의 도움으로 작성된 지역규모 AIFS형 GNN 예측모형과
PyTorch 자동미분 기반 4D-Var 자료동화 원형을 포함한다. 현재 코드는 목표에
맞는 방향으로 진행되고 있으며, 단순 toy prototype을 넘어 실제 동아시아 ERA5
또는 Zarr 분석장, 제한영역 경계조건, 위성 radiance proxy, 그리고 autograd
4D-Var 검증까지 포함한다.

다만 현재 수준은 운영형 자료동화 시스템이 아니라 연구 원형이다. 예측모형은
AIFS/GraphCast 철학을 따른 축소형 multi-mesh GNN에 가깝고, 실제 위성동화는
아직 synthetic observing-system experiment(OSE) 단계이다. 다음 단계에서는
예측모형 검증 workflow를 고정하고, 학습 목적함수와 background-error 모델을
강화한 뒤, 실제 L1B radiance와 RTTOV 14 연결을 순차적으로 진행해야 한다.

## 현재 구현 상태

### 1. 지역 AIFS형 예측모형

핵심 구현은 `src/kim_da/real_world/model.py`의 `RealRegionalAIFS`이다. 이
모델은 다음 요소를 포함한다.

- 과거 두 시각의 분석장을 입력하는 history encoder
- 위도/경도, land-sea mask, 지형고도 proxy 등 static feature
- 다음 시각 lateral boundary forcing
- grid-to-mesh encoder와 mesh-to-grid decoder
- 8방향 edge-conditioned message passing
- fine/coarse mesh 사이의 multi-mesh 정보 교환
- normalized state increment prediction
- 제한영역 경계대 boundary blending

따라서 "지역규모 AIFS 타입 GNN 예측모형"이라는 연구 목적에는 부합한다. 다만
엄밀한 의미의 Anemoi/AIFS graph system은 아직 아니다. 현재 mesh connectivity는
외부 graph object가 아니라 정규격자 8-neighbour message passing과 pooling 기반
multi-mesh 구조로 구현되어 있다.

### 2. 실제자료 로더와 상태벡터

`src/kim_da/real_world/dataset.py`의 `AnalysisDataset`은 실제 동아시아 자료
실험에 필요한 기본 안정성을 갖추고 있다.

- NetCDF/Zarr 입력 지원
- 다중 연도 dataset concat
- 시간 정렬과 중복 timestamp 제거
- native time step 검증
- 연도 경계 또는 자료 gap을 건너뛰는 training window 제외
- 위도 내림차순 자료의 자동 정렬
- domain interpolation
- SST land mask와 static field 생성
- normalization 통계 산정 및 저장

상태벡터는 `z, t, q, u, v`의 13개 pressure level과 `t2m, d2m, u10, v10,
msl, sp, tcwv, sst` surface variable을 포함한다. 기본 설정에서는 총 73개
prognostic channel을 사용한다.

### 3. 자동미분 4D-Var

핵심 구현은 `src/kim_da/real_world/assimilation.py`이다. 목적함수는 normalized
initial-state increment를 control variable로 두고, frozen forecast model과
differentiable radiance operator를 통과시켜 관측 비용을 계산한다.

현재 구현의 장점은 다음과 같다.

- 모델 파라미터를 assimilation 중 freeze
- 초기장 control increment만 gradient를 받음
- observation cost를 batch 수가 아니라 scalar observation 수로 가중
- initial-time-only observation과 empty observation window 지원
- SST land point를 control vector에서 제외
- LBFGS 기반 outer iteration과 cost history 기록
- lateral boundary forcing을 optimized initial state와 분리

테스트도 단순 smoke test 이상이다. `tests/test_real_fourdvar.py`는 autograd
gradient를 centered finite difference와 비교하고, cost reduction 및 model
gradient flag 복원을 검증한다.

### 4. 위성 관측 연산자와 RTTOV 전환

현재 실제 4D-Var 실험은 `PressureLevelRadianceOperator`를 사용한다. 이 연산자는
pressure-level temperature 또는 humidity profile에 Gaussian vertical weighting
function을 적용하는 differentiable proxy이다.

별도로 `src/kim_da/satellite/`에는 실제 L1B/RTTOV 전환을 위한 구조가 있다.

- provider-independent radiance observation schema
- L1B NetCDF reader
- domain/time/zenith/value/provider flag QC
- thinning
- RTTOV 14 backend contract
- RTTOV K-matrix Jacobian을 PyTorch backward에 연결하는 autograd function
- mock RTTOV backend 기반 gradient test

방향은 적절하지만, 실제 RTTOV 설치와 coefficient file, emissivity/atlas,
cloud screening, scan-position bias correction, O-B monitoring은 아직 남은
작업이다.

## 검증 결과

전체 테스트는 통과했다.

```bash
PYTHONPATH=src python3 -m pytest tests -q
```

결과:

```text
15 passed
```

추가로 `train_strict_split.py`의 AST 문법 검사를 통과했고, `--help` 실행도
정상적으로 동작했다. `py_compile`은 macOS Python이 sandbox 밖의
`/Users/lees/Library/Caches/...` 경로에 `.pyc`를 쓰려다 실패했으므로 코드
오류가 아니라 실행환경 권한 문제로 판단된다.

## 주요 리스크와 보완 필요점

### 1. Forecast baseline 검증이 아직 충분히 고정되지 않음

기존 `train_real.py`는 one-step masked MSE 중심의 최소 학습 루프이다. validation
split, checkpoint 재시작, rollout metric, 변수별 물리 단위 metric이 부족했다.
`train_strict_split.py`가 이를 보완하는 실험 스크립트로 존재하지만, 기본 workflow로
더 강화할 필요가 있다.

### 2. 장기 rollout 성능과 수분장 일반화가 핵심 병목

기존 strict split report에서는 forecast error가 lead time에 따라 증가하고,
특히 `q700`, `tcwv` 같은 수분장에서 error growth가 두드러진다. 이는 향후
동화 성능에도 직접 영향을 준다. 관측을 넣어도 model dynamics가 불안정하면
analysis increment의 forecast impact를 해석하기 어렵다.

### 3. Background-error covariance가 너무 단순함

현재 `Jb`는 diagonal `background_std` 기반이다. 공간상관, 변수 간 상관,
balance constraint, vertical correlation이 없다. 연구용 4D-Var로 발전시키려면
control variable transform, 예를 들어 `x = xb + L v` 형태의 diffusion/correlation
operator가 필요하다.

### 4. 실제 위성동화는 아직 OSE 단계

`assimilate_real.py`는 ERA5 truth에서 synthetic radiance를 생성하고, 관측 위치도
uniform random 또는 analytic orbit pattern을 사용한다. 실제 L1B radiance를 읽어
QC, bias correction, RTTOV forward/K-matrix를 거쳐 4D-Var cost에 넣는 end-to-end
script는 아직 완성되지 않았다.

### 5. AIFS/Anemoi 전환 경계가 아직 불명확함

현재 모델은 PyTorch standalone 구현으로 실험하기 좋지만, Anemoi graph/data/training
stack으로 전환하려면 graph 생성, static feature, boundary forcing, processor
구성을 더 명확한 interface로 분리해야 한다.

## 1차 보완 조치

1차적으로 forecast 검증 workflow를 강화했다. 수정 파일은
`src/kim_da/experiments/train_strict_split.py`이다.

추가된 기능:

- `--resume` 옵션 추가
- epoch마다 `last_checkpoint.pt` 저장
- `best_checkpoint.pt`에도 optimizer, history, best loss, bad epoch metadata 저장
- validation/test rollout MSE 추가
- 기본 rollout lead step: `1, 6, 12, 24`
- `metrics.csv`와 `summary.json`에 rollout metric 기록
- rollout 평가 전 contiguous time window 검사

이 변경의 목적은 4D-Var 실험 전에 forecast baseline을 더 재현 가능하게 고정하는
것이다. one-step validation loss는 checkpoint 선택 기준으로 유지하고, rollout
metric은 forecast error growth 해석용으로 함께 저장한다.

예시 실행:

```bash
PYTHONPATH=src python3 -m kim_da.experiments.train_strict_split \
  --train-data east_asia_1h_2023.zarr east_asia_1h_2024.zarr \
  --eval-data east_asia_1h_2025.zarr \
  --epochs 10 \
  --rollout-steps 1 6 12 24 \
  --rollout-samples 64
```

재시작 예시:

```bash
PYTHONPATH=src python3 -m kim_da.experiments.train_strict_split \
  --train-data east_asia_1h_2023.zarr east_asia_1h_2024.zarr \
  --eval-data east_asia_1h_2025.zarr \
  --epochs 20 \
  --resume strict_split_run/last_checkpoint.pt
```

## 권장 진행 순서

### 1단계: 예측모형 baseline 고정

- `train_strict_split.py`를 기준 workflow로 사용
- 2023-2024 train, 2025 validation/test chronological split 유지
- 전체 training window 사용 실험 수행
- `hidden`, `processor_blocks`, `mesh_stride`, `mesh_levels` sensitivity 비교
- one-step loss와 6h/12h/24h rollout MSE를 모두 저장
- persistence 또는 단순 CNN baseline과 비교

### 2단계: 학습 목적함수 개선

- 변수별 loss weight 추가
- 상층/지상/수분장 group metric 저장
- boundary zone과 interior metric 분리
- short rollout consistency loss 추가
- 수분장 `q`, `tcwv`에 대한 별도 가중 실험

### 3단계: 4D-Var B 행렬 강화

- channel별 `background_std`를 통계 기반으로 분리
- Gaussian diffusion 또는 recursive filter 기반 공간상관 도입
- vertical correlation과 변수별 control scaling 추가
- analysis increment의 smoothness, balance, boundary behavior 점검

### 4단계: OSE 동화 실험 체계화

- random observation, orbit observation, dense observation을 같은 평가 harness에서 비교
- background RMSE, analysis RMSE, forecast impact를 lead별로 저장
- 관측 수, 관측오차, assimilation window length, instrument 조합 sensitivity 실험
- analysis-only 개선이 아니라 analysis에서 시작한 forecast가 좋아지는지 확인

### 5단계: 실제 L1B/RTTOV 연결

- `RadianceObservationSet`을 4D-Var observation batch로 변환하는 adapter 작성
- AMSU-A clear-sky temperature sounding channel부터 시작
- O-B histogram, scan-position bias, zenith-angle dependency 모니터링
- gross check, thinning, blacklist, bias correction 추가
- RTTOV 14 forward/K-matrix wrapper 연결
- MHS, IASI, GEO water vapor channel은 clear-sky microwave path가 안정된 뒤 확장

### 6단계: Anemoi 전환 준비

- graph construction을 model 내부에서 분리
- processor가 explicit graph metadata를 받을 수 있게 interface 정리
- dataset/stat/checkpoint metadata를 Anemoi recipe와 매핑
- PyTorch standalone 원형은 유지하되, graph/data/training boundary를 분리

## 결론

프로젝트는 "AIFS 타입 GNN 기반 지역규모 예측모형과 자동미분 4D-Var로 가기 위한
코드"라는 목적에 부합한다. 특히 실제자료 로더, 제한영역 경계조건, differentiable
rollout, autograd 4D-Var, RTTOV 연결 contract가 이미 준비되어 있어 연구 원형으로서
의미 있는 수준에 도달했다.

다음 병목은 모델 구조 자체보다 검증 체계와 자료동화 현실성이다. 먼저 strict
chronological split 기반 forecast baseline을 안정화하고, 이어서 background-error
covariance와 OSE 평가체계를 강화한 뒤, 실제 L1B/RTTOV 동화로 넘어가는 순서가
가장 안전하다.

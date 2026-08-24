# Explicit-graph GNN 기반 4D-Var 개발 현황 및 실행 보고서

작성일: 2026-08-18
프로젝트: `kim-da-regional-aifs`
기준 체크포인트: `strict_split_explicit/best_checkpoint.pt`

## 1. 요약

현재 새 `explicit_graph_gnn` 예측모델을 관측창 안에서 직접 미분하는 autograd
4D-Var를 구현했고, 기존 대각 배경오차와 GNN 예보오차 기반 배경오차를 선택적으로
실행할 수 있다.

주요 결론은 다음과 같다.

1. T+1h 관측항의 기울기가 explicit graph mapper, message-passing processor와
   rollout을 거쳐 분석 초기장까지 정상적으로 전달된다.
2. 기존 대각 배경오차도 이전 실행과 동일한 결과를 재현한다.
3. 6시간 GNN 예보오차로 구성한 배경오차 변환은 sparse 관측의 분석증분을 수평 및
   채널 방향으로 전파해 대각 방식보다 분석·후속예보 RMSE를 더 크게 개선했다.
4. 2025-07-17 사례에서 예보오차 기반 배경오차는 온도 RMSE를 분석시각 2.44%,
   T+6h 2.59% 개선했다. 2026-05-18 독립 사례에서도 분석시각 2.28%, T+6h 1.96%
   개선해 효과 방향이 유지됐다.
5. 현재 관측은 실제 위성 L1B가 아니라 ERA5에서 생성한 합성 AMSU-A proxy이므로,
   결과는 실제 관측 동화 성능 입증이 아니라 수치적 proof of concept이다.

## 2. 기준 GNN 예측모델

| 항목 | 값 |
|---|---|
| architecture | `explicit_graph_gnn` |
| hidden channels | 96 |
| processor blocks | 8 |
| mesh stride / levels | 4 / 2 |
| 모델 파라미터 | 585,769 |
| optimizer steps | 52,626 |
| 훈련 표본 | 17,542 |
| validation 표본 | 256 |
| test 표본 | 512 |
| best epoch | 3 |
| best validation loss | 0.00379348 |
| test loss | 0.00419871 |

독립 test rollout MSE는 T+1h `0.004778`, T+6h `0.072812`, T+12h
`0.200964`, T+24h `0.514936`이다. 모델은 24시간까지 유한한 rollout을 생성하지만
lead time에 따라 오차가 증가하므로, 자료동화 효과는 분석시각뿐 아니라 후속예보에서
반드시 평가해야 한다.

## 3. 구현된 4D-Var

현재 비용함수는 다음과 같다.

\[
J(v) = \frac{1}{2}v^T v
+ \frac{1}{2}\sum_k
[H_k(M_{0\rightarrow k}(x_b+Lv))-y_k]^T
R_k^{-1}
[H_k(M_{0\rightarrow k}(x_b+Lv))-y_k].
\]

- `x_b`: 분석시각 6시간 전에서 시작한 GNN 예보 배경장
- `v`: 비조건화 제어변수
- `L`: 배경오차 공분산 제곱근
- `M`: frozen explicit-graph GNN rollout
- `H`: 미분 가능한 pressure-level radiance proxy
- `y`: 분석시각과 미래시각의 합성 관측
- `R`: 채널별 관측오차 분산

분석시각과 T+1h 관측을 함께 사용한다. T+1h 관측항은 GNN 예측을 통과하므로 현재
시험은 초기시각 관측만 사용하는 3D-Var가 아니라 1시간 관측창의 4D-Var이다.

### 3.1 공정한 배경장과 경계자료

- 배경장은 `truth + random noise`가 아니라 실제 GNN 6시간 예보로 생성한다.
- 미래 ERA5 정답장을 lateral boundary로 사용하지 않는다.
- GNN 자유 배경예보에서 분리한 고정 경계 sequence를 배경예보와 분석예보에 동일하게
  적용한다.
- 분석시각 이전 history는 GNN rollout으로 일관되게 구성한다.

### 3.2 최적화

- 모델 가중치는 고정하고 초기 상태만 최적화한다.
- 최적화기는 strong-Wolfe line search를 사용하는 LBFGS이다.
- 현재 비교시험은 outer iteration 5회, learning rate 0.25를 사용했다.
- `Jb`와 `Jo`는 동일한 Bayesian sum reduction을 사용한다.
- 기존 mean reduction은 이전 코드 호환을 위해 유지한다.

## 4. 선택 가능한 배경오차

### 4.1 기존 대각 방식

`diagonal`은 기존 코드와 동일하게 분석증분을 직접 최적화한다.

\[
J_b = \frac{1}{2}\sum_i
\left(\frac{x_i-x_{b,i}}{\sigma_{b,i}}\right)^2.
\]

현재 비교 설정은 정규화 공간에서 모든 제어 채널에 `diagonal_std=0.35`를 사용한다.
수평 또는 채널 간 상관이 없어 관측 영향이 관측점 주변에 제한된다.

### 4.2 예보오차 기반 방식

`forecast_error`는 다음 변환을 사용한다.

\[
\delta x = Lv, \qquad L = D C^{1/2} S_h.
\]

- `D`: 6시간 forecast-minus-analysis의 채널별 표준편차
- `C`: shrinkage를 적용한 경험적 채널 상관행렬
- `S_h`: lag-1 예보오차 상관에서 구한 채널별 수평 Gaussian filter

온도만 제어할 때는 전체 73채널 행렬이 아니라 선택된 13개 온도 채널의 상관
부분행렬만 인수분해한다. 이로써 비제어 채널 및 채널 순서가 온도 증분 분산에 영향을
주는 것을 방지한다.

현재 통계는 2025-07-17 이후 자료가 시험에 유입되지 않도록 2025-01-01부터
2025-06-30까지의 6시간 GNN 예보오차 8개 표본으로 산출했다.

| 통계 | 최소 | 중앙값 | 최대 |
|---|---:|---:|---:|
| 정규화 예보오차 표준편차 | 0.001 | 0.206 | 0.548 |
| 수평 Gaussian sigma, grid | 1.740 | 3.518 | 3.518 |

8개 표본은 기능 검증용이다. 연구 결론 또는 운영 적용에는 계절별 50~100개 이상의
독립 예보오차 표본이 필요하다.

## 5. 시험 구성

| 항목 | 설정 |
|---|---|
| 영역 | 동아시아 0.25°, 181×321 |
| 분석 사례 | 2025-07-17 12 UTC, 2026-05-18 12 UTC |
| 배경장 | 분석시각 6시간 전에서 시작한 GNN 자유예보 |
| 관측시각 | T+0h, T+1h |
| 관측 | 시각당 100 footprint × AMSU-A proxy 10 channels |
| 전체 관측 수 | 2,000 scalar observations |
| 제어 채널 | 온도 13개 기압면 |
| 관측오차 | 주 비교는 무잡음, 별도로 설정오차 1배 시험 수행 |
| 최적화 | LBFGS 5회, learning rate 0.25 |
| 예보평가 | 분석시각부터 T+6h |
| 실행 장치 | CPU |

## 6. 결과

### 6.1 2025-07-17 대각/예보오차 비교

| 지표 | diagonal | forecast_error |
|---|---:|---:|
| 초기 비용 | 2002.96 | 2002.96 |
| 최종 비용 | 337.18 | 327.71 |
| 비용 감소율 | 83.17% | 83.64% |
| 초기 정규화 관측잔차 RMS | 1.415 | 1.415 |
| 최종 정규화 관측잔차 RMS | 0.565 | 0.544 |
| 분석시각 온도 RMSE 개선 | 0.043% | 2.436% |
| T+6h 온도 RMSE 개선 | 0.049% | 2.588% |
| 분석시각 전체 상태 RMSE 개선 | 0.002% | 0.087% |
| T+6h 전체 상태 RMSE 개선 | 0.003% | 0.133% |

예보오차 방식의 온도 RMSE는 분석시각 `0.130304 → 0.127130`, T+6h
`0.202136 → 0.196906`으로 감소했다. 대각 방식보다 분석증분이 넓고 균형 있게
퍼져 sparse 관측이 전 영역 온도 RMSE에 미치는 영향이 커졌다.

비용 감소만 보면 두 방식의 차이가 작지만 예보 RMSE 차이는 크다. 이는 더 낮은
목적함수만으로 배경오차 모델의 우수성을 판단할 수 없으며, 분석 및 후속예보 영향을
함께 확인해야 함을 보여준다.

### 6.2 2026-05-18 독립기간 시험

| 지표 | forecast_error |
|---|---:|
| 초기 비용 | 2716.31 |
| 최종 비용 | 502.39 |
| 비용 감소율 | 81.50% |
| 관측잔차 RMS | 1.648 → 0.683 |
| 분석시각 온도 RMSE | 0.140989 → 0.137772, 2.282% 개선 |
| T+6h 온도 RMSE | 0.198736 → 0.194846, 1.958% 개선 |
| 분석시각 전체 상태 RMSE 개선 | 0.110% |
| T+6h 전체 상태 RMSE 개선 | 0.170% |

2025년 상반기에서 산출한 배경오차 통계를 2026년 사례에 적용해도 분석과 T+6h의
개선 부호가 유지됐다. 이는 제한적이나마 시기 외 강건성에 대한 긍정적 신호다.

### 6.3 관측오차 민감도

2025-07-17 대각 방식에 채널 설정오차의 1배를 합성관측에 추가한 시험에서는 비용이
`3101.07 → 1203.91`, 관측잔차 RMS가 `1.761 → 1.087`로 감소했다. 온도 RMSE도
분석시각 약 0.043%, T+6h 약 0.050% 개선돼 개선 방향은 유지됐다.

예보오차 방식의 관측오차 민감도와 operator mismatch 시험은 추가로 수행해야 한다.

## 7. 실행 방법

모든 명령은 저장소 루트 `/Users/lees/nwp/rdps`에서 실행한다.

### 7.1 환경 준비

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,real-data]"
```

현재 실행기에 필요한 패키지는 Python 3.9+, PyTorch, NumPy, Xarray, Zarr 및
PyYAML이다. 설치 상태는 다음 명령으로 확인한다.

```bash
PYTHONPATH=src python3 -c "import torch, numpy, xarray, zarr, yaml"
```

필수 입력파일:

```text
strict_split_explicit/best_checkpoint.pt
east_asia_1h_2025.zarr
east_asia_1h_2026_05.zarr
```

### 7.2 예보오차 통계 산출

```bash
PYTHONPATH=src python3 -m kim_da.experiments.estimate_background_error \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --forecast-lead 6 \
  --samples 8 \
  --start-time 2025-01-01T07:00:00 \
  --end-time 2025-06-30T23:00:00 \
  --spatial-stride 4 \
  --interior-margin-grid 8 \
  --correlation-shrinkage 0.1 \
  --device cpu \
  --output forecasts/background_error/forecast_error_stats_6h.npz
```

연구용 통계 산출 시에는 `--samples`를 최소 50~100으로 늘리고 계절별 결과를 비교한다.
자료에 시간 간격이 있으면 연속된 history와 forecast window만 자동으로 사용한다.

### 7.3 네임리스트 설정

`configs/east_asia_real.yaml`에서 다음을 선택한다.

```yaml
assimilation:
  background_error:
    type: diagonal
    diagonal_std: 0.35
    forecast_error_stats: forecasts/background_error/forecast_error_stats_6h.npz
    standard_deviation_scale: 1.0
    horizontal_sigma_grid: null
```

- `type: diagonal`: 기존 대각 방식
- `type: forecast_error`: 예보오차 변환 사용
- `horizontal_sigma_grid: null`: NPZ에 저장된 채널별 값을 사용
- 숫자를 지정하면 모든 채널의 수평 sigma를 해당 값으로 덮어쓴다.

설정 우선순위는 `CLI > YAML > 내장 기본값`이다. 네임리스트를 지정하지 않으면 기존
호환성을 위해 `diagonal`, `diagonal_std=0.35`가 적용된다.

### 7.4 2025 대각 배경오차 실행

```bash
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --namelist configs/east_asia_real.yaml \
  --background-error diagonal \
  --analysis-time 2025-07-17T12:00:00 \
  --background-lead 6 --window-steps 1 --forecast-steps 6 \
  --outer-steps 5 --lr 0.25 --obs-points 100 \
  --instrument amsua --control-variables t \
  --observation-noise-scale 0 --device cpu \
  --output forecasts/graph_4dvar_ose/ose_20250717T1200_diagonal_b.json
```

### 7.5 2025 예보오차 배경오차 실행

```bash
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --namelist configs/east_asia_real.yaml \
  --background-error forecast_error \
  --analysis-time 2025-07-17T12:00:00 \
  --background-lead 6 --window-steps 1 --forecast-steps 6 \
  --outer-steps 5 --lr 0.25 --obs-points 100 \
  --instrument amsua --control-variables t \
  --observation-noise-scale 0 --device cpu \
  --output forecasts/graph_4dvar_ose/ose_20250717T1200_forecast_error_b.json
```

### 7.6 2026 독립 사례 실행

```bash
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --data east_asia_1h_2026_05.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --namelist configs/east_asia_real.yaml \
  --background-error forecast_error \
  --analysis-time 2026-05-18T12:00:00 \
  --background-lead 6 --window-steps 1 --forecast-steps 6 \
  --outer-steps 5 --lr 0.25 --obs-points 100 \
  --instrument amsua --control-variables t \
  --observation-noise-scale 0 --device cpu \
  --output forecasts/graph_4dvar_ose/ose_20260518T1200_forecast_error_b.json
```

MPS가 사용 가능한 macOS에서는 `--device mps`, 자동 선택은 `--device auto`를 사용할 수
있다.

### 7.7 테스트

```bash
PYTHONPATH=src python3 -m pytest -q
```

현재 전체 결과는 `31 passed`이다. 경고 14개는 Matplotlib가 사용하는 구버전
Pyparsing API의 deprecation warning이며 시험 실패나 4D-Var 수치오류는 아니다.

### 7.8 결과 확인

```bash
python3 -m json.tool \
  forecasts/graph_4dvar_ose/ose_20250717T1200_forecast_error_b.json
```

JSON에서 우선 확인할 항목:

- `background_error`: 선택 방식, 통계파일, 표준편차 및 수평상관 정보
- `cost_history`: LBFGS 반복별 총비용
- `initial_cost_components`, `final_cost_components`: `Jb`, `Jo` 분리값
- `normalized_innovation_rms`: background와 analysis의 정규화 관측잔차
- `analysis_increment_normalized`: 분석증분 RMS와 최대 절댓값
- `metrics`: 분석시각부터 T+6h까지 전체 상태 및 제어변수 RMSE 영향

`impact_percent`와 `control_variable_impact_percent`는 양수가 개선, 음수가 악화이다.

## 8. 파일 구성

| 파일 | 역할 |
|---|---|
| `src/kim_da/real_world/background_error.py` | 대각·예보오차 변환 및 통계 추정 |
| `src/kim_da/real_world/assimilation.py` | 4D-Var 비용, rollout, LBFGS 최적화 |
| `src/kim_da/experiments/estimate_background_error.py` | 예보오차 NPZ 생성 |
| `src/kim_da/experiments/assimilate_graph_ose.py` | GNN OSE와 CLI/YAML 선택 |
| `configs/east_asia_real.yaml` | 배경오차 네임리스트 |
| `tests/test_background_error.py` | 변환·상관·gradient·YAML 시험 |
| `tests/test_real_fourdvar.py` | 비용·finite difference·GNN 4D-Var 시험 |

현재 주요 산출물:

```text
forecasts/background_error/forecast_error_stats_6h.npz
forecasts/graph_4dvar_ose/ose_20250717T1200_diagonal_b.json
forecasts/graph_4dvar_ose/ose_20250717T1200_forecast_error_b.json
forecasts/graph_4dvar_ose/ose_20260518T1200_forecast_error_b.json
```

대용량 통계·텐서·forecast 결과는 저장소 지침에 따라 Git에 커밋하지 않는다.

## 9. 현재 한계

1. 실제 위성 L1B가 아니라 ERA5에서 동일 proxy operator로 생성한 합성관측이다.
2. 실제 RTTOV forward/K, 구름·강수 제거, emissivity, scan/airmass bias correction이
   연결되지 않았다.
3. 관측창은 1시간, 사례는 2개, 예보영향은 T+6h까지만 평가했다.
4. 배경오차 통계가 8개 표본뿐이며 정상·등방 수평 Gaussian 근사를 사용한다.
5. 실제 관측과 operator error를 포함한 correlated `R`을 사용하지 않는다.
6. 온도 채널만 제어했으며 수분·바람·지상변수의 다변수 균형은 검증하지 않았다.
7. 경계자료는 정답 누출은 없지만 실제 전지구 예보 LBC가 아니라 지역 GNN 자유예보에서
   고정한 값이다.

## 10. 권장 후속 작업

1. 계절별 50~100개 이상의 6시간 및 12시간 예보오차로 `L`을 재추정한다.
2. 여러 seed와 최소 수십 사례에서 diagonal/forecast_error paired impact와 bootstrap
   confidence interval을 계산한다.
3. 관측창을 3~6시간, 예보평가를 T+24h로 확장한다.
4. 동화에 사용하지 않은 관측으로 O-A를 검증한다.
5. 온도-바람-기압의 균형 및 수분 양의 제약을 추가한다.
6. clear-sky AMSU-A L1B, RTTOV K matrix, QC와 bias correction을 순차적으로 연결한다.

## 11. 최종 판단

새 GNN을 기반으로 한 4D-Var 계산 경로와 예보오차 기반 배경오차 변환은 정상적으로
작동한다. 특히 예보오차 기반 `L`이 대각 방식보다 분석 및 T+6h 온도 RMSE를 크게
개선했고, 2026 독립 사례에서도 양의 효과가 유지됐다.

따라서 다음 단계로 진행할 기술적 근거는 확보됐다. 다만 현재 결과를 실제 위성관측의
예보개선 효과로 해석해서는 안 된다. 충분한 배경오차 표본, 더 긴 관측창과 예보시간,
독립 관측검증을 통과한 뒤 실제 RTTOV 기반 AMSU-A 동화로 확장하는 것이 타당하다.

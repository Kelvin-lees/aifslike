# 예보오차 기반 배경오차 변환 구현

작성일: 2026-08-18

## 구현 결과

4D-Var의 배경오차를 다음 두 방식 중 선택할 수 있도록 구현했다.

1. `diagonal`: 기존 코드와 동일하게 분석증분을 직접 최적화하고 채널별 대각
   표준편차로 `Jb`를 계산한다.
2. `forecast_error`: GNN의 forecast-minus-analysis 표본으로 만든 경험적 공분산
   제곱근을 사용해 비조건화 제어변수 `v`를 분석증분으로 변환한다.

새 방식은 다음 식을 사용한다.

\[
\delta x = L v, \qquad
J_b = \frac{1}{2}v^T v,
\]

\[
L = D C^{1/2} S_h.
\]

- `D`: 6시간 GNN 예보오차의 채널별 표준편차
- `C`: 예보오차에서 추정하고 shrinkage를 적용한 채널 상관행렬
- `S_h`: lag-1 공간상관으로 추정한 채널별 수평 Gaussian 필터

온도처럼 일부 채널만 제어할 때는 선택된 채널의 상관 부분행렬만 인수분해한다.
따라서 전체 73채널 Cholesky 순서에 따라 온도 증분 분산이 달라지지 않는다.

## 네임리스트 선택

[`configs/east_asia_real.yaml`](../configs/east_asia_real.yaml)의 설정은 다음과 같다.

```yaml
assimilation:
  background_error:
    type: diagonal
    diagonal_std: 0.35
    forecast_error_stats: forecasts/background_error/forecast_error_stats_6h.npz
    standard_deviation_scale: 1.0
    horizontal_sigma_grid: null
```

- 기존 대각 방식: `type: diagonal`
- 예보오차 방식: `type: forecast_error`
- `horizontal_sigma_grid: null`: NPZ의 채널별 추정값 사용
- 숫자를 지정하면 모든 채널의 수평 sigma를 해당 격자 수로 덮어쓴다.

네임리스트를 바꾸지 않고 CLI에서 일시적으로 덮어쓸 수도 있다.

```bash
# 기존 대각 B
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --namelist configs/east_asia_real.yaml \
  --background-error diagonal \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --analysis-time 2025-07-17T12:00:00

# 예보오차 B
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --namelist configs/east_asia_real.yaml \
  --background-error forecast_error \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --analysis-time 2025-07-17T12:00:00
```

명령행 우선순위는 `CLI > YAML > 내장 기본값`이다. 네임리스트를 주지 않은 경우 기존
호환성을 위해 `diagonal`, 표준편차 `0.35`가 적용된다.

## 예보오차 통계 산출

분석 사례 이후 자료가 배경오차 통계에 들어가는 것을 방지하기 위해 기간을 제한할 수
있다. 현재 기본 NPZ는 2025-07-17 사례보다 앞선 2025년 1~6월의 8개 표본으로
생성했다.

```bash
PYTHONPATH=src python3 -m kim_da.experiments.estimate_background_error \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --forecast-lead 6 --samples 8 \
  --start-time 2025-01-01T07:00:00 \
  --end-time 2025-06-30T23:00:00 \
  --spatial-stride 4 --interior-margin-grid 8 \
  --correlation-shrinkage 0.1 \
  --output forecasts/background_error/forecast_error_stats_6h.npz
```

저장되는 주요 값은 다음과 같다.

- `standard_deviation[channels]`
- `channel_correlation[channels, channels]`
- `horizontal_sigma_grid[channels]`
- `lag_one_correlation[channels]`
- 사용 checkpoint, 기간, 사례시각 및 채널명을 포함한 `metadata_json`

현재 8개 표본의 정규화 예보오차 표준편차는 최소 0.001, 중앙값 0.206, 최대
0.548이고, 수평 Gaussian sigma 중앙값은 약 3.52개 격자이다.

## 대각 B와의 시험 비교

공통 설정은 6시간 GNN 배경예보, T+0/T+1 합성 AMSU-A 관측 2,000개, 온도 13개
채널 제어, LBFGS 5회 및 T+6 예보평가이다.

| 사례와 B | 최종 비용 | 관측잔차 RMS | 분석 온도 RMSE 개선 | T+6 온도 RMSE 개선 | T+6 전체 RMSE 개선 |
|---|---:|---:|---:|---:|---:|
| 2025-07-17, diagonal | 337.18 | 0.565 | 0.04% | 0.05% | 0.003% |
| 2025-07-17, forecast_error | 327.71 | 0.544 | 2.44% | 2.59% | 0.13% |
| 2026-05-18, forecast_error | 502.39 | 0.683 | 2.28% | 1.96% | 0.17% |

예보오차 변환은 sparse 관측의 증분을 경험적 수평·채널 상관에 따라 전파해 대각
방식보다 전 영역 온도 RMSE 개선을 크게 만들었다. 2026 독립기간에서도 개선 방향이
유지됐다.

## 해석상 제한

- 8개 표본은 실행 검증용이며 안정적인 운영 공분산으로는 부족하다.
- 같은 proxy operator로 관측을 생성하고 동화한 perfect-operator OSE이다.
- 수평 상관은 정상·등방 Gaussian 근사이며 지역과 계절에 따른 변화를 표현하지 않는다.
- 통계에 2025년 상반기를 사용했으므로 2026에는 독립적이지만, 2025 전체에 대한 완전한
  독립 통계는 아니다.
- 실제 적용 전 계절별 50~100개 이상의 6~12시간 forecast error, 독립 관측 검증,
  물리적 균형과 T+24 예보영향을 확인해야 한다.

## 관련 파일

- `src/kim_da/real_world/background_error.py`: 변환과 통계 추정 함수
- `src/kim_da/real_world/assimilation.py`: 선택적 `L` 적용과 상세 최적화 결과
- `src/kim_da/experiments/estimate_background_error.py`: NPZ 산출 실행기
- `src/kim_da/experiments/assimilate_graph_ose.py`: YAML/CLI 선택과 OSE
- `tests/test_background_error.py`: 변환, 상관, 기울기 및 YAML 시험
- `forecasts/background_error/forecast_error_stats_6h.npz`: 현재 소표본 통계

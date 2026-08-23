# 기존 5k 모델과 새 explicit-graph 모델 비교

## 한 문장 요약

2023년 7월 15일 예측에 사용한 모델은 2023년 자료로 5,000 step 학습한
격자 기반 dilated CNN 프로토타입이고, 새 모델은 2023~2024년 전체 자료를 세 번
순회하며 52,626 step 학습하고 2025년 독립 검증으로 선택한 explicit graph GNN이다.
새 모델은 더 작고 훨씬 엄격하게 검증됐지만, 모든 변수와 모든 기상 사례에서 기존
모델보다 우수하지는 않다.

## 모델과 학습 설정

| 구분 | 기존 모델 | 새 모델 |
|---|---|---|
| 체크포인트 | `real_aifs_5k.pt` | `strict_split_explicit/best_checkpoint.pt` |
| 구조 | 10-block dilated residual CNN | explicit grid↔mesh graph GNN |
| 공간 처리 | 181×321 격자에서 dilation 1·2·4·8 convolution | 명시적 edge/edge attribute, stride-4 mesh, 2개 mesh level |
| hidden width | 96 | 96 |
| processor block | 10 | 8 |
| 정적 입력 | 위·경도와 정규화 좌표 6채널 | 기존 좌표 + land–sea mask + orography, 총 8채널 |
| 파라미터 | 973,033 | 585,769 (기존 대비 39.8% 감소) |
| 학습자료 | 2023 ERA5 1시간 자료 | 2023~2024 ERA5 1시간 자료 |
| 학습량 | 무작위 5,000 step | 17,542 sample × 3 epoch = 52,626 step |
| 검증/선택 | 독립 검증 없이 마지막 step 저장 | 2025년 validation, epoch 3 best 선택, 2025년 후반 test |
| 최종 validation loss | 기록 없음 | 0.003793 |
| 최종 test loss | 기록 없음 | 0.004199 |
| 자유예측 경계 | persistence | persistence를 명시적으로 구분 |

새 checkpoint가 7.36 MiB로 기존 3.74 MiB보다 큰 것은 새 모델의 파라미터가 많아서가
아니다. 새 best checkpoint에는 optimizer, RNG, 학습 진행상태와 history가 함께 들어
있기 때문이다.

기존 학습 loss는 전체 격자의 일반 MSE이고 새 학습 loss는 mask를 적용한 MSE이므로,
`0.001229`와 `0.003793` 같은 loss 숫자를 직접 비교해서 어느 모델이 우수하다고 판단하면
안 된다.

## 왜 기존 2023 결과와 새 2026 결과를 직접 비교하면 안 되는가

- 2023-07-15는 두 모델 모두의 학습기간 안에 있다. 특히 기존 모델에는 in-sample 사례다.
- 2026-05-18은 두 모델 모두 학습기간 밖의 완전한 외삽 사례다.
- 날짜가 다르면 계절, 종관장, 수분량과 예측 난이도가 동시에 달라진다.
- 따라서 기존 2023 그림과 새 2026 그림의 RMSE 차이는 `모델 차이 + 사례 차이`가 섞인 값이다.

2023 기존 모델을 당시 코드로 복원해 다시 계산한 T+24h 동아시아 RMSE는 z500
72.62 gpm, t850 2.91 °C, q700 2.15 g/kg, msl 8.81 hPa, t2m 4.33 °C,
tcwv 7.58 kg/m²로 기존 작업 기록과 일치한다. 이는 비교용 구 모델 복원이 올바름을
확인하는 회귀 검증이다.

## 동일 날짜 공정 비교: 동아시아 T+24h RMSE

### 2025-07-17 12 UTC

| 변수 | 기존 CNN | 새 graph | 새 모델 변화 |
|---|---:|---:|---:|
| z500 (gpm) | 57.02 | 54.20 | 4.9% 개선 |
| t850 (°C) | 3.18 | 2.55 | 19.8% 개선 |
| q700 (g/kg) | **2.10** | 3.98 | 89.6% 악화 |
| msl (hPa) | 7.74 | 4.34 | 44.0% 개선 |
| t2m (°C) | 4.18 | 2.94 | 29.6% 개선 |
| tcwv (kg/m²) | **8.38** | 15.29 | 82.4% 악화 |

새 모델은 역학장과 온도·기압에서 대체로 우수하지만 q700과 tcwv의 장기 건조 편향이
크다. 한반도에서는 z500 77.0%, msl 71.6%, t2m 56.5% 개선인 반면 q700은 118.8%,
tcwv는 142.6% 악화됐다.

### 2026-05-18 12 UTC

| 변수 | 기존 CNN | 새 graph | 새 모델 변화 |
|---|---:|---:|---:|
| z500 (gpm) | 61.86 | 37.89 | 38.7% 개선 |
| t850 (°C) | **3.26** | 4.61 | 41.5% 악화 |
| q700 (g/kg) | **2.34** | 2.47 | 5.6% 악화 |
| msl (hPa) | **5.17** | 8.52 | 64.7% 악화 |
| t2m (°C) | **4.77** | 7.13 | 49.3% 악화 |
| tcwv (kg/m²) | **8.71** | 10.48 | 20.4% 악화 |

동아시아 전체에서는 새 모델이 z500만 뚜렷하게 개선한다. 그러나 한반도만 보면 새
모델이 z500 67.0%, t850 11.4%, q700 16.1%, t2m 18.3%, tcwv 11.0% 개선하고,
msl만 22.6% 악화된다. 즉 영역 평균과 한반도 성능의 결론도 서로 다를 수 있다.

## 발표용 해석

1. **구조적 진전:** 새 모델은 단순한 격자 convolution 대신 실제 edge와 grid–mesh
   mapping을 사용하는 graph message passing으로 바뀌었다.
2. **학습·검증의 진전:** 학습자료가 1년에서 2년으로 늘었고, 업데이트 수는 약 10.5배,
   strict chronological validation/test와 best-checkpoint 선택이 추가됐다.
3. **효율성:** 파라미터는 약 40% 줄었으면서 2025 사례의 z500·t850·msl·t2m 및 두
   사례의 한반도 z500을 크게 개선했다.
4. **남은 한계:** 새 모델은 사례에 따라 수분장 또는 2026 동아시아 온도·기압장이
   악화된다. single-step loss만 학습하기 때문에 24시간 rollout 편향이 누적된다.
5. **정확한 결론:** 새 모델은 “전 변수에서 우수한 최종 모델”이라기보다,
   “더 엄격하게 학습·평가된 효율적 graph baseline이며 변수별 보완이 필요한 모델”이다.

## 재현 산출물

- `forecasts/model_comparison/model_comparison_20230715T1200.csv/.png`
- `forecasts/model_comparison/model_comparison_20250717T1200.csv/.png`
- `forecasts/model_comparison/model_comparison_20260518T1200.csv/.png`
- 실행 모듈: `python3 -m kim_da.experiments.compare_forecast_models --help`

모든 비교는 두 모델이 각자 저장한 normalization 통계를 사용해 동일 ERA5 입력을
정규화하고, 결과를 다시 동일한 물리 단위로 변환했다. 미래 분석장을 경계로 주입하지
않는 persistence boundary를 사용했다.

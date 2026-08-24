# Explicit-graph GNN 기반 4D-Var 구현 및 시험 결과

작성일: 2026-08-17
대상 체크포인트: `strict_split_explicit/best_checkpoint.pt`

## 결론

새 `explicit_graph_gnn`의 1시간 예측을 관측창 안에서 직접 미분하는 4D-Var 경로를
구현했다. 작은 그래프 단위시험과 실제 181×321 동아시아 격자 시험에서 미래시각
관측의 기울기가 초기장까지 정상적으로 전달됐으며, LBFGS 최적화가 유한한 분석장을
생성했다.

2025-07-17과 2026-05-18 두 사례 모두에서 관측공간 비용과 온도장 분석·예보 RMSE가
같은 방향으로 개선됐다. 따라서 **새 GNN을 이용한 autograd 4D-Var의 계산 경로는
작동한다**고 판단한다. 다만 온도장 전 영역 RMSE 개선은 0.04~0.07%로 작기 때문에,
현재 결과는 실제 관측 동화의 성능 입증이 아니라 다음 단계로 진행할 수 있는
기술적·수치적 proof of concept이다.

## 구현 내용

새 실행 모듈은 `kim_da.experiments.assimilate_graph_ose`이다.

- checkpoint의 architecture가 `explicit_graph_gnn`인지 검사한다.
- 분석시각 6시간 전에서 GNN을 전개해 분석시각의 배경장을 생성한다.
- 분석시각과 T+1h의 합성 AMSU-A 관측을 사용한다. T+1h 관측항의 기울기는 GNN
  예측을 거슬러 분석 초기장으로 전달되므로 단순 3D-Var가 아닌 4D-Var 시험이다.
- 정답 ERA5 미래장을 경계자료로 사용하지 않는다. 자유 배경예보에서 분리한 경계장을
  배경예보와 분석예보에 동일하게 사용한다.
- 온도 13개 기압면만 제어해 비관측 변수에 생기는 무근거 증분을 제한한다.
- `Jb`와 `Jo`에 동일한 Bayesian sum reduction을 적용한다. 기존 mean reduction은
  이전 실행과의 호환을 위해 유지했다.
- 분석시각부터 T+6h까지 배경/분석 예보 RMSE, 관측 잔차, 비용 성분과 분석증분을
  JSON으로 저장한다.

## 시험 설정

| 항목 | 설정 |
|---|---|
| 모델 | 새 explicit-graph GNN, 585,769 parameters |
| 격자 | 동아시아 0.25°, 181×321 |
| 배경장 | 분석시각 6시간 전에서 시작한 GNN 예보 |
| 관측창 | 분석시각 및 T+1h |
| 관측 | 각 시각 100 footprint × AMSU-A proxy 10 channels |
| 전체 스칼라 관측 수 | 2,000 |
| 제어변수 | 13개 기압면 온도장 |
| 배경오차 표준편차 | 정규화 공간 0.35, diagonal |
| 최적화 | LBFGS 5 outer iterations, learning rate 0.25 |
| 예보영향 평가 | 분석시각, T+1~T+6h |
| 실행 장치 | CPU |

## 정량 결과

| 사례 | 관측오차 | 총비용 | 정규화 관측잔차 RMS | 분석시각 온도 RMSE 개선 | T+6h 온도 RMSE 개선 |
|---|---:|---:|---:|---:|---:|
| 2025-07-17 12 UTC | 무잡음 | 2002.96 → 337.18 (-83.2%) | 1.415 → 0.565 (-60.1%) | +0.043% | +0.049% |
| 2026-05-18 12 UTC | 무잡음 | 2716.31 → 473.54 (-82.6%) | 1.648 → 0.668 (-59.5%) | +0.060% | +0.053% |
| 2025-07-17 12 UTC | 설정 오차 1배 | 3101.07 → 1203.91 (-61.2%) | 1.761 → 1.087 (-38.3%) | +0.043% | +0.050% |

`개선`은 `(background RMSE - analysis RMSE) / background RMSE`로 계산했으며,
양수는 분석에서 시작한 결과가 더 좋다는 뜻이다. 2025 무잡음 시험의 온도 RMSE는
분석시각 `0.130304 → 0.130249`, T+6h `0.202136 → 0.202038`이었다. 2026
무잡음 시험은 각각 `0.140989 → 0.140905`, `0.198736 → 0.198632`였다.

## 해석

이번 결과에서 확인된 사항은 세 가지다.

1. explicit graph의 mapper, message passing, 반복 rollout을 포함한 autograd 경로가
   실제 체크포인트와 전체 격자에서 동작한다.
2. 비용 감소가 관측 적합도에만 머물지 않고, 작은 크기지만 분석 및 T+6h 온도예보
   RMSE 개선으로 이어졌다.
3. 합성 관측에 설정된 오차를 추가해도 개선 방향이 유지됐다.

효과가 작은 주된 이유는 58,101개 격자점 중 시각당 100개 위치만 관측했고, 공간상관이
없는 diagonal `B`를 사용했기 때문이다. 현재 분석증분은 관측점 주변의 좁은 영역에
주로 제한되며, 이를 동아시아 전 영역 RMSE로 평균하면 영향이 희석된다. 이는 비용을
더 강하게 줄여야 한다는 뜻이 아니라, 예보오차에서 추정한 공간·연직 상관구조를 가진
배경오차 변환 `L`이 다음 핵심 구현이라는 뜻이다.

## 아직 입증하지 않은 사항

- 관측은 실제 위성 L1B가 아니라 ERA5에서 동일 proxy operator로 생성한 합성자료다.
- 관측창은 1시간이고 최적화 반복도 5회뿐이다.
- 배경오차는 단일 표준편차를 사용하며 변수·연직·수평 상관이 없다.
- 실제 RTTOV, 구름 제거, 편향보정, 관측 thinning 및 correlated `R`은 적용하지 않았다.
- 2개 사례만 시험했으므로 통계적 유의성을 주장할 수 없다.
- 경계장은 정답 누출은 없지만 실제 전지구 예보 LBC가 아니라 지역 GNN의 자유예보에서
  고정한 값이다.

## 재현 명령

```bash
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_explicit/best_checkpoint.pt \
  --analysis-time 2025-07-17T12:00:00 \
  --background-lead 6 --window-steps 1 --forecast-steps 6 \
  --outer-steps 5 --lr 0.25 --obs-points 100 \
  --instrument amsua --control-variables t --background-std 0.35 \
  --observation-noise-scale 1 \
  --output forecasts/graph_4dvar_ose/ose_20250717T1200_noisy.json
```

## 다음 우선순위

1. ~~6시간 GNN forecast error로 변수·기압면별 `B` scale을 추정한다.~~ 구현 완료.
2. ~~수평·채널 상관을 포함하는 증분 변환 `delta_x = L v`를 구현한다.~~ 구현 완료.
3. 3~6시간 관측창과 더 넓은 위성 궤도 분포에서 분석·T+24h 예보영향을 평가한다.
4. 사용하지 않은 관측으로 O-A를 검증하고, 최소 수십 사례의 paired impact를 계산한다.
5. 그 후 clear-sky AMSU-A L1B와 RTTOV K matrix 경로를 연결한다.

완료된 배경오차 변환과 대각 `B` 비교 결과는
[`background_error_transform.md`](background_error_transform.md)에 정리했다.

## 산출물

- `forecasts/graph_4dvar_ose/ose_20250717T1200.json`
- `forecasts/graph_4dvar_ose/ose_20250717T1200_noisy.json`
- `forecasts/graph_4dvar_ose/ose_20260518T1200.json`
- `forecasts/graph_4dvar_ose/ose_20250717T1200.pt`
- `forecasts/graph_4dvar_ose/ose_20260518T1200.pt`

검증은 `PYTHONPATH=src python3 -m pytest -q`로 수행했으며 25개 시험이 통과했다.

# 새 explicit-graph 예측모델과 실제 관측 4D-Var 결합 가능성 검토

작성 기준일: 2026-08-17
대상 checkpoint: `strict_split_explicit/best_checkpoint.pt`
대상 사례: 2023-07-15 12 UTC, 2025-07-17 12 UTC, 2026-05-18 12 UTC

## 1. 결론

실제 관측을 이용해 초기장을 보정하면 새 모델의 단기 예측이 좋아질 **물리적·수학적
가능성은 있다**. 새 모델은 초기 상태에서 24시간까지 완전히 미분 가능하고, 실제
ERA5 분석장 주변에서 학습됐으며, 2025 독립기간과 2026 외삽기간에서 유한하고
구조적인 예측을 생성한다. 따라서 관측이 배경오차의 실제 성분을 줄이고, 분석증분이
모델이 학습한 상태공간 안에 머문다면 개선된 정보가 예측으로 전달될 수 있다.

그러나 **현재 코드를 그대로 실제 radiance에 연결했을 때 좋은 방향으로 갈 가능성은
낮다**. 현재 end-to-end 동화 경로는 실제 관측이 아니라 ERA5 truth에서 만든 합성
proxy 관측을 사용한다. 실제 RTTOV는 연결되지 않았고, background-error covariance는
대각·균일하며, 이전 history와 분석시각 사이의 동역학적 일관성도 제약하지 않는다.
기존 합성 OSE에서는 비용함수가 크게 감소했는데도 분석 RMSE가 악화됐다. 이는
optimizer가 작동한다는 증거이지, 유용한 분석을 만든다는 증거가 아니다.

따라서 현재 단계의 권고는 다음과 같다.

> 실제 관측을 바로 대량 동화하지 말고, 새 checkpoint를 사용하는 forecast-impact
> OSE를 먼저 완성한다. 상관된 B와 history-consistent control을 도입하고, 동일 날짜의
> background forecast와 analysis forecast를 1/6/12/24시간에서 비교해 통과한 뒤,
> clear-sky AMSU-A와 RTTOV를 연결한다.

준비도를 구분하면 다음과 같다.

| 단계 | 현재 성공 가능성 | 판단 |
|---|---|---|
| 비용함수와 gradient의 수치적 최적화 | 높음 | finite-difference와 cost-reduction 테스트 통과 |
| 동일 연산자 합성 OSE에서 관측 적합 | 높음 | 기존 실험에서 cost 40~55% 감소 |
| 합성 OSE에서 초기장 RMSE 개선 | 낮음~중간 | 기존 세 실험 모두 분석 RMSE 악화 |
| 새 모델에서 6~24시간 forecast impact 개선 | 미확인 | 이를 계산하는 실험 harness가 아직 없음 |
| 실제 L1B radiance의 안전한 동화 | 낮음 | RTTOV/QC/bias/adapter가 미완성 |
| 보완 후 clear-sky AMSU-A 실제 실험 | 중간 | 단계별 gate를 통과하면 연구 가치가 충분함 |

## 2. 개선 가능성이 존재하는 논리

배경오차를 `e_b`, 분석오차를 `e_a`, 관측연산자의 선형화를 `H`, 관측오차를
`epsilon_o`, 분석 gain을 `K`라 하면 이상화된 분석오차는 다음처럼 쓸 수 있다.

```text
e_a ≈ (I - K H) e_b + K epsilon_o + bias/representativeness error
```

예측시간 `tau`에서 모델 tangent를 `M_tau`라 하면 초기장 개선이 예측 개선으로
이어지는 조건은 대략 다음과 같다.

```text
|| M_tau e_a ||_W < || M_tau e_b ||_W
```

즉 관측을 잘 맞추는 것만으로는 충분하지 않다. 분석증분이 실제 배경오차를 줄이는
방향이어야 하고, 모델에서 빠르게 성장하는 방향의 오차를 줄여야 하며, 관측 bias와
연산자 오차를 상태에 흡수하지 않아야 한다.

새 모델에 유리한 요소는 다음과 같다.

1. `ExplicitGraphRegionalAIFS`의 rollout 전체가 PyTorch autograd graph에 포함된다.
2. 2023~2024 전체 자료를 세 epoch 학습해 기존 5k CNN보다 분석장 주변의 동역학을
   더 많이 보았다.
3. 2025 strict validation/test에서 과적합 징후가 크지 않았고, epoch 3의 validation
   loss와 모든 rollout metric이 epoch 1보다 개선됐다.
4. 2025와 2026 사례의 T+1h 오차는 비교적 작아, 작은 초기증분을 전달할 수 있는
   단기 모델 tangent가 완전히 붕괴한 상태는 아니다.
5. 명시적 graph 연결은 관측점의 국지 정보가 주변 mesh node로 전파될 계산 경로를
   제공한다.

반대로 자료동화가 해결할 수 없는 것은 모델 자체의 systematic error다. 2025 사례의
q700/tcwv 건조 편향, 2026 동아시아의 t850·msl·t2m 장기 오차, persistence lateral
boundary 오차는 초기장 조정만으로 지속적으로 고치기 어렵다. 분석시각에는 좋아져도
모델 attractor가 같은 편향으로 돌아가면 forecast impact는 빠르게 사라진다.

## 3. 현재 구현에서 확인된 긍정적 근거

### 3.1 자동미분 4D-Var 핵심은 수치적으로 작동한다

`src/kim_da/real_world/assimilation.py`는 normalized initial increment를 control로
두고, frozen forecast model을 window 끝까지 적분해 `Jb + Jo`를 LBFGS로 최소화한다.

- model parameter freeze와 상태 복원
- initial-state control만 gradient 계산
- autograd gradient와 centered finite difference 일치
- scalar observation 수를 반영한 Jo
- initial-time-only와 empty observation 처리
- SST land control 제외
- future boundary와 control state 분리

현재 전체 테스트 23건이 통과하므로 tensor shape, 기본 gradient와 최적화 plumbing은
연구 원형으로 사용할 수 있다.

### 3.2 새 예측모델은 동화 실험을 시작할 최소 baseline을 갖췄다

새 모델은 585,769개 파라미터의 explicit graph GNN이며 52,626 optimizer step을
수행했다. 최종 normalized test loss는 0.004199다. 2025 후반과 2026-05의 서로 다른
사례에서 24시간 rollout이 폭주하거나 NaN이 발생하지 않았다.

이는 “분석증분이 forecast model을 통과할 수 있는가”에 대한 최소 조건은 충족한다는
뜻이다. 다만 단 세 사례와 ERA5 초기장으로 확인한 결과이므로 동화효과의 통계적
증거는 아니다.

## 4. 현재 가장 강한 부정적 근거

저장된 기존 proxy OSE 세 건은 모두 비용을 줄였지만 상태 RMSE를 악화시켰다.

| 실험 | 초기 cost → 최종 cost | cost 감소 | background RMSE → analysis RMSE | 분석 변화 |
|---|---:|---:|---:|---:|
| smoke model | 0.5149 → 0.3112 | 39.6% | 0.5001 → 0.5110 | 2.2% 악화 |
| 기존 5k model | 0.5165 → 0.2301 | 55.5% | 0.5001 → 0.5203 | 4.0% 악화 |
| orbit OSE | 0.5462 → 0.2505 | 54.1% | 0.5001 → 0.5214 | 4.3% 악화 |

이 결과는 기존 모델과 synthetic setup의 결과이므로 새 graph 모델도 반드시 실패한다는
뜻은 아니다. 그러나 다음 실패 가능성이 실제로 존재함을 보여준다.

- Jo를 줄이는 관측공간 방향과 전체 상태 RMSE를 줄이는 방향이 다르다.
- 대각 B가 sparse radiance의 정보를 물리적으로 균형 잡힌 공간으로 확산하지 못한다.
- proxy operator의 null space에서 비관측 변수가 악화될 수 있다.
- 관측 bias나 operator error를 상태증분으로 흡수할 수 있다.

따라서 이후 실험에서 `cost 감소`는 필수조건일 뿐 성공 판정 기준이 되어서는 안 된다.

## 5. 실제 관측을 바로 넣을 수 없는 이유

### 5.1 현재 실행 경로는 실제 관측을 읽지 않는다

`assimilate_real.py`와 `assimilate_real_orbit.py`는 ERA5 truth에
`PressureLevelRadianceOperator`를 적용해 관측을 만든다. 관측 위치도 uniform random
또는 analytic orbit이다. `obs_orbit.npz`에는 실제 radiance가 아니라 합성 관측의
위치만 저장돼 있다.

별도의 L1B reader와 `RadianceObservationSet`은 존재하지만, 전처리 NPZ를
`RealRadianceBatch`로 변환해 4D-Var에 넣는 adapter와 실행 entry point가 없다.

### 5.2 proxy operator는 실제 radiative transfer가 아니다

현재 proxy는 pressure-level temperature 또는 humidity를 Gaussian weighting으로
합치고 SST의 1%를 더한다. 실제 brightness temperature에 필요한 absorption,
emissivity, surface type, viewing geometry, cloud/precipitation과 instrument-specific
coefficient를 표현하지 않는다.

RTTOV K-matrix를 autograd backward에 연결하는 interface는 있지만
`RTTOV14Backend`의 실제 forward/K runner와 coefficient file은 설정되지 않았다.
Mock backend 통과는 software contract 검증이지 실제 radiance 정확도 검증이 아니다.

### 5.3 실제 관측 QC와 bias correction이 부족하다

현재 QC는 위치·시간·천정각·유한값·provider flag·값 범위와 단순 thinning을 제공한다.
실제 동화에 필요한 다음 항목은 아직 없다.

- scan-position/air-mass bias correction
- channel blacklist와 platform별 monitoring
- duplicate 처리
- cloud/precipitation screening
- surface emissivity, sea ice와 고지대 channel 처리
- 관측오차 상관 및 representativeness error
- independent O-B histogram과 gross-check threshold tuning

이 상태에서 실제 관측을 넣으면 관측 bias를 대기 상태로 해석할 가능성이 높다.

## 6. 배경장과 B의 문제

### 6.1 현재 baseline 초기장은 이미 ERA5 분석장이다

현재 세 사례의 예측은 ERA5 분석장을 초기 history로 사용한다. ERA5 자체가 위성·재래
관측을 이미 동화한 고품질 분석이므로, 같은 시각의 실제 위성 radiance를 다시 넣으면
정보를 이중계수할 수 있다. 또한 배경오차가 매우 작아 분석 개선 여지가 모델오차보다
작을 가능성이 높다.

자료동화 효과를 정당하게 평가하려면 다음 중 하나가 필요하다.

- 이전 cycle의 6~12시간 model forecast를 background로 사용하고 ERA5를 truth로 검증
- ERA5가 사용하지 않은 withheld 관측으로 독립 검증
- 동일한 truth와 알려진 오차를 사용하는 OSE/OSSE

`truth + iid Gaussian noise` background는 gradient 시험에는 좋지만 실제 forecast
error의 공간·수직·변수 상관을 재현하지 않는다.

### 6.2 현재 B는 424만 자유도를 독립적으로 취급한다

상태 control의 크기는 `73 × 181 × 321 = 4,241,373`이다. 현재 Jb는 channel별 또는
전체 상수 `background_std`로 나눈 diagonal penalty다. 공간상관, vertical
correlation, 변수 간 balance, latitude weighting이 없다.

따라서 sparse radiance가 관측점 주변에 noisy increment를 만들거나, temperature와
wind/geopotential, humidity와 surface pressure 사이의 불균형을 만들 수 있다. 권장
형태는 다음과 같은 control transform이다.

```text
x0 = xb + L v
Jb = 0.5 * mean(v²)
```

여기서 `L`은 최소한 변수·기압면별 forecast-error std, 수평 diffusion/recursive
filter와 vertical correlation을 포함해야 한다.

### 6.3 history 불연속이 생긴다

모델은 연속된 두 분석시각을 입력받아 학습됐지만 현재 4D-Var는 마지막 `x0`만
수정하고 이전 history state는 고정한다. 큰 increment가 생기면 두 입력 사이에
비물리적인 1시간 변화가 생기며, 모델은 이를 실제 tendency로 오해할 수 있다.

두 history state를 함께 control하거나, 분석 increment를 시간적으로 분배하거나,
분석된 x0에 일관되는 이전 state를 재구성하는 방식을 검토해야 한다.

## 7. 제한영역 경계조건과 평가 누수

현재 합성 4D-Var 실행은 assimilation window의 future ERA5 truth를 lateral boundary로
제공한다. 이는 수치시험에는 편리하지만 실제 운용에서는 사용할 수 없는 oracle-LBC다.
반면 현재 24시간 forecast 평가는 persistence boundary를 사용한다.

동화효과 비교에서는 background forecast와 analysis forecast에 완전히 같은 boundary를
써야 한다. 초기 단계에서는 둘 다 persistence로 고정하고 경계 8-grid band를 제외한
interior metric을 주 지표로 사용한다. 이후에는 global model forecast LBC를 연결해야
한다. 초기장 동화만으로 persistence boundary에서 유입되는 24시간 오차를 고칠 수는
없다.

## 8. 사례별 기대와 위험

### 8.1 2023-07-15

- 새 모델의 학습기간 안이며 기존 모델에도 in-sample이다.
- 소프트웨어 회귀시험과 identical-twin OSE에는 유용하다.
- 실제 일반화 성능 또는 운영 효과의 근거로 사용하면 안 된다.
- 기존 5k checkpoint 복원 결과가 과거 forecast와 일치하므로 old/new DA pipeline
  회귀 비교에 사용할 수 있다.

판정: **개발·회귀시험용**, 최종 과학 결론에서는 제외한다.

### 8.2 2025-07-17

- 새 모델의 held-out test 기간에 해당해 가장 중요한 1차 사례다.
- 새 모델은 z500·t850·msl·t2m에서 기존 CNN보다 좋지만 q700·tcwv 24시간 오차와
  건조 편향이 크다.
- AMSU-A temperature sounding은 비교적 안정적인 첫 대상이 될 수 있다.
- MHS/humidity 동화는 초기 q를 개선할 가능성이 있지만 model drift가 수분 증분을
  빠르게 지우거나 과증폭할 위험이 있으므로 뒤 단계로 둔다.

판정: **첫 forecast-impact OSE의 주 사례**.

### 8.3 2026-05-18

- 학습·validation 기간 밖의 강한 robustness 사례다.
- 한반도에서는 새 모델의 z500, t850, q700, t2m, tcwv가 기존 CNN보다 좋다.
- 동아시아 전체에서는 T+24h t850·msl·t2m가 크게 악화해 사례 의존적 model error가
  뚜렷하다.
- 관측동화가 한반도 초기장에 도움을 주더라도 동아시아 model bias와 boundary error가
  forecast를 다시 악화시킬 수 있다.

판정: **두 번째 독립 사례**, 지역별 forecast impact를 반드시 분리한다.

## 9. 권장 실험 설계

### 단계 A: 새 모델 identical-twin OSE

목적은 코드와 최적화가 새 graph checkpoint에서 실제로 분석·예측을 개선할 수 있는지
확인하는 것이다.

1. background는 ERA5 truth에 iid noise를 더하지 말고 T-6h 또는 T-12h에서 시작한
   새 모델 forecast로 만든다.
2. ERA5를 truth로 사용하고 먼저 perfect proxy observation을 생성한다.
3. 2023 회귀사례에서 시작한 뒤 2025와 2026으로 이동한다.
4. 초기에는 temperature 관련 channel만 control/observe하고 humidity는 분리한다.
5. background/analysis forecast 모두 같은 persistence boundary를 사용한다.
6. 경계 포함 전체영역, 경계 제외 interior, 한반도 지표를 모두 저장한다.
7. 분석시각뿐 아니라 T+1/6/12/24h forecast RMSE와 bias를 비교한다.

### 단계 B: B와 control 개선

1. 2025의 6~12시간 forecast-minus-ERA5 차이에서 변수·기압면별 std를 산출한다.
2. 수평 Gaussian diffusion 또는 recursive filter를 `L`에 넣는다.
3. vertical correlation을 추가하고 temperature–geopotential–wind balance를 점검한다.
4. 두 history state를 함께 조정하거나 history-consistency penalty를 추가한다.
5. humidity positivity, surface pressure 범위와 increment clipping을 추가한다.
6. Jb와 Jo를 별도로 기록하고 weight sensitivity를 수행한다.

### 단계 C: imperfect OSE

1. truth 생성 operator와 assimilation operator를 다르게 해 inverse crime을 제거한다.
2. orbit sampling, realistic noise, channel bias, thinning과 누락을 단계적으로 추가한다.
3. 동화에 쓰지 않은 관측을 independent verification으로 남긴다.
4. 관측 수·window 길이·B scale·R scale sensitivity를 수행한다.

### 단계 D: 실제 clear-sky AMSU-A

1. 실제 provider-decoded L1B 샘플의 변수 mapping과 scale factor를 검증한다.
2. RTTOV14 forward/K runner와 정확한 platform coefficient를 연결한다.
3. humidity gas unit, pressure ordering, surface/angle/emissivity 입력을 검증한다.
4. 동화 전에 최소 수 주의 O-B monitoring으로 channel별 bias와 std를 계산한다.
5. clear-sky microwave temperature channel의 보수적 subset부터 시작한다.
6. MHS와 GEO water-vapor channel은 temperature experiment가 통과한 뒤 추가한다.

### 단계 E: cycling과 다사례 검증

단발 사례에서 양의 impact가 확인된 뒤에만 analysis–forecast–next analysis cycling을
구현한다. 세 사례만으로 채택 여부를 결정하지 말고, 계절별 여러 날에서 paired
background/analysis forecast difference와 bootstrap confidence interval을 계산한다.

## 10. 성공 판정표

| Gate | 필수 결과 | 실패 시 조치 |
|---|---|---|
| G0 수치정합성 | finite gradient, finite-difference 일치, cost 감소 | autograd/operator 수정 |
| G1 관측공간 | O-A bias/RMS가 O-B보다 감소, normalized innovation이 합리적 | QC·bias·R 조정 |
| G2 분석공간 | 관측 변수 분석 RMSE 개선, 비관측 변수·균형·물리범위 악화 없음 | B/control transform 수정 |
| G3 예측영향 | T+6/12h 핵심변수 weighted RMSE 개선, T+24h 중립 이상 | 모델오차·history·LBC 점검 |
| G4 독립성 | withheld 관측과 독립 날짜에서도 양의 impact | 과적합·bias 재검토 |
| G5 실제관측 | 여러 사례의 median impact 양수, 신뢰구간과 실패사례 보고 | cycling 보류 |

최소 저장 지표는 다음과 같다.

- channel/scan/time별 O-B와 O-A mean, std, histogram, observation count
- J, Jb, Jo와 gradient norm의 iteration history
- 변수·기압면별 background/analysis RMSE와 bias
- increment RMS, max, 수평 spectrum, vertical profile와 balance diagnostic
- background/analysis forecast의 T+1/6/12/24h RMSE·bias
- 한반도, 동아시아 interior, boundary band의 분리 지표
- persistence/no-DA baseline과 동일 boundary 조건 비교

연구용 사전 기준으로는 관측 변수의 분석 RMSE가 반복적으로 개선되고, unobserved
핵심 변수의 악화가 없으며, T+6/12h forecast impact가 여러 독립 사례에서 양수여야
한다. cost 감소만 통과한 실험은 실패로 분류한다.

## 11. 필요한 구현 작업

우선순위 순서는 다음과 같다.

1. 새 checkpoint 기반 `background forecast → 4D-Var → analysis forecast` 비교 harness
2. 실제 forecast error로부터 channel/level별 B scale 계산
3. diffusion/vertical-correlation control transform과 history consistency
4. physical constraint 및 increment diagnostic
5. `RadianceObservationSet` → assimilation-time batch adapter와 비동기 시간 보간
6. generic differentiable observation-operator protocol
7. RTTOV14 forward/K runner와 coefficient/emissivity 설정
8. O-B/O-A monitoring, bias correction, cloud/precipitation QC
9. global forecast lateral boundary 또는 공정한 persistence-LBC 평가
10. cycling과 다사례 통계

## 12. 최종 판단

새 모델과 변분자료동화를 결합하는 연구 방향은 타당하다. 새 graph 모델은 기존보다
더 긴 학습, strict chronological 검증과 안정적인 differentiable rollout을 갖춰
4D-Var를 시험하기에 이전보다 좋은 기반이다.

하지만 현재 예측은 이미 ERA5 분석장에서 시작하고, 기존 OSE에서는 cost가 감소해도
analysis RMSE가 악화됐으며, 실제 radiance 경로는 아직 연결되지 않았다. 그러므로
“실제 관측을 추가하면 현재 예측이 좋아질 것”이라고 지금 단정할 수는 없다.

현 시점의 가장 정확한 결론은 다음과 같다.

> **조건부로 가능성이 있지만, 현재 구현 그대로는 negative forecast impact 위험이
> 더 크다.** 먼저 새 모델에서 상관 B, history-consistent control, 공정한 boundary와
> forecast-impact 검증을 통과시키면 clear-sky AMSU-A 실제 동화로 진행할 근거가
> 생긴다. 2025-07-17을 주 사례, 2026-05-18을 독립 robustness 사례, 2023-07-15를
> 회귀시험 사례로 사용하는 순서가 가장 논리적이다.

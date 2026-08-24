# Regional AIFS + 4D-Var 개발 작업흐름 및 점검표

## 목표와 현재 기준선

최종 목표는 ERA5로 지역 AIFS 예측모델을 학습하고, 자동미분 4D-Var로 실제
위성 radiance를 동화하는 것이다. 현재 구현은 **AIFS형 지역 예측모델 +
ERA5 기반 OSE(가상 관측 실험)** 단계이다. 실제 위성관측 동화로 간주하면 안 된다.

현재 완료된 핵심 변경:

- 기존 dilated Conv2D processor를 grid-to-mesh, multi-mesh graph message
  passing, mesh-to-grid 구조로 교체
- 미래 boundary forcing을 경계 구역에서만 모델 입력으로 사용
- 모델 구조 설정을 체크포인트에 저장하고 예측·동화 시 복원
- 0-step differentiable rollout 처리와 기본 shape/gradient 테스트 추가

## 전체 작업흐름

```mermaid
flowchart TD
    A[ERA5 및 정적자료 수집] --> B[자료 QC·시간간격·결측 검증]
    B --> C[AIFS형 예측모델 학습]
    C --> D[독립기간 예측 검증]
    D -->|기준 미달| B
    D -->|기준 통과| E[4D-Var 수치 정합성 검증]
    E --> F[Proxy 관측연산자 OSE]
    F -->|기준 미달| E
    F -->|기준 통과| G[실제 위성자료 전처리·QC]
    G --> H[RTTOV/CRTM 또는 미분가능 surrogate]
    H --> I[실제 radiance 4D-Var 동화]
    I --> J[cycling·독립관측·예측영향 검증]
```

## 단계별 작업 및 완료조건

### 1. 자료 기반 확정

작업:

- [x] `spec.dt_hours`와 ERA5 실제 시간 간격을 일치시키고 불일치 시 중단
- [ ] 학습/검증/시험 연도를 분리하여 자료 누출 방지
- [x] SST 육지 결측의 0 K 채움을 제거하고 land-sea mask 기반 loss 적용
- [ ] 실제 orography 및 계절·시각 forcing 추가
- [ ] 채널별 NaN, 최솟값, 최댓값, 평균, 표준편차 보고서 생성

완료조건: 모든 샘플의 shape·시간 연속성·물리 범위가 자동 테스트를 통과한다.

### 2. AIFS형 예측모델 검증

작업:

- [x] grid-to-mesh와 mesh-to-grid 경로 구현
- [x] edge-conditioned multi-mesh message passing 구현
- [x] 명시적 `edge_index`/`edge_attr` graph와 bipartite mapper 구현
- [x] legacy/explicit architecture factory 및 checkpoint 호환성 구현
- [x] persistence/oracle boundary provider 분리
- [x] 경계 forcing의 내부 격자 정보 누출 제한
- [x] land-sea mask와 surface-pressure 기반 지형고도 proxy를 mesh에 연결
- [ ] one-step 학습에서 multi-step rollout loss로 확장
- [ ] persistence, climatology, 기존 Conv2D 모델과 동일 조건 비교

점검 지표:

- [ ] 채널별·기압면별 면적가중 RMSE와 bias
- [ ] 1/6/12/24시간 rollout 안정성 및 drift
- [ ] 한반도·동아시아 내부영역과 경계영역 성능 분리
- [ ] gradient finite, 메모리 사용량, 재현 가능한 seed

완료조건: 독립 시험기간에서 baseline보다 우수하고 24시간 rollout에 NaN이나
비정상 폭주가 없다.

### 3. 자동미분 4D-Var 정합성

작업:

- [x] 동화 중 모델 파라미터를 freeze하고 `x0` gradient만 계산
- [x] finite-difference와 autograd gradient 비교
- [x] 관측이 없거나 초기시각에만 있는 경우를 테스트
- [x] 관측 수를 보존하는 `Jo` 합산과 채널별 대각 `R` 구현
- [ ] 대각 `B`를 공간·변수 상관을 포함하는 제어변수 변환으로 교체

완료조건: gradient 상대오차가 설정 기준 이하이고, perfect-observation 실험에서
최종 cost와 분석 오차가 모두 감소한다.

### 4. Proxy 관측연산자 OSE

작업:

- [x] 관측연산자 입력을 물리 단위로 역정규화
- [ ] 온도·습도 단위와 출력 brightness temperature 단위 일치
- [ ] 동일 연산자로 truth와 동화를 수행하는 inverse-crime 결과를 기준선으로 기록
- [ ] 서로 다른 연산자 또는 noise/bias를 사용한 강건성 시험
- [ ] thinning, 위치·시간 오차, scan angle 민감도 시험

완료조건: 관측별 O-B/O-A 통계와 독립 상태변수 분석 RMSE가 일관되게 개선된다.

### 5. 실제 위성 radiance 동화

작업:

- [x] provider-decoded NetCDF용 공통 observation schema와 기초 reader 구현
- [x] 기초 위치·시간·천정각 QC, 채널 선택, thinning 구현
- [ ] 실제 AMSU-A/MHS 샘플별 변수 매핑, scale factor, provider flag 검증
- [ ] 중복 제거와 cloud/강수 screening 구현
- [ ] 관측 bias correction과 blacklist 관리
- [x] RTTOV14 forward/K-matrix 연결 인터페이스와 mock gradient 시험 구현
- [ ] 로컬 RTTOV14 계수파일 및 실제 forward/K-matrix runner 연결
- [ ] 실제 관측 O-B 분포와 관측연산자 Jacobian 검증

완료조건: 실제 관측 O-B/O-A가 합리적이며, 독립 관측 및 후속 예측에서 중립
이상의 영향을 보인다.

### 6. Cycling 및 운영 검증

작업:

- [ ] 분석-예측-다음 분석 cycling 자동화
- [ ] 실험 설정, 데이터 버전, checkpoint, seed 기록
- [ ] 장기간 평균과 사례별 통계 생성
- [ ] 실패 시 재시작, 메모리·시간 모니터링, 산출물 보존 정책 구현

완료조건: 여러 사례에서 재현 가능하며, 독립 시험기간의 예측 skill 개선이
통계적으로 확인된다.

## 공통 점검 규칙

- 새 기능에는 최소한 shape, finite-value, gradient, 실패 입력 테스트를 추가한다.
- 학습 loss 감소만으로 모델 개선을 판단하지 않는다.
- normalized-space 지표와 물리 단위 지표를 함께 기록한다.
- 경계 포함 전체영역 지표와 내부영역 지표를 분리한다.
- 체크포인트에는 모델 구조, 자료 기간, 정규화 통계, 시간 간격을 저장한다.
- 각 단계의 완료조건을 만족하기 전에는 다음 단계 결과를 연구 결론으로 사용하지 않는다.

## 현재 우선순위

1. ERA5 시간 간격 검증과 SST/정적자료 처리 수정
2. 새 grid-mesh 모델 재학습 및 독립기간 baseline 비교
3. 4D-Var gradient·비용함수 정합성 수정
4. 물리 단위 proxy OSE 검증
5. 실제 위성자료와 radiative-transfer 연산자 연결

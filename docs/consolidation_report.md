# rdps / rdps2 통합 검토 보고서

작성일: 2026-08-07

## 결론

`rdps`를 유일한 기준 프로젝트로 사용한다. 두 디렉터리는 서로 독립적으로
발전한 동등한 최신 버전이 아니다.

- `rdps2`는 최초 커밋 `91d7481`에서 코드와 실험을 미커밋 상태로 확장한 작업본이다.
- `rdps`는 같은 최초 커밋에서 출발해 후속 커밋 `1b6ca9e`로 grid-mesh GNN,
  다년 자료 로더, 위성/RTTOV 골격, 4D-Var 수정, 테스트를 정리한 후속 계보다.
- 같은 파일 대부분은 동일하고, 차이가 있는 핵심 파일은 모두 `rdps` 쪽이 더
  최근이거나 오류 검증을 강화한 버전이다.
- `rdps2`에만 있던 유효 자산은 2023-2025 자료로 학습한 20,000-step 체크포인트와
  2026년 5월 독립기간 검증 로그다. 이를 `artifacts/three_year_20k/`로 통합했다.

앞으로 코드, 문서, 학습, 검증, Git 작업은 모두 `rdps`에서 수행한다. `rdps2`는
누락 확인용 읽기 전용 보관본으로만 유지하고 새 변경을 만들지 않는다.

## 통합 판정 근거

| 항목 | rdps | rdps2 | 판정 |
|---|---|---|---|
| Git 기준 | `1b6ca9e`, 원격 `main`과 일치 | `91d7481` + 대량 미커밋 변경 | `rdps` 기준 |
| 실제 예측모형 | grid-to-mesh, multi-level GNN | 현재 파일은 사실상 같은 구현 | 동일 계열 |
| 4D-Var | 비용 가중, 입력 검증, frozen model, finite-difference test | 초기 구현 | `rdps` 채택 |
| 위성 L1B/RTTOV | reader, QC, thinning, autograd contract 및 테스트 | 없음 | `rdps` 채택 |
| 학습 산출물 | strict-split 소형 실험 | 3년 20k 최종 모델과 2026 holdout | 산출물만 통합 |
| 테스트 | 통합 전 15개, explicit graph 구현 후 19개 | 2개 테스트 파일 | `rdps` 채택 |

20k 체크포인트는 현재 `RealRegionalAIFS`로 직접 생성한 모델에 strict load했으며
누락/초과 key 없이 호환됐다. 내장 설정은 `hidden=96`, `processor_blocks=8`,
`mesh_stride=4`, `mesh_levels=2`, 총 741,481 parameter다. 반면 초기 smoke
체크포인트는 static channel이 6개에서 8개로 바뀌기 전 구조여서 현재 모델에
strict load되지 않는다. 오래된 smoke/5k 결과는 재현 기준선으로 사용하지 않는다.

## 최초 설계 의도와의 일치 여부

### 일치하는 부분

최초 계획의 핵심은 작은 독립 PyTorch 원형에서 시작해 실제 자료와 Anemoi
구성요소로 단계적으로 교체하는 것이었다. 현 `RealRegionalAIFS`는 다음 점에서
그 목적에 부합한다.

- 과거 두 시각의 73개 prognostic channel을 입력한다.
- grid encoder, 축소 mesh, edge-conditioned message passing, decoder 구조다.
- 여러 해의 ERA5/Zarr, 시간 gap 검사, 제한영역 boundary forcing을 지원한다.
- 예측 rollout 전체가 미분 가능해 autograd 4D-Var에 연결된다.
- 실제 L1B/RTTOV로 넘어가기 전 proxy 및 backend contract가 분리돼 있다.

따라서 현재 구현은 **AIFS형 지역 GNN 연구 원형**이라는 표현에는 적합하다.

### 다른 부분

그러나 **현재 ECMWF AIFS를 재현한 모델** 또는 **Anemoi 모델**이라고 부르면
정확하지 않다.

1. 현재 AIFS Single은 GNN encoder/decoder와 sliding-window Transformer
   processor를 쓰는 encoder-processor-decoder 모델이다. 현 프로젝트는 processor도
   8-neighbour GNN이며 attention/Transformer가 없다.
2. Anemoi는 YAML recipe와 graph provider를 사용한다. 새 `explicit_graph_gnn`은
   node/edge/attribute와 bipartite mapper를 명시적으로 분리했지만, 아직 순수 PyTorch
   graph이며 Anemoi recipe/provider 객체를 직접 사용하지 않는다.
3. toy `RegionalAIFS`도 explicit edge message passing으로 전환했지만 Anemoi
   dataset/training/inference stack과 연결되지는 않았다.
4. 최초 계획은 6시간 다음 장 또는 증분을 기본으로 기술했으나 실제 학습은
   1시간 간격 one-step teacher forcing이다. 24시간 예측은 24회 재귀 호출이어서
   drift가 빠르게 누적된다.
5. 학습 loss는 masked normalized MSE 하나이며 변수/면적 가중, multi-step loss,
   물리 제약 bounding layer가 없다.
6. one-step 학습에서는 미래 ERA5 boundary를 주고 자유 rollout 기본값은
   persistence다. 공급원은 provider와 CLI에서 명시적으로 구분되지만 학습과 추론의
   경계조건 분포 차이는 후속 비교 실험으로 해결해야 한다.
7. 20k 모델은 2023-2025 전체를 학습했으므로 2023-2025 계절 사례는 in-sample이다.
   독립 검증은 2026년 5월 세 사례뿐이고 persistence/Conv/CNN baseline과의 비교가 없다.

공식 자료 기준으로 Anemoi는 GNN, Graph Transformer, Transformer processor를 모두
지원하며 모두 encoder-processor-decoder 형태다. 따라서 “AIFS 타입의 GNN”을
**Anemoi GNN processor 모델**로 정의할지, **운영 AIFS Single에 가까운 hybrid
GNN+Transformer**로 정의할지 먼저 고정해야 한다.

참고 자료:

- [ECMWF AIFS Single 1.0 운영 구조](https://www.ecmwf.int/en/newsletter/183/news/operational-release-aifs-single-10)
- [Anemoi Training 모델 및 processor 종류](https://anemoi.readthedocs.io/projects/training/en/latest/user-guide/models.html)
- [Anemoi Models encoder-processor-decoder 및 graph provider](https://anemoi.readthedocs.io/projects/models/en/latest/introduction/overview.html)
- [Anemoi Graphs recipe 구조](https://anemoi.readthedocs.io/projects/graphs/en/latest/graphs/introduction.html)

## 현재 기준선 해석

통합한 20k 모델은 2026년 5월 5/15/25일 세 사례에서 정상적으로 24시간 rollout을
완료했다. 세 사례 평균 T+24h RMSE는 z500 69.69 gpm, t850 4.67 degC, q700
2.38 g/kg, msl 9.61 hPa, t2m 4.77 degC, tcwv 8.45 kg/m2다.

이는 코드가 학습되고 독립기간에 유한한 예측을 생성한다는 증거지만, forecast
skill의 증거는 아니다. persistence보다 우수한지 확인하지 않았고 세 사례만으로
통계적 일반화를 주장할 수 없으며, 1시간 one-step 오차가 24회 누적되는 현재
설계의 한계가 결과에 포함돼 있다.

`strict_split_run` 결과도 train 512, validation 64, test 128개로 축소한 smoke
성격이며 모델 크기도 75,993 parameter다. workflow 검증에는 유효하지만 20k
모델과 성능을 직접 비교하면 안 된다.

## 권장 구현 방향

### 1. 먼저 목표 아키텍처를 고정

로컬 24 GB 환경과 최초 의도를 고려한 1차 기준인 **Anemoi형 explicit-graph
GNN processor**를 구현했다. 기존 `RealRegionalAIFS`의 tensor I/O와 4D-Var
미분 경로 및 legacy checkpoint 호환성을 유지하면서 다음 경계를 분리했다.

- `GraphDefinition`: grid/mesh node, edge index, edge attribute, boundary node mask
- `GridToMeshMapper`와 `MeshToGridMapper`: 명시적 bipartite graph message passing
- `Processor`: 선택 가능한 GNN 또는 GraphTransformer
- `BoundaryProvider`: persistence, ERA5 oracle, global-model LBC를 명시적으로 구분

구현과 검증 범위는 [`explicit_graph_architecture.md`](explicit_graph_architecture.md)에
기록했다. 다음 비교 실험 전까지 새 구조의 forecast skill을 기존 모델보다 우수하다고
해석하지 않는다.

운영 AIFS Single과의 구조 유사성이 우선이면 GNN mapper + coarser-grid
sliding-window Transformer processor를 별도 2차 모델로 비교한다. 두 정의를
`AIFS`라는 한 이름 아래 섞지 않는다.

### 2. 학습/검증 기준선을 다시 생성

1. 2023-2024 train, 2025 validation, 2026 test를 고정한다.
2. 통계는 train 기간만으로 계산하고 checkpoint에 split manifest와 seed를 저장한다.
3. 1h 모델과 6h 모델을 분리 비교한다. 1h 모델에는 6/12/24-step rollout loss를
   단계적으로 추가한다.
4. latitude-area 및 variable/level loss weight를 추가한다.
5. persistence, 현 grid-mesh GNN, explicit-graph GNN을 같은 split과 LBC로 비교한다.
6. physical-unit RMSE/bias, interior/boundary 지표, spectral error를 저장한다.

### 3. boundary forcing 계약을 수정

학습과 검증 모두 같은 공급원을 사용한다. ERA5 미래장을 사용한 경우 결과를
`oracle-LBC`로 명시하고, 실제 forecast 기준선은 global model forecast LBC 또는
정의된 persistence-LBC로 별도 산출한다. rollout API는 매 step의 boundary가
필요한 설정에서 누락되면 조용히 persistence로 대체하지 말고 오류를 내도록 한다.

### 4. 예측 기준 통과 후 4D-Var를 확장

현재 diagonal `B`와 proxy radiance OSE는 수치 검증용으로 유지한다. forecast
baseline이 고정된 다음 spatial/vertical control transform, 실제 AMSU-A clear-sky
RTTOV, bias/QC, O-B/O-A, analysis forecast impact 순서로 확장한다. 예측모형의
24시간 안정성이 확보되기 전에는 동화 결과를 실제 성능으로 해석하지 않는다.

## 즉시 적용할 운영 규칙

- 새 작업 디렉터리: `/Users/lees/nwp/rdps`
- 현재 호환 legacy baseline checkpoint: `artifacts/three_year_20k/checkpoint.pt`
- 구조/학습 workflow 후보: `src/kim_da/experiments/train_strict_split.py`
- 코드 검증: `PYTHONPATH=src python3 -m pytest tests -q`
- `rdps2`의 checkpoint를 직접 참조하는 스크립트나 문서를 새로 만들지 않는다.
- 기존 20k 모델은 baseline 보존용이며 새 strict split 모델로 교체되기 전까지
  “최종 모델”이 아니라 “legacy baseline”으로 표기한다.

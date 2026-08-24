# Explicit-Graph Regional AIFS Architecture

작성일: 2026-08-07

## 목적

새 학습의 기준 아키텍처는 `explicit_graph_gnn`이다. 기존 tensor-shift 및
pooling 기반 모델을 삭제하지 않고 legacy checkpoint loader로 유지하면서,
graph 정의와 message passing을 모델 코드에서 분리했다.

## 구성요소

- `src/kim_da/graph.py`
  - `GraphDefinition`: grid/mesh shape, `edge_index`, `edge_attr` 정의
  - `GraphMapper`: 명시적 bipartite edge를 통한 grid-to-mesh 및 mesh-to-grid 집계
  - `GraphMessagePassingBlock`: source/target node와 edge attribute 기반 processor
  - `GraphBuffers`: device 이동은 지원하되 topology를 checkpoint weight에 중복 저장하지 않음
- `src/kim_da/real_world/explicit_graph_model.py`
  - encoder -> grid-to-mesh mapper -> multi-scale GNN processor -> mesh-to-grid mapper -> decoder
- `src/kim_da/real_world/boundary.py`
  - `PersistenceBoundaryProvider`
  - `SequenceBoundaryProvider` (`oracle`, global-model LBC 등 source label 포함)
- `src/kim_da/real_world/factory.py`
  - checkpoint의 `model_config.architecture`에 따라 legacy 또는 explicit model 생성

동아시아 0.25도 기본 설정은 181x321 grid, 46x81 mesh를 사용한다. grid-to-mesh와
mesh-to-grid는 각각 177,276 edges, 2-level mesh processor는 57,350 directed
edges를 갖는다. edge attribute는 상대 y/x 거리, Euclidean distance와
interpolation weight 또는 graph scale을 포함한다.

## 체크포인트 호환성

- 새 checkpoint: `model_config.architecture=explicit_graph_gnn`
- 기존 checkpoint: architecture가 없으면 `legacy_grid_mesh_gnn`으로 해석
- 과거 설정의 `grid_mesh_aifs`도 legacy alias로 지원

따라서 `artifacts/three_year_20k/checkpoint.pt`는 기존 741,481-parameter 모델에
strict load되고, 새 기본 96-channel/8-block explicit model은 585,769 parameters다.
두 checkpoint의 weight는 서로 호환되지 않으며 factory가 올바른 클래스를 선택한다.

## Boundary 계약

자유 예측은 기본적으로 `persistence` boundary를 사용한다. 미래 분석장을 쓰는
평가는 반드시 `--boundary-source oracle`을 지정하며 결과를 operational forecast
skill로 해석하면 안 된다. 두 입력을 동시에 제공하거나 boundary sequence 길이와
shape가 부족하면 즉시 오류가 발생한다.

## 실행

```bash
export PYTHONPATH=src

python3 -m kim_da.experiments.train_real \
  --data east_asia_1h_2023.zarr east_asia_1h_2024.zarr \
  --architecture explicit_graph_gnn \
  --checkpoint explicit_graph_aifs.pt

python3 -m kim_da.experiments.forecast_real \
  --data east_asia_1h_2025.zarr \
  --checkpoint explicit_graph_aifs.pt \
  --date 2025-07-15T12:00 \
  --boundary-source persistence
```

## 검증된 범위

- explicit topology 및 interpolation weight
- 작은 domain forward, rollout, finite gradient
- boundary provider source/length/shape 검사
- toy model explicit message passing 학습
- 실제 2023 ERA5 Zarr에서 MPS 1-step forward/backward/optimizer/checkpoint
- 기존 20k checkpoint factory strict load

아직 장기 학습 성능은 검증하지 않았다. 다음 단계는 동일 split과 boundary source에서
persistence, legacy grid-mesh, explicit graph 모델을 비교하는 것이다.

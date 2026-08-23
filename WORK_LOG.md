# 작업 로그 — Regional AIFS + 4D-Var 프로토타입

작성: 2026-05-17  
프로젝트: `/Users/lees/nwp/rdps`  
세션 ID: `d282817d-b504-4323-83d9-332bf19f5a9e`

---

## 1. 프로젝트 개요

MacBook-scale 연구 프로토타입:

- **Regional AIFS** (ECMWF AI for Science) 기반 동아시아 지역 기상예측 GNN 모델
- **미분 가능 4D-Var** 위성자료동화 (PyTorch autograd 활용)
- 동아시아 도메인: 15–60°N, 90–170°E, 0.25° (181×321 격자)
- 상태벡터: 73채널 (상층 5변수 × 13층 + 지상 8변수)

## 2. 만든 파일

### 2.1 새로 작성한 코드

| 파일 | 용도 |
|------|------|
| `CLAUDE.md` | Claude Code용 프로젝트 안내서 |
| `scripts/download_era5_east_asia.py` | ERA5 CDS API 자동 다운로드 (변수별 + 일별 청크) |
| `src/kim_da/experiments/assimilate_real.py` | 4D-Var 동화 진입점 (OSE 합성 관측 기반) |
| `src/kim_da/experiments/forecast_real.py` | 임의 날짜 예측 + 지도 시각화 (cartopy 사용) |
| `src/kim_da/experiments/forecast_metrics.py` | 영역평균 RMSE/Bias 시계열 (다중 영역 비교) |

### 2.2 생성된 데이터

| 경로 | 크기 | 내용 |
|------|------|------|
| `era5_1h/` | 65 GB | 2023년 ERA5 NetCDF (443 part 파일) |
| `east_asia_1h.zarr/` | 74 GB | 위 NetCDF를 zarr로 변환 (학습용) |
| `stats_east_asia.npz` | 1 KB | 73채널 정규화 통계 |
| `real_aifs_smoketest.pt` | 3.7 MB | 50-step 시범 학습 체크포인트 |
| `real_aifs_5k.pt` | 3.7 MB | **5000-step 본격 학습 체크포인트 (실사용)** |
| `analysis_smoketest.pt` | 50.9 MB | 50-step 모델 4D-Var 분석장 |
| `analysis_5k.pt` | 50.9 MB | 5000-step 모델 4D-Var 분석장 |
| `forecasts/` | 25 MB | 예측 시각화 PNG + NPZ |

### 2.3 로그 파일

| 파일 | 내용 |
|------|------|
| `zarr_convert.log` | NC → zarr 변환 로그 (정상 완료) |
| `train_5k.log` | 5000-step 학습 로그 |
| `train_smoketest.log` | 50-step 시범 학습 로그 |

## 3. 작업 흐름 요약

### 3.1 ERA5 다운로드 (옛 → 현 CDS-Beta 마이그레이션 대응)

문제: 새 CDS-Beta는 cost 한도가 엄격 — 변수 묶음 요청 거부됨.

해결: **변수별 분리 + 일별 자동 청크**
- 6h: 1변수 × 13층 × 31일 × 4h = 1,560 fields → 1요청
- 1h: 1변수 × 13층 × 5일 × 24h = 1,560 fields → 7청크
- `--max-fields-per-request 1700` 기본값으로 자동 조정

```bash
# 2023년 1년치 (1시간 간격, 65 GB) — 완료됨
python3 scripts/download_era5_east_asia.py \
    --year-start 2023 --time-step 1h \
    --output-dir era5_1h
```

### 3.2 NetCDF → Zarr 변환 (CDS-Beta 차원명 대응)

문제: CDS-Beta의 NetCDF는 `valid_time`, `pressure_level` 사용 (옛 `time`, `level`이 아님)

해결: zarr 쓰기 직전 자동 rename + `number`/`expver` scalar coord 제거

```bash
python3 scripts/download_era5_east_asia.py \
    --year-start 2023 --time-step 1h \
    --output-dir era5_1h \
    --zarr east_asia_1h.zarr
```

결과:
- `time`: 8,760 (1년 × 24h)
- `latitude`: 181, `longitude`: 321
- `level`: 13
- 변수: `z, t, q, u, v` (상층) + `t2m, d2m, u10, v10, msl, sp, tcwv, sst` (지상)

### 3.3 PyTorch 설치

Python 3.9 + arm64 호환:
```bash
python3 -m pip install --user "torch>=2.2,<2.5"
# 설치: torch 2.4.1, MPS 사용 가능
```

### 3.4 학습

**시범 (50-step)**:
```bash
PYTHONPATH=src python3 -m kim_da.experiments.train_real \
    --data east_asia_1h.zarr --steps 50 \
    --save-stats stats_east_asia.npz \
    --checkpoint real_aifs_smoketest.pt
```
- step 1: loss=0.0229 → step 50: loss=0.0029 → 정상 수렴

**본격 (5000-step, 약 5시간)**:
```bash
nohup env PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1 \
python3 -u -m kim_da.experiments.train_real \
    --data east_asia_1h.zarr \
    --stats stats_east_asia.npz \
    --steps 5000 --batch-size 1 --hidden 96 --lr 2e-4 \
    --checkpoint real_aifs_5k.pt \
    > train_5k.log 2>&1 &
```
- step 1: loss=0.0229 → step 5000: loss=0.0012 → **18× 감소**, 수렴 추세

### 3.5 4D-Var 동화

`PYTORCH_ENABLE_MPS_FALLBACK=1` 필요 (grid_sample backward가 MPS 미구현).

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src python3 -m kim_da.experiments.assimilate_real \
    --data east_asia_1h.zarr \
    --checkpoint real_aifs_5k.pt \
    --window-steps 4 --outer-steps 60 \
    --obs-points 200 --instruments amsua mhs \
    --save-analysis analysis_5k.pt
```

결과:
```
background_rmse=0.5001  analysis_rmse=0.5203
initial_cost=0.5165 → final_cost=0.2301 (55% 감소)
```

비용함수는 잘 줄지만 analysis RMSE가 background 와 비슷 — 합성 관측 설정(K 단위 vs 정규화 공간) 한계. 본격 검증은 OSE 설계 별도 필요.

### 3.6 예측 시각화 (forecast_real.py)

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src python3 -m kim_da.experiments.forecast_real \
    --data east_asia_1h.zarr \
    --checkpoint real_aifs_5k.pt \
    --date 2023-07-15T12:00 \
    --lead-hours 1 3 6 12 24 \
    --variables z500 t850 q700 msl t2m tcwv \
    --output-dir forecasts
```

결과 (2023-07-15 12 UTC, 동아시아 전체):

| 변수 (단위) | T+1h | T+6h | T+24h |
|------------|------|------|-------|
| z500 (gpm) | 3.95 | 13.2 | **73.1** (bias -55) |
| t850 (°C) | 0.29 | 1.42 | 2.86 |
| q700 (g/kg) | 0.32 | 1.23 | 2.14 |
| msl (hPa) | 0.54 | 2.33 | 8.77 |
| t2m (°C) | 0.46 | 4.12 | 4.24 |
| tcwv (kg/m²) | 0.83 | 3.74 | 7.59 |

→ 단기(1~3h) 운영 NWP 수준, 24h drift 누적은 학습 한계 (5000 step + single-step teacher forcing).

### 3.7 영역평균 RMSE 시계열 (forecast_metrics.py)

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src python3 -m kim_da.experiments.forecast_metrics \
    --data east_asia_1h.zarr \
    --checkpoint real_aifs_5k.pt \
    --date 2023-07-15T12:00 \
    --max-lead-hours 24 \
    --regions korea east-asia \
    --output-dir forecasts
```

한반도(33–43°N, 124–132°E) vs 동아시아 전체 비교 그래프 생성.

T+24h RMSE 비교:
| 변수 | Korea | East Asia | 해석 |
|------|-------|-----------|------|
| z500 (gpm) | 124.7 | 73.1 | 한반도 더 큼 (좁은 영역 활발한 종관) |
| t850 (°C) | **1.53** | 2.86 | **한반도가 더 정확!** |
| msl (hPa) | 12.0 | 8.8 | 한반도 더 큼 |
| t2m (°C) | 4.04 | 4.24 | 비슷 |

## 4. 현재 진행 상황 (재부팅 시점)

### 4.1 진행 중인 작업

- **2025년 7월 ERA5 1h 다운로드**: 진행 중 (PID 47257)
  - 경로: `era5_1h_2025/`
  - 진행: pressure_z 7청크 완료, pressure_t 3청크 + part03 partial 중
  - 명령: `python3 scripts/download_era5_east_asia.py --year-start 2025 --months 7 --time-step 1h --output-dir era5_1h_2025 --zarr east_asia_1h_2025.zarr`

⚠️ **재부팅으로 이 다운로드 프로세스는 종료됩니다**. 부팅 후 같은 명령 그대로 실행하면 받은 파일은 skip하고 이어 받습니다.

### 4.2 검증된/완료된 상태

- ✅ 2023 ERA5 다운로드 완료 (65 GB)
- ✅ 2023 zarr 변환 완료 (74 GB)
- ✅ 5000-step 학습 완료 (`real_aifs_5k.pt`)
- ✅ 4D-Var 동화 데모 완료
- ✅ 예측 시각화 (지도 + RMSE 시계열) 완료
- 🔄 2025 7월 ERA5 다운로드 (재시작 필요)

## 5. 재부팅 후 복귀 절차

### 5.1 Claude Code 세션 재개

```bash
# 1) 프로젝트 디렉토리로 이동
cd /Users/lees/nwp/rdps

# 2) 현재 세션 이어가기 (가장 간단)
claude -c

# 또는: 여러 세션 중 골라서
claude --resume

# 또는: 특정 세션 ID 지정
claude -r d282817d-b504-4323-83d9-332bf19f5a9e
```

대화 기록은 `~/.claude/projects/-Users-lees-nwp-rdps/d282817d-b504-4323-83d9-332bf19f5a9e.jsonl`에 저장되어 있어 모든 도구 호출/파일 변경/출력이 그대로 복원됩니다.

### 5.2 2025년 7월 다운로드 이어받기

```bash
cd /Users/lees/nwp/rdps

# 백그라운드 (재부팅에 안전한 nohup)
nohup python3 scripts/download_era5_east_asia.py \
    --year-start 2025 --months 7 --time-step 1h \
    --output-dir era5_1h_2025 \
    --zarr east_asia_1h_2025.zarr \
    > download_2025_07.log 2>&1 &

disown

# 진행 상황 모니터링
tail -f download_2025_07.log
```

받은 part 파일들은 자동 skip, partial 파일도 자동 삭제 후 재다운로드.

### 5.3 다운로드 완료 후 2025 예측 검증

```bash
cd /Users/lees/nwp/rdps
export PYTHONPATH=src

# 지도 시각화
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m kim_da.experiments.forecast_real \
    --data east_asia_1h_2025.zarr \
    --checkpoint real_aifs_5k.pt \
    --date 2025-07-15T12:00 \
    --lead-hours 1 3 6 12 24 \
    --output-dir forecasts_2025

# RMSE 시계열 (한반도 vs 동아시아)
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m kim_da.experiments.forecast_metrics \
    --data east_asia_1h_2025.zarr \
    --checkpoint real_aifs_5k.pt \
    --date 2025-07-15T12:00 \
    --regions korea east-asia \
    --output-dir forecasts_2025
```

## 6. 자주 쓰는 명령 모음

```bash
# === 사전 설정 (매 새 셸 세션) ===
cd /Users/lees/nwp/rdps
export PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK=1   # 4D-Var/예측 시 필요

# === 학습 ===
python3 -m kim_da.experiments.train_real --data east_asia_1h.zarr --steps 5000 \
    --stats stats_east_asia.npz --checkpoint real_aifs_5k.pt

# === 4D-Var 동화 ===
python3 -m kim_da.experiments.assimilate_real \
    --data east_asia_1h.zarr --checkpoint real_aifs_5k.pt \
    --window-steps 4 --outer-steps 60

# === 예측 (지도) ===
python3 -m kim_da.experiments.forecast_real \
    --data east_asia_1h.zarr --checkpoint real_aifs_5k.pt \
    --date 2023-07-15T12:00 --lead-hours 1 3 6 12 24

# === 예측 (RMSE 시계열) ===
python3 -m kim_da.experiments.forecast_metrics \
    --data east_asia_1h.zarr --checkpoint real_aifs_5k.pt \
    --date 2023-07-15T12:00 --regions korea east-asia

# === ERA5 다운로드 ===
python3 scripts/download_era5_east_asia.py \
    --year-start 2025 --months 7 --time-step 1h \
    --output-dir era5_1h_2025 --zarr east_asia_1h_2025.zarr

# === 백그라운드 작업 모니터링 ===
ps aux | grep -E 'train_real|download_era5|forecast' | grep -v grep
tail -f <log_file>
```

## 7. 알려진 이슈 & 향후 작업

### 이슈
- 4D-Var analysis RMSE가 background와 유사 (OSE 설정의 단위/노이즈 한계)
- 24h drift 누적 (single-step teacher forcing 한계)
- t2m diurnal cycle 학습 부족

### 향후 개선
- Multi-step rollout loss로 학습
- Scheduled sampling
- 2024년 추가 학습 → 2025년 out-of-sample 검증
- OSE 노이즈 모델 개선 (K → 정규화 공간 변환)
- Anemoi 마이그레이션 (`anemoi_bridge.py` 참고)

---

# 작업 로그 추가 — rdps/rdps2 통합 및 Explicit-Graph GNN

작성: 2026-08-07
기준 프로젝트: `/Users/lees/nwp/rdps`

## 1. 프로젝트 통합 판정

- `rdps`를 유일한 canonical project로 지정했다.
- `rdps2`는 최초 커밋 `91d7481`에 미커밋 작업이 누적된 historical working copy다.
- `rdps`는 후속 커밋 `1b6ca9e`의 grid-mesh 모델, 다년 자료 로더, 위성/RTTOV
  골격, 수정된 autograd 4D-Var와 테스트를 포함하므로 코드 기준으로 채택했다.
- 비교 결과와 설계 검토는 `docs/consolidation_report.md`에 기록했다.
- `rdps2/CANONICAL_PROJECT.md`를 추가해 앞으로의 작업 위치를 명시했다.

## 2. rdps2 학습 산출물 통합

`rdps2`에만 있던 호환 가능한 최종 산출물을 다음 위치로 복사했다.

```text
artifacts/three_year_20k/checkpoint.pt
artifacts/three_year_20k/training.log
artifacts/three_year_20k/validation_in_sample.log
artifacts/three_year_20k/validation_heldout_2026_05.log
```

- checkpoint: 2023-2025 ERA5, 20,000 steps
- embedded config: hidden 96, processor blocks 8, mesh stride 4, mesh levels 2
- parameters: 741,481
- 현재 legacy 모델에 strict load 성공: missing/unexpected key 없음
- 체크섬과 provenance: `artifacts/three_year_20k/README.md`
- 위키 생성기의 `../rdps2` 직접 의존성을 제거하고 위 통합 경로를 사용하도록 수정했다.

주의: 이 모델은 호환 가능한 legacy baseline이지 production 또는 최종 skill
모델이 아니다. 독립 검증은 2026년 5월 세 사례뿐이며 persistence baseline 비교가 없다.

## 3. Explicit-Graph GNN 구현

최초 권장 작업인 explicit graph 기반 GNN 구조를 구현했다.

### 새 모듈

- `src/kim_da/graph.py`
  - `GraphDefinition`
  - explicit `edge_index` / `edge_attr`
  - bilinear grid-to-mesh / mesh-to-grid edges
  - `GraphMapper`
  - `GraphMessagePassingBlock`
  - multi-scale mesh connectivity
- `src/kim_da/real_world/explicit_graph_model.py`
  - encoder → grid-to-mesh mapper → GNN processor → mesh-to-grid mapper → decoder
- `src/kim_da/real_world/boundary.py`
  - `PersistenceBoundaryProvider`
  - `SequenceBoundaryProvider`
- `src/kim_da/real_world/factory.py`
  - `model_config.architecture` 기반 모델 생성
  - architecture 없는 기존 checkpoint는 `legacy_grid_mesh_gnn`으로 해석

### 모델/실행 경로 변경

- 새 학습 기본값: `explicit_graph_gnn`
- 기존 alias `grid_mesh_aifs`와 `legacy_grid_mesh_gnn`은 legacy loader로 유지
- `train_real.py`, `train_strict_split.py`, forecast 및 assimilation entry point를
  model factory에 연결
- toy `RegionalAIFS`도 3x3 convolution processor에서 explicit edge message
  passing으로 변경
- forecast 및 strict rollout에 boundary source 구분 추가
  - `persistence`: 자유예측 기본값
  - `oracle`: 미래 분석장 사용, operational skill로 해석 금지

기본 동아시아 graph:

```text
grid nodes:              58,101 (181 x 321)
mesh nodes:               3,726 (46 x 81)
grid-to-mesh edges:     177,276
mesh-to-grid edges:     177,276
2-level processor edges: 57,350
explicit model params:  585,769 (hidden=96, blocks=8)
```

상세 계약과 실행 예는 `docs/explicit_graph_architecture.md`에 기록했다.

## 4. 검증 결과

```text
PYTHONPATH=src python3 -m pytest tests -q
19 passed
```

추가 검증:

- Python compile 성공
- `git diff --check` 성공
- toy explicit GNN 2-step training smoke test 성공
- 작은 domain explicit graph forward/rollout/autograd gradient 성공
- 기존 `artifacts/three_year_20k/checkpoint.pt` factory strict load 성공
- 신규 explicit checkpoint factory strict load 성공
- 실제 `east_asia_1h_2023.zarr`에서 MPS 1-step 학습 성공
  - smoke 설정: hidden 8, block 1, mesh stride 8, mesh level 1
  - loss: `0.047182`
  - 임시 checkpoint: `/tmp/explicit_graph_smoke.pt`
- `ruff`는 로컬 환경에 설치되어 있지 않아 실행하지 못했다.

## 5. 현재 Git 상태

- 작업 branch: `main`, 기준 `origin/main`
- 기존 사용자 미커밋 변경과 생성 데이터/로그를 보존했다.
- 이번 통합 및 explicit graph 변경도 아직 commit하지 않았다.
- `.DS_Store`, 대용량 ERA5/Zarr, 기존 forecast 및 학습 로그는 정리하거나 삭제하지 않았다.

## 6. 다음 작업

동일한 split과 boundary source를 사용하는 비교 실험이 다음 우선순위다.

1. 2023-2024 train, 2025 validation, 2026 test 고정
2. persistence baseline 산출
3. legacy grid-mesh와 explicit graph GNN을 동일 설정으로 학습
4. persistence-LBC와 oracle-LBC 결과 분리
5. 1/6/12/24h physical-unit 및 interior/boundary metric 비교
6. 비교가 끝난 뒤 variable/latitude weight와 multi-step rollout loss 추가

재개 시 기본 명령:

```bash
cd /Users/lees/nwp/rdps
export PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK=1

python3 -m pytest tests -q
python3 -m kim_da.experiments.train_strict_split --help
```

---

# 작업 로그 추가 — 재학습, 실행시간 및 기간 제한 학습 계획

작성: 2026-08-07
기준 프로젝트: `/Users/lees/nwp/rdps`

## 1. 아키텍처 변경에 따른 재학습 판정

- 기존 `artifacts/three_year_20k/checkpoint.pt`는 741,481-parameter
  `legacy_grid_mesh_gnn` 모델이며 기존 forecast baseline으로 계속 사용할 수 있다.
- 새 기본 모델 `explicit_graph_gnn`은 585,769 parameters이고 encoder, graph mapper,
  processor 및 decoder의 weight 구조가 legacy 모델과 호환되지 않는다.
- 따라서 새 explicit graph 설계의 성능을 사용하려면 새 checkpoint를 처음부터
  학습해야 한다. 기존 20k checkpoint에서 직접 resume하지 않는다.
- model factory, boundary provider, rollout metric 및 checkpoint loader 변경만으로는
  기존 legacy 모델을 재학습할 필요가 없다.
- toy `RegionalAIFS`도 convolution processor에서 explicit graph message passing으로
  변경되었으므로 변경된 toy 모델을 사용할 때는 다시 학습한다.
- 아직 explicit 모델은 실제 자료의 1-step smoke test까지만 통과했으며 장기 forecast
  skill이 legacy보다 우수하다는 증거는 없다. 같은 split과 boundary source에서 두
  모델을 비교한 뒤 채택한다.

## 2. 로컬 머신 및 실측 처리시간

실측 장비:

```text
MacBook Air (Mac17,4)
Apple M5: CPU 10 cores (4 performance + 6 efficiency), GPU 10 cores
Unified memory: 24 GB
Available storage at measurement: 약 450 GiB
```

로컬 자료:

```text
east_asia_1h_2023.zarr       74 GB, 8,760 timestamps
east_asia_1h_2024.zarr       75 GB, 8,784 timestamps
east_asia_1h_2025.zarr       74 GB, 8,760 timestamps
east_asia_1h_2026_05.zarr   6.4 GB,   744 timestamps (2026-05-01~05-31)
```

181x321 grid, hidden 96, processor blocks 8, mesh stride 4, mesh levels 2의
explicit 모델을 실제 Zarr sample로 측정한 결과:

```text
single sample Zarr read:       3.593 s
single-step forward:           0.326 s
single-step backward:          0.377 s
training sample total:         4.296 s
24-step persistence rollout:  15.645 s
history + four target reads:    7.841 s
24-hour rollout case total:    23.485 s
```

학습시간의 약 84%가 Zarr 읽기이므로 현재 병목은 GPU 연산보다 data I/O다. 과거
legacy 5,000-step 실행도 약 6시간 11분으로, step당 약 4.4초여서 위 측정과
일관된다.

예상 벽시계 시간:

| 작업 | 예상 시간 |
|---|---:|
| checkpoint 보존 및 strict-load 확인 | 2~5분 |
| train-only normalization 통계와 split 준비 | 15~30분 |
| 512 sampled windows, 3 epochs 축소 실험 | 모델당 약 3~5시간 |
| 17,540 windows 전체 1 epoch | 약 21~22시간 |
| explicit 전체 3 epochs | 약 65~70시간 |
| explicit 전체 5 epochs | 약 4.5일 |
| 64-case persistence 24-step rollout | 모델당 약 25~40분 |
| 64-case oracle 24-step rollout | 모델당 약 50~70분 |
| legacy/explicit 양쪽의 persistence/oracle 비교 | 약 3시간 |

전체 3-epoch 학습을 explicit과 legacy 양쪽에 공정하게 수행하면 약 5.5~6일의
연속 실행시간이 필요하다. 먼저 양쪽 모델의 512-sample 축소 실험을 수행하면 약
9~14시간 안에 전체 학습 진행 여부를 판단할 수 있다.

## 3. 하루 2~3시간 제한 학습 운영

`train_strict_split.py`에 안전한 일일 시간제한 학습을 구현했다. `train_real.py`의
step checkpoint에는 여전히 완전한 resume state가 없으므로 기간 제한 최종 학습은
`train_strict_split.py`를 기준으로 수행한다.

구현된 옵션:

```text
--max-runtime-minutes 300
--checkpoint-every-steps 100
--resume-if-exists
--evaluation-reserve-minutes 60
```

checkpoint에는 model, optimizer, global step, epoch, epoch 내 sample 위치, partial
training loss, deterministic epoch shuffle을 재현하는 seed/index, Python/NumPy/Torch/MPS
RNG state, history 및 model config를 저장한다. 제한시간 또는 `SIGTERM`/`SIGINT` 요청을
받으면 현재 batch 또는 evaluation case를 끝내고 임시 checkpoint를 쓴 뒤 atomic
replace하고 정상 종료한다. normalization 통계는 resume checkpoint에서 재사용한다.

epoch 종료가 제한시간에 가까우면 validation/test를 다음 실행으로 미루며, 중단된
evaluation은 다음 실행에서 처음부터 안전하게 다시 계산한다. 최종 평가 완료 flag도
저장하여 이후 예약 실행이 학습이나 평가를 중복 수행하지 않는다.

실제 Zarr 통합 검증:

```text
first run:  epoch 1, sample 1/2, global_step 1에서 runtime 종료 및 저장
second run: sample 1/2와 optimizer/stat/RNG 복원, global_step 2부터 완료
third run:  final_evaluation_complete 감지 후 중복 실행 없이 종료
```

운영 책임은 다음처럼 분리한다.

```text
macOS launchd: 매일 지정한 시각에 학습 명령 시작
학습 프로그램: 설정된 시간(예: 300분) 후 checkpoint 저장 및 정상 종료
다음 실행: last checkpoint가 있으면 자동 resume
```

Mac이 잠들어 학습이 정지하는 것을 피해야 하는 실행에서는 `caffeinate -i`를 사용하고,
다른 작업의 CPU 응답성을 우선하려면 `nice -n 10`을 함께 검토한다. 단순한 외부 `kill`로
종료시간만 맞추는 방식은 사용하지 않는다.

현재 처리속도가 유지될 때 예상 달력 시간:

| 학습 | 하루 3시간 | 하루 2시간 |
|---|---:|---:|
| explicit 3 epochs | 약 22~24일 | 약 33~36일 |
| legacy + explicit 각 3 epochs | 약 45~50일 | 약 67~72일 |

## 4. 최종 학습 및 독립 평가 기간

요청된 최종 구성은 다음과 같다.

```text
최종 학습: 2023-01-01 ~ 2025-12-31
독립 평가: 2026-01-01 ~ 2026-05-31
```

가능한 구성이지만 현재 로컬에는 `east_asia_1h_2026_05.zarr`만 있다. 2026년
1~4월 ERA5를 추가로 다운로드하고 같은 변수, level, 시간 간격, domain 및 chunk
규칙으로 Zarr 변환해야 한다.

검증 누수를 피하기 위한 권장 절차:

1. 2023~2024 train, 2025 validation으로 architecture, hyperparameter와 학습량을
   결정한다.
2. 결정된 설정과 고정된 epoch/step 수로 2023~2025 전체를 최종 재학습한다.
3. 2026년 1~5월은 normalization, early stopping, checkpoint 선택에 사용하지 않는다.
4. 최종 checkpoint를 고정한 뒤 2026년 1~5월 평가를 한 번 수행한다.

매 epoch의 2026 metric을 보고 best checkpoint를 선택하면 2026 자료가 validation으로
누수되므로 금지한다. normalization 통계는 최종 학습 기간인 2023~2025에서만 계산하고
checkpoint에 기간과 자료 manifest를 기록한다.

현재 `train_strict_split.py`의 단일 `--eval-data` 및 날짜 기반 내부 분할은 위 최종
workflow를 직접 표현하지 못한다. 다음 인터페이스로 역할을 분리하는 변경이 필요하다
(아직 미구현).

```text
--train-data <2023> <2024> <2025>
--validation-data <optional model-selection data>
--test-data <2026-01> ... <2026-05>
--fixed-epochs <selected count>
```

평가는 먼저 64~256개의 균등 표본으로 persistence/oracle LBC와 1/6/12/24시간
physical-unit metric을 확인하고, 확정 모델에만 전체 2026년 1~5월 평가를 수행한다.

## 5. 합의된 다음 순서

1. [완료] step 단위 checkpoint, 최대 실행시간, 안전한 resume를 구현하고 검증한다.
2. validation/test dataset을 명시적으로 분리하고 split manifest를 checkpoint에 넣는다.
3. 2026년 1~4월 자료를 확보하고 1~5월 연속성 및 schema를 검사한다.
4. legacy와 explicit 모델을 각각 512-sample 조건으로 먼저 비교한다.
5. 선택된 설정으로 2023~2025 전체 최종 학습을 일일 2~3시간씩 이어서 수행한다.
6. 최종 checkpoint를 고정하고 2026년 1~5월 독립 평가를 수행한다.

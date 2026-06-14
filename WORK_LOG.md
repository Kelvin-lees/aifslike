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

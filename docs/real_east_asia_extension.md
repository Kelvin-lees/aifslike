# 실제 동아시아 Regional AIFS 확장판

이 확장판은 toy `kim_da` 모델을 실제 대기장에 적용할 수 있도록 다음 구조로
확장한다.

## 상태벡터

기본 동아시아 영역은 `15-60N, 90-170E, 0.25도`이다. 기본 상태는 다음이다.

- 상층: `z, t, q, u, v`
- 기압면: `1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50 hPa`
- 지상/단일층: `t2m, d2m, u10, v10, msl, sp, tcwv, sst`

총 채널 수는 `5 * 13 + 8 = 73`이다. 입력은 과거 두 시각이므로 모델 입력의
대기 채널은 `146`개이고, 여기에 정적 지리정보와 lateral boundary forcing을
추가한다.

## 모델

`RealRegionalAIFS`는 동아시아 제한영역에서 쓸 수 있는 경량 AIFS형 모델이다.
구조는 다음과 같다.

- history encoder
- latitude/longitude, land-sea mask, 지형고도 proxy 정적 feature
- 다음 시각 lateral boundary forcing
- grid-to-mesh encoder와 mesh-to-grid decoder
- 8방향 edge-conditioned graph message passing
- fine/coarse mesh 사이의 다중 해상도 정보 교환
- increment prediction
- 경계 blend로 제한영역 경계조건 유지

실행 예:

```bash
python -m kim_da.experiments.train_real \
  --data east_asia_1h_2023.zarr east_asia_1h_2024.zarr east_asia_1h_2025.zarr \
  --save-stats stats/east_asia_stats.npz \
  --stats-samples 256 \
  --steps 1000 \
  --checkpoint real_regional_aifs_mesh.pt
```

## 입력자료 요구조건

NetCDF 또는 Zarr에 다음 차원이 있어야 한다.

- 상층 변수: `time, level 또는 pressure_level, latitude/lat, longitude/lon`
- 지상 변수: `time, latitude/lat, longitude/lon`

ERA5/KIM/LDAPS 변수명이 다르면 `AnalysisDataset(..., variable_aliases={...})`로
매핑한다.

로더는 위도 내림차순 자료를 자동으로 오름차순 정렬하고, 기본적으로 설정된
동아시아 격자에 `xarray.interp`로 맞춘다. 이미 목표 격자라면
`interpolate_to_domain=False`로 끌 수 있다.

로더는 자료의 native time step이 모델의 `dt_hours`와 일치하는지 검사한다.
현재 `east_asia_1h_2023.zarr`부터 `east_asia_1h_2025.zarr`까지는 1시간
간격으로 설정한다. SST의 육지 0 K 값은 정규화 통계와 loss에서 제외하며,
SST 유효영역과 surface pressure로 land-sea mask와 지형고도 proxy를 만든다.

## 위성자료동화

`PressureLevelRadianceOperator`는 RTTOV/CRTM 전 단계의 미분가능 proxy이다.
AMSU-A는 온도, MHS는 습도, IASI temperature channel subset은 온도 연직 profile에
Gaussian weighting function을 적용한다. 실제 연구에서는 이 인터페이스를 유지한
채 RTTOV/CRTM 또는 neural radiative-transfer surrogate로 교체한다.

## Anemoi 전환

현재 코드는 로컬 맥북에서 독립 실행되도록 PyTorch/xarray 경계로 작성했다.
운영형으로 갈 때는 다음 순서로 교체한다.

1. `AnalysisDataset` -> `anemoi-datasets` training-ready dataset
2. `RealRegionalAIFS` graph/static/boundary 구성 -> `anemoi-graphs`
3. 학습 루프 -> `anemoi-training` Hydra recipe
4. checkpoint rollout -> `anemoi-inference`
5. proxy radiance operator -> RTTOV/CRTM 또는 미분가능 surrogate

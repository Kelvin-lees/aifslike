# 개발·독립 사례 분리와 holdout O-A 검증

## 목적

모델 선택에 사용된 2025년 사례와 모델 선택 이후인 2026년 사례를 동일한 최종시험
표본으로 취급하지 않도록 manifest를 분리했다. 또한 합성관측 OSE에서 동화 비용함수에
사용한 위치와 별도의 위치를 고정하여, 독립적인 공간 holdout O-B/O-A를 계산하도록
실험 경로를 확장했다.

## 사례 manifest

기준 시각 `2026-01-01T00:00:00Z`를 사용한다.

| 역할 | 파일 | 사례 수 | 계절 구성 |
|---|---|---:|---|
| 개발 | `configs/development_cases_2025.csv` | 21 | 여름 9, 가을 9, 겨울 3 |
| 독립시험 | `configs/independent_test_cases_2026.csv` | 24 | 겨울 6, 봄 9, 여름 9 |

2026년 6～8월 여름 9사례는 기존과 같은 월별 3사례, 72시간 최소 간격, 월별 고영향
상위 20% 제외 규칙으로 새로 고정했다. 2026년 9～11월 자료가 아직 없으므로 독립시험
manifest에는 가을이 없으며, 이 상태에서 독립적인 사계절 결론을 주장하면 안 된다.

재생성 명령은 다음과 같다.

```bash
PYTHONPATH=src python3 -m kim_da.experiments.select_balanced_final_cases \
  --profile independent_summer_2026 \
  --output configs/independent_summer_cases_2026.csv

PYTHONPATH=src python3 -m kim_da.experiments.split_case_manifests \
  --additional-independent configs/independent_summer_cases_2026.csv
```

분리 결과와 계절별 개수는 `configs/case_manifest_split_v3.json`에 기록된다. 각 CSV에는
`evaluation_role`, `model_selection_independent`, `source_manifest`가 포함된다.

## Holdout 관측 진단

`assimilate_graph_ose`의 관측은 다음 두 집합으로 나뉜다.

1. `assimilated`: 4D-Var의 `Jo`에 들어가는 위치
2. `withheld`: `Jo`에는 들어가지 않고 분석 후 O-B/O-A 계산에만 쓰는 위치

두 집합은 동일 seed에서 한 번에 생성한 서로 다른 공간 위치이며, 각 위치 집합은
관측창 전체에서 유지된다. 현재 holdout은 공간적으로 독립일 뿐 truth 생성과 동화에
같은 proxy 연산자를 사용하는 perfect-operator OSE라는 제한은 남아 있다.

결과 JSON의 `observation_departures.assimilated`와
`observation_departures.withheld`에는 다음 진단이 저장된다.

- 전체, 관측시각별, 채널별 O-B/O-A bias와 RMSE
- 관측오차로 정규화한 O-B/O-A RMS
- 정규화 RMS 개선률
- 관측 수와 관측 분할 방법

독립시험 실행 예시는 다음과 같다.

```bash
PYTHONPATH=src python3 -m kim_da.experiments.run_balanced_seasonal_ose \
  --cases configs/independent_test_cases_2026.csv \
  --seasons spring summer winter \
  --validation-obs-points 100 \
  --output-root forecasts/independent_2026_holdout
```

배치 실행기의 기본값은 시각당 동화 위치 100개와 holdout 위치 100개다. 기존 결과에는
holdout 진단이 없으므로 새 출력 디렉터리를 사용하는 것이 안전하다.

## 종단간 확인

2026-03-18 00 UTC 봄 사례, 대각 B, `t,q`, LBFGS 1회로 smoke test를 수행했다.

- 동화 관측: 2,000 scalar observations
- holdout 관측: 2,000 scalar observations
- 비용: `4290.97 → 3191.34`
- 동화 관측 정규화 RMS: `2.0715 → 1.7860`
- holdout 정규화 RMS: `2.2558 → 2.2548`
- holdout 관측의 비용함수 사용 여부: `false`

이 시험은 진단 경로가 분리되어 작동함을 확인하는 기능 시험이며, LBFGS 1회·단일 사례
결과를 동화 성능 결론으로 사용해서는 안 된다.

# Rust 로 옮기면 빨라지나 -- 워크로드별 실측

**결론: 지금은 어느 워크로드도 Rust 포팅 값이 없다.**  네 곳 모두 시간이 Python 에
있지 않거나(학습: GPU), 있어도 절대량이 작거나(제출·평가), 원인이 언어가 아니라
알고리즘이다(뷰어).  측정은 2026-09-22, 본학습(`runs/g0probe`)이 도는 중에 CPU 쪽만
건드려서 쟀다 (GPU 프로파일링은 안 했다 -- 카드를 본학습이 쓰고 있다).

| 워크로드 | 시간이 가는 곳 (실측) | Rust 가 바꿀 수 있는 몫 | 상한 (Amdahl) | 판정 |
|---|---|---|---|---|
| **GPU 학습** | GPU 가 93.2 % 시간 동안 커널 실행 중, 학습 프로세스 CPU 0.78 코어 | GPU 가 노는 ~7 % 뿐 | **<= 1.07 배** | 안 한다 |
| **CPU 평가** (JSBSim 맞대결) | JSBSim C++ 21 % + 속성 입출력 20 % / 원본 gym Python 21 % / 우리 관측 29 % + 신경망 10 % | 우리 관측+신경망 39 % (원본은 못 건드린다) | **<= 1.64 배**, 300 판 25~32 초에서 약 10 초 | 안 한다 |
| **제출** `Policy.act` | 호출당 0.35 ms (관측 0.17 + SB3 predict 0.12), 결정 주기 50 ms 의 0.7 % | 전부 | 점수에 영향 0 | 안 한다 (계약 위험만 있다) |
| **뷰어** | `/api/runs` 0.76~1.07 s -- 매번 `progress.json` 3 만 줄을 다시 파싱 | 서버 전체 | 알고리즘 고치면 Python 으로 ms 대 | 안 한다, Python 에서 캐시 |

## 1. GPU 학습 -- 시간은 이미 GPU 에 있다

    이터 9.98 s = 롤아웃 3.76 (CUDA 그래프) + Main 갱신 4.15 + 착취자 갱신 2.07 (CUDA 그래프)
                                          -- 학습_설계와_실패.md 10 절, 2026-09-21

오늘 조용할 때 다시 쟀다 (125 초, 11 이터 = 11.4 s/이터, `rollout_s` 중앙값 4.30,
`update_s` 4.71 -- 9.98 보다 느린 이유는 이 검토 범위 밖이라 안 팠다):

| 지표 | 값 |
|---|---|
| GPU 사용률 (`nvidia-smi` 100 ms 표본 1,144 개) | 평균 **93.2 %**, 99 % 이상 47.7 %, 50 % 미만 0.3 % |
| 학습 프로세스 CPU (30 초간 `TotalProcessorTime` 증가) | **0.78 코어** |
| 롤아웃 처리량 | 65,472 x 96 / 3.76 s = 1.67 M steps/s -- 포화점 2.01 M (환경 130,944) 의 83 % ([GPU 포팅](GPU시뮬레이터_JSBSim_포팅.md) 0 절) |

`nvidia-smi` 사용률은 "커널이 하나라도 도는 시간 비율" 이다.  Python 이 GPU 를 굶기는
시간은 **많아야 나머지 ~7 %** 이고, 호스트를 Rust 로 바꿔 얻을 수 있는 것은 그 이하다.
**1.07 배가 천장**이고 그것도 7 % 전부가 호스트 탓일 때다.

Rust 쪽 선택지와 비용:

| 선택지 | 무엇이 바뀌나 | 비용 |
|---|---|---|
| `tch-rs` (libtorch 바인딩) | 호스트 언어만.  커널은 **같은 libtorch 것** | 위 7 % 가 상한.  SB3 PPO(`train()`)를 다시 짜야 하고 `--selftest` 의 "SB3 와 최대오차 0" 기준이 사라진다 |
| `candle` | 자체 커널 | 연산 수백 개(공력표 보간·FLCS·오토파일럿·관측·보상)를 다시 짜고 **JSBSim 대비 계층별 검증을 처음부터** -- 조용히 틀릴 뻔한 자리가 열 곳이었다 ([GPU 포팅](GPU시뮬레이터_JSBSim_포팅.md) 표, `guards.py` 10 개).  CUDA 그래프 지원·속도는 **안 쟀다** |
| `cudarc` + 손 커널 | 커널을 합쳐(fusion) 메모리 왕복을 줄인다 | 이득이 있다면 **커널 융합 덕이지 Rust 덕이 아니다** -- 같은 것을 Python 에서 CUDA C++ 확장·Triton 으로 할 수 있고 기존 검증·SB3 가 산다.  이득 크기는 **안 쟀다** |

남은 속도 여지는 언어가 아니라 **커널 수준**(융합, autocast, `torch.compile`)이고, 앞의
둘은 수치를 바꾼다는 기록이 이미 있다 ([GPU 포팅](GPU시뮬레이터_JSBSim_포팅.md) 0 절).

## 2. CPU 평가 -- JSBSim 은 이미 C++ 이다

한 프로세스, 결정론, 체크포인트(`last.zip` 사본) 대 `ace`, 6 판(시뮬 563.8 초, 결정
11,275 번).  함수에 타이머를 씌워 쪼갰다 (씌운 비용 때문에 전체가 6.53 -> 7.31 s, +12 %).

| 몫 | 초 | 비율 | 호출당 | 누구 코드 |
|---|---|---|---|---|
| JSBSim `fdm.run()` (적분) | 1.52 | 20.8 % | 11.2 us | C++ |
| JSBSim 속성 읽기(`state`)·쓰기(`set_controls`) | 1.42 | 19.5 % | 3.7 us | C++ 속성 트리 + Python |
| 오토파일럿 `update` | 0.51 | 7.0 % | 3.8 us | 원본 Python |
| 나머지 (환경 스텝·판정·`ace` 봇·루프) | 1.01 | 13.8 % | | 원본 Python |
| **우리 관측** `State.__call__` | 2.09 | **28.6 %** | 185 us | 우리 Python/numpy |
| **우리 신경망** (프레임 스택+순전파) | 0.76 | 10.4 % | 68 us | torch CPU |

- 한 결정(두 기체, 물리 12 틱) **579 us**, 실시간의 **86 배**, 한 판 약 1.1 s.
- 실제 쓰는 명령 `my_h2h.py <ck> ace --games 150 --deterministic` (300 판):
  **16 프로세스 31.7 s, 28 프로세스 24.9 s.**  그중 약 7 s 는 프로세스 기동·torch 임포트·
  가중치 로드다 (16 판짜리가 7.5 s).  "몇 분" 이 아니라 **30 초 안팎**이다.
- 원본(`aircombat_gym/`)은 고치지 않는다 -- JSBSim(C++ 적분+속성 40 %)과 원본 Python
  (오토파일럿·판정·봇 21 %)은 건드릴 수 없는 몫이다.  **Rust 가 바꿀 수 있는 것은 우리 관측+신경망 39 % 뿐 -> 상한
  1/(1-0.39) = 1.64 배**, 300 판 기준 약 10 초.
- 관측 185 us 의 정체는 **3 원소 배열에 numpy 를 쓰는 호출 비용**이다.  같은 연산을 재면:

  | 3 원소 연산 | numpy | 순수 Python |
  |---|---|---|
  | 외적 | `np.cross` 9.02 us | 0.11 us |
  | 노름 | `np.linalg.norm` 0.72 us | `math.hypot` 0.06 us |
  | NaN 정리 | `np.nan_to_num` 3.64 us | -- |

  (cProfile: 판 4 개에 `nan_to_num` 46,048 번, `np.cross` 11,512 번, `norm` 97,848 번.)
  즉 줄일 거라면 **Python 안에서 `math` 로 바꾸는 것**이 Rust 확장과 같은 방향이고 빌드
  체인이 없다.  단 관측은 GPU 판(`gpu/obs.py`)과 대조 검사 셋(`test_observation`,
  `test_damage_matches_env`, `validate_observation`)으로 묶여 있어 **어느 쪽으로 고쳐도
  다시 돌려야 한다.**  그리고 30 초짜리 작업에서 10 초다 -- 지금은 할 이유가 없다.
- 신경망: 같은 MLP 를 numpy 로 돌리면 9.8 us (argmax 2,000/2,000 일치) -- 68 us 에서
  줄일 수 있는 양은 전체의 약 9 % 다.

## 3. 제출 `Policy.act` -- 50 ms 중 0.35 ms

대회 환경(`my_env_config.Task`, ABEAM)에서 3 판 2,576 스텝의 실제 관측을 모아 잰 것
(CPU, torch 스레드 16 / 1 둘 다 비슷):

| 부분 | 중앙값 | p99 |
|---|---|---|
| **`Policy.act` 전체** | **345~364 us** | 504~733 us |
| 관측 `State(obs)` | 172 us | 221 us |
| SB3 `model.predict` | 119~127 us | 228~299 us |
| (참고) torch 모듈 직접 호출 | 42~46 us | 55~169 us |
| (참고) 같은 MLP numpy | 9.8 us | 11.1 us |

- 결정 주기 50 ms 대비 **0.7 %**.  채점기(`tools/grade.py`, `tools/policies.py`)에는
  지연 검사가 없다 (`timeout`/`perf_counter` 검색 0 건).  빨라져도 점수는 그대로다.
- 계약은 **`policy.py` 의 `Policy(weights).act(obs)`** 이고 가중치는 `policy_net.zip`/`.pth`
  (`tools/policies.py` 머리말).  Rust 는 PyO3 `.pyd` 로 design 폴더에 넣는 길뿐인데,
  채점 기계의 Python 버전·OS 를 모르면 **임포트 실패 = 0 점**이다.  얻는 것 0, 잃을 수
  있는 것 전부.
- 만약 줄여야 할 일이 생겨도 첫 수는 `predict` 대신 모듈 직접 호출(-80 us, 이미
  `my_selfplay.Driver` 가 쓰는 방식)이다 -- Python 한 줄이다.

## 4. 뷰어 -- 느린 곳은 언어가 아니라 다시 읽기다

서버(포트 7800)에 요청마다 5 번씩:

| 요청 | 응답 | 크기 |
|---|---|---|
| `/` · `/api/meta` · `/api/metrics?from=끝` | 1.3~1.7 ms | 1~12 KB |
| `/api/replays` · `/api/pool` | 4~9 ms (한 번 105 ms) | 34~135 KB |
| `/api/episodes` · `/api/opponents` | 83~108 ms | 7.4 MB / 168 KB |
| `/api/metrics` 전체 (처음 열 때 한 번) | 380~444 ms | 42.9 MB |
| **`/api/runs`** (탭마다 15 초 간격) | **756~1,072 ms** | 6 KB |

`/api/runs` 는 6 KB 를 내면서 1 초 가깝게 걸린다.  같은 함수를 따로 불러 cProfile:
따뜻한 상태에서도 **0.32 s 중 0.25 s 가 `json.loads` 30,192 번** --
`_progress_stat` 이 부를 때마다 `progress.json`(4,290 만 바이트) 전체를 처음부터
파싱한다.  `_jsonl` 에 이미 있는 **"커진 만큼만 읽는" 캐시**를 여기에도 쓰면 ms 대로
떨어진다 (추정, 안 쟀다).  Rust 서버로 다시 쓰면 파싱은 빨라지겠지만 같은 낭비를
빠르게 할 뿐이고, 서버 전체와 API 여덟 개를 다시 짜야 한다.

## 5. Rust 가 값을 하게 되는 조건

- **CPU 에서 대량으로 JSBSim 과 같은 물리를 다시 돌려야 할 때** -- 예: GPU 없는 곳에서
  학습.  그때도 JSBSim 자체(C++)는 그대로 두고 **바깥 Python**(원본 gym 21 % + 우리
  39 %)만 옮기는 것이고, 원본을 못 고치는 한 성립하지 않는다.
- **호스트가 GPU 를 굶기기 시작할 때** -- GPU 사용률이 지금의 93 % 에서 크게 떨어지고
  학습 프로세스 CPU 가 1 코어에 붙을 때.  2026-09-21 업데이트 단계가 그랬는데
  (GPU 83 %, CPU 100 %) 답은 언어가 아니라 **CUDA 그래프**였다 (12.04 -> 9.98 s).
- **실시간 제출 규칙이 있는 대회**로 옮길 때 -- 그래도 지금 0.35 ms 는 어떤 결정
  주기에서도 몇십 배 여유가 있다.  먼저 잴 것은 그 대회 채점기의 호출 경로다.

## 재현

측정 스크립트는 남기지 않았다 (`student/CLAUDE.md` 8 절).  방법만:

- 평가 쪼개기: `JSBSimF16.run_one`/`.state`/`.set_controls`, `Autopilot.update`,
  `my_observation.State.__call__`, `my_selfplay.Driver.act`, `Aircraft.hold` 에
  `perf_counter` 래퍼를 씌우고 `my_h2h._play` 를 6 판 (`CUDA_VISIBLE_DEVICES=""`).
  첫 판은 워밍업으로 버린다.
- 제출: `policy.Policy(<사본 zip>, "cpu")` 로 `Task(spawn=ABEAM)` 3 판을 돌며 관측을
  모은 뒤 같은 관측으로 부분별 `perf_counter_ns`.
- 학습: `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 100`
  과 `progress.json` 줄 수 증가.  체크포인트는 **사본**을 읽어라 (`last.zip` 은 10
  이터마다 다시 쓰인다).

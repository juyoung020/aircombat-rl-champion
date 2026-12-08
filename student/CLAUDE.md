# student/ 작업 규칙

앞으로의 세션이 읽는 지침서다.  **규칙만 적는다** -- 경위와 측정값은
[`docs/`](../docs/README.md) (특히 [운영 기록](../docs/운영_기록.md) ·
[관측 구현](../docs/관측_구현.md)).  **여기 숫자와 소스가 갈리면 소스가 옳다.**

## 0. 지금의 사실 (자주 낡는 것들)

| | |
|---|---|
| 학습 경로 | **GPU 판**(`gpu/train_gpu.py`).  물리·관측·보상·PPO 가 전부 디바이스에서 돈다 |
| 구조 | **v2 (새 실행 기본)**: 관측 v2 343 + 가치망 특권 18 -> 정규화 -> 정책·가치 각 MLP [1024, 1024] tanh.  융합 Triton + **FP8 `all+acc16` 기본** + heads_back bf16.  **PPO 에폭 2** (11-17, 같은 시간 학습 맞대결로 판정 -- `docs/학습_루프_속도.md` 14 절, 이어받기도 적용).  계산량을 바꾸면 **승패로만** 판정한다 (같은 체크포인트에서 같은 벽시계 학습 -> `my_h2h.py --deterministic --games 500`).  본학습 `runs/v2obs` (2,124억, 이터 50,700).  v3([1024] x 4 + 잔차, `g0_20260926-061721` -- 최종 `last.zip` 만 남김) · v1(49 x 4 스택, `g0probe` -- `last.zip` 만)은 체크포인트의 판 그대로.  행동 `Discrete(9)` |
| 관측 판 | 스위치 `my_network.OBS_VERSION` (**새 실행**만, 지금 **2**).  관측 모듈 `obs_module(v)`.  **판 4** = v2 관측 343 + 뒤 40 칸(특권 18 + 원시 22: 나·상대 서버 9 값 · 연료 · 무게)을 정책망도 본다 (`my_network` v4 머리말).  v2 실행은 `my_to_v4.py <스크래치 실행 폴더>` 로 바꿔 이어받는다 (새 칸 가중치 0, 바꾼 직후 행동 같음).  🔴 교수님 배틀(`project_wvr`) 관측은 39 채널이라 연료 · 무게 · 상대 명령이 없다 -- `policy.py` 는 판 4 면 멈춘다.  "관측 v3 계열" 조건은 판 번호 말고 `obs_module(v) is obs_module(3)` 로 가른다.  이어받기·채점·맞대결은 **체크포인트의 판** (`obs_version`) |
| 행동 격자 | 스위치 `AIRCOMBAT_ACTION_GRID` (환경 변수, `my_actions.py`).  없으면 교수님 9 칸 (`Discrete(9)`).  `q27` = 기수 9 단계 (0, ±1, ±2.5, ±3.5, ±30 도) x 속도 3 단계 = 27 칸 -- 학습은 카테고리 그대로, 제출은 교수님 continuous 모드 (고른 칸의 값을 [-1, 1] 두 칸으로).  격자는 체크포인트에 실린다 (정책 버퍼 `act_table`) -- 평가 · 제출 · 리그는 체크포인트를 보고 안다.  이어받기는 같은 환경 변수로, 9 칸 실행을 바꾸려면 `my_to_quant.py`.  고쳤으면 `test/test_actions.py`.  근거 · 쓰는 법 [행동 양자화](../docs/행동_양자화_연속.md) |
| BC | **안 쓴다.**  `INIT_FROM = None`, `BC_ANCHOR = 0.0` |
| 보상 | **승패만** (2026-11-17 사용자 결정): `win_loss` 이기면 +1, 지면 -1, 동시 · 시간초과 0 (`my_reward.yaml`, 나머지 항은 가중치 0 으로 남음).  **고도 띠 실격**: 20,000 ft 에서 ±1,000 ft 를 벗어나면 그 판은 실격 패 (둘 다면 동시) -- 교수님 `templates/project_wvr/arena.py` 규칙, GPU `gpu/combat.alt_band` · CPU `my_env_config.Task.verdict` (끄기 `AIRCOMBAT_ALT_BAND_FT=0`).  **시간초과는 남은 체력으로** 가른다 -- 많은 쪽 승, 같으면 무승부 (교수님 말씀, `gpu/combat.timeout_by_health`, 끄기 `AIRCOMBAT_TIMEOUT_BY_HEALTH=0`).  착취자 성향(`league.PROFILES`)은 기본 보상에 배수를 곱하는 방식이라 지금은 넷 다 같은 보상이다 |
| 리그 | 현역 = ace 1 + **고정 상대 v2 1,701억 1 + v1 1,508억 1** (각 3 좌석 박힘, 은퇴 · PFSP 없음, v1 · v2 좌석 fp32, v1 관측은 리그가 좌석 구간만 따로 만든다, 관측 v3 계열 실행(판 3 · 4)만, 끄기 `--v2-fixed off` / `--v1-fixed off`) + 자가대전 6 + **영구 사다리** (504 이터마다 그 Main 스냅샷, 은퇴 · 정리 없음, 상한 64, 끄기 `--perm-every off`) + 착취자 4 (mirror_a/mirror_b/aggro/cautious).  좌석 48 = 착취자 학습 4 x 4 + Main 32 (PFSP 11 + 사다리 4 + 착취자 사본 8 + v1 3 + v2 3 + ace 3, D안 2026-09-29).  리그 점수는 시간초과 0 점 (`league.TIMEOUT_SCORE`), 재배치 오염 표시는 상대가 바뀐 좌석만 (`League.taint_mask`).  **v1 · v2 는 이제 학습 상대라 일반화 평가에는 리그에 없는 상대를 따로 둔다**.  룰베이스 봇 `bt` · `bt2` 와 교수님 봇 `pursuit` · `lead` · `circler` · `evader` 는 `--bot-seats evader=4` 꼴로 고정 좌석에 앉는다 (자가대전 몫에서 뗀다, 배치판 `gpu/script_bots.py` -- 교수님 봇은 `BatchProf`, CPU 원본과 대조 `gpu/script_bots_verify.py` · `gpu/prof_bots_verify.py`, 리그 1a''' 절, 기본 끔).  **학습 중 제어**: 실행 폴더 `live.json` (`"bots"` 봇 좌석 · `"ent_coef_fixed"` / `"ent_target"` Main 엔트로피 계수 모드 · `"absorb_alt"` · 엔트로피 안전장치 `"ent_floor_h"` (기본 0.35) / `"ent_guard_target"` (기본 0.4) -- 고정 계수 모드에서 H 최근 5 이터 평균이 바닥 아래면 목표 제어로, 되돌리는 건 사람이) 을 이터 경계마다 읽는다 -- 재시작 없음 (`gpu/live_ctl.py`, 시험 `tools/live_bots_check.py`) |
| 검사 | `python gpu/guards.py` -- **12 개**.  물리·배선·보상·배치 파일을 고쳤으면 돌려라.  `--selftest` 와 전 크기(65,472 env) GPU 실행은 **동시에 하나만** (VRAM 16 GB 초과 -> TDR, 2026-09-23) |
| 학습 환경 | **교수님 기말 배틀 조건 그대로** (2026-11-17, `templates/project_wvr/config.yaml`): `my_env_config.TRAIN_SPAWN = ARENA` (±5 km 북향 · 남향 ±10 도, 둘 다 450 kt × 한 배수 ±10 %, 맞바꾸기 반반), `TRAIN_T_MAX = 120` (교수님 코드와 같다, 끝나면 체력 판정), 고도 ±1,000 ft 실격.  GPU 엔진도 `TRAIN_SPAWN` 을 읽는다.  대회(AIPilot) 배치 `ABEAM` 은 남아 있다.  상세 [교수님 기말 환경](../docs/교수님_기말환경.md) |

## 1. 학습은 별도 cmd 창 둘로 -- 백그라운드 금지

사용자가 창에서 로그를 직접 본다.  **학습 창 하나, 대시보드 창 하나.**  에이전트가
백그라운드 태스크로 띄우지 않는다 (PowerShell `Start-Process cmd.exe -ArgumentList '/k', ...`).

```cmd
my_train.cmd --gpu --resume                  마지막 체크포인트에서 이어서  (기본)
my_train.cmd --gpu --resume v2obs --retry 30 --steps 50000000000     지금 본학습 (v2 MLP, 2,124억에서 이어서)
my_train.cmd --gpu                           새로 시작 -- 사용자가 요청할 때만
my_train.cmd --gpu --until 07:00 --retry 30  그 시각에 저장하고 끝, 죽으면 이어서 재시작
my_viewer.cmd --host 0.0.0.0                 대시보드 (PC 127.0.0.1:7800, 폰은 Tailscale IP)
```

- `.cmd` 는 한 줄짜리 껍데기다.  **배치 로직을 넣지 않는다, ASCII 만 (주석도)** -- `guards [10]`.
- **GPU 학습은 `.stop` 을 안 본다.**  끌 때는 `runs/<실행>/last.zip` 이 새로 저장된
  직후에 프로세스를 죽인다 (체크포인트는 10 이터마다).
- 본학습(`runs/v2obs`)은 계획된 멈춤·재개가 아니면 죽이지 않는다.  `runs/g0probe`(v1) · `runs/g0_20260926-061721`(v3) 은 최종 `last.zip` 만 남긴 보관본이다 (이어받기 불가).

## 2. 이어받기(`--resume`)가 기본이다

설정을 바꿔 다시 띄울 때도 **가장 최근 체크포인트에서 이어받는다.**  새로 시작해야 할
이유가 있으면(롤아웃 모양 `--envs`/`--n-steps` 변경 등) **띄우기 전에 묻는다.**  설정이
바뀐 이터를 기록해 둔다.  `runs/` 를 지우면 체크포인트도 사라진다.
`results/s*/policy_net.zip` 은 재개 소스가 아니다.

## 3. 하지 않는 것

- **`aircombat_gym/` 은 수정하지 않는다** -- 교수님 원본, 정답지다.
- **상대를 약하게 만들지 않는다** (쉬운 봇, 옛 스냅샷, 난이도 하향).  낮은 자가대전
  승률은 문제가 아니다 -- 문제는 **절대 기준 대비 후퇴**다.
- 결정 주기(20 Hz)와 오토파일럿은 바꾸지 않는다.
- **판정 코드를 옮겨 적지 않는다** -- `gpu/combat.py` 의 것을 가져다 쓴다 (`guards [9]`).

## 4. 절대 실력은 이렇게 잰다 (학습을 멈출 필요 없다)

```cmd
python my_h2h.py <체크포인트> ace --games 150 --deterministic   절대 실력 (대회 환경)
python my_watch.py <체크포인트>                                 눈으로 보기 (대회 환경, 원본 뷰어)
python my_probe.py                                             정책이 관측을 보고 있는지
```

`my_eval_upstream.py` 가 재는 gym id(`AirCombat/…-v0`)는 스폰이 다른 **별개 시나리오**라
대회 성적이 아니다 (일반화 확인용).  실측은 [운영 기록](../docs/운영_기록.md) 3 절.

## 5. 숫자·용어

- **CPU 상수를 GPU 로 옮겨 적지 마라** -- 이터당 경험이 1,754 배 다르다.
- 간격은 스텝이 아니라 **이터**로 센다.  스냅샷 간격은 `snapshot_every()` 함수다 (실효 63).
- 한 스텝은 **reward**, 한 판의 합은 **return**.  `rollout/ep_rew_mean` 안의 값은 return 이다.

## 6. 관측 -- 서버가 주는 9 개(`x,y,h, phi,theta,psi, vx,vy,vz`)에서만

- 위치·속도는 **ENU**, 각도는 **NED** -- 같이 변환하면 조용히 틀린다.
- 기수벡터 `(sin psi, cos psi, sin theta)` 는 단위벡터가 아니지만 **바로잡지 않는다** (환경 WEZ 정의).
- 무기 상수(`WEZ_*`, `TRACK_LOCK_S`, `FLAT_DAMAGE`, `MUZZLE_MS`)는 환경과 **수동 동기**다.
- `State(obs)` 다음, 행동을 넘기기 전에 `State.note_action(a)` 를 부른다.
- **관측을 건드렸으면 셋 다 돌린다:** `test/test_observation.py`,
  `test/test_damage_matches_env.py`, `test/validate_observation.py`.  v2 · v3 를 건드렸으면
  `test/test_observation_v2.py` · `test/test_observation_v3.py` 와 `gpu/obs_v3_verify.py`
  (CPU 대 GPU, 융합 대 torch) 도.

상세는 [관측 구현](../docs/관측_구현.md).

## 7. 채점 경로에서 걸리는 것

`policy.py` 와 `wrappers.py` 는 **이름이 계약**이다.

- 채점기는 `Policy.reset()` 을 안 부른다 -- 새 판은 위치 점프로 스스로 감지한다.
- **지연 임포트 금지.**  `my_*` 임포트(특히 `my_env_config`)는 반드시 모듈 스코프.
- 특징 추출기에 커스텀 클래스를 넣으면 가중치 zip 에 모듈 이름이 박힌다 (지금은 기본값이라 안 걸린다).

## 8. 잔재를 남기지 않는다

시험 스크립트·로그·임시 폴더는 끝내기 전에 치운다.  조사 결과는 `docs/` 에 옮긴 뒤
지운다 -- 남겨 두면 다음 사람이 그게 현행인 줄 안다.

## 9. 보상 -- `my_reward.py` 가 원본, `gpu/reward_t.py` 가 배치판

- 항은 넷뿐이다 (`my_reward.TERMS`).  가중치는 `my_reward.yaml`, 착취자 덮어쓰기는
  `my_exploiters.yaml` -- 학습 중에 고쳐도 다음 이터에 **제자리로** 반영된다 (재캡처 없음).
  모르는 이름·YAML 오류는 경고만 찍고 이전 값을 유지한다.
- 착취자 성향은 기준선에 곱하는 **배수**다 (`league.PROFILES`) -- 가중치 사본을 두지 않는다.
- 포텐셜은 `gamma Phi(s') - Phi(s)`, gamma 는 `my_network.GAMMA` 그대로다.  격추·피격·
  동시격추만 `Phi(s') = 0`, **시간초과는 잘림이라 그대로 둔다** (루프가 V 로 부트스트랩한다).
- A1/A2·거리는 `combat.look_batch` 를 부른다 -- 옮겨 적지 않는다.
- **보상을 고쳤으면 둘 다 돌린다:** `test/test_reward.py`, `gpu/obs_verify.py`.

## 10. 스타일 리그 -- `--rivals` · `--ppo-file`

- `train_gpu.py --rivals <폴더> [--rival-seats N]` -- 폴더의 `*.zip` 하나하나를 **고정 상대**로
  앉힌다 (태그 `rival_<파일 이름>`, 은퇴 · PFSP 없음, `gpu/league.py` 1a'' 절).  **판 1 ~ 7 어느 짝이든**
  앉는다: 라이벌 판의 상대 관측이 실행 상대 관측의 앞부분이면 그대로 읽고, 아니면 그 좌석 구간만
  리그가 라이벌 판 관측을 따로 만든다 (`gpu/rival_obs.py`, 판 q 실행과 비트 동일 -- 고치면
  `gpu/rival_obs_verify.py` 를 돌린다).  좌석은 전체 `--rival-seats` (기본 Main 좌석의 1/3, 48 이면 16)를
  라이벌끼리 고르게, 자가대전 몫에서 뗀다.  `--rivals` 가 없으면 좌석 · 난수가 전과 같다.
- **라운드 = 이어받기.**  시작할 때마다 폴더와 맞춘다: 새 파일은 넣고, 바뀐 파일(크기 · 시각 ->
  sha1)은 같은 `.pt` 에 다시 싣고 그 라이벌 전적 · Elo 를 비우고, 없어진 파일은 은퇴 + `.pt` 삭제.
- 라이벌별 전적: `runs/<실행>/pool_w.json` 의 `league.rivals.<태그>` (`n` · `win` · `loss` ·
  `mutual` · `timeout` · `score` · `win_rate` · `sha1` · `loaded_it`, **지금 판본 상대만**), 누적은
  `rec.<태그>`, 롤아웃별 점수는 `progress.json` 의 `league/<태그>`.
- `--ppo-file <json>` -- PPO 하이퍼파라미터 덮어쓰기 (`gamma` · `gae_lambda` · `learning_rate`
  (숫자 또는 `{"start","end"}` = 이 실행 `--steps` 에 걸쳐 선형) · `clip_range` · `ent_coef` ·
  `vf_coef` · `target_kl`(null 허용) · `n_epochs` · `batch_size` · `n_steps` · `max_grad_norm`).
  모르는 키는 죽는다, 관측 · 망 구조는 못 바꾼다, 시작 때 적용값 한 줄.  파일이 없으면 전과 같다.

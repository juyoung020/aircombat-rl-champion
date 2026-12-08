"""보상 판 21 (12-03 사용자 "쫓길 때 고도 내려가서 리드턴 노리는 보상항") -- 판 20 그대로에 쫓김 항 D_DIVE 하나를 더했다.
  D_DIVE  쫓김 출발 판 · 상대가 내 3-9 선 뒤 · 2.5 km 안 · 상대 기수가 나를 60 도 안으로 겨눌 때, 고도를 쓰며 (하강률 50 ft/s 를 1)
          상대 쪽으로 도는 (선회율 10 도/초 를 1) 스텝에 준다 -- 내려가며 돌면 선회율이 커져 (x512 실측 내려가는 중 10.4 ~ 11.5 도/초,
          수평 8.4 ~ 10.3) 상대를 앞으로 지나치게 (오버슈트) 만들고, 지나친 뒤 꼬리 잡기 (D_REV) 로 이어진다.
          고도 띠 (19,000 ft 아래 실격) 여유: 19,400 ft 아래로는 0 으로 줄인다 (19,400 -> 19,600 ft 에서 0 -> 1).
          다른 쫓김 항과 같이 판 처음 60 초만 (CHASE_WIN_S).
  D_LT    리드턴 성공 (12-03 사용자 "리드턴 성공 시 보상") -- 쫓김 출발 판에서 한 번 '몰림' (상대가 내 3-9 선 뒤 · 2.5 km 안 ·
          나를 60 도 안으로 겨눔) 을 겪은 뒤, 처음으로 '공격 자리' (3 km 안 · 내 ATA < 45 도 · 상대 ATA > 90 도) 에 서는 스텝에
          K_D_LT 한 번 (판당 한 번만, 판 시간 제한 없음).  상태 12 = 몰림 겪음, 13 = 이미 받음.
  D_SIX   적 뒤로 가기 (12-03 사용자 "쫓길 때 적 뒤로 가면 보상") -- 쫓김 출발 판에서 몰림을 겪은 뒤 처음으로 상대 3-9 선 뒤
          (내가 본 상대 aa < 90 도) · 3 km 안에 들어가면 K_D_SIX 한 번 (판당 한 번, 상태 14).
  D_BEHIND  그 뒤 상대 3-9 선 뒤 · 3 km 안에 머무는 스텝마다 K_D_BEHIND (판 처음 60 초만 -- 60 초 꽉 차도 +0.36).
  탈출 기동 (12-03 사용자 "스피드 올려서 특정 거리 벌리고, 극단의 값을 계속 내고 스피드 줄이면서 대각선으로 하강 비행으로 벗어나야 리드턴"
  -- 고도 내리는 법은 docs/과뱅크와_고도_실험.md: 고도 명령이 없어 기수 명령 끝값 (+-30) 을 번갈아 뱅크를 100 도 넘게 넘겨야 내려간다.
  1 절 "100 도 위에서 반대 명령 = 더 넘김", 5 절 "470 ~ 500 kt 에서만 넘어간다", 6 절 (가) "107 도에 붙들고 도는 강하 선회"):
    D_ACC   몰림 (상대 뒤 · 나를 60 도 안으로 겨눔) 인데 2.5 km 안이면 가속 명령 (+) 이고 거리가 벌어지는 스텝마다 K_D_ACC -- 먼저 벌린다.
            3 km 를 넘겨 벌리는 것은 도주 시계라 2.5 km 에서 멈춘다 (2.5 km 밖에서 벌리면 판 20 의 D_OPEN 감점).
    D_SPD   몰림 · 2.0 km 밖 (벌린 뒤) 이면 속도가 470 ~ 500 kt 창 안인 스텝마다 K_D_SPD -- 줄여서 넘기는 창으로.
    D_OVB   몰림 · 2.0 km 밖이면 뱅크가 100 도 넘는 스텝마다 K_D_OVB x 고도 안전 (19,400 -> 19,600 ft 에서 0 -> 1) -- 넘겨서 내려간다.
            내려가며 상대 쪽으로 도는 것은 D_DIVE, 상대가 앞으로 지나치면 D_SIX · D_LT.
    전부 판 처음 60 초만.  실격 (19,000 ft) 여유는 D_DIVE 와 같은 고도 안전.
  과뱅크 길잡이 (12-03 사용자 "그걸 보상으로 유도해야 하는데 발견을 잘 못하고 있어" -- 이터 416 까지 판 최저 고도 평균 19,992 ft, 한 번도 안 내려감).
  100 도를 넘길 때만 주면 순서 (한쪽 선회 -> 반대로 -72 도 감기 -> 되돌리기 -> 85 도에서 반대 명령, my_bt2.Dive) 를 우연히 맞춰야 해서
  못 찾는다 -> 넘기기 전 단계부터 점점 커지게 준다.  탈출 창 = 몰림 (상대 뒤 · 나를 60 도 안 · 3 km 안) · 사거리 1.5 km 밖 · 처음 60 초:
    D_BANK  뱅크 |phi| 70 -> 105 도에서 0 -> 1 (오토파일럿 한계 ~78 도를 넘기려면 감았다 되돌리는 롤 운동량이 필요)
    D_ROLL  롤 속도 |dphi/dt| 90 도/초 를 1 (감기 · 되돌리기 -- 모델 기록 최대 184 도/초).  상태 15 = 직전 뱅크
    D_SINK  하강률 100 ft/s 를 1 (넘긴 뒤 실제로 내려감), 고도 안전 곱
  D_OVB 도 0.001 -> 0.002.
  과뱅크 답지 D_SEQ (12-03 사용자 "리워드로 답지 주듯 타이밍을 알려줘") -- 룰베이스 봇 `my_bt2.Dive` 순서를 단계마다 확인해 맞추면 그 단계 보상.
    단계 1 PRE    뱅크 76 도 넘김 -> 그쪽 (s) 으로 0.4 초 버팀                           -> +R1
    단계 2 WIND   2.5 초 안에 반대로 감기 (s 기준 뱅크 -60 도 아래, 봇 목표 -72 도)       -> +R2
    단계 3 FLICK  2.0 초 안에 s 쪽으로 되돌려 85 도 넘김                                  -> +R3
    단계 4 PUSH   1.5 초 안에 100 도 넘김 (여기서 반대 명령을 주면 더 넘어간다)            -> +R4
    단계 5 DIVE   6 초 안에 뱅크 88 도 아래로 돌아오며 하강률 50 ft/s 넘김 (강하 성공)     -> +R5
    시간 넘기거나 뱅크가 풀리면 처음으로.  1 ~ 3 단계 보상은 판마다 시도 3 번까지, 4 · 5 단계는 성공 2 번까지 (단계만 돌며 모으지 못하게).
    쫓김 판 · 처음 60 초 · 4 km 안, 4 · 5 단계는 고도 안전 곱.  상태 16 = 단계, 17 = 방향 s, 18 = 단계 시간, 19 = 성공 수, 20 = 시도 수.
"""
"""보상 판 20 (12-02 사용자 "우리 리워드 다 떼고 승패무 + 타격 · 피격만, 범용성 있게") -- 판 10.5 플러그인을 베껴 판 끝 결과 항만 남겼다.
남은 것 (판이 끝나는 스텝에만): 격추승 +1.5 (승패 +1 + W_KILL_BONUS 0.5) · 체력 판정승 +0.3 (+1 - W_TIMEOUT_WIN 0.7) ·
무승부 (동시 격추 · 동점 시간초과 · 체력 차 0.02 이하) -1 (W_DRAW 1.0) · 패배 -1 (승패 항).
뺀 것 (가중치 0): 잠재 함수 (선착 조준 · 아래로 들어가기 · 싸움 거리 · 꼬리 좁히기), 바닥 여유, 위로 · 하강 선회 · 도주 시간 · 따라잡기 · 도주 판정승.
타격 · 피격은 reward.yaml 의 damage_dealt · damage_taken (피격 = 타격의 1/10).
"""
"""보상 판 10.5 (11-30 계획 T4-1) -- 판 10 (제출본 78,000 시점) 에서 결과 값과 뺀 항만 바꿨다.  reward_v105/reward.yaml 머리말."""
"""본학습 보상 플러그인 판 10 (2026-11-25).  가중치 파일 `plugin: 1.0`.  설계 근거 · 검증 숫자: docs/리워드_설계_판10.md

이 게임의 승패 (교수님 엔진 CPU 416 판 x 두 시점 실측): 첫 교차 4 초 뒤 2 틱 이상 앞서면 승 92 %, 2 틱 이상 뒤지면 패 92 %,
같으면 무 66 %.  그 틱 차는 사거리 진입 때 고도 차가 정한다 (150 ft 넘게 아래면 2 틱 이상 앞섬 88 %, +-50 ft 면 30 % 대 30 %).
이긴 판의 56 % 는 격추가 아니라 시간초과 체력 판정이고, 그 판정승의 74 % 는 끝이 일직선 도주 꼴이다.
-> 승패 + 피해 + 교수님 판정 규칙 그대로.  기동을 직접 사는 항은 없다.

항 (전부 합쳐 돌려준다, 가중치 곱하기 전):

  판정 규칙 (판이 끝나는 스텝에만)
    r_margin  시간초과 체력 판정인데 체력 차가 0.02 이하면 교수님 `match.py` 에서는 무승부다 (`MUTUAL_HEALTH_TOL`).
              학습 엔진은 1 틱 (0.0165) 차도 승패로 주므로 그 +-W_WIN 을 되돌린다.
    r_draw    결판 안 난 판 (동시 격추 · 동점 시간초과 · 위 0.02 이하 판정) -W_DRAW.
    r_flee    체력 판정승인데 끝이 일직선 도주면 -W_FLEE x (1 - E).  교수님 규칙 (11-24): 치고 빠지기는 한 경기 10 판에
              2 번까지, 3 번째부터 판정패 -- 끝 궤적이 일직선이면 도주, 원을 그리면 교전.
              E (교전 점수, 0 ~ 1) = max( 회전 x 거리 , 추격 )
                회전 = clamp(Theta / 60 도, 0, 1),  Theta = 내 진행 방위 변화 |d psi| 의 새는 적분 (시간상수 10 초)
                거리 = clamp((8 km - r) / 4 km, 0, 1)                (4 km 안 1, 8 km 밖 0)
                추격 = clamp(P / 0.6, 0, 1),  P = [내 ATA < 60 도] 의 지수이동평균 (시간상수 15 초)
              격추 · 실격으로 끝난 판과 진 판은 그대로다.

  잠재 함수 Phi = 셋의 합,  r_phi = gamma Phi' - Phi  (판 끝 Phi' = 0 -- 할인 합이 판 첫 Phi 뿐이라 최적 정책을 안 바꾼다)
    (1) 선착 조준   K_AIM x [4 km 안] x tanh((T_상대 - T_나) / 2 초),  T = (각 - 30 도) / 최대 선회율
                    각 = 기수각 + s (리드각 - 기수각),  s = clamp((2,500 m - 거리) / 1,000 m, 0, 1)
    (2) 아래로 들어가기  K_LOW x [8 km 안] x 안전 x clamp((상대 - 나 고도) / 150 m, 0, 1),  안전 = clamp((내 고도 - 19,200 ft) / 200 ft, 0, 1)
    (3) 싸움 거리   K(체력) x clamp((8 km - r) / 6.5 km, 0, 1),  K = K_RE (체력 차 <= 0.02, 아직 못 앞섬) / K_KEEP (앞섬)

  바닥 여유 (스텝마다)
    r_floor   3 초 뒤 예측 고도 (내려갈 때만 vz x 3 초) 가 19,300 ft 아래면 -W_FLOOR x clamp((19,300 - 예측) / 150 ft, 0, 1).  (12-01 19,150 -> 19,300)
              실격 (19,000 ft) 자체는 엔진이 패로 준다 -- 이 항은 GPU 대 CPU 엔진 차이에 대한 여유다.

x512 판 (`hunt/x512/plugin_x.py`) 에서 뺀 것: 사각 사격 가점 · 위치 우위 · 앞서면 지키기 · 후반 동점 압박 · 슬라이스 · 조준 경주 ·
근접 조준 유지 · 그림자 다이브 · 회피 창 · 역전 · 수직 원뿔 빠지기 (11 항).  스텝마다 상태에 주는 항이라 죽이지 않고 모을 수 있다 --
학습 리플레이에서 위치 우위 + 조준 경주 한 판 +2.49 (원뿔 가장자리를 47 번 드나들며 120 초 동안 격추 안 함), 다이브 항을 세 배로
올린 판은 판당 평균 +1.18 을 모아 동점 시간초과의 판 합이 +0.93 이 됐다 (승리 = +1).  사각 사격 · 앞서면 지키기 · 슬라이스 · 회피 창 ·
역전 · 수직 원뿔 빠지기는 판당 평균 0.04 아래로 죽어 있고, 후반 동점 압박은 무승부를 패배 쪽으로 당긴다 (docs 5 절).

판정 코드 · 고도 띠 · 0.02 는 엔진 (`gpu/combat.py`) 것을 가져다 쓴다 (옮겨 적지 않는다).
상태 (n, 8): [직전 Phi, 판 경과 스텝, 직전 진행 방위 rad, Theta rad, P, 직전 거리 m, 달아남 새는 평균, 달아남이 이어진 시간 s].  판마다 reset 으로 0.
텐서 연산 · 제자리 갱신만 (CUDA 그래프 안전).  `DEBUG = True` 면 항별 값을 `LAST` 에 남긴다 (CPU 검증용, 학습에서는 끈다).

판 끝 표시: `judge_init(n, device)` 가 `flee_win` · `small` (n,) bool 을 준다.  `reward_t.BatchReward` 가 그것을 `ctx.judge` 로
넘기면 이 스텝 값으로 덮는다 (GPU 검증 채점 -- 0.02 이하 판정 · 도주 판정승 = 무).  보상 값은 표시와 상관없다.
"""
import math

import torch

from gpu.combat import (ALT_BAND_FT, ALT_REF_FT, DIED, DT, FT, KILL, KT_TO_MS, MUTUAL,
                        MUTUAL_HEALTH_TOL, TIMEOUT)
from my_env_config import TRAIN_T_MAX as _T_MAX_S   # 학습 판 시간 (120 초) -- 판정은 이 끝에서만

#: `reward.yaml` 의 win_loss 가중치와 같아야 한다 (0.02 이하 판정을 되돌리는 크기)
W_WIN = 1.0
W_DRAW = 1.0   # 12-02 사용자 "무승부가 없게 -- 무승부는 패배랑 똑같이": 동시 격추 · 동점 시간초과 · 0.02 이하 판정 = -1 (패배 -1 과 같음). 전 0.45 (판 10.5), 0.174 (판 10)
#: 시간초과 판정은 체력 차가 이 값을 넘어야 승패다 (교수님 `arena.ArenaEnv.verdict`, `base.MUTUAL_HEALTH_TOL` = 0.02)
MARGIN = MUTUAL_HEALTH_TOL
#: 일직선 도주 판정승에서 빼는 크기.  1.0 이면 도주 판정승 = 승패 0 + 피해 몫 (판당 약 +0.3) -- 10 판에 3 번 도주한 값과 같다
W_FLEE = 0.0   # 12-02 새 대회 규칙: 도주는 엔진이 교수님 규칙 그대로 판정 (`gpu/combat._flee`, 학습자 30 초 도주 = 그 순간 패) -- 옛 11-24 '일직선 끝 판정승 감점' 은 뺀다 (전 0.25)
TURN_TAU_S, TURN_FULL = 10.0, math.radians(60.0)
ENG_NEAR_M, ENG_FAR_M = 4000.0, 8000.0
POINT_TAU_S, POINT_FULL, POINT_ATA = 15.0, 0.6, math.radians(60.0)

#: 판 10.5: 격추승 · 상대 고도 실격승에 더하는 가점 (승패 +1 과 합해 +1.2), 체력 판정승에서 빼는 값 (+1 -> +0.85)
W_KILL_BONUS = 0.5   # 12-02 사용자 "상대방 격추가 제일 많이 나오게": 격추승 (· 상대 고도 실격승) = 승패 +1 + 0.5 = +1.5 (전 0.2 -> +1.2)
W_TIMEOUT_WIN = -0.5   # 12-03 17:0x 사용자 "판정승이랑 격추승이랑 똑같이, 둘 중 하나만": 판정승 = 승패 +1 + 0.5 = +1.5 (격추승과 같음, 따로 더하지 않음).  전 0.3 (+0.7).  # 12-02 오후 사용자 "체력 우위일 때 버티게" (118 실험): 체력 판정승 +0.3 -> +0.7 (대회는 판정승도 1 승). 전: "판정승은 살짝 조금 보상" 0.7
#: 12-01 사용자 "앞서면 꼬리를 잡고 버티기 -- 상대가 달아나면 턴 기회를 준다" -> 이어서 "꼬리를 유지는 하는데 거리를 안 좁힌다".
#: 꼬리 좁히기 포텐셜: 상대 바로 뒤 · 내가 겨눔 일 때 거리가 가까울수록 Phi 가 커진다 (좁힌 만큼 받고, 벌어진 만큼 잃는다).
#:   상대 바로 뒤   상대 ATA 120 -> 160 도에서 0 -> 1        내가 겨눔   내 ATA 45 -> 0 도에서 0 -> 1
#:   거리           4,000 -> 600 m 에서 0 -> 1 (사격 피해는 1,500 m 에서 0, 600 m 에서 67 %, 300 m 에서 89 %), 300 ~ 600 m 는 1,
#:                  300 -> 150 m 에서 1 -> 0 (지나쳐 튀어 나가면 잃는다)
#: 이전 제어 구역 (500 ~ 1,500 m + 거리 변화 0 일 때만) 은 2,500 m 밖이 0 이고 좁히면 깎여서, 꼬리 중 97 ~ 100 % 를 1.5 km 밖에서
#: 상대보다 40 ~ 100 kt 느리게 따라만 갔다 (이터 15,300 ~ 16,200 재생).  앞설 때 K_TAIL_LEAD, 아닐 때 K_TAIL (못 앞서면 그냥 때리러 간다).
K_TAIL_LEAD, K_TAIL = 0.0, 0.0   # 판 20: 뺌 (전 0.6, 0.3)
CTRL_OPP_LO, CTRL_OPP_SPAN, CTRL_MY_ATA = math.radians(120.0), math.radians(40.0), math.radians(45.0)
TAIL_R_MIN, TAIL_R_IN, TAIL_R_HOLD, TAIL_R_FAR = 150.0, 300.0, 600.0, 4000.0

K_AIM, AIM_TAU = 0.0, 2.0   # 판 20: 뺌 (전 0.3)
CONE = math.radians(30.0)
NEAR_M = 4000.0
LEAD_IN_M, LEAD_BLEND_M = 2500.0, 1000.0
#: 아래로 들어가기 -- 11-26 사용자 "왜 들어갔는지 모르겠다, 제대로": 근거는 사거리 진입 때 고도 차가 틱 차를 정한다는 실측
#: (150 ft 넘게 아래면 2 틱 이상 앞섬 88 %).  그래서 창을 8 km 에서 **진입 구간 3 km 안** 으로 좁혔다 -- 8 km 부터 아래로 깔면 상대가
#: 따라 내려올 시간 (약 7 초) 이 있어 이득이 사라지고 (docs/과뱅크와_고도_실험.md), 위에서 본 대로 일찍 내려가 오래 머물면 하강 선회에
#: 쓸 고도도 남지 않는다.  LOW_FAR_SPAN_M 으로 3 -> 4 km 를 부드럽게 끈다.
K_LOW, LOW_NEAR_M, LOW_REF_M, LOW_FAR_SPAN_M = 0.0, 3000.0, 150.0, 1000.0   # K_LOW 11-26 밤 PBT 값 (기본 0.2)
SAFE_LO_FT, SAFE_SPAN_FT = 19200.0, 200.0
K_RE, K_KEEP, RE_FAR_M, RE_SPAN_M = 0.0, 0.0, 8000.0, 6500.0
# 11-28 사용자 (s65, 기회주의 56,270 에게 시간초과 체력 판정패 26/64 -- 상대가 앞서자마자 일직선으로 달아남):
#   K_CHASE = 체력이 뒤질 때 (8 km 안) 스텝마다 좁히는 속도 (300 m/s 를 1) 만큼 +, 벌어지면 -.  잠재 함수가 아니다 --
#             체력 차로 잠재 함수 크기를 바꾸면 맞아서 뒤지는 순간 보상이 튄다.  60 초 꽉 좁히면 약 +0.8 (K_RUN 과 같은 크기).
#   W_JUDGED_LOSS = 체력 판정패 (뒤진 채 시간초과) 에 더하는 감점.
K_CHASE, CHASE_REF_MS, W_JUDGED_LOSS = 0.0, 300.0, 0.0   # 판 10.5: 뺌

#: 12-01 바닥 여유 150 ft 올림 (19,150 -> 19,300): 극좌표 바둑판에서 우리 고도 실격 0.1 ~ 1.5 % 판 (teamA_aggro 43 / 2,880), #16 26 판.  되돌림 hunt/backups/reward_v105_plugin_before_floor_1201.py
W_FLOOR, FLOOR_FT, FLOOR_SPAN_FT, PRED_S = 0.0, 19300.0, 150.0, 3.0
#: K_UP 0 (11-26 밤 사용자: "위로 갔을 때 보상을 주다 보니 쓸데없이 위로 갔다가 선회력을 못 쓰고 양력을 잃는다" -- 스텝마다 주는 항이라 보상 해킹).
#: 날개 펴 올려 들어가기 (11-26 사용자: "날개 펴는 거 써먹게, 진입 전에") -- 스텝마다, 교차 진입 전 (다가오는 중 · 1.2 ~ 3.5 km ·
#: 상대가 앞 60 도 안) 에 상대보다 아래에서 날개를 펴 (뱅크 45 도 아래) 올라오는 중 (상승률 > 0) 이면 준다.  오토파일럿이 고도 유지로
#: 계속 당기고 있어 날개를 펴는 순간 피치가 초당 13.5 도 올라 초당 350 ft 로 솟는다 (docs/과뱅크와_고도_실험.md 11 절) -- 위 상대는
#: 기수를 내릴 힘이 과뱅크뿐이라 못 겨눈다.  K_UP 0.006 x 1.5 초 (30 스텝) 꽉 차면 약 0.18 (66k 궤적 384 판: 이 항 0.01 ~ 0.05 판 16 개 승패 평균 +0.63, 0 판 +0.07).
K_UP, UP_FAR_M, UP_FAR_SPAN_M, UP_NEAR_M, UP_NEAR_SPAN_M = 0.0, 3500.0, 800.0, 1200.0, 300.0
UP_ATA, UP_BANK, UP_VZ_FT = math.radians(60.0), math.radians(45.0), 100.0
#: 하강 선회 (11-26 사용자: "올렸다가 내리면서 슬라이드하면 선회율이 커진다").  x512 리플레이 300 판 실측: 선회 중 평균 선회율이
#: 내려가는 중 10.4 ~ 11.5 도/초, 수평 8.4 ~ 10.3, 올라가는 중 6.1 ~ 8.4, 20,000 ft 위에서는 3.6 ~ 5.1 (오토파일럿이 기준 고도로
#: 내려오려고 당김을 줄인다).  -> 고도를 쓰며 상대 쪽으로 도는 스텝에 준다 (스텝마다):
#:   K_DT x [6 km 안] x clamp(하강률 / 50 ft/s, 0, 1) x clamp(선회율 / 10 도/초, 0, 1) x clamp(ATA 줄어든 각속도 / 5 도/초, 0, 1) x 안전
#: 66k 궤적 384 판: K_DT 1e-3 이면 판당 평균 약 0.08 (최대 약 0.46), 이 항 상위 1/3 판 승패 평균 +0.40 · 중간 -0.29 · 하위 -0.13.
#: 올라가는 것은 따로 사지 않는다 -- 내려갈 고도를 만드는 준비라 이 항을 받으려면 저절로 필요하다 (위에 머무는 것은 선회가 떨어져 손해).
K_DT, DT_NEAR_M, DT_VZ_FT, DT_TR_DPS, DT_CLOSE_DPS = 0.0, 6000.0, 50.0, 10.0, 5.0   # 판 10.5: 하강 선회 뺌

#: '달아남' = 내 기수각 > 110 도 & 거리 > 2 km & 거리가 벌어지는 중 & 거의 곧게 (방위 변화 < 6 도/초).
#: RUN_TAU_S 새는 평균이 RUN_FULL 이면 교전 점수 E 를 0 으로 깎는다 (E 는 마지막 10~15 초만 봐서, 벌리다 끝나기 직전에만 돌아오는 꼴을 놓친다).
#: 도주 감점 r_run (11-25 밤 사용자: "앞서 있을 때만" 이 아니라 도주 자체를 깎는다):
#:   달아남이 이어진 시간 T_run 이 RUN_GRACE_S 를 넘으면, 넘은 뒤 RUN_RAMP_S 동안 0 -> K_RUN 으로 올려 스텝마다 뺀다.  체력 앞섬과 상관없다.
#:   교차 뒤 벌렸다가 돌아오는 분리 (곧게 8 초 안) 는 감점이 없다.  끝까지 곧게 달아나면 60 초에 약 -0.8 (11-26 2 배).
#:   T_run 은 달아나지 않는 스텝마다 RUN_RECOVER 배 빠르게 줄어든다 (한두 스텝 흔들려도 0 으로 돌아가지 않게).
RUN_ATA, RUN_MIN_M, RUN_TAU_S, RUN_FULL = math.radians(110.0), 2000.0, 40.0, 0.6
K_RUN, RUN_GRACE_S, RUN_RAMP_S, RUN_RECOVER = 0.0, 8.0, 4.0, 2.0   # 판 10.5: 도주 시간 감점 뺌
#: 방위가 초당 이보다 덜 돌면 '곧게' -- 교수님 규칙 "끝 궤적이 일직선이면 도주, 원을 그리면 교전"
RUN_TURN = math.radians(6.0)

#: 쫓김 감속 습관 (12-02 사용자 "쫓길 때 리드턴하려면 속도를 내리는 걸 배워야 -- - 를 낼 줄 모른다, 보상으로 습관을 임시로 유도해
#: 탐색을 그쪽으로", "관측에서 스폰이 꼬리잡기에서 쫓기고 있을 때로 한정").  실측: 쫓기면 10 초에 +91 ~ +117 kt 가속해 코너 (500 kt)
#: 를 넘긴다 (docs/추격_출발_진단_1202.md).
#:   판 첫 스텝 기하가 관측 판 13 의 '추격 · 쫓김' 칸과 같은 판정 (0.8 ~ 3.5 km · 기수 차 35 도 안 · 상대가 내 뒤 135 도 밖,
#:   `my_observation_v13.classify` 의 3 번) 이면 그 판 내내, 상대가 내 3-9 선 뒤 (내 ATA > 90 도) 이고 내 속도가 BRAKE_V_KT 를 넘을 때
#:   속도 명령이 - 면 스텝마다 +K_BRAKE.  BRAKE_V_KT 아래로는 안 준다 (300 kt 로 무너지면 선회율 6 도/초).  착취자는 plugin 0 이라 Main 만.
K_BRAKE, BRAKE_V_KT = 0.0, 420.0   # 판 21 (12-03 15:30 사용자 "쫓김 뺄 리워드 빼"): 뺌 -- 먼저 가속해 벌리는 D_ACC 와 반대.  전 0.002. 쫓김 3 단계 감속 (아래 순서) -- 상대가 가까이 빠르게 붙을 때만
#: 추격 전용 항은 판 앞부분만 (문턱 근처를 오르내리며 판 내내 모으지 못하게): 감속 처음 30 초, 나머지 처음 60 초
BRAKE_WIN_S, CHASE_WIN_S = 30.0, 60.0
SP_NEAR_LO_M, SP_NEAR_HI_M = 800.0, 3500.0
SP_SAME_HDG, SP_BEHIND, SP_AHEAD = math.radians(35.0), math.radians(180.0 - 45.0), math.radians(45.0)
#: 추격 출발 전용 항 (12-02 사용자) -- 판 첫 스텝 기하가 관측 판 13 의 '추격' 칸 (쫓음 = 2 번, 쫓김 = 3 번) 인 판에서만, 판 내내.
#: 쫓음 "속도를 올려서 적을 계속 에임에 담는 연습, 리드턴 안 되게 조준 범위 안에서 갖고 놀게":
#:   C_AIM    3 km 안 · 내가 상대 3-9 선 뒤 (상대 aa < 90 도) 일 때 조준 품질 (1 - 리드각 / 30 도) -- 사거리 밖에서도 기수를 대고 있게
#:   C_CLOSE  1.2 km 밖 · 리드각 30 도 안 일 때 좁히는 속도 (30 m/s 를 1) -- 가속해 사거리로
#:   C_OVS    3 km 안에서 상대 기수가 나를 45 도 안으로 겨누면 (리드턴 당함 · 오버슈트) 감점
#: 쫓김 -- 12-02 사용자가 고른 방어 순서를 그대로 ("그거를 리워드로 하드코딩"; 벌리기는 뺀다 -- 같은 기체라 끝까지 쫓는 상대는 못 떼고
#: 3 km 넘게 벌리면 도주 시계, 출발 2 km 는 사거리 1.5 km 밖이라 기다릴 시간이 있다):
#:   1 기다리기  D_CORNER  상대가 내 3-9 선 뒤 · 1.8 km 밖 (또는 내가 공격 자리) 일 때 코너 속도 띠 (500 kt 에서 1, +-40 kt 에서 0)
#:               D_OPEN    2.5 km 밖에서 상대가 내 뒤 · 나를 겨누는데 거리가 벌어지면 감점 (달아나기)
#:   2 꺾기      D_TURN    상대 쪽으로 도는 선회율 (10 도/초 를 1) -- 상대가 1.8 km 안 · 내 3-9 선 뒤일 때,
#:                         또는 10 초 지나도 상대가 안 좁혀 올 때 (5 번 마주 보기)
#:               D_ASP     3 km 안에서 상대가 나를 60 도 안으로 겨눌 때 내 꼬리 각 (1 - max(0, cos aa)) -- 상대를 내 옆에 두면 피해 0.15 배
#:   3 감속      K_BRAKE   1.8 km 안 · 상대가 빠르게 붙음 (15 m/s 넘게 좁힘) · 상대가 내 뒤 · 420 kt 넘음 일 때 속도 명령 -
#:   4 꼬리 잡기 D_REV     3 km 안에서 내가 공격 자리 (내 ATA < 45 도 · 상대 ATA > 90 도), 그때는 1 번 코너 속도 띠도 받는다
K_C_AIM, K_C_CLOSE, K_C_OVS = 0.0003, 0.0005, 0.002
K_D_TURN, K_D_ASP, K_D_REV, K_D_CORNER, K_D_OPEN = 0.0008, 0.0005, 0.002, 0.0, 0.001   # 판 21: D_CORNER 뺌 (500 kt 띠가 과뱅크 속도 창 470~500 kt D_SPD 와 어긋남, 전 0.0003)
R_SEQ = (0.02, 0.04, 0.06, 0.15, 0.25)   # 판 21 과뱅크 답지: 단계 1 ~ 5
K_D_BANK, K_D_ROLL, K_D_SINK = 0.001, 0.0, 0.001   # 판 21 과뱅크 길잡이 (D_ROLL 뺌 12-03 15:25: 아무렇게나 흔들어도 롤 속도가 나서 엔트로피 4.2 · 모델 상대 패 428 / 승 146 -- 순서는 D_SEQ 가 맡는다)
K_D_ACC, K_D_SPD, K_D_OVB = 0.0005, 0.0003, 0.002   # 판 21 탈출 기동: 벌리기 · 속도 창 · 과뱅크
D_ESC_R_M = 3000.0   # 탈출 창 몰림 거리 (D_DIVE 의 2.5 km 보다 넓게)
D_ESC_OPEN_M, D_ESC_GO_M, D_ESC_V_LO, D_ESC_V_HI, D_ESC_BANK = 2500.0, 1500.0, 470.0, 500.0, math.radians(100.0)
K_D_SIX, K_D_BEHIND = 0.2, 0.0003   # 판 21: 적 뒤로 가기 한 번 · 머무는 스텝마다
K_D_LT = 0.3   # 판 21: 리드턴 성공 한 번 (격추승 +1.5 의 1/5)
K_D_DIVE, D_DIVE_M, D_DIVE_ATA, D_DIVE_VZ_FT, D_DIVE_SAFE_FT, D_DIVE_SAFE_SPAN = 0.0008, 2500.0, math.radians(60.0), 50.0, 19400.0, 200.0   # 판 21
D_WAIT_M, D_TURN_M, D_OPEN_M, D_FACE_S, D_CLOSE_MS, D_CORNER_KT, D_CORNER_BAND = 1800.0, 1800.0, 2500.0, 10.0, 15.0, 500.0, 40.0   # 꺾기 문턱 2.5 -> 1.8 km (출발 2 km 라 2.5 km 면 기다리기가 없어졌다)
C_CLOSE_MS, C_CLOSE_MIN_M, D_TURN_DPS = 30.0, 1200.0, 10.0
#: 체력 차 항 (12-02 오후 사용자 118 실험 "체력 우위일 때 버티는 게 없다 -- 도망갈 듯 말 듯 돌면 된다", 임시 탐색 유도 -- 모든 출발, Main 만):
#:   H_HOLD  체력이 0.02 넘게 앞설 때, 위협받지 않고 (상대 사거리 1.5 km 밖이거나 상대 기수가 나를 60 도 안으로 못 겨눔)
#:           도주 조건 (3 km 넘음 · 벌어짐 · 상대가 내 3-9 선 뒤 · 상대가 나를 겨눔) 에 안 걸리고 6 km 안이면 스텝마다 +
#:   H_PEN   앞선 채 상대 사격 구역 안 (in_wez) 이거나 정면 교차 (서로 30 도 안 · 3 km 안) 면 감점
#:   T_CLOSE 체력이 0.02 넘게 뒤질 때 8 km 안에서 좁히는 속도 (100 m/s 를 1, 벌어지면 -) -- 118 실험 78 ~ 93 초처럼 등 돌리기 막기
#:   T_AIM   뒤질 때 내 기수가 상대를 60 도 안으로 겨누면 +
K_H_HOLD, K_H_PEN, K_T_CLOSE, K_T_AIM = 0.0003, 0.002, 0.0003, 0.0002
#: 꼬리 WEZ 체류 (12-02 사용자 "꼬리 잡았을 때 WEZ 체류를 늘려야" -> "상대 뒤를 잡았을 때만", 임시 탐색 유도 -- 모든 출발, Main 만):
#:   상대 꼬리 쪽 (상대 aa < 60 도 = 상대 꼬리 방향에서 60 도 안) · 3 km 안 · 내 사격 구역 안 (`in_wez`) 이면 스텝마다
#:   +K_TAIL_WEZ x ln(1 + 연속 체류 초) x (1 - 리드각 / 30 도) -- 사용자 "체류할 때마다 log 함수로 보상 증가": 오래 붙어 있을수록 커지되
#:   점점 덜 늘게.  조건을 벗어나면 연속 체류가 0 으로 (state 11)
K_TAIL_WEZ, TAIL_AA = 0.002, math.radians(60.0)
H_SAFE_ATA, H_FAR_M, T_REF_MS, T_FAR_M = math.radians(60.0), 6000.0, 100.0, 8000.0

_A_TURN = math.exp(-DT / TURN_TAU_S)
_A_POINT = math.exp(-DT / POINT_TAU_S)
_A_RUN = math.exp(-DT / RUN_TAU_S)
GAMMA = None
_NMAX = None
DEBUG = False
LAST = {}


# 12-03 사용자 "방법을 발견한 것 같으니 하드코딩된 리워드 하나하나 떼면서 지켜보자" -- 떼기 목록 파일.
# 이 폴더의 `off.txt` 에 상수 이름을 한 줄에 하나 (# 뒤는 메모) 적으면 그 상수를 0 으로 (튜플 R_SEQ 는 전부 0).
# 상수는 CUDA 그래프에 박히므로 학습을 다시 띄워야 반영된다.  떼는 순서 · 결과는 docs/리눅스_학습_준비_1203.md 9 절.
def _apply_off():
    import pathlib
    f = pathlib.Path(__file__).with_name("off.txt")
    if not f.is_file():
        return []
    done = []
    for line in f.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if not name or name not in globals():
            continue
        v = globals()[name]
        globals()[name] = tuple(0.0 for _ in v) if isinstance(v, tuple) else 0.0
        done.append(name)
    if done:
        print(f"    보상 판 21 떼기 (off.txt): {', '.join(done)}", flush=True)
    return done


OFF = _apply_off()


def init(n, device, dtype):
    global _NMAX, GAMMA
    import autopilot
    import my_network as N
    _NMAX = autopilot.NMaxTable(device, dtype)
    GAMMA = float(N.GAMMA)
    return torch.zeros(n, 21, device=device, dtype=dtype)      # 16 ~ 20 = 과뱅크 답지 (단계 · 방향 · 단계 시간 · 성공 · 시도).  15 = 직전 뱅크 (판 21 과뱅크 길잡이).  14 = 적 뒤로 가기 보상 받음 (판 21).  12 = 쫓김 판에서 몰림을 겪음, 13 = 리드턴 성공 보상 받음 (판 21).  9 = '쫓김' 출발인가, 10 = '쫓음' 출발인가 (판 첫 스텝에 정함), 11 = 꼬리 WEZ 연속 체류 [s]


#: 도주 판정승 표시 문턱: 판 끝 1 - E (교전 점수) 가 이 이상이면 "도주 판정승" (검증 채점 0.5)
FLEE_WIN_AT = 2.0   # 12-02: 옛 규칙 '일직선 도주 판정승 = 무' 표시 끔 (1 - E 는 1 을 넘지 않는다 -- 검증 채점은 엔진 판정 그대로). 전 0.5


def judge_init(n, device):
    return dict(flee_win=torch.zeros(n, device=device, dtype=torch.bool),
                small=torch.zeros(n, device=device, dtype=torch.bool))


def reset(state, keep):
    state.mul_(keep.unsqueeze(-1))


def terms(ctx):
    z = ctx.zero
    f = z.dtype
    one = torch.ones_like(z)
    hp = ctx.hp.to(f)
    oc = ctx.outcome
    ended = (oc != 0)
    eng = ctx.eng
    r = eng["r"][:, 0]
    h_me, h_op = ctx.h[:, 0], ctx.h[:, 1]
    lead = h_me - h_op
    alt_ft = ctx.S[:, :, 2] / FT
    jd = getattr(ctx, "judge", None)

    # --- 교전 점수 E: 내 진행 방위 변화의 새는 적분 (회전) x 싸움 거리, 또는 추격 -------------------
    hd = torch.atan2(ctx.S[:, 0, 6], ctx.S[:, 0, 7])
    seen = (ctx.state[:, 1] >= 1.0).to(f)                      # 판 첫 스텝은 직전 방위가 없다
    d_hd_s = torch.remainder(hd - ctx.state[:, 2] + math.pi, 2.0 * math.pi).sub(math.pi) * seen   # + 오른쪽으로 돎
    d_hd = d_hd_s.abs()
    theta = ctx.state[:, 3] * _A_TURN + d_hd
    point = ctx.state[:, 4] * _A_POINT + (1.0 - _A_POINT) * (eng["ata"][:, 0] < POINT_ATA).to(f)
    e_turn = (theta / TURN_FULL).clamp(0.0, 1.0)
    e_prox = ((ENG_FAR_M - r) / (ENG_FAR_M - ENG_NEAR_M)).clamp(0.0, 1.0)
    e_point = (point / POINT_FULL).clamp(0.0, 1.0)
    e_circle = e_turn * e_prox
    engaged = torch.where(e_circle > e_point, e_circle, e_point)
    opening = (r > ctx.state[:, 5]) & (ctx.state[:, 1] >= 1.0)
    straight = d_hd < RUN_TURN * DT                              # 교차 뒤 되돌아 도는 중(선회)은 달아남이 아니다
    running = ((eng["ata"][:, 0] > RUN_ATA) & (r > RUN_MIN_M) & opening & straight).to(f)
    run_avg = ctx.state[:, 6] * _A_RUN + (1.0 - _A_RUN) * running
    engaged = engaged * (1.0 - (run_avg / RUN_FULL).clamp(0.0, 1.0))
    close_ms = (ctx.state[:, 5] - r) / DT * (ctx.state[:, 1] >= 1.0).to(f)   # 좁히는 속도 m/s (첫 스텝 0)
    ctx.state[:, 5].copy_(r)
    ctx.state[:, 6].copy_(run_avg)
    run_t = torch.where(running > 0.5, ctx.state[:, 7] + DT, (ctx.state[:, 7] - RUN_RECOVER * DT).clamp_min(0.0))
    ctx.state[:, 7].copy_(run_t)
    ctx.state[:, 2].copy_(hd)
    ctx.state[:, 3].copy_(theta)
    ctx.state[:, 4].copy_(point)

    # --- 판정 규칙 (판 끝 스텝) -----------------------------------------------------------------
    # 체력 판정 = 승패로 끝났는데 둘 다 살아 있고 둘 다 고도 띠 안 (격추 · 실격이 아닌 것)
    # 12-02: 체력 판정은 **시간이 다 된 판만** -- 시간 전에 둘 다 살아 끝난 판은 도주 실격 (학습자 도주 패 · 상대 도주 승, `combat.FOE_FLEE_WIN`)
    # 이라 판정승 (+0.7) · 0.02 이하 무승부가 아니라 격추와 같은 결판 (+1.5 / -1) 으로 친다.  전에는 상대 도주 실격승이 체력이 같으면 무승부 -1 이었다
    at_timeout = ctx.state[:, 1] >= (_T_MAX_S / DT - 2.0)
    judged = ((oc == KILL) | (oc == DIED)) & (h_me > 0.0) & (h_op > 0.0) & at_timeout
    if ALT_BAND_FT:
        in_band = (alt_ft - ALT_REF_FT).abs() <= ALT_BAND_FT
        judged = judged & in_band[:, 0] & in_band[:, 1]
    small = judged & (lead.abs() <= MARGIN)                   # 교수님 match.py 에서는 무승부
    r_margin = W_WIN * (torch.where(small & (oc == DIED), one, z) - torch.where(small & (oc == KILL), one, z))
    r_draw = -W_DRAW * ((oc == MUTUAL) | (oc == TIMEOUT) | small).to(f)
    r_flee = -W_FLEE * (1.0 - engaged) * (judged & ~small & (oc == KILL)).to(f)
    r_jl = -W_JUDGED_LOSS * (judged & ~small & (oc == DIED)).to(f)          # 체력 판정패 (뒤진 채 시간초과) 추가 감점
    r_kb = W_KILL_BONUS * ((oc == KILL) & ~judged).to(f)                    # 판 10.5: 격추 · 상대 실격으로 이긴 판 +0.2
    r_tw = -W_TIMEOUT_WIN * (judged & ~small & (oc == KILL)).to(f)          # 판 10.5: 체력 판정승 -0.15
    if jd is not None:
        jd["small"].copy_(small)
        jd["flee_win"].copy_(judged & ~small & (oc == KILL) & ((1.0 - engaged) >= FLEE_WIN_AT))

    # --- 잠재 함수 -------------------------------------------------------------------------------
    v = torch.sqrt((ctx.S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)                  # (B, 2) m/s
    nm = _NMAX((v / KT_TO_MS).reshape(-1), alt_ft.reshape(-1)).reshape(-1, 2)
    om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v                   # 최대 선회율 rad/s
    # (1) 선착 조준 -- 1.5 km 안은 사격 판정 그대로 리드각, 2.5 km 밖은 기수각
    s = ((LEAD_IN_M - eng["r"]) / LEAD_BLEND_M).clamp(0.0, 1.0)
    ang = eng["ata"] + s * (eng["ata_lead"] - eng["ata"])
    t_aim = (ang - CONE) / om.clamp(min=1e-3)
    phi = K_AIM * (r <= NEAR_M).to(f) * torch.tanh((t_aim[:, 1] - t_aim[:, 0]) / AIM_TAU)
    # (2) 아래로 들어가기
    dz = ctx.S[:, 1, 2] - ctx.S[:, 0, 2]
    safe = ((alt_ft[:, 0] - SAFE_LO_FT) / SAFE_SPAN_FT).clamp(0.0, 1.0)
    phi = phi + K_LOW * ((LOW_NEAR_M + LOW_FAR_SPAN_M - r) / LOW_FAR_SPAN_M).clamp(0.0, 1.0) * safe * (dz / LOW_REF_M).clamp(0.0, 1.0)
    # (3) 싸움 거리 -- 못 앞섰으면 다시 붙기 (K_RE), 앞섰으면 떠나지 않기 (K_KEEP)
    tail = (((eng["ata"][:, 1] - CTRL_OPP_LO) / CTRL_OPP_SPAN).clamp(0.0, 1.0)
            * ((CTRL_MY_ATA - eng["ata"][:, 0]) / CTRL_MY_ATA).clamp(0.0, 1.0)
            * ((r - TAIL_R_MIN) / (TAIL_R_IN - TAIL_R_MIN)).clamp(0.0, 1.0)
            * ((TAIL_R_FAR - r) / (TAIL_R_FAR - TAIL_R_HOLD)).clamp(0.0, 1.0))
    phi = phi + torch.where(lead > MARGIN, K_TAIL_LEAD * one, K_TAIL * one) * tail
    k_prox = torch.where(lead <= MARGIN, K_RE * one, K_KEEP * one)
    phi = phi + k_prox * ((RE_FAR_M - r) / RE_SPAN_M).clamp(0.0, 1.0)
    phi_next = torch.where(ended, z, phi)
    r_phi = (GAMMA * phi_next - ctx.state[:, 0]) * hp
    ctx.state[:, 0].copy_(phi_next)

    # --- 바닥 여유 -------------------------------------------------------------------------------
    vz_ft = ctx.S[:, 0, 8] / FT
    alt_p = alt_ft[:, 0] + PRED_S * vz_ft.clamp(max=0.0)
    r_floor = -W_FLOOR * ((FLOOR_FT - alt_p) / FLOOR_SPAN_FT).clamp(0.0, 1.0) * hp
    r_chase = K_CHASE * (close_ms / CHASE_REF_MS).clamp(-1.0, 1.0) * (lead < -MARGIN).to(f) * (r < RE_FAR_M).to(f) * hp
    r_run = -K_RUN * running * ((run_t - RUN_GRACE_S) / RUN_RAMP_S).clamp(0.0, 1.0) * hp
    # --- 날개 펴 올려 들어가기 (진입 전) ---------------------------------------------------------------
    closing = (~opening & (ctx.state[:, 1] >= 1.0)).to(f)
    win_r = ((UP_FAR_M - r) / UP_FAR_SPAN_M).clamp(0.0, 1.0) * ((r - UP_NEAR_M) / UP_NEAR_SPAN_M).clamp(0.0, 1.0)
    level = ((torch.cos(ctx.S[:, 0, 3].abs().clamp(max=math.pi)) - math.cos(UP_BANK)) / (1.0 - math.cos(UP_BANK))).clamp(0.0, 1.0)
    climb = (vz_ft / UP_VZ_FT).clamp(0.0, 1.0)
    ahead = (eng["ata"][:, 0] < UP_ATA).to(f)
    tr_dps = d_hd / DT * (180.0 / math.pi)
    ata = eng["ata"][:, 0]
    close_dps = (ctx.state[:, 8] - ata) / DT * (180.0 / math.pi) * seen
    ctx.state[:, 8].copy_(ata)
    r_dturn = (K_DT * (r <= DT_NEAR_M).to(f) * ((-vz_ft) / DT_VZ_FT).clamp(0.0, 1.0) * (tr_dps / DT_TR_DPS).clamp(0.0, 1.0)
               * (close_dps / DT_CLOSE_DPS).clamp(0.0, 1.0) * safe * hp)
    r_up = K_UP * closing * win_r * (dz / LOW_REF_M).clamp(0.0, 1.0) * level * climb * ahead * hp

    # --- 쫓김 감속 습관 (12-02) -------------------------------------------------------------------
    dxh, dyh = ctx.S[:, 1, 0] - ctx.S[:, 0, 0], ctx.S[:, 1, 1] - ctx.S[:, 0, 1]
    r_h = torch.sqrt(dxh * dxh + dyh * dyh)
    a_brg = torch.atan2(dxh, dyh) - ctx.S[:, 0, 5]
    brg = torch.atan2(torch.sin(a_brg), torch.cos(a_brg)).abs()
    a_rel = ctx.S[:, 1, 5] - ctx.S[:, 0, 5]
    rel = torch.atan2(torch.sin(a_rel), torch.cos(a_rel)).abs()
    near_same = (r_h > SP_NEAR_LO_M) & (r_h < SP_NEAR_HI_M) & (rel < SP_SAME_HDG)
    chased_now = (near_same & (brg > SP_BEHIND)).to(f)
    chasing_now = (near_same & (brg < SP_AHEAD)).to(f)
    first = (ctx.state[:, 1] < 0.5).to(f)
    chased_ep = first * chased_now + (1.0 - first) * ctx.state[:, 9]
    chasing_ep = first * chasing_now + (1.0 - first) * ctx.state[:, 10]
    ctx.state[:, 9].copy_(chased_ep)
    ctx.state[:, 10].copy_(chasing_ep)
    ata_me, ata_op = eng["ata"][:, 0], eng["ata"][:, 1]
    behind = (ata_me > 0.5 * math.pi).to(f)                     # 상대가 내 3-9 선 뒤
    cmd = getattr(ctx, "cmd", None)
    if cmd is not None and K_BRAKE:
        fast = (v[:, 0] > BRAKE_V_KT * KT_TO_MS).to(f)
        closing_fast = (eng["r_dot"][:, 0] < -D_CLOSE_MS).to(f)
        r_brake = (K_BRAKE * chased_ep * behind * fast * (cmd < 0.0).to(f) * (r < D_WAIT_M).to(f) * closing_fast
                   * (ctx.state[:, 1] < CHASE_WIN_S / DT).to(f) * hp)
    else:
        r_brake = z
    in3 = (r < 3000.0).to(f)
    # 쫓음
    lead_q = (1.0 - eng["ata_lead"][:, 0] / CONE).clamp(0.0, 1.0)
    on_tail = (eng["aa"][:, 0] < 0.5 * math.pi).to(f)
    r_c_aim = K_C_AIM * lead_q * on_tail * in3
    r_c_close = (K_C_CLOSE * ((-eng["r_dot"][:, 0]) / C_CLOSE_MS).clamp(0.0, 1.0) * (r > C_CLOSE_MIN_M).to(f)
                 * (eng["ata_lead"][:, 0] < CONE).to(f))
    r_c_ovs = -K_C_OVS * (ata_op < SP_AHEAD).to(f) * in3
    win = (ctx.state[:, 1] < CHASE_WIN_S / DT).to(f)
    r_chasing = chasing_ep * (r_c_aim + r_c_close + r_c_ovs) * win * hp
    # 쫓김
    t_s = ctx.state[:, 1] * DT
    into = ((d_hd_s * eng["ata_signed"][:, 0]) > 0.0).to(f)               # 상대가 있는 쪽으로 돈다
    not_closing = (eng["r_dot"][:, 0] > -5.0).to(f)
    turn_gate = torch.maximum(behind * (r < D_TURN_M).to(f), (t_s > D_FACE_S).to(f) * not_closing * (ata_me > SP_AHEAD).to(f))
    r_d_turn = K_D_TURN * (d_hd / DT / math.radians(D_TURN_DPS)).clamp(0.0, 1.0) * into * turn_gate
    offensive = (ata_me < SP_AHEAD).to(f) * (ata_op > 0.5 * math.pi).to(f) * in3
    corner_gate = torch.maximum(behind * (r > D_WAIT_M).to(f), offensive)
    r_d_corner = K_D_CORNER * (1.0 - ((v[:, 0] / KT_TO_MS - D_CORNER_KT).abs() / D_CORNER_BAND).clamp(0.0, 1.0)) * corner_gate
    r_d_open = -K_D_OPEN * (r > D_OPEN_M).to(f) * (eng["r_dot"][:, 0] > 0.0).to(f) * behind * (ata_op < 0.5 * math.pi).to(f)
    r_d_asp = K_D_ASP * (1.0 - torch.cos(eng["aa"][:, 1]).clamp_min(0.0)) * (ata_op < math.radians(60.0)).to(f) * in3
    r_d_rev = K_D_REV * offensive
    dive_safe = ((alt_ft[:, 0] - D_DIVE_SAFE_FT) / D_DIVE_SAFE_SPAN).clamp(0.0, 1.0)
    r_d_dive = (K_D_DIVE * behind * (ata_op < D_DIVE_ATA).to(f) * (r < D_DIVE_M).to(f) * ((-vz_ft) / D_DIVE_VZ_FT).clamp(0.0, 1.0)
                * (d_hd / DT / math.radians(D_TURN_DPS)).clamp(0.0, 1.0) * into * dive_safe)
    r_chased = chased_ep * (r_d_turn + r_d_asp + r_d_rev + r_d_corner + r_d_open + r_d_dive) * win * hp
    pinned = behind * (ata_op < D_DIVE_ATA).to(f) * (r < D_DIVE_M).to(f)
    was_pinned = torch.maximum(ctx.state[:, 12], pinned * chased_ep)
    lt_now = chased_ep * (ctx.state[:, 12] > 0.5).to(f) * offensive * (ctx.state[:, 13] < 0.5).to(f)
    r_d_lt = K_D_LT * lt_now * hp
    ctx.state[:, 12].copy_(was_pinned)
    ctx.state[:, 13].copy_(torch.maximum(ctx.state[:, 13], lt_now))
    six = (eng["aa"][:, 0] < 0.5 * math.pi).to(f) * in3                # 내가 상대 3-9 선 뒤 · 3 km 안
    six_now = chased_ep * (ctx.state[:, 12] > 0.5).to(f) * six * (ctx.state[:, 14] < 0.5).to(f)
    r_d_six = K_D_SIX * six_now * hp
    r_d_behind = K_D_BEHIND * chased_ep * (ctx.state[:, 12] > 0.5).to(f) * six * win * hp
    ctx.state[:, 14].copy_(torch.maximum(ctx.state[:, 14], six_now))
    v_kt = v[:, 0] / KT_TO_MS
    acc_cmd = (cmd > 0.0).to(f) if cmd is not None else z
    r_d_acc = K_D_ACC * chased_ep * pinned * (r < D_ESC_OPEN_M).to(f) * acc_cmd * (eng["r_dot"][:, 0] > 0.0).to(f) * win * hp
    pinned_esc = behind * (ata_op < D_DIVE_ATA).to(f) * (r < D_ESC_R_M).to(f)
    esc = chased_ep * pinned_esc * (r > D_ESC_GO_M).to(f) * win * hp
    phi_abs = ctx.S[:, 0, 3].abs()
    dphi = torch.remainder(ctx.S[:, 0, 3] - ctx.state[:, 15] + math.pi, 2.0 * math.pi).sub(math.pi) * seen
    ctx.state[:, 15].copy_(ctx.S[:, 0, 3])
    r_d_bank = K_D_BANK * esc * ((phi_abs - math.radians(70.0)) / math.radians(35.0)).clamp(0.0, 1.0) * dive_safe
    r_d_roll = K_D_ROLL * esc * (dphi.abs() / DT / math.radians(90.0)).clamp(0.0, 1.0)
    r_d_sink = K_D_SINK * esc * ((-vz_ft) / 100.0).clamp(0.0, 1.0) * dive_safe
    # --- 과뱅크 답지 (단계 기계, 판마다 reset 으로 0) ---
    ph, sd, tm, nc, na = ctx.state[:, 16], ctx.state[:, 17], ctx.state[:, 18] + DT, ctx.state[:, 19], ctx.state[:, 20]
    phd = ctx.S[:, 0, 3] * (180.0 / math.pi)                       # 뱅크 [도], 부호 있음
    ps = phd * sd                                                  # s 쪽 기준 뱅크
    g_seq = chased_ep * win * hp * (r < 4000.0).to(f)
    e0, e1, e2, e3, e4, e5 = [(ph == k) for k in range(6)]
    go1 = e0 & (phd.abs() > 76.0)
    sd_n = torch.where(go1, torch.sign(phd), sd)
    ps_n = phd * sd_n
    ok1 = e1 & (ps_n >= 70.0) & (tm >= 0.4)
    bad1 = e1 & (ps_n < 70.0)
    ok2 = e2 & (ps_n <= -60.0)
    bad2 = e2 & ~ok2 & (tm > 2.5)
    ok3 = e3 & (ps_n >= 85.0)
    bad3 = e3 & ~ok3 & (tm > 2.0)
    ok4 = e4 & (ps_n >= 100.0)
    bad4 = e4 & ~ok4 & ((tm > 1.5) | (ps_n < 60.0))
    ok5 = e5 & (ps_n < 88.0) & (vz_ft < -50.0)
    bad5 = e5 & ~ok5 & (tm > 6.0)
    tries_ok = (na < 3.0).to(f)
    wins_ok = (nc < 2.0).to(f)
    r_d_seq = g_seq * (R_SEQ[0] * ok1.to(f) * tries_ok + R_SEQ[1] * ok2.to(f) * tries_ok + R_SEQ[2] * ok3.to(f) * tries_ok
                       + (R_SEQ[3] * ok4.to(f) + R_SEQ[4] * ok5.to(f)) * wins_ok * dive_safe)
    adv = ok1 | ok2 | ok3 | ok4 | go1
    ph_n = torch.where(go1, one, ph)
    ph_n = torch.where(ok1, 2.0 * one, ph_n)
    ph_n = torch.where(ok2, 3.0 * one, ph_n)
    ph_n = torch.where(ok3, 4.0 * one, ph_n)
    ph_n = torch.where(ok4, 5.0 * one, ph_n)
    ph_n = torch.where(ok5 | bad1 | bad2 | bad3 | bad4 | bad5, z, ph_n)
    ctx.state[:, 16].copy_(ph_n)
    ctx.state[:, 17].copy_(sd_n)
    ctx.state[:, 18].copy_(torch.where(adv | ok5 | bad1 | bad2 | bad3 | bad4 | bad5, z, tm))
    ctx.state[:, 19].copy_(nc + ok5.to(f))
    ctx.state[:, 20].copy_(na + ok1.to(f))
    r_d_spd = K_D_SPD * esc * ((v_kt >= D_ESC_V_LO) & (v_kt <= D_ESC_V_HI)).to(f)
    r_d_ovb = K_D_OVB * esc * (ctx.S[:, 0, 3].abs() > D_ESC_BANK).to(f) * dive_safe
    # 체력 차 (앞서면 버티기 · 뒤지면 따라붙기)
    leading = (lead > MARGIN).to(f)
    trailing = (lead < -MARGIN).to(f)
    not_threat = torch.maximum((r > 1500.0).to(f), (ata_op > H_SAFE_ATA).to(f))
    fleeing = (r > 3000.0) & (eng["r_dot"][:, 0] > 0.0) & (ata_me > 0.5 * math.pi) & (ata_op < 0.5 * math.pi)
    headon = (ata_me < CONE) & (ata_op < CONE) & (r < 3000.0)
    r_h_hold = K_H_HOLD * not_threat * (~fleeing).to(f) * (r < H_FAR_M).to(f)
    r_h_pen = -K_H_PEN * (eng["in_wez"][:, 1] | headon).to(f)
    r_t_close = K_T_CLOSE * ((-eng["r_dot"][:, 0]) / T_REF_MS).clamp(-1.0, 1.0) * (r < T_FAR_M).to(f)
    r_t_aim = K_T_AIM * (ata_me < H_SAFE_ATA).to(f)
    r_hold = leading * (r_h_hold + r_h_pen) * hp
    r_trail = trailing * (r_t_close + r_t_aim) * hp
    on_tail6 = (eng["aa"][:, 0] < TAIL_AA).to(f) * in3
    tw_on = on_tail6 * eng["in_wez"][:, 0].to(f)
    dwell = tw_on * (ctx.state[:, 11] + DT)                        # 연속 체류 [s] -- 벗어나면 0
    ctx.state[:, 11].copy_(dwell)
    r_tail_wez = K_TAIL_WEZ * tw_on * torch.log1p(dwell) * lead_q * hp

    ctx.state[:, 1].add_(1.0)
    if DEBUG:
        LAST.clear()
        LAST.update(margin=r_margin, draw=r_draw, flee=r_flee, jl=r_jl, kb=r_kb, tw=r_tw, chase=r_chase, phi=r_phi, floor=r_floor, run=r_run, up=r_up, dturn=r_dturn,
                    brake=r_brake, chasing=r_chasing, chased=r_chased,
                    c_aim=chasing_ep * r_c_aim * win * hp, c_close=chasing_ep * r_c_close * win * hp, c_ovs=chasing_ep * r_c_ovs * win * hp,
                    d_turn=chased_ep * r_d_turn * win * hp, d_asp=chased_ep * r_d_asp * win * hp, d_rev=chased_ep * r_d_rev * win * hp,
                    d_corner=chased_ep * r_d_corner * win * hp, d_dive=chased_ep * r_d_dive * win * hp, d_lt=r_d_lt, d_six=r_d_six, d_behind=r_d_behind, d_acc=r_d_acc, d_spd=r_d_spd, d_ovb=r_d_ovb, d_bank=r_d_bank, d_roll=r_d_roll, d_sink=r_d_sink, d_seq=r_d_seq, d_open=chased_ep * r_d_open * win * hp,
                    tail_wez=r_tail_wez, h_hold=leading * r_h_hold * hp, h_pen=leading * r_h_pen * hp, t_close=trailing * r_t_close * hp, t_aim=trailing * r_t_aim * hp,
                    _engaged=engaged, _e_turn=e_turn, _e_prox=e_prox, _e_point=e_point, _chased=chased_ep, _chasing=chasing_ep)
    return (r_margin + r_draw + r_flee + r_jl + r_kb + r_tw + r_chase + r_phi + r_floor + r_run + r_up + r_dturn + r_brake
            + r_chasing + r_chased + r_hold + r_trail + r_tail_wez + r_d_lt + r_d_six + r_d_behind + r_d_acc + r_d_spd + r_d_ovb + r_d_bank + r_d_roll + r_d_sink + r_d_seq)

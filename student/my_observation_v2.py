"""관측 v2 -- 의 "좌표계에 담은 벡터" 구조를 우리 규칙으로 옮기고, 서버 9 값에서
재구성할 수 있는 것을 전부 넣은 것.  343 차원.

v1(`my_observation`, 49 채널 x 4 프레임 스택)과 **나란히** 둔다.  v1 은 한 글자도
안 바꿨다.  어느 판을 쓰는지는 관측이 아니라 `my_network` 가 정한다 --
새 실행은 `my_network.OBS_VERSION`, 이어받기·채점은 체크포인트에 적힌 `obs_version`.
v2 는 **프레임 스택이 없다** (`my_network.frame_stack(2) == 1`): 시간 미분(각속도·
가속도·선회율)과 직전 행동을 관측 안에 직접 넣었으므로 쌓아서 차분을 읽힐 이유가 없다.

    [  0,  41)  스칼라 41        좌표계와 무관하거나 지면 기준인 값
    [ 41, 182)  벡터 성분 141    벡터 9 개 x 좌표계 6 개에서 뜻 없는 칸을 뺀 것
    [182, 202)  행동 이력 20     직전 10 수 x (기수 델타 / 30, 속도 델타 / 20), 최근 것이 앞
    [202, 223)  v1 전술 21       v1 채널 중 v2 에 같은 물리량이 없는 것 (v1 코드 그대로)
    [223, 232)   스칼라 9  조준 정밀도 · 사거리 창 여유 · 순간 피해 · 추격 점수 · 고도 여유
    [232, 266)  물리 재구성 34   G 미터 · 선회 반경 · Ps · 접근 시간 · 1/2 초 뒤 위치 · 고도 목표 오차
    [266, 325)  자세 벡터 59     기수·양력 방향(나, 상대) x 좌표계 5 개
    [325, 343)  기억 18          신호 9 개의 지수이동평균 x 시간상수 (0.5, 2) 초

앞 192 칸(스칼라 · 벡터 · 최근 5 수)은 처음 만든 판 그대로다.  기억 블록은 순환망
대신 넣은 "값싼 기억" 이다 (`MEM_SIGNALS`).

## 입력은 v1 과 같다 -- 서버 9 개뿐

기체당 `x, y, h, phi, theta, psi, vx, vy, vz` 와 우리가 재구성한 값(체력·조준시간·
오토파일럿 목표·직전 행동·직전 자세와 속도·판 첫 고도)만 읽는다.
`test/test_observation_v2.py::test_uses_only_the_nine_server_values` 가 부족해도
초과해도 실패시킨다.  **각속도 `p, q, r` 과 하중배수 `nx, ny, nz` 는 로컬 시뮬에는
있지만 실제 교전 서버에서 0 이라 못 쓴다** -- 그래서 자세의 시간차분(log-SO3)과
속도의 시간차분(가속도 -> 비력 -> G 미터)으로 만든다.
`test/validate_observation.py --obs 2` 가 둘을 시뮬의 진짜 값에 대 본다.

## 프레임 규약도 v1 과 같다

위치·속도는 ENU 로 들어와 NED 로 뒤집고(`[y, x, -h]`, `[vy, vx, -vz]`), 각도는 NED
그대로다 (`docs/관측_구현.md`).  **무기 모델에 닿는 값은 환경의 기수벡터**
`(sin psi, cos psi, sin theta)` (ENU, 단위벡터 아님) 로 잰다 -- ATA · AA · WEZ 여유 ·
체력 · 조준시간 · 순간 피해 · 조준 정밀도 · lift_align/lift_side.  **좌표계(body 등)는
진짜 자세로 만든다** (log-SO3 가 진짜 회전행렬을 요구한다).  둘의 차이는 피치에서만
나고, 고도를 잠근 이 과제에서는 1 도 안쪽이다.

## 빼는 것 -- 절대 방위, 절대 위치, 연료, 무게

  * 절대 방위(yaw): 정책이 스폰 방위를 외우면 시작 배치가 바뀌는 순간 무너진다 (v1 규칙).
    의 "world" 좌표계 대신 **내 기수 수평 좌표계**(x = 내 수평 기수, z = 아래).
  * 절대 위치: 경기장 반경 50 km 는 판 안에 닿지 않는다 (`wvr/envs/base.ARENA_R`).
  * 연료: 우리 환경의 연료는 늘기만 하고(급유 램프) 서버가 주지도 않는다.
  * 추정 무게: 그 급유 램프(`jsbsim_f16.py:114`)는 원본 저장소 이슈 #1 에 결함으로 올라가
    있다 -- 고쳐지면 무게가 고정되므로 램프 식을 박으면 그때 틀린 값이 된다.  무게가
    시간에 따라 변하는 동안은 `t_remaining` 으로 망이 짐작한다.

## 판의 첫 스텝

채점기는 `reset()` 을 안 부른다 -- 새 판은 위치 점프(한 스텝에 `5 x 335 x dt` m
이상)로 스스로 감지한다 (v1 과 같다).  판의 첫 관측에서는 **이력 채널이 0** 이다
(`FIRST_ZERO_IDX`: 각속도 · 가속도 · 행동 이력 · v1 의 선회율 둘 · 상대 가감속 · 조준각
변화율 둘 · 기억 18).  그것에서 파생되는 값(G 미터 · 선회 반경 · Ps · 1/2 초 뒤 위치)은 가속도 0 을
넣은 값이 된다 -- 등속 비행으로 읽힌다 (G 미터는 0 이 아니라 등속일 때의 값, 수평이면 1 g).
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.core.envelope import H0_FT, V_MAX_KT, V_MIN_KT
from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.envs.base import ALT_FLOOR_FT

import my_observation as V1
# 무기 상수와 v1 눈금은 **v1 에서 가져온다** -- 환경과의 수동 동기를 한 곳에서만 한다.
from my_observation import (CLOSURE_REF_MS, CMD_HDG_REF_DEG, CMD_SPD_REF_KT,
                            ENERGY_REF_M, FLAT_DAMAGE, G_MS2, LIFT_EPS,
                            MUZZLE_MS, R_REF_M, TIME_TAU_S, TRACK_LOCK_S,
                            V_HI_MS, V_LO_MS, V_REF_MS, WEZ_CONE_DEG,
                            WEZ_R_MAX_M, WEZ_R_MIN_M, action_deltas)
from my_env_config import Task

VERSION = 2
FT_M = 0.3048

# ---------------------------------------------------------------- 눈금
#
# 전부 **우리 환경에서 잰 범위**로 정했다 (대회 환경 `Task`·ABEAM, ace 대 ace 와
# 각속도 4 rad/s, 가속도 150)은 그쪽 기체·고도 개방 과제의 것이라 옮기지 않는다.
# tanh 는 드물게 크게 튀는 값(오토파일럿이 롤을 뒤집는 순간 등)을 벽에 붙이지 않고
# 매끄럽게 누르려는 것이다.

#: 기체 속도 벡터 [m/s].  **선형**.  포락선 최대 650 kt = 334 m/s 가 0.95 라
#: 잘리지 않는다 (실측 최대 305 m/s = 0.87).
VEL_REF_MS = 350.0
#: 상대속도 벡터 [m/s].  tanh.  실측 |상대속도| 중앙 376, 최대 516 m/s (ABEAM 은 기수가
#: 반대라 스치며 지나간다).  꼬리 추격의 수십 m/s 도 같은 눈금에 있어야 해서 선형
#: (/600) 대신 tanh 로 눌렀다 -- 30 m/s 가 0.10, 190 m/s 가 0.56, 490 m/s 가 0.93.
REL_VEL_REF_MS = 300.0
#: body 각속도 [rad/s].  tanh.  축마다 크기가 크게 다르다: 롤 p 는 p90 0.93 · 최대
#: 3.4 rad/s, 피치 q 는 중앙 0.15 · 최대 0.57, 요 r 은 p99 0.27 · 최대 0.58.  한 벡터라
#: 눈금은 하나여야 하므로 (좌표계를 돌리면 성분이 섞인다) q · r 이 선형 구간에 남고
#: p 가 p90 에서 0.73 이 되는 1.0 을 골랐다.
RATE_REF_RAD_S = 1.0
#: 가속도 [m/s^2].  tanh.  실측 |가속도| 중앙 27 (약 3 g 선회), p99 56, 최대 63.
#: 수평 성분 중앙 15 가 0.36, p90 36 이 0.72, 최대 60 이 0.91.
ACC_REF_MS2 = 40.0
#: 받음각·옆미끄럼각 [deg].  tanh.  실측 받음각 중앙 11 · 최대 21 도, 옆미끄럼 중앙
#: 2.4 · 최대 9.3 도.  v1 의 선형 눈금(15 / 10)과 원점 기울기가 같다.
ALPHA_REF_DEG = 15.0
BETA_REF_DEG = 10.0

#: G 미터 [g].  비력(가속도 - 중력)을 자기 body 로 본 **하중배수** `n = (f_x, f_y, -f_z) / g`
#: -- 시뮬의 `nx, ny, nz` 와 같은 규약이다 (수평 비행 (0, 0, +1), 당기면 nz 가 커진다).
#: 실측 (시뮬 값과 대조, 1 만 4 천 표본): nx 평균 0.64 · 최대 1.17 (받음각만큼 양력이
#: body x 로 기울어 늘 + 다), ny p90 0.24 · 최대 0.95, nz 중앙 3.2 · 최대 6.5.  좌표계
#: 하나(body)에만 넣으므로 축마다 눈금이 달라도 된다.  tanh.
G_REF_X, G_REF_Y, G_REF_Z = 1.0, 0.5, 4.0
#: 선회 반경 눈금 [m].  채널은 `(k - 1) / (k + 1)`, `k = R_REF / 반경` -- 직진 -1,
#: 반경 1,500 m (사거리 끝 = 코너 선회 반경 근처) 가 0, 급선회가 +1 쪽.  곡률로
#: 계산하므로 직진에서 발산하지 않는다.  실측 반경 중앙 1,609 m.
TURN_R_REF_M = 1500.0
#: 비에너지 변화율 Ps = 상승률 + v.a / g [m/s].  tanh.  실측 |Ps| 중앙 31, p90 125,
#: p99 228 -- 150 이면 0.20 / 0.68 / 0.91.
PS_REF_MS = 150.0
#: 접근 시간의 역수 `-거리변화율 / 거리` [1/s] 에 곱하는 시간 [s].  tanh.  실측 |값|
#: 중앙 0.044, p90 0.23, p99 0.85 -- 3 초면 0.13 / 0.60 / 0.99.  거리/접근율을 그대로
#: 쓰지 않는 이유: 접근율이 0 을 지날 때 무한으로 튄다.  역수는 연속이다.
TTC_REF_S = 3.0
#: 최근접 시각 [s].  tanh.  음수면 이미 지나쳤다.  실측 |값| 중앙 5.6, p90 18.
TCPA_REF_S = 10.0
#: 내 오토파일럿 고도 목표 오차 [m] (목표 - 지금, + 면 가라앉았다).  tanh.  실측 |값|
#: 중앙 7, p90 18, 최대 32 m (대회 환경 CPU 판) -- 30 m 면 0.23 / 0.55 / 0.79.  더 크게
#: 가라앉는 판(`docs/고도_유지가_깨지는_조건.md`)은 1 로 붙는데, 그것이 경보다.
ALT_ERR_REF_M = 30.0
#: 바닥까지의 고도 여유 눈금 [m] -- 스폰 고도(20,000 ft)에서 바닥(4,500 ft)까지.
#: 스폰에서 tanh(1) = 0.76, 바닥에서 0.
ALT_MARGIN_REF_M = (H0_FT - ALT_FLOOR_FT) * FT_M
ALT_FLOOR_M = ALT_FLOOR_FT * FT_M
#: 30 도라 폭을 원뿔 자체로 둔다 -- 15 도에서 0.56, 원뿔 끝 30 도에서 -0.26.
AIM_WIDTH_DEG = WEZ_CONE_DEG
PURSUIT_ATA_DEG = WEZ_CONE_DEG
PURSUIT_RANGE_M = 2.0 * WEZ_R_MAX_M
#: 1 / 2 초 뒤 위치 예측의 지평 [s].
PRED_HORIZONS_S = (1.0, 2.0)

#: 기억 블록 -- 지수이동평균의 시간상수 [s].  `a = 1 - exp(-dt / tau)`.
MEM_TAUS_S = (0.5, 2.0)
#: 기억 블록 신호와 눈금 (tanh(평균 / 눈금)).  값은 순간값 채널과 같은 단위다.
#:   opp_turn   상대 선회율 [deg/s]  (v1 4 점 후방차분, 안의 v1 `opp_turn`)
#:   opp_nz     상대 하중배수 nz [g] (C 블록 G 미터와 같은 식)
#:   ata_rate   내 / 상대 ATA 변화율 [deg/s] (안의 v1 `ata_rate`).  AA 변화율은 따로 안
#:              넣는다 -- 환경 정의로 AA = 180 - 상대 ATA 라 상대 ATA 변화율의 부호만
#:              바꾼 값이다
#:   los_rate   시선각속도 내 body 오른쪽 / 아래 [rad/s]
#:   range_rate 거리 변화율 [m/s]
#:   ps         내 / 상대 비에너지 변화율 [m/s]
MEM_SIGNALS = (("opp_turn", 10.0), ("opp_nz", 4.0), ("ata_rate_own", 20.0),
               ("ata_rate_opp", 20.0), ("los_rate_right", 0.15),
               ("los_rate_down", 0.15), ("range_rate", 250.0),
               ("ps_own", 150.0), ("ps_opp", 150.0))

#: 행동 이력 길이와 눈금.  행동 격자가 +-30 도 / +-20 kt 이므로 한 칸이 +-1 이다.
HIST_LEN = 10
HIST_HDG_REF_DEG = 30.0
HIST_SPD_REF_KT = 20.0

# ---------------------------------------------------------------- 채널 이름

SCALARS = (
    "own_speed", "opp_speed",
    "range", "range_rate",
    "ata_sin", "ata_cos",                # 환경 기수벡터 기준 (무기 모델과 같다)
    "aa_sin", "aa_cos",                  # 환경 정의: 상대 꼬리에서 본 내 방향
    "los_az_sin", "los_az_cos",          # 내 body 에서 본 상대 방위
    "los_el_sin", "los_el_cos",          # 내 body 에서 본 상대 올려본각
    "alpha_own", "beta_own", "alpha_opp", "beta_opp",
    "own_roll_sin", "own_roll_cos", "own_pitch_sin", "own_pitch_cos",
    "opp_roll_sin", "opp_roll_cos", "opp_pitch_sin", "opp_pitch_cos",
    "own_vbank_sin", "own_vbank_cos",    # 속도축 뱅크 = 양력 벡터의 기울기
    "opp_vbank_sin", "opp_vbank_cos",
    "energy_diff",
    "hp_own", "hp_opp", "hp_diff",
    "track_own", "track_opp",
    "wez_own", "wez_opp",
    "t_remaining",
    "cmd_heading_err", "cmd_speed_err",  # 오토파일럿의 숨은 목표 (v1 18 · 19)
    "lift_align", "lift_side",           # v1 47 · 48
)

#: 좌표계 6 개.  순서가 관측 인덱스 규약이다.
#:   own     내 body            -- x 기수, y 오른쪽 날개, z 배
#:   opp     상대 body
#:   ownvel  내 속도 좌표계      -- x 속도방향, 롤은 중력으로 고정 (`dir_frame`)
#:   oppvel  상대 속도 좌표계
#:   los     시선 좌표계         -- x 나 -> 상대, 롤은 중력으로 고정
FRAMES = ("hdg", "own", "opp", "ownvel", "oppvel", "los")

#: 거기서 값이 상수(`grav@hdg`, `los@los`)이거나 스칼라 하나로 줄어 이미 있는 것
#: 따른다 (다른 다섯 좌표계에서 같은 벡터가 이미 온전히 보인다).
VECTORS = (
    ("grav", "unit", ("hdg",)),
    ("los", "unit", ("los",)),
    ("own_vel", "vel", ("ownvel",)),
    ("opp_vel", "vel", ("oppvel",)),
    ("rel_vel", "rel", ()),
    ("own_rate", "rate", ()),
    ("opp_rate", "rate", ()),
    ("own_acc", "acc", ("ownvel",)),
    ("opp_acc", "acc", ("oppvel",)),
)

#: 자세 벡터 4 개 (D 블록).  자기 body 에서는 상수((1,0,0) / (0,0,-1))라 뺀다.
#: 양력 방향 = -body z (배의 반대, 조종사 머리 위).
VECTORS2 = (
    ("own_nose", "unit", ("own",)),
    ("own_lift", "unit", ("own",)),
    ("opp_nose", "unit", ("opp",)),
    ("opp_lift", "unit", ("opp",)),
)

#: **구조상 늘 0 인 성분.**  속도·시선 좌표계는 롤을 중력으로 고정하므로(z 축이 중력을
#: x 에 수직으로 투영한 것) 중력의 y 성분이 정의상 0 이다.  내 기수를 내 기수 수평
#: 좌표계로 보면 y 가 정의상 0 이다.  상수 입력은 정보가 없고 `validate_observation` 이
#: 상수 채널을 실패로 친다.
ZERO = frozenset({("grav", "ownvel", 1), ("grav", "oppvel", 1), ("grav", "los", 1),
                  ("own_nose", "hdg", 1)})

#: v1 채널 중 v2 에 **같은 물리량이 없는 것** (A 블록).  v1 의 `State` 를 안에서 그대로
#: 돌려 그 값을 옮긴다 -- 다시 짜지 않는다 (v1 은 검증이 끝난 채널이다).
#: v1 의 나머지 28 개가 v2 의 어디에 있는지는 `docs/관측_구현.md` 의 매핑표.
V1_PICK = (
    "lead_offset", "opp_turn_rate", "own_turn_rate", "los_rate_right",
    "los_rate_down", "opp_accel", "ata_rate_own", "ata_rate_opp",
    "point_margin_own", "point_margin_opp", "turn_advantage",
    "corner_gap_own", "corner_gap_opp", "load_own", "load_opp",
    "in_his_circle", "he_in_my_circle", "circle_bearing", "circle_ahead",
    "climb_own", "climb_opp",
)
V1_IDX = tuple(V1.NAMES.index(n) for n in V1_PICK)

TACT = ("aim_own", "aim_opp", "rng_margin_near", "rng_margin_far",
        "dmg_dealt", "dmg_taken", "pursuit", "alt_margin_own", "alt_margin_opp")

#: 물리 재구성 (C 블록).
PHYS = (("g_own_x", "g_own_y", "g_own_z", "g_opp_x", "g_opp_y", "g_opp_z",
         "turn_radius_own", "turn_radius_opp", "ps_own", "ps_opp",
         "inv_ttc", "t_cpa", "d_cpa")
        + tuple(f"pred{int(t)}_{k}" for t in PRED_HORIZONS_S
                for k in ("own_x", "own_y", "own_z", "hdg_x", "hdg_y", "hdg_z",
                          "dist", "threat_x", "threat_y", "threat_z"))
        + ("alt_cmd_err",))

_AX = "xyz"


def _layout(vectors) -> tuple:
    """(벡터 번호, 좌표계 번호, 성분) -- 벡터 블록의 칸 순서.  GPU 판도 이것을 쓴다."""
    out = []
    for vi, (name, _kind, skip) in enumerate(vectors):
        for fi, fr in enumerate(FRAMES):
            if fr in skip:
                continue
            for c in range(3):
                if (name, fr, c) not in ZERO:
                    out.append((vi, fi, c))
    return tuple(out)


LAYOUT = _layout(VECTORS)
LAYOUT2 = _layout(VECTORS2)
VEC_NAMES = tuple(f"{VECTORS[v][0]}@{FRAMES[f]}_{_AX[c]}" for v, f, c in LAYOUT)
ATT_NAMES = tuple(f"{VECTORS2[v][0]}@{FRAMES[f]}_{_AX[c]}" for v, f, c in LAYOUT2)
HIST_NAMES = tuple(f"act_t-{k}_{ch}" for k in range(1, HIST_LEN + 1)
                   for ch in ("hdg", "spd"))
V1_NAMES = tuple(f"v1_{n}" for n in V1_PICK)
MEM_NAMES = tuple(f"mem{tau:g}_{sig}" for sig, _r in MEM_SIGNALS for tau in MEM_TAUS_S)

NAMES = (SCALARS + VEC_NAMES + HIST_NAMES + V1_NAMES + TACT + PHYS + ATT_NAMES
         + MEM_NAMES)
DIM = len(NAMES)
N_SCALAR = len(SCALARS)
VEC0 = N_SCALAR
HIST0 = VEC0 + len(VEC_NAMES)
V10 = HIST0 + len(HIST_NAMES)
TACT0 = V10 + len(V1_NAMES)
PHYS0 = TACT0 + len(TACT)
ATT0 = PHYS0 + len(PHYS)
MEM0 = ATT0 + len(ATT_NAMES)
assert (N_SCALAR, len(VEC_NAMES), len(HIST_NAMES), len(V1_NAMES), len(TACT),
        len(PHYS), len(ATT_NAMES), len(MEM_NAMES), DIM) == (41, 141, 20, 21, 9, 34,
                                                             59, 18, 343)
assert (HIST0, V10, TACT0, PHYS0, ATT0, MEM0) == (182, 202, 223, 232, 266, 325)
# 폭으로 판을 가르는 곳이 있다 (`my_network.version_of` 의 폴백).  v1 의 쌓인 폭
# 49 x 4 = 196 과 같아지면 그 폴백이 틀린다.
assert DIM != 49 * 4
assert len(set(NAMES)) == DIM

#: 판 첫 스텝에 **정확히 0** 이어야 하는 칸 (이력이 필요한 값).  검사가 쓴다.
RATE_IDX = tuple(VEC0 + i for i, (v, _f, _c) in enumerate(LAYOUT)
                 if VECTORS[v][0] in ("own_rate", "opp_rate"))
ACC_IDX = tuple(VEC0 + i for i, (v, _f, _c) in enumerate(LAYOUT)
                if VECTORS[v][0] in ("own_acc", "opp_acc"))
HIST_IDX = tuple(range(HIST0, V10))
V1_HIST_IDX = tuple(V10 + V1_PICK.index(n) for n in
                    ("opp_turn_rate", "own_turn_rate", "opp_accel",
                     "ata_rate_own", "ata_rate_opp"))
MEM_IDX = tuple(range(MEM0, DIM))
FIRST_ZERO_IDX = RATE_IDX + ACC_IDX + HIST_IDX + V1_HIST_IDX + MEM_IDX

#: 벡터 종류별 (선형 나눔수, tanh 여부).  `unit` 은 그대로.
KIND_SCALE = {"unit": (1.0, False), "vel": (VEL_REF_MS, False),
              "rel": (REL_VEL_REF_MS, True), "rate": (RATE_REF_RAD_S, True),
              "acc": (ACC_REF_MS2, True)}

_DOWN = np.array([0.0, 0.0, 1.0])
_NORTH = np.array([1.0, 0.0, 0.0])
_EAST = np.array([0.0, 1.0, 0.0])
_UX = np.array([1.0, 0.0, 0.0])
_G_NED = np.array([0.0, 0.0, G_MS2])


# ---------------------------------------------------------------- 기하 도우미

def rot_n2b(phi: float, theta: float, psi: float) -> np.ndarray:
    """NED -> body 회전행렬 (라디안).  v1 `body_from_world` 와 같은 원소식이다.

    행이 body 축(x 기수, y 오른쪽 날개, z 배)의 NED 표현이다.
    """
    cr, sr = math.cos(phi), math.sin(phi)
    cp, sp = math.cos(theta), math.sin(theta)
    cy, sy = math.cos(psi), math.sin(psi)
    return np.array([
        [cy * cp, sy * cp, -sp],
        [cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr],
        [cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr],
    ])


def heading_frame(psi: float) -> np.ndarray:
    """내 기수 수평 좌표계 (NED -> 그 좌표계).  x 수평 기수, y 오른쪽, z 아래."""
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def dir_frame(x_ned) -> np.ndarray:
    """`x_ned` 를 x 축으로, 롤은 중력으로 고정한 좌표계 (NED -> 그 좌표계, 행 = 축).

     `_dir_frame` 과 같은 규약이다 -- z 는 아래 방향을 x 에 수직으로 투영한
    것, y = z x x.  x 가 수직이면 북 -> 동 순으로 대신 쓴다.  x 가 0 이면 항등.
    """
    x = np.asarray(x_ned, dtype=np.float64)
    n = float(np.linalg.norm(x))
    if n < 1e-8:
        return np.eye(3)
    x = x / n
    z = _DOWN - float(x @ _DOWN) * x
    if float(np.linalg.norm(z)) < 1e-6:
        z = _NORTH - float(x @ _NORTH) * x
        if float(np.linalg.norm(z)) < 1e-6:
            z = _EAST - float(x @ _EAST) * x
    z = z / float(np.linalg.norm(z))
    y = np.cross(z, x)
    y = y / float(np.linalg.norm(y))
    z = np.cross(x, y)
    return np.vstack([x, y, z])


def log_so3(rd: np.ndarray) -> np.ndarray:
    """회전행렬 -> 회전벡터 (축 x 각).

    각을 `atan2(|반대칭부|, (tr-1)/2)` 로 낸다.  의 `arccos((tr-1)/2)` 는 작은
    각에서 조건수가 나빠(float32 에서 각 오차 3e-4 rad) 한 스텝 0.05 초로 나누면
    각속도에 7e-3 rad/s 잡음이 얹힌다.  `theta / sin(theta)` 는 0 근처에서 급수로
    이어 붙여 문턱에서 값이 튀지 않게 한다 (은 1e-8 아래를 0 으로 잘랐다).
    """
    a = 0.5 * np.array([rd[2, 1] - rd[1, 2], rd[0, 2] - rd[2, 0],
                        rd[1, 0] - rd[0, 1]])
    s = float(np.linalg.norm(a))
    c = 0.5 * (float(rd[0, 0] + rd[1, 1] + rd[2, 2]) - 1.0)
    th = math.atan2(s, c)
    k = th / s if s > 1e-6 else 1.0 + th * th / 6.0
    return a * k


def _angle_cs(d: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """두 벡터 사이 각의 (cos, sin).  `wvr/engagement._angle_to` 와 같은 가드 (0 벡터면 각 0).

    sin 은 외적 크기로 낸다 -- `sqrt(1 - cos^2)` 는 각이 0 근처에서 float32 cos 의
    한 ulp 를 1e-4 대로 키운다.
    """
    rd, rn = float(np.linalg.norm(d)), float(np.linalg.norm(n))
    if rd < 1e-6 or rn < 1e-6:
        return 1.0, 0.0
    return (_clip(float(d @ n) / (rd * rn)),
            _clip(float(np.linalg.norm(np.cross(d, n))) / (rd * rn)))


def _nose(rot) -> np.ndarray:
    """환경의 총구선 (NED).  **단위벡터가 아니다** -- 바로잡지 않는다 (v1 과 같다)."""
    return np.array([math.cos(rot[2]), math.sin(rot[2]), -math.sin(rot[1])])


def _finite(v) -> np.ndarray:
    return np.nan_to_num(np.asarray(v, dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


def _unit_pair(a: float, b: float) -> tuple[float, float]:
    """(a, b) 방향의 (sin, cos) = (a / h, b / h).  길이가 0 이면 (0, 1)."""
    h = math.hypot(a, b)
    if h < 1e-12:
        return 0.0, 1.0
    return a / h, b / h


def _unit(v: np.ndarray) -> np.ndarray:
    """단위벡터.  길이가 0 이면 (1, 0, 0)."""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else _UX.copy()


def _range_code(r: float) -> float:
    """거리 눈금 (range 채널과 같다).  0 -> 1, 1,500 m -> 0, 무한 -> -1."""
    return 2.0 / (1.0 + r / R_REF_M) - 1.0


# ---------------------------------------------------------------- 본체

class State:
    """39 개 원시 채널 -> 정책이 읽는 343 차원 (서버가 주는 9 개만 읽는다).

    v1 `my_observation.State` 와 **같은 계약**이다 -- `__call__` 은 한 스텝에 한 번
    (누적 진행), `channels` 는 읽기 전용, `note_action` 은 `__call__` 다음·행동을
    넘기기 전에 한 번, `new_episode` 는 위치 점프로 새 판을 감지했을 때 참.

    v1 의 `State` 를 **안에 하나 들고** 같이 굴린다 (A 블록).  리셋·행동 알림도 같이
    넘기므로 v1 을 따로 돌린 것과 값이 같다.
    """

    dim = DIM
    version = VERSION

    def __init__(self, dt: float | None = None, t_max: float | None = None):
        if dt is None:
            from aircombat_gym.core.aircraft import DECISION_HZ
            dt = 1.0 / DECISION_HZ
        if t_max is None:
            t_max = Task.t_max
        self.dt, self.t_max = float(dt), float(t_max)
        self._v1 = V1.State(self.dt, self.t_max)
        self.reset()

    def reset(self) -> None:
        """새 교전.  누적을 전부 버린다."""
        self.dmg_to_opp = 0.0
        self.dmg_to_own = 0.0
        self.track = {"own": 0.0, "opp": 0.0}
        #: 이번 스텝에 실제로 피해가 들어갔나 (준, 받은).  B 블록의 순간 피해.
        self.hit = (0.0, 0.0)
        self.steps = 0
        self._first = True
        self._prev_own_pos: np.ndarray | None = None
        self.new_episode = False
        self._now: tuple[float, float] = (0.0, 0.0)
        self._cmd: tuple[float, float] | None = None
        #: 내 오토파일럿의 고도 목표 [m].  판 첫 스텝의 고도다 -- 리셋 때 목표를 지금
        #: 고도로 잡고(`core/aircraft.py:55-58`) 우리 행동에는 고도 칸이 없어 안 바뀐다.
        self._alt_cmd: float | None = None
        #: 직전 스텝의 NED -> body 회전 (내, 상대) 와 NED 속도.  첫 스텝은 None.
        self._prev_rot: tuple[np.ndarray, np.ndarray] | None = None
        self._prev_vel: tuple[np.ndarray, np.ndarray] | None = None
        #: body 각속도 [rad/s] (각자 자기 body 성분) 와 NED 가속도 [m/s^2].  행 0 = 나.
        self.rate = np.zeros((2, 3))
        self.acc = np.zeros((2, 3))
        #: 직전 행동 (기수 델타 도, 속도 델타 kt).  행 0 이 가장 최근.
        self.hist = np.zeros((HIST_LEN, 2))
        #: 기억 블록 -- (신호 9, 시간상수 2) 지수이동평균 (눈금 전 단위).  판 첫 스텝 0.
        self.mem = np.zeros((len(MEM_SIGNALS), len(MEM_TAUS_S)))
        self._v1.reset()

    # -- 원시 -> 평면 ----------------------------------------------------------

    @staticmethod
    def _plane(d: dict, who: str):
        """(위치 NED, 자세 [phi, theta, psi] rad, 속도 NED)."""
        return (
            _finite([d[f"{who}_y"], d[f"{who}_x"], -d[f"{who}_h"]]),
            _finite([d[f"{who}_phi"], d[f"{who}_theta"], d[f"{who}_psi"]]),
            _finite([d[f"{who}_vy"], d[f"{who}_vx"], -d[f"{who}_vz"]]),
        )

    @staticmethod
    def _geometry(own, opp) -> dict:
        """두 기체 상태의 순간값.  이력을 쓰지 않는다."""
        (op, orot, ov), (pp, prot, pv) = own, opp
        dp, dv = pp - op, pv - ov
        r = float(np.linalg.norm(dp))
        if not (r > 1e-6) or not math.isfinite(r):
            u, r = _UX.copy(), 1e-6
        else:
            u = dp / r
        n_own, n_opp = rot_n2b(*orot), rot_n2b(*prot)

        # --- 무기 모델 (환경의 기수벡터) -----------------------------------
        nose_o, nose_p = _nose(orot), _nose(prot)
        tof = r / MUZZLE_MS
        aim = dp + dv * tof
        in_band = WEZ_R_MIN_M <= r <= WEZ_R_MAX_M
        lead_own = math.degrees(math.acos(_angle_cs(aim, nose_o)[0]))
        lead_opp = math.degrees(math.acos(_angle_cs(-aim, nose_p)[0]))
        ata_c, ata_s = _angle_cs(u, nose_o)
        aa_c, aa_s = _angle_cs(u, nose_p)

        # lift_align / lift_side -- v1 47 · 48 과 같은 식 (실효 피치 atan(sin theta))
        n_lift = rot_n2b(orot[0], math.atan(math.sin(orot[1])), orot[2])
        lb = np.clip(n_lift @ u, -1.0, 1.0)

        # --- 흐름각 · 속도축 뱅크 ----------------------------------------------
        def flow(n, v):
            vb = n @ v
            return (math.degrees(math.atan2(float(vb[2]), float(vb[0]))),
                    math.degrees(math.atan2(float(vb[1]),
                                            math.hypot(float(vb[0]), float(vb[2])))))

        def vbank(n, v):
            yv = dir_frame(v) @ n[1]          # body y 축(NED) 을 속도 좌표계로
            return _unit_pair(float(yv[2]), float(yv[1]))

        return dict(
            op=op, pp=pp, ov=ov, pv=pv, orot=orot, prot=prot, dp=dp, dv=dv, u=u, r=r,
            n_own=n_own, n_opp=n_opp,
            in_band=in_band, lead_own=lead_own, lead_opp=lead_opp,
            in_wez_own=in_band and lead_own <= WEZ_CONE_DEG,
            in_wez_opp=in_band and lead_opp <= WEZ_CONE_DEG,
            ata_c=ata_c, ata_s=ata_s, aa_c=aa_c, aa_s=aa_s, lift_b=lb,
            range_rate=float(dp @ dv) / r,
            # 시선각속도 (dp x dv) / r^2 를 내 body 로 [rad/s] (v1 22 · 23 과 같은 식,
            # 좌표계만 진짜 자세)
            los_rate_b=n_own @ (np.cross(dp, dv) / max(r * r, 1e-6)),
            los_b=n_own @ u,
            flow_own=flow(n_own, ov), flow_opp=flow(n_opp, pv),
            vbank_own=vbank(n_own, ov), vbank_opp=vbank(n_opp, pv),
            speed_own=float(np.linalg.norm(ov)),
            speed_opp=float(np.linalg.norm(pv)),
            e_diff=(-float(op[2]) + float(ov @ ov) / (2.0 * G_MS2))
            - (-float(pp[2]) + float(pv @ pv) / (2.0 * G_MS2)),
        )

    # -- 누적 -----------------------------------------------------------------

    def _accumulate(self, g: dict) -> None:
        """체력 · 조준시간 · 스텝 · 각속도 · 가속도.  한 스텝에 한 번."""
        rot = (g["n_own"], g["n_opp"])
        vel = (g["ov"], g["pv"])
        if self._first:
            self._first = False
            self._prev_rot, self._prev_vel = rot, vel
            self.rate[:] = 0.0
            self.acc[:] = 0.0
            self._alt_cmd = -float(g["op"][2])
            return
        dt = self.dt
        self.steps += 1
        hit = [0.0, 0.0]
        for k, who in enumerate(("own", "opp")):
            if g[f"in_wez_{who}"]:
                self.track[who] += dt
                if self.track[who] >= TRACK_LOCK_S:
                    hit[k] = 1.0
                    d = FLAT_DAMAGE * dt
                    if who == "own":
                        self.dmg_to_opp = min(1.0, self.dmg_to_opp + d)
                    else:
                        self.dmg_to_own = min(1.0, self.dmg_to_own + d)
            else:
                self.track[who] = 0.0
        self.hit = (hit[0], hit[1])
        # body 각속도: 직전 -> 지금 자세의 상대 회전.  n 은 NED -> body 라
        # body -> NED 로 쓰면 R_prev^T R_now = n_prev n_now^T 다.
        for k in (0, 1):
            self.rate[k] = log_so3(self._prev_rot[k] @ rot[k].T) / dt
            self.acc[k] = (vel[k] - self._prev_vel[k]) / dt
        self._prev_rot, self._prev_vel = rot, vel
        # 기억 블록 -- 이번 스텝 값으로 한 번 민다 (판 첫 스텝은 위에서 돌아갔다 = 0)
        x = self.mem_signals(g)
        for j, tau in enumerate(MEM_TAUS_S):
            a = 1.0 - math.exp(-dt / tau)
            self.mem[:, j] += a * (x - self.mem[:, j])

    # -- 진입점 ---------------------------------------------------------------

    def channels(self, obs) -> dict[str, float]:
        """이름 붙인 343 채널.  **누적을 건드리지 않는다** -- 디버깅과 로그용."""
        d = O.unpack(obs)
        g = self._geometry(self._plane(d, "own"), self._plane(d, "opp"))
        v1 = self._v1._vector(self._v1._geometry(self._v1._plane(d, "own"),
                                                 self._v1._plane(d, "opp")))
        return dict(zip(NAMES, (float(x) for x in self._vector(g, v1))))

    def __call__(self, obs) -> np.ndarray:
        """39 개 원시 채널 -> 343 차원.  **한 스텝에 한 번만** -- 누적이 진행된다."""
        d = O.unpack(obs)
        own, opp = self._plane(d, "own"), self._plane(d, "opp")
        jumped = (self._prev_own_pos is not None
                  and float(np.linalg.norm(own[0] - self._prev_own_pos))
                  > 5.0 * V_REF_MS * self.dt)
        if jumped:
            self.reset()                   # 안의 v1 도 같이 비운다
        self.new_episode = jumped
        self._prev_own_pos = own[0]
        self._now = (math.degrees(float(own[1][2])),
                     float(np.linalg.norm(own[2])) / 0.514444)
        if self._cmd is None:
            self._cmd = self._now
        v1 = self._v1(obs)                 # 같은 점프 기준이라 v1 은 따로 리셋하지 않는다
        g = self._geometry(own, opp)
        self._accumulate(g)
        return self._vector(g, v1)

    def note_action(self, action) -> None:
        """고른 행동을 알린다 -- 오토파일럿 목표 추적(v1 과 같다) + 행동 이력 + 안의 v1.

        `__call__` 다음, 환경에 행동을 넘기기 전에 **한 번**.  그러면 다음 관측의
        이력 맨 앞이 방금 고른 이 행동이다 ( `push_action` 과 같은 자리).
        학습(`gpu/vec._body`)·채점(`policy.Policy.act`)·상대(`my_selfplay.Driver`)가
        모두 이 순서다.
        """
        dh, dv = action_deltas(action)
        psi, v = self._now
        cpsi, cv = self._cmd if self._cmd is not None else self._now
        if dh != 0.0:
            cpsi = (psi + dh + 180.0) % 360.0 - 180.0
        if dv != 0.0:
            cv = min(max(v + dv, V_MIN_KT), V_MAX_KT)
        self._cmd = (cpsi, cv)
        self.hist[1:] = self.hist[:-1].copy()
        self.hist[0] = (dh, dv)
        self._v1.note_action(action)

    # -- 343 채널 -------------------------------------------------------------

    def frames(self, g: dict) -> np.ndarray:
        """좌표계 6 개 (6, 3, 3), `FRAMES` 순서."""
        return np.stack([heading_frame(float(g["orot"][2])), g["n_own"], g["n_opp"],
                         dir_frame(g["ov"]), dir_frame(g["pv"]), dir_frame(g["u"])])

    def vectors(self, g: dict) -> np.ndarray:
        """벡터 9 개 (9, 3) NED, `VECTORS` 순서.  눈금 전."""
        return np.stack([
            _DOWN, g["u"], g["ov"], g["pv"], g["pv"] - g["ov"],
            g["n_own"].T @ self.rate[0], g["n_opp"].T @ self.rate[1],
            self.acc[0], self.acc[1]])

    def _nz(self, k: int, n: np.ndarray) -> float:
        """기체 k 의 하중배수 nz [g] (G 미터 z 와 같은 식, 눈금 전)."""
        return -float((n @ (self.acc[k] - _G_NED))[2]) / G_MS2

    def _ps(self, k: int, v: np.ndarray) -> float:
        """기체 k 의 비에너지 변화율 [m/s] = 상승률 + v.a / g."""
        return -float(v[2]) + float(v @ self.acc[k]) / G_MS2

    def mem_signals(self, g: dict) -> np.ndarray:
        """기억 블록의 신호 9 개 (`MEM_SIGNALS` 순서, 눈금 전 단위)."""
        v1 = self._v1
        lr = g["los_rate_b"]
        return np.array([
            float(v1.opp_turn), self._nz(1, g["n_opp"]),
            float(v1.ata_rate[0]), float(v1.ata_rate[1]),
            float(lr[1]), float(lr[2]), g["range_rate"],
            self._ps(0, g["ov"]), self._ps(1, g["pv"])])

    def _tact(self, g: dict) -> list[float]:
        """B 블록 --  스칼라를 우리 무기 모델로."""
        ata = math.degrees(math.atan2(g["ata_s"], g["ata_c"]))
        ata_opp = 180.0 - math.degrees(math.atan2(g["aa_s"], g["aa_c"]))
        span = WEZ_R_MAX_M - WEZ_R_MIN_M
        r = g["r"]
        pursuit = (max(0.0, 1.0 - ata / PURSUIT_ATA_DEG)
                   * max(0.0, 1.0 - r / PURSUIT_RANGE_M))
        return [
            2.0 * math.exp(-(ata / AIM_WIDTH_DEG) ** 2) - 1.0,
            2.0 * math.exp(-(ata_opp / AIM_WIDTH_DEG) ** 2) - 1.0,
            math.tanh((r - WEZ_R_MIN_M) / span),
            math.tanh((WEZ_R_MAX_M - r) / span),
            2.0 * self.hit[0] - 1.0, 2.0 * self.hit[1] - 1.0,
            2.0 * pursuit - 1.0,
            math.tanh((-float(g["op"][2]) - ALT_FLOOR_M) / ALT_MARGIN_REF_M),
            math.tanh((-float(g["pp"][2]) - ALT_FLOOR_M) / ALT_MARGIN_REF_M),
        ]

    def _phys(self, g: dict) -> list[float]:
        """C 블록 -- 가속도·각속도에서 재구성한 물리량."""
        out: list[float] = []
        # G 미터: 비력 (a - g) 을 자기 body 로 본 하중배수 (f_x, f_y, -f_z) / g.
        # 수평 비행이 (0, 0, +1) -- 시뮬의 `nx, ny, nz` 와 같은 규약.
        for k, n in ((0, g["n_own"]), (1, g["n_opp"])):
            f = n @ (self.acc[k] - _G_NED) / G_MS2
            out += [math.tanh(float(f[0]) / G_REF_X), math.tanh(float(f[1]) / G_REF_Y),
                    math.tanh(-float(f[2]) / G_REF_Z)]
        # 선회 반경 (곡률로).  속도에 수직인 가속도 / 속도^2.
        for k, v in ((0, g["ov"]), (1, g["pv"])):
            v2 = float(v @ v)
            a = self.acc[k]
            if v2 > 1e-6:
                a_perp = a - (float(a @ v) / v2) * v
                kap = float(np.linalg.norm(a_perp)) / v2
            else:
                kap = 0.0
            x = kap * TURN_R_REF_M
            out.append((x - 1.0) / (x + 1.0))
        # Ps = 상승률 + v.a / g  [m/s]
        for k, v in ((0, g["ov"]), (1, g["pv"])):
            out.append(math.tanh((-float(v[2]) + float(v @ self.acc[k]) / G_MS2)
                                 / PS_REF_MS))
        # 접근 시간 역수, 최근접 시각·거리
        r, dp, dv = g["r"], g["dp"], g["dv"]
        out.append(math.tanh(TTC_REF_S * (-g["range_rate"]) / r))
        dv2 = float(dv @ dv)
        t_cpa = -float(dp @ dv) / dv2 if dv2 > 1e-6 else 0.0
        out.append(math.tanh(t_cpa / TCPA_REF_S))
        out.append(_range_code(float(np.linalg.norm(dp + dv * max(t_cpa, 0.0)))))
        # 1 / 2 초 뒤 상대 위치 (상대가속도까지 쓴 등가속 외삽)
        da = self.acc[1] - self.acc[0]
        hdg = heading_frame(float(g["orot"][2]))
        for tau in PRED_HORIZONS_S:
            p = dp + dv * tau + 0.5 * da * tau * tau
            e = _unit(p)
            out += list(g["n_own"] @ e) + list(hdg @ e)
            out.append(_range_code(float(np.linalg.norm(p))))
            out += list(g["n_opp"] @ (-e))
        # 내 오토파일럿 고도 목표 - 지금 고도 [m]
        alt_cmd = self._alt_cmd if self._alt_cmd is not None else -float(g["op"][2])
        out.append(math.tanh((alt_cmd + float(g["op"][2])) / ALT_ERR_REF_M))
        return out

    def _vector(self, g: dict, v1: np.ndarray) -> np.ndarray:
        """기하 + 지금 누적 -> 343 차원.  상태를 바꾸지 않는다."""
        o = np.empty(DIM, dtype=np.float32)
        s = []
        s.append(_clip(2.0 * (g["speed_own"] - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0))
        s.append(_clip(2.0 * (g["speed_opp"] - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0))
        s.append(_range_code(g["r"]))
        s.append(math.tanh(g["range_rate"] / CLOSURE_REF_MS))
        s += [g["ata_s"], g["ata_c"], g["aa_s"], g["aa_c"]]
        b = g["los_b"]
        s += list(_unit_pair(float(b[1]), float(b[0])))              # 방위
        s += [_clip(-float(b[2])), math.hypot(float(b[0]), float(b[1]))]   # 올려본각
        for a_deg, b_deg in (g["flow_own"], g["flow_opp"]):
            s += [math.tanh(a_deg / ALPHA_REF_DEG), math.tanh(b_deg / BETA_REF_DEG)]
        for rot in (g["orot"], g["prot"]):
            s += [math.sin(rot[0]), math.cos(rot[0]),
                  math.sin(rot[1]), math.cos(rot[1])]
        s += list(g["vbank_own"]) + list(g["vbank_opp"])
        s.append(math.tanh(g["e_diff"] / ENERGY_REF_M))
        hp_own = _clip(1.0 - self.dmg_to_own, 0.0, 1.0)
        hp_opp = _clip(1.0 - self.dmg_to_opp, 0.0, 1.0)
        s += [hp_own, hp_opp, hp_own - hp_opp]
        s += [_clip(self.track["own"] / TRACK_LOCK_S, 0.0, 1.0),
              _clip(self.track["opp"] / TRACK_LOCK_S, 0.0, 1.0)]
        for lead in (g["lead_own"], g["lead_opp"]):
            s.append(_clip((WEZ_CONE_DEG - lead) / WEZ_CONE_DEG)
                     if g["in_band"] else -1.0)
        s.append(_clip(1.0 - math.exp(
            -max(0.0, self.t_max - self.steps * self.dt) / TIME_TAU_S), 0.0, 1.0))
        if self._cmd is None:
            s += [0.0, 0.0]
        else:
            yaw = math.degrees(float(g["orot"][2]))
            s.append(_clip(((self._cmd[0] - yaw + 180.0) % 360.0 - 180.0)
                           / CMD_HDG_REF_DEG))
            s.append(_clip((self._cmd[1] - g["speed_own"] / 0.514444)
                           / CMD_SPD_REF_KT))
        y_b, z_b = float(g["lift_b"][1]), float(g["lift_b"][2])
        h_b = math.hypot(y_b, z_b) + LIFT_EPS
        s += [-z_b / h_b, y_b / h_b]
        o[:VEC0] = s

        fr = self.frames(g)
        comp = np.einsum("fij,vj->vfi", fr, self.vectors(g))
        for k, (vi, fi, c) in enumerate(LAYOUT):
            ref, squash = KIND_SCALE[VECTORS[vi][1]]
            x = float(comp[vi, fi, c]) / ref
            o[VEC0 + k] = math.tanh(x) if squash else x

        o[HIST0:V10] = (self.hist / (HIST_HDG_REF_DEG, HIST_SPD_REF_KT)).reshape(-1)
        o[V10:TACT0] = np.asarray(v1, dtype=np.float32)[list(V1_IDX)]
        o[TACT0:PHYS0] = self._tact(g)
        o[PHYS0:ATT0] = self._phys(g)

        att = np.stack([g["n_own"][0], -g["n_own"][2], g["n_opp"][0], -g["n_opp"][2]])
        comp2 = np.einsum("fij,vj->vfi", fr, att)
        for k, (vi, fi, c) in enumerate(LAYOUT2):
            o[ATT0 + k] = float(comp2[vi, fi, c])

        ref = np.array([r for _s, r in MEM_SIGNALS])[:, None]
        o[MEM0:] = np.tanh(self.mem / ref).reshape(-1)

        np.nan_to_num(o, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(o, -1.0, 1.0, out=o)

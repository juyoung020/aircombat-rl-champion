"""관측 v3 -- v2 343 칸을 **그대로(순서 불변)** 두고 뒤에 46 칸을 붙인 것.  389 차원.

v2(`my_observation_v2`)는 한 글자도 안 바꿨다 -- v3 `State` 가 v2 `State` 를 **상속**해 v2 가
만든 343 칸을 그대로 앞에 두고, 자기 누적만 따로 든다 (`test_v2_block_is_exactly_v2` 가
비트 단위로 잰다).  판은 `my_network` 가 정한다 (새 실행 `OBS_VERSION`, 이어받기·채점은
체크포인트의 `obs_version`).  프레임 스택 없음 (v2 와 같다).

    [  0, 343)  v2 그대로
    [343, 361)  A 결판 18        남은 시간 안에 끝내나 2 · 교착 시계 4 · 긴 기억 8 ·
                                 시선 누적 회전 2 · 선회 싸움 2
    [361, 367)  B 고도 벌점 대비 6   19,000 ft 까지 · 양력 여유 · 300 kt 까지 (나, 상대)
    [367, 387)  C 상대 행동 추정 20  상대의 실효 명령 10 수 x (기수, 속도), 한 스텝 늦게
    [387, 389)  D 판 시작 2       판 첫 스텝의 내 속도 · 상대 속도

왜 이 칸들인가: v2 는 잘 피하는 상대를 끝내지 못했다 -- v1 상대 시간초과 80~90 %, v2 가
blue 면 99 % (`docs/평가_v2_대_v1.md`).  v2 의 기억은 최대 2 초라 한 바퀴 30 초짜리 원
선회(Lufbery)도, "몇 초째 아무 일도 없다" 도 못 본다.  근거·실측은 `docs/관측_구현.md` v3 절.

## 규칙은 v2 와 같다

  * **서버 9 값**(`x,y,h, phi,theta,psi, vx,vy,vz`)과 우리가 재구성한 값만 읽는다.  각속도
    `p,q,r` 과 하중배수는 교전 서버에서 0 이라 못 쓴다 -- 양력 여유의 "지금 g" 는 v2 G 미터
    (속도 차분 비력)이고, 상대 행동 추정의 롤 각속도는 **롤각의 차분**이다.
  * **판의 첫 스텝은 이력 칸이 0** (`FIRST_ZERO_IDX`: v2 것 + 교착 시계 4 · 긴 기억 8 · 누적
    회전 2 · 상대 행동 20).  새 판은 위치 점프로 감지한다 (채점기는 `reset()` 을 안 부른다).
  * **무기 모델에 닿는 값은 환경 기수벡터** `(sin psi, cos psi, sin theta)` 로 잰 v2 값을 쓴다
    -- 체력 · 조준시간 · WEZ 안 · 리드각 · ATA/AA.  무기 상수는 v1 에서 가져온다 (수동 동기 한 곳).
  * **기체 포락선은 `aircombat_gym.core.envelope` 의 표를 읽기만 한다** (`n_max`, `N_RESERVE`).
    고치지 않는다.

## 새 칸이 이력을 쓰는 법

긴 기억은 **편향 보정한 지수이동평균**이다 (`mem / w`, `w` 는 같은 식으로 민 1 의 평균).
0 에서 시작한 30 초 평균은 판 첫 1 분 동안 "거리 0 m, ATA 0 도" 쪽으로 끌려간다 -- 보정하면
처음 몇 스텝은 본 표본의 평균 그대로다.  판 첫 스텝은 표본이 없어 0 (규칙).
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.core import envelope as ENV
from aircombat_gym.core.envelope import N_RESERVE, V_MIN_KT

import my_observation_v2 as V2
from my_observation_v2 import (FLAT_DAMAGE, G_MS2, TRACK_LOCK_S, V_HI_MS,
                               V_LO_MS, WEZ_CONE_DEG, _clip, _range_code)

VERSION = 3
FT_M = 0.3048
KT_MS = 0.514444

# ---------------------------------------------------------------- 눈금 · 상수
#
# 실측은 대회 환경(ABEAM, CPU JSBSim) v2 1,701억 대 v1 결정론 100 판(시간초과 85 %) +
# v2 대 ace 40 판, 36 만 스텝 (`docs/관측_구현.md` "v3 눈금").

#: A. 결판 -- 남은 시간 - 끝내는 데 드는 시간 [s] 의 눈금.  tanh.  드는 시간은 **잠금까지
#: 남은 시간 + 상대 체력 / 0.33** (지금 조준 중이면 이미 쌓인 조준시간만큼 줄어든다).
#: 여유가 0 이면 지금 잠가도 못 끝낸다.  20 초면 여유 10 초가 0.46, 30 초가 0.91 -- 판 끝
#: 30 초 안에서만 움직이고 그 앞은 1 에 붙는다 (그때는 시간이 문제가 아니다).
KILL_REF_S = 20.0
#: 교착 시계 [s] -- 마지막 사건 뒤 지난 시간, 한 번도 없었으면 판 시작부터.  **로그 눈금**
#: `log(1 + t / 5) / log(1 + 200 / 5)` (200 초 = 학습 판 길이에서 1, 위는 1 로 자름).
#: 실측 (v2 대 v1, 시간초과 85 %): 내 WEZ 뒤 중앙 78 s · p90 171 s, ace 상대는 중앙 20 s ·
#: p90 86 s -- 두 세계가 둘 다 눈금 안에 들어와야 한다.  tanh(t / 30) 은 v2 대 v1 의 49 % 를
#: 0.99 위에 붙였다.  로그 눈금이면 1 s 0.05, 5 s 0.19, 20 s 0.43, 60 s 0.69, 120 s 0.87.
CLOCK_T0_S = 5.0
CLOCK_MAX_S = 200.0
#: 긴 기억 -- 편향 보정 지수이동평균의 시간상수 [s].  한 바퀴 30 초짜리 원 선회를 보려면
#: 한 바퀴 길이의 평균(30)과 반 바퀴 남짓(8)이 둘 다 있어야 한다.
LMEM_TAUS_S = (8.0, 30.0)
#: 긴 기억 신호 (이름, 부호화).  부호화는 순간값 채널과 같은 눈금이다:
#:   range       거리 [m]            -> `_range_code` (0 m 1, 1,500 m 0, 무한 -1)
#:   ata_own     내 ATA [deg]         -> 1 - ata / 90  (정면 1, 옆 0, 뒤 -1)
#:   ata_opp     상대 ATA [deg] (= 180 - AA, 환경 정의)
#:   range_rate  거리 변화율 [m/s]    -> tanh(/ 250)  (v1 `closure` 와 같은 눈금)
LMEM_SIGNALS = ("range", "ata_own", "ata_opp", "range_rate")
#: 시선(LOS) 수평 회전의 새는 적분 -- 시간상수 [s] 와 눈금 [deg].  한 스텝마다 시선 방위각의
#: 변화(감싼 차)를 더하고 `exp(-dt / 30)` 로 샌다.  꾸준히 w [deg/s] 로 돌면 정상값은 w x 30:
#: 8 deg/s (원 선회) 이면 240 도 -> tanh(240 / 180) = 0.87.  실측 절대값 중앙 50 · p90 110 도
#: (v2 대 v1), 중앙 96 · p90 227 도 (ace 상대) -- 360 도 눈금은 0.5 아래에 몰렸다.  순(부호 있음)과
#: 절대(|변화|의 적분) 둘 -- 같은 방향으로 계속 돌면(원 선회, Lufbery) 둘이 같고, 가위
#: (scissors)처럼 번갈아 돌면 순은 0 근처 · 절대는 크다.
LOS_TURN_TAU_S = 30.0
LOS_TURN_REF_DEG = 180.0
#: 선회 싸움 -- 원뿔에 넣는 데 걸리는 시간 [s] 의 눈금.  tanh, 못 넣으면(시선이 내 최대
#: 선회율보다 빨리 도망) 1.  이미 원뿔 안이면 0.  10 초면 5 초가 0.46, 15 초가 0.91.
POINT_REF_S = 10.0

#: B. 고도 벌점 문턱 [ft].  **`my_reward.ALT_PENALTY_FT` 와 수동 동기** (관측이 보상 모듈을
#: 임포트하지 않게 -- `test_observation_v3` 가 둘이 같은지 본다).  오토파일럿은 판 첫 고도
#: 20,000 ft 를 붙잡는다.
ALT_PENALTY_FT = 19000.0
#: 19,000 ft 까지 남은 고도의 눈금 [ft].  tanh.  20,000 ft 가 0.76, 18,000 ft 가 -0.76.
ALT_PEN_REF_FT = 1000.0
#: 판 8 고도 칸 (2026-11-19 사용자 "20,000 ft 에서 +-1,000 을 0 ~ 1 로 정규화, 실격선이 덜 도드라지게 간단히"):
#: (고도 - 19,000) / 2,000 을 0 ~ 1 로 자른다 -- 19,000 ft (아래 실격선) 0, 20,000 ft 0.5, 21,000 ft (위 실격선) 1.
ALT_LIN_LO_FT = 19000.0
ALT_LIN_SPAN_FT = 2000.0
#: 양력 여유 [g] = 이 속도 · 고도의 `envelope.n_max` - 지금 하중배수 nz (v2 G 미터).  tanh.
#: 직진 고속이면 5 g 넘게 남는다 -- 2 g 눈금은 v2 대 v1 의 39 % 를 0.99 위에 붙였다.  3 g 면
#: 1 g 0.32, 2 g 0.58, 5 g 0.93.
LIFT_REF_G = 3.0
#: 300 kt(`V_MIN_KT`, 오토파일럿 속도 명령의 바닥) 까지 남은 속도 [kt].  tanh.  v2 의
#: `own_speed` 는 포락선(300~650 kt)에 선형이라 300 kt 아래가 -1 로 잘린다 -- 여기는 300 kt
#: 둘레에 해상도를 몰고 아래도 본다.  325 kt 0.24, 350 kt 0.46, 400 kt 0.76, 280 kt -0.20.
#: (50 kt 눈금은 v2 대 v1 의 98 % 를 0.99 위에 붙였다 -- 실측 속도 대부분이 400 kt 위다.)
SPD_MARGIN_REF_KT = 100.0

#: C. 상대 행동 추정.  추정 대상은 상대의 **실효 명령** = 오토파일럿 목표 오차를 격자에
#: 맞춘 것 (기수 +-30 / 0, 속도 +-20 / 0).  누른 단추 자체가 아니다: 0 은 목표를 **얼리므로**
#: +30 다음의 0 은 목표가 여전히 약 30 도 앞이라 +30 과 몸짓이 같다 -- 누른 단추는
#: 관측으로 가를 수 없다 (실측 v1 · v2 는 기수 단추를 스텝마다 54 % 바꾼다).
#:
#: 기수: 명령 뱅크 추정 `b = (phi + T1 p + T2 dp/dt) / max_bank`.  오토파일럿은 목표 오차가
#: 약 4 도만 넘어도 뱅크를 한계(`max_bank`)로 문다 (`k_psi = 20`) -- 그래서 오차의 **부호**가
#: 롤의 방향 · 롤 가속으로 드러난다.  `p` 는 롤각의 한 스텝 차분 [deg/s], `max_bank` 는
#: 오토파일럿과 같은 식 `acos(1 / (n_max - 0.35))` 에서 고도 보정 몫을 뺀 것(= 0).
#: T1 · T2 · 문턱은 실측 36 만 스텝에서 골랐다 (`docs/관측_구현.md` v3 "상대 행동 추정").
EST_T1_S = 1.5
EST_T2_S2 = 0.8
EST_BANK_THR = 0.15
#: 속도: 추력 - 항력 추정 `s = a + K n^2 / (v / 100 kt)^2 + A0` [m/s^2].  `a` 는 경로 방향
#: 가속도 + g sin(경로각) (= (추력 - 항력) / 질량), 둘째 항이 유도항력(하중배수 제곱 / 속도
#: 제곱)을 되돌린다.  +20 이면 스로틀이 1 로, -20 이면 0 으로 붙어 s 가 크게 갈린다.
EST_K_IND = 10.0
EST_A0 = -0.5
EST_ACC_THR = 2.0
#: 한 스텝 늦게 넣는다: 칸 j 는 t-2-j 스텝의 명령이다 (우리 이력 칸 j 는 t-1-j).  롤 응답이
#: 명령보다 한 스텝 늦어 **가장 최근 수(t-1)의 기수 명령은 우연 수준**이다 (같은 특징의
#: 최소제곱으로 48 %, 다수결 52 %).  한 스텝 뒤(t-2)는 위 식으로 97 % 다.
OPP_HIST_LEN = 10

# ---------------------------------------------------------------- 칸 이름

FIN = ("kill_margin_own", "kill_margin_opp",
       "since_wez_own", "since_wez_opp", "since_hit_dealt", "since_hit_taken")
LMEM_NAMES = tuple(f"lmem{tau:g}_{sig}" for sig in LMEM_SIGNALS for tau in LMEM_TAUS_S)
TURN = ("los_turn_net", "los_turn_abs", "t_point_own", "t_point_opp")
ALT = ("alt_pen_own", "alt_pen_opp", "lift_margin_own", "lift_margin_opp",
       "spd_margin_own", "spd_margin_opp")
OPP_HIST_NAMES = tuple(f"opp_act_t-{k}_{ch}" for k in range(2, OPP_HIST_LEN + 2)
                       for ch in ("hdg", "spd"))
INIT = ("init_speed_own", "init_speed_opp")

NEW_NAMES = FIN + LMEM_NAMES + TURN + ALT + OPP_HIST_NAMES + INIT
NAMES = V2.NAMES + NEW_NAMES
DIM = len(NAMES)
V2DIM = V2.DIM
FIN0 = V2DIM                       # 343
LMEM0 = FIN0 + len(FIN)            # 349
TURN0 = LMEM0 + len(LMEM_NAMES)    # 357
ALT0 = TURN0 + len(TURN)           # 361
OPPH0 = ALT0 + len(ALT)            # 367
INIT0 = OPPH0 + len(OPP_HIST_NAMES)  # 387
assert (len(FIN), len(LMEM_NAMES), len(TURN), len(ALT), len(OPP_HIST_NAMES), len(INIT),
        DIM) == (6, 8, 4, 6, 20, 2, 389)
assert (FIN0, LMEM0, TURN0, ALT0, OPPH0, INIT0) == (343, 349, 357, 361, 367, 387)
assert len(set(NAMES)) == DIM
# `my_network.version_of` 가 폭으로 판을 가르는 폴백이 있다 -- 다른 판과 폭이 겹치면 안 된다.
assert DIM not in (49 * 4, V2.DIM)

#: 판 첫 스텝에 **정확히 0** 이어야 하는 칸.
CLOCK_IDX = tuple(range(FIN0 + 2, LMEM0))
LMEM_IDX = tuple(range(LMEM0, TURN0))
LOS_TURN_IDX = (TURN0, TURN0 + 1)
OPP_HIST_IDX = tuple(range(OPPH0, INIT0))
FIRST_ZERO_IDX = V2.FIRST_ZERO_IDX + CLOCK_IDX + LMEM_IDX + LOS_TURN_IDX + OPP_HIST_IDX
#: 값이 {-1, 0, +1} 뿐인 칸 (float32 대조가 문턱 근처 뒤집힘을 따로 센다).
DISCRETE_IDX = OPP_HIST_IDX


# ---------------------------------------------------------------- 포락선 (읽기만)

def n_max(v_kt: float, h_ft: float) -> float:
    """`envelope.n_max` 그대로 (속도 · 고도 이중 선형, 표 밖은 가장자리)."""
    return ENV.n_max(v_kt, h_ft)


def max_bank_deg(v_kt: float, h_ft: float) -> float:
    """오토파일럿 뱅크 한계 [deg] -- `autopilot.update` 의 `mb` 에서 고도 보정 몫 0."""
    n_turn = max(1.02, max(1.05, n_max(v_kt, h_ft) - N_RESERVE))
    return math.degrees(math.acos(1.0 / n_turn))


def turn_rate_deg_s(v_kt: float, h_ft: float) -> float:
    """지금 낼 수 있는 선회율 [deg/s] -- `envelope.level_turn_rate_deg_s` 와 같은 식.

    속도만 1 kt 아래를 막는다 (0 으로 나누기 -- 퇴화 입력 전용).
    """
    n = max(1.05, n_max(v_kt, h_ft) - N_RESERVE)
    return math.degrees(G_MS2 * math.sqrt(n * n - 1.0) / (max(v_kt, 1.0) * KT_MS))


def clock_code(t: float) -> float:
    """교착 시계 [s] -> [0, 1] (로그 눈금, `CLOCK_T0_S` · `CLOCK_MAX_S`)."""
    return min(1.0, math.log1p(t / CLOCK_T0_S) / math.log1p(CLOCK_MAX_S / CLOCK_T0_S))


def _wrap180(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def _snap(x: float, thr: float) -> float:
    return 1.0 if x > thr else (-1.0 if x < -thr else 0.0)


def _point_code(lead_deg: float, closure_dps: float) -> float:
    """원뿔에 넣는 데 걸리는 시간의 부호화.  안이면 0, 못 넣으면 1, 아니면 tanh(t / 10)."""
    a = lead_deg - WEZ_CONE_DEG
    if not (a > 0.0):
        return 0.0
    if not (closure_dps > 0.0):
        return 1.0
    return math.tanh(a / (closure_dps * POINT_REF_S))


# ---------------------------------------------------------------- 본체

class State(V2.State):
    """39 개 원시 채널 -> 389 차원.  v2 `State` 와 같은 계약 (`__call__` 한 스텝 한 번,
    `note_action` 은 그 다음, `channels` 는 읽기 전용, `new_episode`)."""

    dim = DIM
    version = VERSION
    #: 고도 칸 방식.  False = tanh((고도 - 19,000 ft) / 1,000 ft) (판 3 · 6 · 7), True = 고도 띠 직선 0 ~ 1 (판 8).
    alt_linear = False

    def _alt_feat(self, h: float) -> float:
        if self.alt_linear:
            return min(max((h - ALT_LIN_LO_FT) / ALT_LIN_SPAN_FT, 0.0), 1.0)
        return math.tanh((h - ALT_PENALTY_FT) / ALT_PEN_REF_FT)

    def reset(self) -> None:
        super().reset()
        #: 교착 시계 [s] -- (내 WEZ, 상대 WEZ, 피해 준, 피해 받은)
        self.clock = np.zeros(4)
        #: 긴 기억 (신호 4, 시간상수 2) 와 편향 보정 가중치 (시간상수 2)
        self.lmem = np.zeros((len(LMEM_SIGNALS), len(LMEM_TAUS_S)))
        self.lmem_w = np.zeros(len(LMEM_TAUS_S))
        #: 시선 누적 회전 [deg] (순, 절대) 와 직전 시선 방위각 [deg]
        self.los_turn = np.zeros(2)
        self._prev_az = 0.0
        #: 상대 행동 추정 이력 (칸 0 = t-2), 값은 {-1, 0, +1}
        self.opp_hist = np.zeros((OPP_HIST_LEN, 2))
        #: 추정에 쓰는 직전 값 -- 상대 롤각 [deg], 롤 각속도 [deg/s], 추력-항력 추정 [m/s^2]
        self._prev_phi = 0.0
        self._prev_p = 0.0
        self._prev_s = 0.0
        #: 판 첫 스텝의 속도 [m/s] (나, 상대)
        self.v0 = np.zeros(2)

    # -- 누적 -----------------------------------------------------------------

    def _accumulate(self, g: dict) -> None:
        first = self._first
        super()._accumulate(g)                 # v2 (체력 · 조준 · 각속도 · 가속도 · 기억)
        self._accumulate3(g, first)

    @staticmethod
    def _los_az(g: dict) -> float:
        dp = g["dp"]
        return math.degrees(math.atan2(float(dp[1]), float(dp[0])))

    def _thrust_est(self, g: dict) -> float:
        """상대 추력 - 항력 추정 `s` [m/s^2] (이번 스텝 가속도로)."""
        v = g["pv"]
        spd = float(np.linalg.norm(v))
        sc = max(spd, 1.0)
        a = float(v @ self.acc[1]) / sc + G_MS2 * (-float(v[2])) / sc
        x = max(spd / KT_MS / 100.0, 1.0)
        nz = self._nz(1, g["n_opp"])
        return a + EST_K_IND * nz * nz / (x * x) + EST_A0

    def _accumulate3(self, g: dict, first: bool) -> None:
        phi = math.degrees(float(g["prot"][0]))
        az = self._los_az(g)
        if first:
            self.v0[:] = (g["speed_own"], g["speed_opp"])
            self._prev_az = az
            self._prev_phi = phi
            return
        dt = self.dt
        k = self.steps                        # 판 첫 스텝 뒤 몇 번째 (v2 가 방금 셌다)
        # 교착 시계
        self.clock += dt
        ev = (g["in_wez_own"], g["in_wez_opp"], self.hit[0] > 0.0, self.hit[1] > 0.0)
        for i, e in enumerate(ev):
            if e:
                self.clock[i] = 0.0
        # 긴 기억 (편향 보정)
        x = self.lmem_signals(g)
        for j, tau in enumerate(LMEM_TAUS_S):
            a = 1.0 - math.exp(-dt / tau)
            self.lmem[:, j] += a * (x - self.lmem[:, j])
            self.lmem_w[j] += a * (1.0 - self.lmem_w[j])
        # 시선 누적 회전
        d = _wrap180(az - self._prev_az)
        self._prev_az = az
        e = math.exp(-dt / LOS_TURN_TAU_S)
        self.los_turn[0] = self.los_turn[0] * e + d
        self.los_turn[1] = self.los_turn[1] * e + abs(d)
        # 상대 행동 추정 -- 칸 0 = t-2 스텝의 실효 명령
        p = _wrap180(phi - self._prev_phi) / dt
        s = self._thrust_est(g)
        est = (0.0, 0.0)
        if k >= 2:
            h_ft = -float(g["pp"][2]) / FT_M
            mb = max_bank_deg(g["speed_opp"] / KT_MS, h_ft)
            b = (phi + EST_T1_S * p + EST_T2_S2 * (p - self._prev_p) / dt) / mb
            est = (_snap(b, EST_BANK_THR), _snap(self._prev_s, EST_ACC_THR))
        self.opp_hist[1:] = self.opp_hist[:-1].copy()
        self.opp_hist[0] = est
        self._prev_phi, self._prev_p, self._prev_s = phi, p, s

    def lmem_signals(self, g: dict) -> np.ndarray:
        """긴 기억 신호 4 개 (눈금 전 단위: m, deg, deg, m/s)."""
        ata = math.degrees(math.atan2(g["ata_s"], g["ata_c"]))
        ata_opp = 180.0 - math.degrees(math.atan2(g["aa_s"], g["aa_c"]))
        return np.array([g["r"], ata, ata_opp, g["range_rate"]])

    # -- 새 46 칸 -------------------------------------------------------------

    def _new(self, g: dict) -> list[float]:
        out: list[float] = []
        # --- A. 결판 ---
        left = max(0.0, self.t_max - self.steps * self.dt)
        hp_own = _clip(1.0 - self.dmg_to_own, 0.0, 1.0)
        hp_opp = _clip(1.0 - self.dmg_to_opp, 0.0, 1.0)
        for trk, hp in ((self.track["own"], hp_opp), (self.track["opp"], hp_own)):
            need = max(0.0, TRACK_LOCK_S - trk) + hp / FLAT_DAMAGE
            out.append(math.tanh((left - need) / KILL_REF_S))
        out += [clock_code(c) for c in self.clock]
        for i, sig in enumerate(LMEM_SIGNALS):
            for j in range(len(LMEM_TAUS_S)):
                w = self.lmem_w[j]
                if not (w > 0.0):
                    out.append(0.0)
                    continue
                m = self.lmem[i, j] / w
                if sig == "range":
                    out.append(_range_code(m))
                elif sig == "range_rate":
                    out.append(math.tanh(m / V2.CLOSURE_REF_MS))
                else:
                    out.append(1.0 - m / 90.0)
        out += [math.tanh(self.los_turn[0] / LOS_TURN_REF_DEG),
                math.tanh(self.los_turn[1] / LOS_TURN_REF_DEG)]
        out += self._point(g)
        # --- B. 고도 벌점 대비 ---
        v_kt = (g["speed_own"] / KT_MS, g["speed_opp"] / KT_MS)
        h_ft = (-float(g["op"][2]) / FT_M, -float(g["pp"][2]) / FT_M)
        out += [self._alt_feat(h) for h in h_ft]
        for k, n in ((0, g["n_own"]), (1, g["n_opp"])):
            out.append(math.tanh((n_max(v_kt[k], h_ft[k]) - self._nz(k, n)) / LIFT_REF_G))
        out += [math.tanh((v - V_MIN_KT) / SPD_MARGIN_REF_KT) for v in v_kt]
        # --- C. 상대 행동 추정 ---
        out += list(self.opp_hist.reshape(-1))
        # --- D. 판 시작 ---
        out += [_clip(2.0 * (v - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0) for v in self.v0]
        return out

    def _point(self, g: dict) -> list[float]:
        """선회 싸움 -- 나 / 상대가 상대 / 나를 30 도 원뿔에 넣는 데 걸리는 시간 (부호화).

        각은 환경 무기 모델의 리드각(`lead_own/opp`, 조준점 대 환경 기수벡터), 도는 속도는
        `envelope` 의 지금 속도 · 고도 선회율, 시선이 도망하는 속도는 시선 방위각의 순간
        변화율 `(dp x dv)_z / r_h^2`.  원뿔 쪽으로 최대로 돌면 각이 `선회율 - 부호 x 시선율`
        로 좁혀진다 (부호 = 조준점이 기수의 오른쪽이면 +).  수평만 본다 -- 고도가 잠긴 과제다.
        """
        dp, dv = g["dp"], g["dv"]
        rh2 = max(float(dp[0] * dp[0] + dp[1] * dp[1]), 1.0)
        w_los = math.degrees(float(dp[0] * dv[1] - dp[1] * dv[0]) / rh2)
        aim = dp + dv * (g["r"] / V2.MUZZLE_MS)
        out = []
        for k, (who, sgn_aim, lead) in enumerate((("o", 1.0, g["lead_own"]),
                                                  ("p", -1.0, g["lead_opp"]))):
            rot = g["orot"] if k == 0 else g["prot"]
            spd = g["speed_own"] if k == 0 else g["speed_opp"]
            h = -float((g["op"] if k == 0 else g["pp"])[2]) / FT_M
            c, s = math.cos(float(rot[2])), math.sin(float(rot[2]))
            side = sgn_aim * (-s * float(aim[0]) + c * float(aim[1]))
            sgn = 1.0 if side >= 0.0 else -1.0
            closure = turn_rate_deg_s(spd / KT_MS, h) - sgn * w_los
            out.append(_point_code(lead, closure))
        return out

    def _vector(self, g: dict, v1: np.ndarray) -> np.ndarray:
        """v2 343 칸(그대로) + 새 46 칸."""
        o = np.empty(DIM, dtype=np.float32)
        o[:V2DIM] = super()._vector(g, v1)
        new = np.asarray(self._new(g), dtype=np.float64)
        new = np.nan_to_num(new, nan=0.0, posinf=1.0, neginf=-1.0)
        o[V2DIM:] = np.clip(new, -1.0, 1.0)
        return o

    def channels(self, obs) -> dict[str, float]:
        """이름 붙인 389 칸.  **누적을 건드리지 않는다**."""
        d = V2.O.unpack(obs)
        g = self._geometry(self._plane(d, "own"), self._plane(d, "opp"))
        v1 = self._v1._vector(self._v1._geometry(self._v1._plane(d, "own"),
                                                 self._v1._plane(d, "opp")))
        return dict(zip(NAMES, (float(x) for x in self._vector(g, v1))))

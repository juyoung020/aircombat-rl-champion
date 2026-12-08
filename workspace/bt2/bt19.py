"""룰베이스 BT v3 (2026-11-25) -- 상대 부류를 알아보고 전술을 고르는 범용 스크립트 조종사.

v2 (`my_bt2.py`, 이름표 `bt2`) 를 복사해 상대별 값을 더한 판이다 (h1_final 전용 값, 다시 찾은 수평 접근 값, 부류 여덟).
학습된 정책은 없다 -- 규칙과, 상대의 서두 움직임을 적어 둔 **지문 표** (`my_bt3_table.npz`) 뿐이다.
출력은 교수님 `project_wvr` 의 연속 행동 (기수 +-30 도 · 속도 +-20 kt, 고도 명령 없음), 입력은 관측 39 채널.

    import my_bt3                                   # 교수님 `baselines.BY_NAME` 에 "bt3" 를 더한다
    python my_h2h.py <모델 zip> bt3 --games 100 --deterministic     # A = 모델, B = bt3 (봇 이름은 두 번째 자리)
    python my_bt3.py --export <폴더>                 # 교수님 형식 팀 폴더 (policy.py · wrappers.py · policy_net.zip = 지문 표)
    python my_bt3_build.py                          # 지문 표를 다시 만든다 (상대나 서두가 바뀌었을 때)

행동 트리 (위에서부터, 먼저 맞는 가지):

    0. 안전        뱅크가 92 도를 넘으면 같은 쪽 명령으로 되돌리고, 바닥 여유가 없으면 뱅크를 줄인다 (강하 조작 중은 뺀다)
    1. 이탈        교차를 지났거나 피하기로 했으면 상대를 꼬리에 두고 650 kt 로 곧게
    2. 서두        처음 8 초: 상대를 80 도 비껴 두고 478 kt.  그동안 상대의 기수 · 속도 · 뱅크 · 고도를 1 초마다 적는다
    3. 부류 가르기  8 초에 지문 표와 견준다 (가까운 3 개의 다수결) -> `PROFILES`
           강하 접근      -- 대부분의 상대 (`DIVE`).  상대 꼴에 따라 값만 다른 판: h1_2147 (`DIVE_H`) · 압박돌격 (`DIVE_P`) ·
                             energy (`DIVE_E`) · h1_final / 첫교차회피 (`DIVE_B`)
           수평 접근      -- x512 계열 꼴.  20 초에 한 번 더 견줘 (가까운 9 개) 이길 수 있는 쪽이 아니면 피한다 (이탈),
                             그때 상대가 6.5 km 보다 멀면 계열이 아니니 강하 접근으로 돌린다
    4. 강하 접근    비껴 다가가다가 교차까지 약 10 초 남았을 때 스플릿-S 꼴로 내려가 (`Dive`), 3 차원 조준으로 올려 쏘며 교차한다
    5. 수평 접근    v1 과 같은 꼴 (멀리서 크게 비껴 577 kt 로 휘어 들어와 정조준), 값은 66,010 · 50,100 · 반격거북이에 같이 맞춘 것

왜 이렇게 나뉘나, 값을 어떻게 찾았나, 상대별 결과는 `docs/룰베이스_BT_v3.md`.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

# --- 환경 상수 (aircombat_gym 과 수동 동기) -----------------------------------------------------------------------------
MUZZLE_MS = 1050.0
KT_TO_MS = 0.514444
FT = 0.3048
D_HEADING_MAX = 30.0
D_SPEED_MAX = 20.0
HOLD = 1e-3                    # 기수 델타 0 은 "지난 목표 유지" -- 지금 기수를 잡으려면 아주 작은 값

# --- 공통 ---------------------------------------------------------------------------------------------------------------
T_CLASSIFY_S = 8.0             # 서두 끝, 부류를 가르는 시각
OPEN_BETA_DEG = 80.0           # 서두: 상대를 이만큼 비껴 두고
OPEN_V_KT = 478.0              # 이 속도로 (강하 진입이 되는 속도 창 안)
OPEN_GAIN = 4.6                # 기수 오차 -> 기수 델타
T_RECHECK_S = 20.0             # 수평 접근 길에서 한 번 더 가르는 시각 (그때 거리 약 5 km -- 돌아서도 안 맞는다)
K_FIRST, K_SECOND = 3, 9       # 견주는 이웃 수
WIN_SHARE = 0.35               # 2 단계: 이웃 가운데 "이길 수 있는 쪽" 이 이보다 많으면 수평 접근을 계속
FAMILY_MAX_M = 6500.0          # x512 계열은 20 초에 4.5 ~ 5.3 km 까지 온다 -- 그때 이보다 멀면 계열이 아니다 (강하 접근으로)
PASS_RANGE_M = 2500.0          # 이 거리 안에서 거리가 벌어지기 시작하면 교차를 지난 것
V_OUT_KT = 650.0
OUT_LIMIT_DEG = 3.0            # 이탈 중 기수 델타 한계 (뱅크 약 60 도)
OUT_NEAR_M = 3000.0
OUT_FREE_DEG = 25.0
OUT_DEAD_DEG = 1.0
NEW_GAME_JUMP_M = 500.0
ROLLOVER_DEG = 92.0            # 이 뱅크를 넘으면 굴러 넘어가는 중 -- 같은 쪽 명령으로 되돌린다
GUARD_ALT_FT = 19400.0         # 예측 바닥이 이 아래면 뱅크를 줄이기 시작
GUARD_FLOOR_FT = 19150.0       # 예측 바닥이 여기면 날개를 편다
LATE_FROM_S = 25.0             # 이 뒤로는 무게가 늘어 당겨 올리는 힘이 준다 -- 초당 1 % 씩 손실을 크게 본다
LATE_GAIN = 0.01
BANK_MAX_DEG = 78.0            # 조준 중 뱅크 한계 (기수 델타 3.9 도)

# --- 강하 접근 (진화 탐색: 상대 10 개 묶음, 시드 61,000 대) --------------------------------------------------------------
DIVE = dict(
    v_in=478.0,                # 접근 속도 -- 진입 조작이 되는 속도 창 (466 ~ 483 kt) 의 가운데
    b_far=80.0, r_far=9000.0,  # 이 거리 밖에서는 상대를 이만큼 비껴 둔다 [도]
    b_dive=39.1, r_dive=5450.0,  # 이 거리에서 비낌 각도 (사이는 직선 보간)
    gain=4.6,                  # 기수 오차 -> 기수 델타
    t_dive=10.14,              # 바닥을 찍을 거리까지 남은 시간이 이 아래로 오면 강하 시작 [s]
    t_late=3.0,                # 그보다 이만큼 넘게 늦었으면 강하를 건너뛴다
    t_min=11.6,                # 판 시작 뒤 이 시각 전에는 진입이 안 된다
    r_bottom=880.0,            # 바닥을 찍고 싶은 거리 [m]
    v_lo=466.0, v_hi=483.0,    # 진입 속도 창 (14 초 뒤로 초당 2.5 kt 씩 위가 넓어진다, 최대 +12)
    phi_ret=120.9,             # 넘긴 뱅크가 이 각도면 되돌린다 (115 도 = 약 450 ft, 125 도 = 약 800 ft)
    floor=19150.0,             # 넘기는 중 예측 바닥이 이 아래면 바로 되돌린다
    floor_tgt=19190.0, m_span=155.5,   # 예측 바닥이 floor_tgt + m_span 아래로 오면 뱅크를 줄여 당겨 올린다
    # 되돌린 뒤의 3 차원 조준 (`RuleBT3._aim_bank`)
    k_h=22.6,                  # 좌우 오차 1 도에 뱅크 몇 도
    tau=0.37,                  # 오차 변화율을 이만큼 앞서 본다 [s]
    dive2=0.0,                 # 1 이면 모델식 강하 (풀기 -> 감기 -> 꺾기 -> phi_ret 까지 밀기 -> 작은 명령으로 되돌리기)
    ret_cmd=3.5,
    pre_r=0.0,                 # > 0: 이 거리 안에서는 상대 쪽으로 최대 선회를 걸어 둔다 (강하가 바로 시작되게)
    react=0.0,                 # 1 이면 상대가 넘기려고 감는 것 (뱅크가 반대로 넘어감) 을 보고 그때 강하한다 -- 나중에 내려가는 쪽이 낮다
    re_hi=45.0, re_lo=35.0, re_win=1.6, re_rmin=2600.0, re_rmax=5200.0, t_dead=7.5,
    mpc=0.0,                   # 1 이면 되돌린 뒤 조준을 앞을 내다보고 고른다 (`Lookahead`)
    mpc_r=4000.0, mpc_h=3.0, mpc_w=1.0, mpc_every=2.0, mpc_seg=0.8,
    kv=0.0,                    # > 0: 피치를 뱅크 크기로 조절한다 -- 상하 오차 1 도에 초당 kv 도만 올린다 (나머지는 뱅크를 세워 버린다)
    q_max=13.5, band=3.0,      # 날개를 폈을 때 피치가 오르는 속도 [도/초], 좌우를 바꾸는 오차 [도]
    v_lead=0.0,                # 조준점보다 이만큼 아래를 겨눈다 [도] (늦게 올라온다)
    w_h=1.37, v0=0.52,         # 조준점이 기수선보다 v0 도 넘게 위면 뱅크를 atan2(w_h x 좌우 오차, 상하 오차) 로 묶는다
)
#: h1_2147 꼴에 쓰는 값 (같은 탐색을 그 상대 하나로) -- 크게 비껴 날아 상대가 따라 내려오지 않게 한다
DIVE_H = dict(DIVE, v_in=477.0, t_dive=11.07, b_dive=83.0, b_far=75.9, phi_ret=119.9, gain=4.6, floor_tgt=19064.0, m_span=191.0,
              t_min=11.7, r_dive=6311.0, r_bottom=1531.0, k_h=20.7, tau=0.34, w_h=0.96, v0=2.35)
#: 압박돌격 (이터 71,700 착취자) 꼴에 쓰는 값 (그 상대 하나로 탐색) -- 거의 옆으로 비껴 날다 강하해 크게 휘어 들어간다
DIVE_P = dict(DIVE, v_in=474.0, t_dive=12.68, b_dive=89.8, b_far=80.2, phi_ret=119.7, gain=1.84, floor_tgt=19110.0, m_span=200.0,
              r_dive=6625.0, r_bottom=1563.0, k_h=18.0, tau=0.30, w_h=0.99, v0=2.6)
#: energy 꼴에 쓰는 값 (그 상대 하나로 탐색) -- 조금 늦게 내려가 580 kt 로 스쳐 가는 상대를 잡는다
DIVE_E = dict(DIVE, v_in=479.0, t_dive=9.33, b_dive=36.8, b_far=78.5, phi_ret=121.6, gain=4.5, floor_tgt=19090.0, m_span=228.0,
              r_dive=5900.0, r_bottom=940.0, k_h=19.6, tau=0.47, w_h=1.33, v0=0.5)
#: 첫교차회피 꼴에 쓰는 값 -- 조금 얕고 느슨한 조준 (이 둘은 봇보다 깊이 내려가는 판이 있어 봇이 오래 낮게 머물면 진다)
DIVE_B = dict(DIVE, t_dive=10.3, b_dive=44.6, phi_ret=120.0, floor_tgt=19150.0, m_span=195.0, r_bottom=1000.0, k_h=20.0, tau=0.5, w_h=1.0, v0=1.0)
#: h1_final 꼴에 쓰는 값 (그 상대 하나로 탐색) -- 크게 비껴 (75.7 도) 내려가 낮게 오래 머문다
DIVE_F = dict(DIVE, v_in=474.9, t_dive=10.56, b_dive=75.7, b_far=81.7, phi_ret=120.4, gain=4.28, floor_tgt=19047.0, m_span=233.0,
              r_dive=6657.0, r_bottom=1599.0, k_h=12.7, tau=0.28, w_h=0.885, v0=-0.06)
#: 8 초 지문의 부류 -> (전술, 값)
PROFILES = {0: ("dive", DIVE), 1: ("level", None), 2: ("dive", DIVE_H), 3: ("dive", DIVE_P), 4: ("dive", DIVE_E), 5: ("dive", DIVE_B),
            6: ("dive", DIVE_F), 7: ("level_sure", None)}
FORCED = {"dive": 0, "level": 1, "dive_h": 2, "dive_p": 3, "dive_e": 4, "dive_b": 5, "dive_f": 6, "level_sure": 7}

# --- 수평 접근 (진화 탐색: x512 계열 7 개 묶음) --------------------------------------------------------------------------
LEVEL_RANGE_M = (1200.0, 1800.0, 2500.0, 3500.0, 5000.0, 8000.0)
LEVEL_BETA_DEG = (-0.64, -12.19, 7.46, 9.21, 78.63, 77.55)
LEVEL_V_KT = 571.2
LEVEL_GAIN = 5.57
SIDE_LOCK_M = 6000.0

TABLE = pathlib.Path(r"C:/aircombat-rl-private/student/my_bt3_table.npz")
FEATURES = ("psi", "dv", "bank", "alt")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _interp(xs, ys, x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + (ys[i] - ys[i - 1]) * t
    return ys[-1]


def _geometry(me, foe) -> tuple[float, float, float, float]:
    """(거리 [m], 상대 방위 [rad, 오른쪽 +], 리드 조준점 방위 [rad], 거리 변화율 [m/s]).  환경 `engagement.look` 과 같은 식."""
    dx, dy, dz = foe[0] - me[0], foe[1] - me[1], foe[2] - me[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    rvx, rvy, rvz = foe[3] - me[3], foe[4] - me[4], foe[5] - me[5]
    tof = r / MUZZLE_MS
    psi = me[11]
    bearing = _wrap(math.atan2(dx, dy) - psi)
    lead = _wrap(math.atan2(dx + rvx * tof, dy + rvy * tof) - psi)
    r_dot = (dx * rvx + dy * rvy + dz * rvz) / max(1e-6, r)
    return r, bearing, lead, r_dot


def aim_errors(me, foe) -> tuple[float, float]:
    """리드 조준점까지의 오차 [도]: (좌우, 오른쪽 +), (상하, 위 +).  환경의 사거리 판정 (`engagement.look`) 과 같은 조준점 · 같은 기수선."""
    dx, dy, dz = foe[0] - me[0], foe[1] - me[1], foe[2] - me[2]
    tof = math.sqrt(dx * dx + dy * dy + dz * dz) / MUZZLE_MS
    ax, ay, az = dx + (foe[3] - me[3]) * tof, dy + (foe[4] - me[4]) * tof, dz + (foe[5] - me[5]) * tof
    e_h = math.degrees(_wrap(math.atan2(ax, ay) - me[11]))
    e_v = math.degrees(math.atan2(az, math.hypot(ax, ay)) - math.atan(math.sin(me[10])))
    return e_h, e_v


def level_loss_ft(hdot_fts: float) -> float:
    """지금 날개를 펴면 더 잃는 고도 [ft].  단독 비행 보정 (`docs/과뱅크와_고도_실험.md`), 넘겼다 되돌린 직후에 맞춘 식."""
    if hdot_fts >= 0.0:
        return 0.0
    return max(0.0, 0.0096 * hdot_fts * hdot_fts - 0.16 * abs(hdot_fts))


def predicted_bottom_ft(h_ft: float, hdot_fts: float, bank_deg: float, t: float) -> float:
    """지금 날개를 펴면 멈출 고도 [ft].  롤아웃 동안 하강률이 남고, 후반에는 당겨 올리는 힘이 준다."""
    late = 1.0 + LATE_GAIN * max(0.0, t - LATE_FROM_S)
    return h_ft - level_loss_ft(hdot_fts) * late - abs(min(0.0, hdot_fts)) * abs(bank_deg) / 200.0


# =====================================================================================================================
# 강하 조작 -- 스플릿-S 꼴
# =====================================================================================================================

class Dive:
    """기수 명령만으로 내려가는 조작.  `step(me)` -> (기수 델타, 상태): "run" 진행 중 · "done" 되돌림 끝 · "fail" 못 넘김.

    PRE     s 쪽 선회, 뱅크 76 도를 넘고 0.4 초
    WIND    반대로 -72 도까지 감는다 (롤 운동량)
    FLICK   s 쪽으로 되돌린다.  85 도를 넘으면
    PUSH    **반대 명령**을 준다 -- 뱅크가 100 도를 넘으면 오토파일럿의 `wrap(phi_cmd - phi)` 부호가 뒤집혀 "더 넘겨라" 가 된다
    RETURN  뱅크가 `phi_ret` 에 닿으면 s 쪽 명령으로 되돌리고, 88 도 아래로 오면 끝

    470 ~ 483 kt 에서 판 14 초부터 된다 (490 kt 는 18 초, 500 kt 는 22 초부터).  반대쪽으로 기운 채 시작하면 안 넘어간다.
    """

    HOLD_S, PHI_WIND, PHI_PUSH, PHI_OVER, PHI_DONE = 0.4, -72.0, 85.0, 101.0, 88.0

    def __init__(self, side: float, phi_ret: float, floor_ft: float) -> None:
        self.s = 1.0 if side >= 0 else -1.0
        self.phi_ret, self.floor = phi_ret, floor_ft
        self.phase, self.k, self.kh, self.over = "PRE", 0, 0, False

    @staticmethod
    def _bottom_ft(h_ft: float, hdot_fts: float, phi_deg: float) -> float:
        """넘기는 중의 거친 예측: 롤아웃 시간 동안 하강률이 남고, 그 뒤 125 ft/s^2 로 세운다."""
        if hdot_fts >= 0.0:
            return h_ft
        return h_ft + hdot_fts * (0.35 + abs(phi_deg) / 200.0) - hdot_fts * hdot_fts / 250.0

    def step(self, me) -> tuple[float, str]:
        s = self.s
        phi = math.degrees(me[9]) * s
        h_ft, hdot = me[2] / FT, me[5] / FT
        self.k += 1
        turn, back = D_HEADING_MAX * s, -D_HEADING_MAX * s
        if self.phase == "PRE":
            if phi >= 76.0:
                self.kh += 1
            if self.kh >= self.HOLD_S * 20 or self.k > 80:
                self.phase, self.k = "WIND", 0
            return turn, "run"
        if self.phase == "WIND":
            if phi <= self.PHI_WIND:
                self.phase, self.k = "FLICK", 0
                return turn, "run"
            return (turn, "fail") if self.k > 50 else (back, "run")
        if self.phase == "FLICK":
            if phi > self.PHI_PUSH:
                self.phase, self.k = "PUSH", 0
                return back, "run"
            return (turn, "fail") if self.k > 40 else (turn, "run")
        if self.phase == "PUSH":
            if phi > self.PHI_OVER:
                self.over = True
            if not self.over and self.k > 14:
                return turn, "fail"                              # 100 도를 못 넘겼다
            too_low = self._bottom_ft(h_ft, hdot, phi) < self.floor
            if (self.over and phi >= self.phi_ret) or too_low:
                self.phase, self.k = "RETURN", 0
                return turn, "run"
            return back, "run"
        if self.phase == "RETURN" and phi > self.PHI_DONE:
            return turn, "run"
        self.phase = "DONE"
        return turn, "done"


# =====================================================================================================================
# 상대 지문
# =====================================================================================================================

class Opening:
    """상대의 서두 움직임을 1 초마다: 기수 변화 [도, 나를 향한 쪽 +] · 속도 변화 [kt] · 뱅크 [도, 나를 향한 쪽 +] · 고도 - 20,000 [ft]."""

    def __init__(self) -> None:
        self.s0 = self.v0 = self.last_psi = None
        self.turned = 0.0
        self.rows: dict[int, tuple[float, float, float, float]] = {}

    def update(self, k: int, me, foe) -> None:
        v = math.sqrt(foe[3] ** 2 + foe[4] ** 2 + foe[5] ** 2) / KT_TO_MS
        if self.s0 is None:
            self.v0, self.last_psi = v, foe[11]
            self.s0 = 1.0 if _wrap(math.atan2(me[0] - foe[0], me[1] - foe[1]) - foe[11]) >= 0.0 else -1.0
        self.turned += _wrap(foe[11] - self.last_psi)
        self.last_psi = foe[11]
        if k % 20 == 0:
            self.rows[k // 20] = (self.s0 * math.degrees(self.turned), v - self.v0,
                                  self.s0 * math.degrees(foe[9]), foe[2] / FT - 20000.0)

    def vector(self, seconds: int):
        """1 ~ seconds 초의 네 값을 이어 붙인 것 (지문 표의 열 순서).  아직 다 안 찼으면 None."""
        if any(t not in self.rows for t in range(1, seconds + 1)):
            return None
        return np.array([x for t in range(1, seconds + 1) for x in self.rows[t]], dtype=np.float64)


class Fingerprints:
    """지문 표 -- 검증 상대들과 미리 붙여 적어 둔 서두 움직임.

    X1 · y1     8 초 지문과 부류 (`PROFILES` 의 번호)
    W1          8 초 지문을 희게 하는 행렬 -- 같은 상대 안에서 흩어지는 방향을 줄여 놓고 거리를 잰다
    X2 · y2     수평 접근 길의 20 초 지문과 부류 (1 이길 수 있는 쪽, 0 피할 쪽)
    sd2         X2 의 열마다 표준편차 (거리를 잴 때 나눈다)
    """

    _cache: dict = {}

    def __init__(self, path) -> None:
        key = str(path)
        if key not in self._cache:
            with np.load(key) as z:
                t = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
            t["X1w"] = t["X1"] @ t["W1"]
            t["X2s"] = t["X2"] / t["sd2"]
            self._cache[key] = t
        self.t = self._cache[key]

    def first(self, x) -> int:
        """8 초 지문의 부류 (가까운 `K_FIRST` 개의 다수결)."""
        t = self.t
        d = ((t["X1w"] - x @ t["W1"]) ** 2).sum(axis=1)
        return int(np.bincount(t["y1"][np.argsort(d)[:K_FIRST]].astype(int)).argmax())

    def second(self, x) -> bool:
        """수평 접근을 계속할까."""
        t = self.t
        d = ((t["X2s"] - x / t["sd2"]) ** 2).sum(axis=1)
        return float(t["y2"][np.argsort(d)[:K_SECOND]].mean()) > WIN_SHARE


# =====================================================================================================================
# 행동 트리
# =====================================================================================================================

class RuleBT3:
    """`act(obs)` 는 39 채널 관측 -> (기수 델타 [도], 속도 델타 [kt]).

    `tactic` 은 시험용: "auto" (지문으로 고름) 말고 "dive" · "dive_h" · "dive_p" · "dive_e" · "dive_b" · "level" · "evade" 를 주면 서두 뒤에 그 전술만 쓴다.
    """

    def __init__(self, table=TABLE, tactic: str = "auto") -> None:
        self.prints = Fingerprints(table) if tactic == "auto" else None
        self.forced = tactic
        self.reset()

    def reset(self) -> None:
        self.k = 0
        self.tactic = None           # None = 서두
        self.P = DIVE
        self.side = 0.0              # 비끼는 쪽 (+1 = 상대를 내 기수 오른쪽에)
        self.passed = False
        self.mode = "IN"             # 강하 접근 안의 단계: IN -> DIVE -> TRACK
        self.dive = None
        self.dived = False
        self.rechecked = False
        self.opening = Opening()             # 지문 표를 만들 때도 이것을 읽는다 (`my_bt3_build.py`)
        self._wside = 1.0
        self._look = None
        self._ob = []                        # 상대 뱅크 기록 (시각, 도)
        self._plan = None
        self._foe_prev = None
        self._aim = None                     # 조준 오차와 그 변화율 [좌우, 상하, 좌우 변화율, 상하 변화율]
        self._last_xy = None

    # --- 0. 안전 ---------------------------------------------------------------------------------------------------------
    def act(self, obs) -> tuple[float, float]:
        d_heading, d_speed = self._tree(obs)
        if self.mode == "DIVE":
            return d_heading, d_speed
        bank = math.degrees(float(obs[9]))
        if abs(bank) > ROLLOVER_DEG:
            return (D_HEADING_MAX if bank > 0 else -D_HEADING_MAX), d_speed
        h_ft, hdot = float(obs[2]) / FT, float(obs[5]) / FT
        bottom = predicted_bottom_ft(h_ft, hdot, bank, self.k / 20.0)
        if self.mode != "TRACK" and bottom < GUARD_ALT_FT and hdot < 0.0:
            cap = 3.9 * _clip((bottom - GUARD_FLOOR_FT) / (GUARD_ALT_FT - GUARD_FLOOR_FT), 0.0, 1.0)
            d_heading = _clip(d_heading, -cap, cap) or HOLD
        return d_heading, d_speed

    def _tree(self, obs) -> tuple[float, float]:
        me = [float(v) for v in obs[0:15]]
        foe = [float(v) for v in obs[15:30]]
        # 채점기는 판 사이에 reset() 을 부르지 않는다 -- 위치 점프로 새 판을 알아챈다
        if self._last_xy is not None and math.hypot(me[0] - self._last_xy[0], me[1] - self._last_xy[1]) > NEW_GAME_JUMP_M:
            self.reset()
        self._last_xy = (me[0], me[1])
        self.k += 1
        t = self.k / 20.0
        self.opening.update(self.k, me, foe)
        r, bearing, lead, r_dot = _geometry(me, foe)
        v_kt = math.sqrt(me[3] ** 2 + me[4] ** 2 + me[5] ** 2) / KT_TO_MS
        h_ft, hdot = me[2] / FT, me[5] / FT

        # --- 3. 부류 가르기 ---
        if self.tactic is None and t >= T_CLASSIFY_S:
            self.tactic, P = self._classify()
            if P is not None:
                self.P = P
            if self.tactic == "level_sure":                              # 50,100 · 반격거북이 꼴: 20 초에 다시 견주지 않는다
                self.tactic, self.rechecked = "level", True
        if self.tactic == "level" and not self.rechecked and t >= T_RECHECK_S and self.forced == "auto":
            self.rechecked = True
            x = self.opening.vector(int(T_RECHECK_S))
            if r > FAMILY_MAX_M:
                self.tactic, self.side = "dive", 0.0                     # 아직 이만큼 멀면 계열이 아니다 -- 강하 접근으로
            elif x is not None and not self.prints.second(x):
                self.tactic = "evade"

        if not self.passed and r < PASS_RANGE_M and r_dot > 0.0:
            self.passed = True

        # --- 1. 이탈 ---
        if self.passed or self.tactic == "evade":
            err = math.degrees(_wrap(bearing + math.pi))                 # 상대를 꼬리에 두는 기수까지의 오차
            lim = OUT_LIMIT_DEG if (r > OUT_NEAR_M or abs(err) < OUT_FREE_DEG) else D_HEADING_MAX
            if self.tactic == "evade" and not self.passed and abs(err) > OUT_FREE_DEG:
                lim = D_HEADING_MAX                                      # 피하기: 상대가 아직 앞에 있으면 최대로 돌아선다
            if abs(err) < OUT_DEAD_DEG:
                err = 0.0
            return _clip(err, -lim, lim) or HOLD, (D_SPEED_MAX if v_kt < V_OUT_KT else -D_SPEED_MAX)

        if self.side == 0.0 or (r > SIDE_LOCK_M and self.tactic == "level"):
            self.side = 1.0 if _geometry(foe, me)[1] >= 0.0 else -1.0    # 상대가 나를 오른쪽에 두면 나도 상대를 오른쪽에

        # --- 2. 서두: 상대가 누구든 같은 길 (지문 표가 이 길에서 적은 것이다) ---
        if self.tactic is None:
            cmd = _clip((math.degrees(lead) - self.side * OPEN_BETA_DEG) * OPEN_GAIN, -D_HEADING_MAX, D_HEADING_MAX)
            return cmd, (D_SPEED_MAX if v_kt < OPEN_V_KT else -D_SPEED_MAX)

        # --- 5. 수평 접근 ---
        if self.tactic == "level":
            err = math.degrees(lead) - self.side * _interp(LEVEL_RANGE_M, LEVEL_BETA_DEG, r)
            return (_clip(err * LEVEL_GAIN, -D_HEADING_MAX, D_HEADING_MAX),
                    D_SPEED_MAX if v_kt < LEVEL_V_KT else -D_SPEED_MAX)

        # --- 4. 강하 접근 ---
        P = self.P
        if self.mode == "IN":
            t_go = (r - P["r_bottom"]) / max(150.0, -r_dot)              # 바닥을 찍고 싶은 거리까지 남은 시간
            s = 1.0 if lead >= 0.0 else -1.0                             # 상대 쪽
            v_ok = P["v_lo"] <= v_kt <= P["v_hi"] + _clip((t - 14.0) * 2.5, 0.0, 12.0)
            bank_ok = math.degrees(me[9]) * s > -15.0                    # 반대쪽으로 기운 채로는 진입이 안 된다
            ob = math.degrees(foe[9])
            self._ob.append((t, ob))
            self._ob = [q for q in self._ob if t - q[0] <= P["re_win"]]
            wound = (abs(ob) >= P["re_lo"] and any(q[1] * ob < 0.0 and abs(q[1]) >= P["re_hi"] for q in self._ob)
                     and P["re_rmin"] < r < P["re_rmax"])
            if P["react"] > 0.5:
                go = wound or (P["t_dead"] - P["t_late"] <= t_go <= P["t_dead"])
            else:
                go = P["t_dive"] - P["t_late"] <= t_go <= P["t_dive"]
            if (self.tactic == "dive" and not self.dived and r_dot < 0.0 and t >= P["t_min"] and v_ok and bank_ok and go):
                self.mode = "DIVE"
                import os
                if os.environ.get("LOOK_DBG"):
                    print(f"DIVE-START t={t:.1f} r={r:.0f} v={v_kt:.0f} bank={math.degrees(me[9]):.0f} s={s:+.0f} wound={wound} t_go={t_go:.1f}", flush=True)
                if P["dive2"] > 0.5:
                    import dive2 as _d2
                    self.dive = _d2.Dive2(s, n_push=P["phi_ret"], ret_cmd=P["ret_cmd"], floor_ft=P["floor"])
                else:
                    self.dive = Dive(s, P["phi_ret"], P["floor"])
            else:
                beta = _interp((P["r_dive"], P["r_far"]), (P["b_dive"], P["b_far"]), r)
                cmd = _clip((math.degrees(lead) - self.side * beta) * P["gain"], -D_HEADING_MAX, D_HEADING_MAX)
                if P["pre_r"] > 0.0 and r < P["pre_r"] and not self.dived and self.tactic == "dive":
                    cmd = D_HEADING_MAX * s
                if not self.dived and t_go < P["t_dive"] + 2.0 and cmd * s < -1.0:
                    cmd = -1.0 * s                                       # 강하 직전에는 반대쪽으로 크게 기울지 않는다
                return cmd, (D_SPEED_MAX if v_kt < P["v_in"] else -D_SPEED_MAX)
        if self.mode == "DIVE":
            cmd, state = self.dive.step(me)
            if state == "run":
                if P["dive2"] > 0.5 and getattr(self.dive, "phase", "R") != "R":
                    return cmd, (D_SPEED_MAX if v_kt < P["v_in"] else -D_SPEED_MAX)      # 넘길 때까지는 속도를 붙든다
                return cmd, D_SPEED_MAX
            import os
            if os.environ.get("LOOK_DBG"):
                print(f"DIVE-END t={t:.1f} {state} phase={getattr(self.dive, 'phase', '')} r={r:.0f} h={h_ft:.0f} v={v_kt:.0f} peak={getattr(self.dive, 'peak', 0):.0f}", flush=True)
            self.dived = True
            self.mode = "TRACK"
        # TRACK: 3 차원 조준.  바닥 여유가 줄면 뱅크를 줄인다 -- 낮은 고도에서는 날개를 펴는 만큼 기수가 올라온다
        bottom = predicted_bottom_ft(h_ft, hdot, math.degrees(me[9]), t)
        cap = BANK_MAX_DEG * _clip((bottom - P["floor_tgt"]) / P["m_span"], 0.0, 1.0)
        if h_ft > 19700.0 and hdot > -50.0:
            cap = BANK_MAX_DEG
        if P["mpc"] > 0.5 and r < P["mpc_r"] and r_dot < 0.0:
            if self._look is None:
                self._look = Lookahead()
            if self._plan is None or self._plan[1] <= 0:
                b = self._look.best(obs, t, self._foe_prev, P, cap, self._aim_bank(me, foe, P, cap))
                self._plan = [b, int(P["mpc_every"])]
            self._plan[1] -= 1
            self._foe_prev = (t, list(foe))
            return self._look.command(self._plan[0], me) or HOLD, D_SPEED_MAX
        self._foe_prev = (t, list(foe))
        return self._aim_bank(me, foe, P, cap) / 20.0 or HOLD, D_SPEED_MAX

    def _aim_bank(self, me, foe, P, cap: float) -> float:
        """조준에 쓸 뱅크 [도, 오른쪽 +].

        20,000 ft 아래에서는 고도 유지 오토파일럿이 계속 당겨 올린다 -- 그래서 뱅크가 곧 기수가 도는 방향이다 (날개를 펴면
        위로, 세우면 옆으로).  좌우 오차만큼 기울이되, 조준점이 기수선보다 위에 있으면 그 비율만큼 날개를 편다.
        오차는 변화율을 `tau` 초 앞서 본 값을 쓴다 (기수가 조준점을 지나쳐 흔들리는 것을 막는다).
        """
        e_h, e_v = aim_errors(me, foe)
        if self._aim is None:
            self._aim = [e_h, e_v, 0.0, 0.0]
        a = self._aim
        a[2] = 0.6 * a[2] + 0.4 * _clip((e_h - a[0]) * 20.0, -60.0, 60.0)
        a[3] = 0.6 * a[3] + 0.4 * _clip((e_v - a[1]) * 20.0, -60.0, 60.0)
        a[0], a[1] = e_h, e_v
        ahead_h, ahead_v = e_h + P["tau"] * a[2], e_v + P["tau"] * a[3]
        if P["kv"] > 0.3 and me[2] / FT < 19900.0:
            q = _clip(P["kv"] * (ahead_v - P["v_lead"]), 0.0, P["q_max"])                # 올리고 싶은 피치 속도
            bank_v = math.degrees(math.acos(q / P["q_max"]))                              # 그만큼만 올라가게 하는 뱅크
            if abs(ahead_h) > P["band"] or self._wside == 0.0:
                self._wside = 1.0 if ahead_h >= 0.0 else -1.0
            bank = max(min(bank_v, BANK_MAX_DEG), min(P["k_h"] * abs(ahead_h), BANK_MAX_DEG)) if (ahead_h >= 0.0) == (self._wside > 0.0) else min(bank_v, BANK_MAX_DEG)
            return self._wside * min(bank, max(cap, 0.0))
        bank = min(P["k_h"] * abs(ahead_h), BANK_MAX_DEG)
        up = ahead_v - P["v0"]
        if up > 0.0:
            bank = min(bank, math.degrees(math.atan2(abs(ahead_h) * P["w_h"], up)))
        return (1.0 if ahead_h >= 0.0 else -1.0) * min(bank, cap)

    def _classify(self):
        """(전술, 값)."""
        if self.forced == "evade":
            return "evade", None
        if self.forced != "auto":
            return PROFILES[FORCED[self.forced]]
        x = self.opening.vector(int(T_CLASSIFY_S))
        return PROFILES[0] if x is None else PROFILES.get(self.prints.first(x), PROFILES[0])


# =====================================================================================================================
# 교수님 스크립트 봇 자리에 (my_h2h · my_gauntlet 의 `bt3`)
# =====================================================================================================================

def _register() -> None:
    from aircombat_gym.wvr.baselines import BY_NAME, Bot

    class BT3(Bot):
        """`RuleBT3` 를 봇 좌석에.  관측만 쓴다 (제출 형식과 같은 정보)."""

        name = "bt3"
        tactic = "auto"

        def __init__(self) -> None:
            self.bt = RuleBT3(tactic=self.tactic)

        def reset(self) -> None:
            self.bt.reset()

        def act(self, info=None, obs=None):
            d_heading, d_speed = self.bt.act(obs)
            return d_heading, d_speed, 0.0

    BY_NAME.setdefault(BT3.name, BT3)


try:
    _register()
except ImportError:          # 팀 폴더의 wrappers.py 로 복사돼 aircombat_gym 없이 읽힐 때
    pass


# =====================================================================================================================
# 교수님 형식 팀 폴더로 내보내기
# =====================================================================================================================

_POLICY_PY = '''"""룰베이스 BT v3 -- 규칙과 상대 지문 표로 난다 (`wrappers.RuleBT3`).  `policy_net.zip` 은 지문 표다.  행동은 연속."""
import numpy as np

from wrappers import D_HEADING_MAX, D_SPEED_MAX, RuleBT3


class Policy:
    ACTION_MODE = "continuous"

    def __init__(self, weights, device="cpu"):
        self.bt = RuleBT3(table=weights)

    def act(self, obs):
        d_heading, d_speed = self.bt.act(obs)
        return np.array([d_heading / D_HEADING_MAX, d_speed / D_SPEED_MAX], dtype=np.float32)

    def __str__(self):
        return "rule-based BT v2"
'''


def export(folder: str) -> None:
    """`folder` 에 policy.py · wrappers.py (이 파일 그대로) · policy_net.zip (지문 표) 을 쓴다."""
    import shutil

    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, out / "wrappers.py")
    (out / "policy.py").write_text(_POLICY_PY, encoding="utf-8")
    shutil.copyfile(TABLE, out / "policy_net.zip")              # npz 는 zip 이다 -- 이름만 채점기가 찾는 것으로
    print(f"팀 폴더: {out}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", metavar="폴더", required=True, help="교수님 형식 팀 폴더로 내보낸다")
    export(ap.parse_args().export)


# =====================================================================================================================
# 앞을 내다보는 조준 -- 기체 응답 모형으로 뱅크 계획을 굴려, (내가 맞히는 시간 - 상대가 맞히는 시간) 이 큰 것을 고른다
# =====================================================================================================================

class Lookahead:
    BANKS = (-78.0, -55.0, -32.0, -12.0, 0.0, 12.0, 32.0, 55.0, 78.0)

    def __init__(self, model_path=r"C:/aircombat-ab/bt3/model.npz"):
        import sys
        sys.path.insert(0, r"C:/aircombat-ab/bt3")
        import ap
        import dyn
        self.dyn, self.ap = dyn, ap
        self.m = dyn.Model(model_path)
        self.pairs = [(a, b) for a in self.BANKS for b in self.BANKS]

    def command(self, bank_deg: float, me) -> float:
        """그 뱅크가 나오게 하는 기수 델타 [도] (오토파일럿: 뱅크 명령 = k_psi x 기수 오차 - k_psi_r x 요 레이트)."""
        G = self.ap.G
        return _clip(math.degrees((math.radians(bank_deg) + G.k_psi_r * me[14]) / G.k_psi), -D_HEADING_MAX, D_HEADING_MAX)

    def best(self, obs, t, foe_prev, P, cap, base_bank) -> float:
        dyn, I = self.dyn, self.dyn.I
        me = [float(v) for v in obs[0:15]]
        foe = [float(v) for v in obs[15:30]]
        cands = [(a, b) for a, b in self.pairs if abs(a) <= cap + 1.0] or [(0.0, 0.0)]
        cands.append((base_bank, base_bank))
        N = len(cands)
        b1 = np.array([c[0] for c in cands])
        b2 = np.array([c[1] for c in cands])
        S = np.repeat(dyn.from_obs(obs, t)[None, :], N, axis=0)
        # 상대: 지금 움직임을 그대로 잇는다 (선회율 · 피치율 · 속도 일정)
        ox, oy, oh = foe[0], foe[1], foe[2]
        ovx, ovy, ovz = foe[3], foe[4], foe[5]
        opsi, oth = foe[11], math.atan(math.sin(foe[10]))
        och = math.atan2(ovx, ovy)
        ovh = math.hypot(ovx, ovy)
        if foe_prev is not None and 0.0 < t - foe_prev[0] < 0.3:
            dt0 = t - foe_prev[0]
            p = foe_prev[1]
            w_psi = _wrap(foe[11] - p[11]) / dt0
            w_ch = _wrap(och - math.atan2(p[3], p[4])) / dt0
            w_th = (oth - math.atan(math.sin(p[10]))) / dt0
            a_z = (ovz - p[5]) / dt0
        else:
            w_psi = w_ch = w_th = a_z = 0.0
        w_th = _clip(w_th, -0.35, 0.35)
        a_z = _clip(a_z, -60.0, 60.0)
        G = self.ap.G
        trk_me = np.full(N, float(obs[32]))
        trk_op = np.full(N, float(obs[33]))
        score = np.zeros(N)
        hmin = np.full(N, 1e9)
        alive = np.ones(N, bool)
        steps = int(P["mpc_h"] / 0.05)
        seg = int(P["mpc_seg"] / 0.05)
        for k in range(steps):
            tk = (k + 1) * 0.05
            bank = np.where(k < seg, b1, b2)
            d = np.degrees((np.radians(bank) + G.k_psi_r * S[:, I["r"]]) / G.k_psi)
            d = np.where(np.abs(d) < 1e-3, 1e-3, np.clip(d, -30.0, 30.0))
            S = self.m.step(S, d, np.full(N, 20.0))
            # 상대 한 스텝
            opsi += w_psi * 0.05
            och += w_ch * 0.05
            oth = _clip(oth + w_th * 0.05, -0.45, 0.45)
            ovz = _clip(ovz + a_z * 0.05, -110.0, 110.0)
            ox += ovh * math.sin(och) * 0.05
            oy += ovh * math.cos(och) * 0.05
            oh += ovz * 0.05
            x, y, h = S[:, I["x"]], S[:, I["y"]], S[:, I["h"]] * FT
            psi, th, v, vz = S[:, I["psi"]], S[:, I["th"]], S[:, I["v"]], S[:, I["vz"]]
            vh = np.sqrt(np.maximum((v * KT_TO_MS) ** 2 - vz ** 2, 1.0))
            chi = psi + S[:, I["off"]]
            mvx, mvy = vh * np.sin(chi), vh * np.cos(chi)
            dx, dy, dz = ox - x, oy - y, oh - h
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            tof = r / MUZZLE_MS
            ax, ay, az = dx + (ovh * math.sin(och) - mvx) * tof, dy + (ovh * math.cos(och) - mvy) * tof, dz + (ovz - vz) * tof
            c_me = (ax * np.sin(psi) + ay * np.cos(psi) + az * np.sin(th)) / (np.sqrt(ax * ax + ay * ay + az * az) * np.sqrt(1.0 + np.sin(th) ** 2) + 1e-9)
            ang_me = np.degrees(np.arccos(np.clip(c_me, -1.0, 1.0)))
            bx, by, bz = -ax, -ay, -az
            c_op = (bx * math.sin(opsi) + by * math.cos(opsi) + bz * math.sin(oth)) / (np.sqrt(bx * bx + by * by + bz * bz) * math.sqrt(1.0 + math.sin(oth) ** 2) + 1e-9)
            ang_op = np.degrees(np.arccos(np.clip(c_op, -1.0, 1.0)))
            rng = (r >= 150.0) & (r <= 1500.0)
            in_me = (ang_me <= 30.0) & rng & alive
            in_op = (ang_op <= 30.0) & rng & alive
            trk_me = np.where(in_me, trk_me + 0.05, 0.0)
            trk_op = np.where(in_op, trk_op + 0.05, 0.0)
            score += (trk_me >= 1.0) * 1.0 - P["mpc_w"] * (trk_op >= 1.0)
            # 사거리 밖 (아직 멀다) 에서는 조준 각도를 줄이는 쪽으로
            score -= np.where(alive & (r > 150.0), 0.004 * np.minimum(ang_me, 60.0) * (1.0 if k >= steps // 2 else 0.3), 0.0)
            alive &= r > 150.0
            hmin = np.minimum(hmin, S[:, I["h"]])
        hd = S[:, I["vz"]] / FT
        bottom = S[:, I["h"]] - np.where(hd < 0, np.maximum(0.0, 0.0096 * hd * hd - 0.16 * np.abs(hd)), 0.0)
        bad = (hmin < P["floor_tgt"] - 40.0) | (bottom < P["floor_tgt"] - 60.0)
        score = np.where(bad, score - 500.0, score)
        score[-1] += 0.05                                     # 같으면 원래 조준
        j = int(np.argmax(score))
        import os
        if os.environ.get("LOOK_DBG"):
            pick = lambda x, y: next((float(score[i]) for i, c in enumerate(cands) if c == (x, y)), None)      # noqa: E731
            print(f"LOOK t={t:.2f} best={cands[j]} sc={score[j]:.2f} | LL={pick(-78.0, -78.0)} RR={pick(78.0, 78.0)} 00={pick(0.0, 0.0)} base={base_bank:.0f}:{score[-1]:.2f} | w_psi={math.degrees(w_psi):.1f} w_th={math.degrees(w_th):.1f} az={a_z:.0f}", flush=True)
        return float(b1[j])

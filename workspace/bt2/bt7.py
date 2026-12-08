"""룰베이스 BT v2 (2026-11-24) -- 상대 부류를 알아보고 전술을 고르는 범용 스크립트 조종사.

v1 (`my_bt.py`, 이름표 `bt`) 은 x512 이터 66,010 하나에 맞춘 것이다.  v2 (`bt2`) 는 검증 상대 22 개 전부를 상대로 만든다.
학습된 정책은 없다 -- 규칙과, 상대의 서두 움직임을 적어 둔 **지문 표** (`my_bt2_table.npz`) 뿐이다.
출력은 교수님 `project_wvr` 의 연속 행동 (기수 +-30 도 · 속도 +-20 kt, 고도 명령 없음), 입력은 관측 39 채널.

    import my_bt2                                   # 교수님 `baselines.BY_NAME` 에 "bt2" 를 더한다
    python my_h2h.py <모델 zip> bt2 --games 100 --deterministic     # A = 모델, B = bt2 (봇 이름은 두 번째 자리)
    python my_bt2.py --export <폴더>                 # 교수님 형식 팀 폴더 (policy.py · wrappers.py · policy_net.zip = 지문 표)
    python my_bt2_build.py                          # 지문 표를 다시 만든다 (상대가 바뀌었을 때)

행동 트리 (위에서부터, 먼저 맞는 가지):

    0. 안전        뱅크가 92 도를 넘으면 같은 쪽 명령으로 되돌리고, 바닥 여유가 없으면 뱅크를 줄인다 (강하 조작 중은 뺀다)
    1. 이탈        교차를 지났거나 피하기로 했으면 상대를 꼬리에 두고 650 kt 로 곧게
    2. 서두        처음 8 초: 상대를 80 도 비껴 두고 478 kt.  그동안 상대의 기수 · 속도 · 뱅크 · 고도를 1 초마다 적는다
    3. 부류 가르기  8 초에 지문 표와 견준다 (가까운 3 개의 다수결)
           강하 접근      -- 대부분의 상대
           강하 접근 (h)  -- h1_2147 꼴: 같은 전술, 그 상대에 맞춘 값
           수평 접근      -- x512 계열 꼴.  20 초에 한 번 더 견줘 (가까운 9 개) 이길 수 있는 쪽이 아니면 피한다 (이탈)
    4. 강하 접근    비껴 다가가다가 교차까지 10.3 초 남았을 때 스플릿-S 꼴로 내려가 (`Dive`) 아래에서 올려 쏘며 교차한다
    5. 수평 접근    v1 과 같은 꼴 (멀리서 크게 비껴 577 kt 로 휘어 들어와 정조준), 값은 66,010 · 50,100 · 반격거북이에 같이 맞춘 것

왜 이렇게 나뉘나, 값을 어떻게 찾았나, 상대별 결과는 `docs/룰베이스_BT_v2.md`.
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
P_FLOOR = 19150.0              # 넘기는 중 예측 바닥이 이 아래면 바로 되돌린다

# --- 공통 ---------------------------------------------------------------------------------------------------------------
T_CLASSIFY_S = 8.0             # 서두 끝, 부류를 가르는 시각
T_RECHECK_S = 20.0             # 수평 접근 길에서 한 번 더 가르는 시각 (그때 거리 약 5 km -- 돌아서도 안 맞는다)
K_FIRST, K_SECOND = 3, 9       # 견주는 이웃 수
WIN_SHARE = 0.35               # 2 단계: 이웃 가운데 "이길 수 있는 쪽" 이 이보다 많으면 수평 접근을 계속
FAMILY_MAX_M = 6500.0          # x512 계열은 20 초에 4.5 ~ 5.3 km 까지 온다 -- 이보다 멀면 계열이 아니다 (강하 접근으로)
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

# --- 강하 접근 (진화 탐색: 상대 10 개 묶음, 시드 61,000 대) --------------------------------------------------------------
DIVE = dict(
    v_in=478.0,                # 접근 속도 -- 진입 조작이 되는 속도 창 (466 ~ 483 kt) 의 가운데
    b_far=80.0, r_far=9000.0,  # 이 거리 밖에서는 상대를 이만큼 비껴 둔다 [도]
    b_dive=44.6, r_dive=5450.0,  # 이 거리에서 비낌 각도 (사이는 직선 보간)
    gain=4.6,                  # 기수 오차 -> 기수 델타
    t_dive=10.3,               # 바닥을 찍을 거리까지 남은 시간이 이 아래로 오면 강하 시작 [s]
    t_late=3.0,                # 그보다 이만큼 넘게 늦었으면 강하를 건너뛴다
    t_min=11.6,                # 판 시작 뒤 이 시각 전에는 진입이 안 된다
    r_bottom=1000.0,           # 바닥을 찍고 싶은 거리 [m]
    v_lo=466.0, v_hi=483.0,    # 진입 속도 창 (14 초 뒤로 초당 2.5 kt 씩 위가 넓어진다, 최대 +12)
    phi_ret=120.0,             # 넘긴 뱅크가 이 각도면 되돌린다 (115 도 = 약 450 ft, 125 도 = 약 800 ft)
    floor=19150.0,             # 넘기는 중 예측 바닥이 이 아래면 바로 되돌린다
    k_trk=3.3,                 # 되돌린 뒤 조준 이득
    floor_tgt=19150.0, m_span=195.0,   # 예측 바닥이 floor_tgt + m_span 아래로 오면 뱅크를 줄여 당겨 올린다
    track3=0.0,                # 1 이면 되돌린 뒤 3 차원 조준 (양력 방향을 조준점 쪽으로)
    k_h=30.0,                  # 좌우 오차 1 도에 뱅크 몇 도
    tau=0.3,                   # 오차 변화율을 이만큼 앞서 본다 [s]
    w_h=1.0, v0=1.0,           # 조준점이 기수선보다 v0 도 넘게 위면 뱅크를 atan2(w_h x 좌우, 상하) 로 묶는다 (날개를 펴면 기수가 든다)
    v_hold=0.0,                # > 0: 기수선이 조준점보다 이만큼 넘게 위면 뱅크를 세워 더 들리지 않게 한다
    hook=0.0,                  # 1 이면 되돌린 뒤 바로 조준하지 않고, 낮은 고도에서 비껴 휘어 들어간다 (뱅크를 세운 채라 고도가 안 오른다)
    hk40=45.0, hk30=35.0, hk22=22.0, hk15=8.0, hk10=0.0,   # 거리 4000 · 3000 · 2200 · 1500 · 1000 m 에서 상대를 비껴 두는 각도 [도]
    k_hook=4.0,                # 휘어 들어갈 때 기수 오차 -> 기수 델타
    r_pull=1300.0,             # 이 거리 안에서는 조준 (track3 면 3 차원)
    v_trk=650.0,               # 되돌린 뒤 속도 목표 [kt]
    abort=0.0,                 # 1 이면 상대가 굴러 넘어가는 (아래로 파고드는) 것을 보면 교차를 포기하고 돌아선다
    ab_bank=98.0, ab_r_min=1800.0, ab_r_max=3600.0,
)
HOOK_R = (1000.0, 1500.0, 2200.0, 3000.0, 4000.0)

# --- 다시 덤비기 (교차를 지나고도 앞서지 못했을 때) -----------------------------------------------------------------------
RE_ON = 0.0                    # 1 이면 켠다
RE_LEAD = 0.01                 # 체력 차가 이보다 크면 앞선 것 -- 이탈한다
RE_T_LEFT_S = 30.0             # 남은 시간이 이보다 적으면 다시 덤비지 않는다
RE_MAX = 3                     # 다시 덤비는 횟수 한계
RE_PHI_RET = 118.0             # 돌아서며 내려갈 때 되돌리는 뱅크
RE_V_LO, RE_V_HI = 462.0, 503.0   # 그 강하가 되는 속도 창 (판 30 초 뒤)
RE_H_MIN_FT = 19750.0          # 이보다 낮으면 내려가지 않고 수평으로 돈다
RE_ON_DEG = 30.0               # 돌다가 상대가 기수 이 각도 안에 들면 조준으로
RE_FAR_M = 6500.0              # 돌아선 뒤 상대가 이보다 멀면 처음부터 다시 접근한다 (강하 접근)
RE_V_KT = 495.0                # 다시 덤비는 동안 속도 목표
#: h1_2147 꼴에 쓰는 값 (같은 탐색을 그 상대 하나로, 2026-11-24)
DIVE_H = dict(DIVE, v_in=477.0, t_dive=10.7, b_dive=69.5, b_far=72.0, phi_ret=120.7, gain=4.6, k_trk=2.4,
              floor_tgt=19113.0, m_span=152.0, t_min=11.7, r_dive=6050.0)

# --- 수평 접근 (진화 탐색: x512 계열 7 개 묶음) --------------------------------------------------------------------------
LEVEL_RANGE_M = (1200.0, 1800.0, 2500.0, 3500.0, 5000.0, 8000.0)
LEVEL_BETA_DEG = (-1.81, -10.32, 8.5, 9.47, 79.06, 78.01)
LEVEL_V_KT = 577.0
LEVEL_GAIN = 5.19
SIDE_LOCK_M = 6000.0

TABLE = pathlib.Path(r"C:/aircombat-rl-private/student/my_bt2_table.npz")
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
    """리드 조준점까지의 오차 [도]: (좌우, 오른쪽 +), (상하, 위 +).  환경의 사거리 판정과 같은 조준점 · 같은 기수선."""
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

    X1 · y1     8 초 지문과 부류 (0 강하 접근, 1 x512 계열 꼴, 2 h1_2147 꼴)
    X2 · y2     수평 접근 길의 20 초 지문과 부류 (1 이길 수 있는 쪽, 0 피할 쪽)
    sd1 · sd2   열마다 표준편차 (거리를 잴 때 나눈다)
    """

    _cache: dict = {}

    def __init__(self, path) -> None:
        key = str(path)
        if key not in self._cache:
            with np.load(key) as z:
                self._cache[key] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.t = self._cache[key]

    def _near(self, which: str, x, k: int):
        t = self.t
        d = (((t["X" + which] - x) / t["sd" + which]) ** 2).sum(axis=1)
        return t["y" + which][np.argsort(d)[:k]]

    def first(self, x) -> int:
        return int(np.bincount(self._near("1", x, K_FIRST).astype(int), minlength=3).argmax())

    def second(self, x) -> bool:
        """수평 접근을 계속할까."""
        return float(self._near("2", x, K_SECOND).mean()) > WIN_SHARE


# =====================================================================================================================
# 행동 트리
# =====================================================================================================================

class RuleBT2:
    """`act(obs)` 는 39 채널 관측 -> (기수 델타 [도], 속도 델타 [kt]).

    `tactic` 은 시험용: "auto" (지문으로 고름) 말고 "dive" · "dive_h" · "level" · "evade" 를 주면 서두 뒤에 그 전술만 쓴다.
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
        self.opening = Opening()             # 지문 표를 만들 때도 이것을 읽는다 (`my_bt2_build.py`)
        self.ev = []
        self._e = None                       # 지난 스텝의 조준 오차와 그 변화율
        self.side_t = 0.0                    # 되돌린 순간 상대가 있던 쪽
        self.post = None                     # 교차 뒤: None · "RUN" 이탈 · "SLICE" 돌아서며 강하 · "TURN" 낮게 돌기
        self.n_re = 0
        self.armed = True                    # 거리가 줄어든 적이 있어야 다음 교차를 센다
        self.re_side = 0.0
        self._hold_side = 0.0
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
            self.tactic = self._classify()
            self.ev.append((t, 'class', self.tactic))
            if self.tactic == "dive_h":
                self.tactic, self.P = "dive", DIVE_H
        if self.tactic == "level" and not self.rechecked and t >= T_RECHECK_S and self.forced == "auto":
            self.rechecked = True
            x = self.opening.vector(int(T_RECHECK_S))
            if r > FAMILY_MAX_M:
                self.tactic, self.side = "dive", 0.0
                self.ev.append((t, 'not-family', round(r)))
            elif x is not None and not self.prints.second(x):
                self.tactic = "evade"
                self.ev.append((t, 'evade', round(r)))

        if r_dot < -30.0:
            self.armed = True
        if not self.passed and self.armed and r < PASS_RANGE_M and r_dot > 0.0:
            self.passed = True
            self.armed = False
            lead_h = float(obs[30]) - float(obs[31])
            self.ev.append((t, 'pass', round(r), round(lead_h, 2)))
            again = (RE_ON > 0.5 and self.tactic == "dive" and lead_h <= RE_LEAD and float(obs[38]) > RE_T_LEFT_S and self.n_re < RE_MAX)
            self.post = "SLICE" if again else "RUN"
            if again:
                self.n_re += 1
                self.re_side = 1.0 if bearing >= 0.0 else -1.0
                self.dive = None
                self.mode = "IN"
                self._e = None

        # --- 1b. 다시 덤비기: 상대 쪽으로 돌아서며 내려가 (되면), 낮게 돌아 다시 마주 본다 ---
        if self.passed and self.post in ("SLICE", "TURN"):
            s = self.re_side
            d_speed = D_SPEED_MAX if v_kt < RE_V_KT else -D_SPEED_MAX
            if self.post == "SLICE":
                if self.dive is None:
                    ok = RE_V_LO <= v_kt <= RE_V_HI and h_ft >= RE_H_MIN_FT and hdot > -40.0 and math.degrees(me[9]) * s > -15.0
                    if ok:
                        self.dive = Dive(s, RE_PHI_RET, P_FLOOR)
                        self.mode = "DIVE"
                        self.ev.append((t, 're-dive', round(r), round(v_kt), round(h_ft)))
                    elif abs(math.degrees(_wrap(lead))) < RE_ON_DEG and r_dot < 0.0:
                        self.post = "TURN"
                    else:
                        return D_HEADING_MAX * s, d_speed            # 창이 열릴 때까지 수평으로 돈다 (안전 가지가 뱅크 · 고도를 본다)
                if self.dive is not None:
                    cmd, state = self.dive.step(me)
                    if state == "run":
                        return cmd, D_SPEED_MAX
                    self.ev.append((t, 're-' + state, round(r), round(h_ft)))
                    self.mode = "TRACK"
                    self.post = "TURN"
            if self.post == "TURN":
                on = abs(math.degrees(lead)) < RE_ON_DEG
                if on or (lead >= 0.0) != (s >= 0.0) and abs(math.degrees(lead)) < 90.0:
                    self.passed = False                              # 다시 마주 봤다 -- 접근 · 조준 가지로
                    self.post = None
                    self.side_t = 0.0
                    self.side = 0.0
                    if r > RE_FAR_M:
                        self.mode, self.dived = "IN", False
                    else:
                        self.mode, self.dived = "TRACK", True
                    self.ev.append((t, 're-on', round(r), round(h_ft), self.mode))
                else:
                    bottom = predicted_bottom_ft(h_ft, hdot, math.degrees(me[9]), t)
                    cap = 78.0 * _clip((bottom - self.P["floor_tgt"]) / self.P["m_span"], 0.0, 1.0)
                    if h_ft > 19700.0 and hdot > -50.0:
                        cap = 78.0
                    return s * cap / 20.0 or HOLD, d_speed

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

        # --- 5. 수평 접근 ---
        if self.tactic == "level":
            err = math.degrees(lead) - self.side * _interp(LEVEL_RANGE_M, LEVEL_BETA_DEG, r)
            return (_clip(err * LEVEL_GAIN, -D_HEADING_MAX, D_HEADING_MAX),
                    D_SPEED_MAX if v_kt < LEVEL_V_KT else -D_SPEED_MAX)

        # --- 2 · 4. 서두와 강하 접근 (서두는 강하 접근의 먼 거리 구간과 같다) ---
        P = self.P
        if self.mode == "IN":
            t_go = (r - P["r_bottom"]) / max(150.0, -r_dot)              # 바닥을 찍고 싶은 거리까지 남은 시간
            s = 1.0 if lead >= 0.0 else -1.0                             # 상대 쪽
            v_ok = P["v_lo"] <= v_kt <= P["v_hi"] + _clip((t - 14.0) * 2.5, 0.0, 12.0)
            bank_ok = math.degrees(me[9]) * s > -15.0                    # 반대쪽으로 기운 채로는 진입이 안 된다
            if (self.tactic == "dive" and not self.dived and r_dot < 0.0 and t >= P["t_min"] and v_ok and bank_ok
                    and P["t_dive"] - P["t_late"] <= t_go <= P["t_dive"]):
                self.mode = "DIVE"
                self.dive = Dive(s, P["phi_ret"], P["floor"])
                self.ev.append((t, 'dive', round(r), round(v_kt), round(t_go, 1)))
            else:
                beta = _interp((P["r_dive"], P["r_far"]), (P["b_dive"], P["b_far"]), r)
                cmd = _clip((math.degrees(lead) - self.side * beta) * P["gain"], -D_HEADING_MAX, D_HEADING_MAX)
                if not self.dived and t_go < P["t_dive"] + 2.0 and cmd * s < -1.0:
                    cmd = -1.0 * s                                       # 강하 직전에는 반대쪽으로 크게 기울지 않는다
                return cmd, (D_SPEED_MAX if v_kt < P["v_in"] else -D_SPEED_MAX)
        if self.mode == "DIVE":
            cmd, state = self.dive.step(me)
            if state == "run":
                return cmd, D_SPEED_MAX
            self.dived = True
            self.mode = "TRACK"
            self.ev.append((t, state, round(r), round(h_ft)))
        # TRACK: 조준점으로 돈다.  당겨 올릴 여유가 줄면 뱅크를 줄인다 -- 낮은 고도에서는 날개를 펴는 만큼 기수가 올라온다
        bottom = predicted_bottom_ft(h_ft, hdot, math.degrees(me[9]), t)
        cap = 78.0 * _clip((bottom - P["floor_tgt"]) / P["m_span"], 0.0, 1.0)
        if h_ft > 19700.0 and hdot > -50.0:
            cap = 78.0
        d_speed = D_SPEED_MAX if v_kt < P["v_trk"] else -D_SPEED_MAX
        if (P["abort"] > 0.5 and abs(math.degrees(foe[9])) > P["ab_bank"] and P["ab_r_min"] < r < P["ab_r_max"] and r_dot < 0.0):
            self.tactic = "evade"
            self.ev.append((t, 'abort', round(r), round(h_ft), round(math.degrees(foe[9]))))
            return (D_HEADING_MAX if bearing < 0.0 else -D_HEADING_MAX), D_SPEED_MAX
        if self.side_t == 0.0:
            self.side_t = 1.0 if lead >= 0.0 else -1.0
        if P["hook"] > 0.5 and r > P["r_pull"] and r_dot < 0.0:
            beta = _interp(HOOK_R, (P["hk10"], P["hk15"], P["hk22"], P["hk30"], P["hk40"]), r)
            err = math.degrees(lead) - self.side_t * beta
            return _clip(err * P["k_hook"], -cap / 20.0, cap / 20.0) or HOLD, d_speed
        if P["track3"] < 0.5:
            return _clip(math.degrees(lead) * P["k_trk"], -cap / 20.0, cap / 20.0) or HOLD, d_speed
        return self._track3(me, foe, P, cap, h_ft) / 20.0 or HOLD, d_speed

    def _track3(self, me, foe, P, cap: float, h_ft: float) -> float:
        """3 차원 조준: 원하는 뱅크 [도].  20,000 ft 아래에서는 오토파일럿이 당겨 올리므로, 뱅크가 곧 양력 (기수가 도는) 방향이다."""
        e_h, e_v = aim_errors(me, foe)
        if self._e is None:
            self._e = [e_h, e_v, 0.0, 0.0]
        pe = self._e
        pe[2] = 0.6 * pe[2] + 0.4 * _clip((e_h - pe[0]) * 20.0, -60.0, 60.0)
        pe[3] = 0.6 * pe[3] + 0.4 * _clip((e_v - pe[1]) * 20.0, -60.0, 60.0)
        pe[0], pe[1] = e_h, e_v
        E_h, E_v = e_h + P["tau"] * pe[2], e_v + P["tau"] * pe[3]
        lat = abs(E_h)
        mag = min(P["k_h"] * lat, 78.0)
        side = 1.0 if E_h >= 0.0 else -1.0
        up = E_v - P["v0"]
        if up > 0.0:
            mag = min(mag, math.degrees(math.atan2(lat * P["w_h"], up)))
        elif P["v_hold"] > 0.0 and E_v < -P["v_hold"] and h_ft < 19900.0:
            if self._hold_side == 0.0 or lat > 4.0:
                self._hold_side = side
            mag, side = 78.0, self._hold_side
        else:
            self._hold_side = 0.0
        return side * min(mag, cap)

    def _classify(self) -> str:
        if self.forced != "auto":
            return self.forced
        x = self.opening.vector(int(T_CLASSIFY_S))
        if x is None:
            return "dive"
        return ("dive", "level", "dive_h")[self.prints.first(x)]



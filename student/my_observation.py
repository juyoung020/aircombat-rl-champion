"""관측 설계 -- 49차원."""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.core.envelope import V_MAX_KT, V_MIN_KT
from aircombat_gym.wvr import actions as A
from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.envs.base import ALTITUDE, HEADING, SPEED

from my_env_config import Task


WEZ_CONE_DEG = 30.0
WEZ_R_MIN_M = 150.0
WEZ_R_MAX_M = 1500.0
MUZZLE_MS = 1050.0
TRACK_LOCK_S = 1.0
FLAT_DAMAGE = 0.33



R_REF_M = 1500.0


#: 속도 채널(10 · 25)의 아래위 끝.  **기체 포락선 그대로다** (`core/envelope.py`).
#: 예전에는 250 ~ 700 kt 였는데 낼 수 없는 구간까지 눈금에 넣은 셈이라 -- 눈금의 22 %
#: 가 영원히 안 쓰인다 -- 실측 1,500 스텝에서 내 속도가 표준편차 0.25, 상대 속도가
#: 0.009 로 거의 죽어 있었다 (2026-09-17).  포락선에 맞추면 0.32 / 0.012 가 된다.
V_LO_MS = V_MIN_KT * 0.514444
V_HI_MS = V_MAX_KT * 0.514444
V_REF_MS = 335.0


CLOSURE_REF_MS = 250.0


OMEGA_REF_DEG_S = 40.0


AIM_POWER = 1.0 / 3.0


TIME_TAU_S = 60.0


CMD_HDG_REF_DEG = 30.0
CMD_SPD_REF_KT = 20.0


#: 시선각속도 정규화 [rad/s].  1,000 m 에서 가로 상대속도 **150 m/s** 면 0.15 rad/s 다
#: (omega = v_perp / r).  `my_reward.LOS_REF_RAD_S` 가 같은 값을 쓴다 -- 둘이 갈라지면
#: 관측의 눈금과 보상의 감쇠가 다른 것을 재게 된다.
LOS_RATE_REF = 0.15
#: 특정 에너지 차 정규화 [m].  E = h + v^2/2g 이므로 20,000 ft 에서 450 -> 550 kt
#: (100 kt 차)가 1,349 m 다.  채널은 `tanh(차 / 1500)` 이라 그 속도차가 0.72 로 찍힌다.
ENERGY_REF_M = 1500.0
#: 속도 변화율 정규화 [m/s^2].  오토파일럿 +20 kt 명령의 실제 가속이 이 부근이다.
ACCEL_REF_MS2 = 5.0
#: 특정 에너지 E = h + v^2 / 2g [m]
G_MS2 = 9.80665

#: 속도별로 **실제로 나오는** 최대 선회율 [(kt, deg/s)].  이론값이 아니라
#: `test/measure_turn.py` 로 20,000 ft 에서 25 초 연속 최대 선회를 걸어 잰 값이다.
#: 우리는 조종면이 아니라 오토파일럿 목표 델타를 내므로 g 를 직접 못 정한다 --
#: 그래서 교과서의 `omega = g sqrt(n^2-1) / V` 가 아니라 이 표가 맞다.
#:
#: **코너 속도는 약 500 kt 다.**  그 아래로 내려가도 반경은 1,400 m 그대로인데
#: (오토파일럿이 속도에 맞춰 뱅크를 키운다) 도는 속도만 느려진다 -- 감속은 순손해다.
#: 550 kt 를 넘으면 뱅크 한계에 걸려 반경이 2,000 m 로 벌어진다.
TURN_CURVE_KT = (300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0)
TURN_CURVE_DPS = (6.31, 7.11, 8.05, 9.01, 10.19, 9.71, 8.67)
CORNER_KT = 500.0
#: 최대 선회율 정규화.  위 표의 최대값.
TURN_MAX_DPS = 10.19
#: 코너 속도 이탈량 정규화 [kt].  150 은 포락선 아래끝(300 kt)이 -1.33 이라 350 kt
#: 아래를 전부 -1 로 뭉갰다 -- 실측에서 이 채널의 7.4 % 가 정확히 -1 이었고, 무작위
#: 행동으로는 50 % 였다 (2026-09-17).  200 이면 300 kt 가 정확히 -1, 650 kt 가 +0.75 라
#: 포락선 전체가 눈금 안에 들어와 클리핑이 사라진다.
CORNER_REF_KT = 200.0

#: 받음각 정규화 [deg].  500 kt 최대 선회에서 10.6 도가 나온다 (`test/measure_turn.py` 옆
#: 실측).  서버는 받음각을 주지 않지만 **자세와 속도벡터로 정확히 복원된다** -- 시뮬의
#: `alpha` 와 오차 0.000 도로 일치하는 것을 확인했다.
#:
#: 이 값이 중요한 것은 **하중배수(g)의 대용**이기 때문이다.  세게 당길수록 커지고,
#: 기수와 속도벡터가 벌어진다는 뜻이라 "상대가 지금 에너지를 버리며 기수만 돌리고 있다"
#: 를 읽는다.  극단이 코브라다 -- 기수는 홱 도는데 비행경로는 거의 안 바뀐다.
ALPHA_REF_DEG = 15.0
#: 하중배수 정규화.  20,000 ft 의 기체 한계가 속도에 따라 2.9 ~ 6.3 g 다 (`core/envelope.py`).
N_REF = 6.5

#: 옆미끄럼각 정규화 [deg].  서버는 안 주지만 받음각과 같은 방식으로 복원된다 --
#: 시뮬의 `AircraftState.beta` 와 오차 0.00002 도로 일치한다 (2026-09-17 실측, 1,500 스텝).
#: 실측 |beta| 는 평균 2.7 도, 95 백분위 6.6 도, 최대 8.1 도라 10 도면 클리핑이 없다.
#:
#: **왜 필요한가 (실측).**  같은 스텝의 선회율과는 상관 0.68 로 같이 움직이니 절반은
#: 겹치는 값이다.  겹치지 않는 절반이 앞을 본다 -- beta 와 **앞으로의 선회율 변화**의
#: 상관이 같은 스텝에서 -0.01, 0.4 초 뒤에 -0.39 다.  옆미끄럼이 크다는 것은 오토파일럿이
#: 아직 조화되지 않은 롤 중이라는 뜻이고, 그 선회가 곧 풀린다는 신호다.  선회율(9 · 24)은
#: 기수각의 4 점 후방차분이라 구조적으로 뒤를 보는 값이라 이 정보가 거기 없다.
BETA_REF_DEG = 10.0
#: 상승률 정규화 [m/s].  고도가 잠긴 과제라 0 근처일 줄 알았는데 실측 표준편차가
#: 4.7 m/s, 범위 -11.8 ~ +14.1 m/s 였다 (2026-09-17).  오토파일럿이 고도를 되찾는
#: 중이라는 뜻이고 그동안 속도를 내주므로, 곧 들어올 에너지 손실의 선행 지표다.
CLIMB_REF_MS = 10.0

#: 양력 벡터 정렬(47 · 48)의 무디개.  표적 방향의 body y·z 성분을 그 크기
#: `h = hypot(y, z)` 로 나누면 "양력 벡터를 표적에 올리려면 어느 쪽으로 얼마나 롤해야
#: 하나" 가 나오는데, 표적이 기수 정면에 오면 h 가 0 으로 가서 방향이 뜻을 잃는다
#: (실측 10.7 % 의 스텝이 h < 0.1 이다).  그래서 h 대신 h + 0.1 로 나눈다 -- 방향이
#: 뚜렷할 때는 단위벡터 그대로고, 정면에 붙으면 크기에 비례해 0 으로 사그라든다.
#: 나누는 값이 항상 0.1 이상이라 분모 가드도, 클리핑도 필요 없다 (|값| < 1 이 보장된다).
#:
#: **왜 이 모양인가 (실측 비교).**  h 로 그냥 나눈 날것은 포화가 20.2 % 로 규칙을
#: 넘고(정면 근처에서 잡음이 증폭된다), 0.5 초 뒤 조준각 변화의 held-out 예측력도
#: 0.238 에 그친다.  h + 0.1 로 나누면 포화 0 %, 예측력 0.368 이다 (아래 NAMES 참조).
LIFT_EPS = 0.1

#: 선회 원 반경의 상한 [m].  직진에 가까우면 반경이 무한으로 가므로 여기서 자른다.
CIRCLE_MAX_M = 20_000.0
#: 선회 원이 성립한다고 보는 최소 선회율 [deg/s]
CIRCLE_MIN_DPS = 1.0


def turn_circle(pos, vel, rate_dps: float):
    """수평 선회 원의 (중심, 반경).  속도벡터와 선회율만으로 정해진다.

    **왜 이것이 필요한가.**  사거리 최대가 1,500 m 인데 500 kt 최대 선회 반경이 1,430 m 다
    (`test/measure_turn.py`).  두 값이 거의 같아서, 상대 선회 원 **바깥**에 앉아 있으면
    사거리 안에 상대를 두면서도 그 원에 갇히지 않는다 -- 같이 돌아 주면 원 안에 갇혀
    현(chord)을 가로지르는 상대에게 뒤나 옆구리를 내준다.

    반경 R = V / omega, 중심은 속도벡터에서 선회 방향으로 90 도 꺾은 쪽으로 R 만큼.

    세 번째로 돌려주는 `w` 는 **원이 얼마나 실재하는가**다 (0~1).  선회율이 0 에 가까우면
    반경이 발산해 중심 위치가 뜻을 잃는다.  예전에는 1 deg/s 아래를 `None` 으로 잘라
    채널이 0.15 부근에서 +1 로 튀었고, 실측 1,500 스텝의 40 % 가 그 가지였다 --
    입력의 40 % 가 불연속 점프였다는 뜻이다.  이제 그 구간을 `w` 로 매끄럽게 건넌다.
    """
    v = np.asarray(vel, dtype=np.float64)
    speed = float(np.linalg.norm(v[:2]))
    if speed < 1e-6:
        return None, CIRCLE_MAX_M, 0.0
    w = min(1.0, abs(rate_dps) / CIRCLE_MIN_DPS)
    radius = min(speed / math.radians(max(abs(rate_dps), 1e-3)), CIRCLE_MAX_M)
    # NED 수평면에서 왼쪽 90 도 = (-vE, vN).  선회 방향 부호를 곱해 중심 쪽으로.
    side = np.array([-v[1], v[0], 0.0]) / speed * math.copysign(1.0, rate_dps or 1.0)
    return np.asarray(pos, dtype=np.float64) - side * radius, radius, w


def max_turn_rate(v_ms: float) -> float:
    """이 속도에서 낼 수 있는 선회율 [deg/s].  측정 표를 선형보간한다."""
    return float(np.interp(v_ms / 0.514444, TURN_CURVE_KT, TURN_CURVE_DPS))

# 환경 `decode()` (`envs/base.py:490-501`) 와 같은 순서로 푼다: 열린 축만, 뒤 축부터.
_AXES = (HEADING, SPEED, ALTITUDE)
_GRID = {HEADING: A.DELTA_HEADING_DEG, SPEED: A.DELTA_SPEED_KT,
         ALTITUDE: A.DELTA_ALT_FT}


DIM = 49

NAMES = (
    "range",
    "los_own_fwd", "los_own_right", "los_own_down",
    "los_opp_fwd", "los_opp_right", "los_opp_down",
    "closure", "lead_offset", "opp_turn_rate", "own_speed",
    "hp_own", "hp_opp", "t_remaining",
    "wez_own", "wez_opp", "track_own", "track_opp",
    "cmd_heading_err", "cmd_speed_err",
    "own_bank_sin", "own_bank_cos",
    # 2026-09-17 추가.  전부 서버가 주는 9 개(위치·자세·속도)에서만 나온다 --
    # 실제 교전 서버(`PlaneInfo`)가 기체당 그 9 개만 주기 때문이다.
    "los_rate_right", "los_rate_down",   # 시선각속도.  0 이면 충돌 침로(조준 수렴)
    "own_turn_rate",                     # 내 선회율.  상대 것(9)만 있었다
    "opp_speed",                         # 상대 속도.  내 것(10)만 있었다
    "energy_diff",                       # 특정 에너지 차 (h + v^2/2g)
    "opp_accel",                         # 상대가 에너지를 버리는 순간
    # "상대보다 빨리 상대 쪽으로 꺾는다" 를 재는 채널들 (2026-09-17)
    "ata_rate_own",                      # 내 조준이 좁혀지는 속도.  음수면 겨누는 중
    "ata_rate_opp",                      # 상대 조준이 좁혀지는 속도
    "point_margin_own",                  # 낼 수 있는 선회율 - 시선각속도.  음수면 오버슛
    "point_margin_opp",                  # 상대가 나를 따라갈 수 있는가
    "turn_advantage",                    # 내 최대 선회율 - 상대 최대 선회율
    "corner_gap_own",                    # 코너 속도(500 kt) 이탈량
    "corner_gap_opp",
    # 받음각과 하중배수.  서버가 안 주지만 자세+속도벡터로 복원된다 (2026-09-17)
    "alpha_own", "alpha_opp",            # 기수와 속도벡터의 벌어짐 = 얼마나 당기고 있나
    "load_own", "load_opp",              # 수평선회 근사 n = 1/cos(뱅크)
    # 선회 원 기하 (2026-09-17).  사거리 1,500 m 와 선회 반경 1,430 m 가 거의 같아서
    # "그의 원 안에 있나 밖에 있나" 가 이 과제의 핵심 위치 판단이다.
    "in_his_circle",                     # 음수면 내가 상대 선회 원 안 -- 갇힌 상태
    "he_in_my_circle",                   # 음수면 상대가 내 원 안 -- 내가 가둔 상태
    "circle_bearing",                    # 상대 선회 원 중심이 내 기수 기준 어느 쪽인가 (sin)
    # 2026-09-17 추가.  각도는 sin·cos 쌍으로, 흐름각은 자세+속도벡터로 복원한다.
    "circle_ahead",                      # 그 중심이 앞인가 뒤인가 (cos).  41 의 짝
    "beta_own", "beta_opp",              # 옆미끄럼각.  이 선회가 곧 풀리는가
    "climb_own", "climb_opp",            # 상승률.  고도를 되찾느라 속도를 내주는 중인가
    # 양력 벡터 정렬 (2026-09-17).  "선회 평면을 표적 쪽으로 돌려 놓았는가" 다 --
    # 평면이 어긋나 있으면 아무리 당겨도 그 힘이 각을 좁히는 데 안 쓰인다.
    #
    # **중복 검증을 하고 넣었다.**  단순 상관만 보면 `los_own_down` 과 -0.90,
    # `los_own_right` 와 +0.81 로 높다.  그런데 직접 재 보면 더해 주는 것이 있다:
    # **0.5 초 뒤 조준각 변화**를 맞히는 held-out R^2 가 기존 10 채널(거리·LOS 3·뱅크
    # 2·선회율·속도·조준각속도·접근율)로 0.202, 여기에 이 두 개를 더하면 0.368 이다.
    # 위약 대조도 했다 -- 같은 자리에 난수 2 개를 넣으면 0.201(제자리), climb 쌍은
    # 0.065, beta 쌍은 -0.153, LOS 제곱항은 -1.247 로 오히려 나빠진다.  즉 "아무 채널
    # 둘을 더하면 오르는" 종류의 착시가 아니다.  `lift_align` 하나만 봐도 0.5 초 뒤
    # 조준각 변화와 상관 -0.39 다 -- 정렬이 좋을수록 다음 반 초에 각이 좁혀진다.
    #
    # 상관이 높은데도 남는 이유는 이것이 2 · 3 번의 **나눗셈**이기 때문이다.  선형
    # 한 층으로는 만들 수 없고 (2·3·20·21 로 맞춘 held-out R^2 가 0.68 / 0.61),
    # 값의 크기가 아니라 **방향**이라 표적이 기수에 가까워도 해상도가 안 죽는다.
    "lift_align",                        # cos: +1 이면 표적이 양력 벡터 쪽 -- 당기면 간다
    "lift_side",                         # sin: 어느 쪽으로 롤해야 평면이 표적을 문다
)
assert len(NAMES) == DIM


def body_from_world(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """월드 → body 회전행렬."""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    body_to_world = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])
    return body_to_world.T


def _angle_to(a: np.ndarray, n: np.ndarray) -> float:
    """두 벡터 사이 각 [rad].  `engagement.py:107-113` 과 같은 가드."""
    ra, rn = float(np.linalg.norm(a)), float(np.linalg.norm(n))
    if ra < 1e-6 or rn < 1e-6:
        return 0.0
    return math.acos(_clip(float(a @ n) / (ra * rn)))


def nose_ned(rot_deg: np.ndarray) -> np.ndarray:
    """환경이 쓰는 기수벡터를 NED 로."""
    psi, theta = math.radians(rot_deg[2]), math.radians(rot_deg[1])
    return np.array([math.cos(psi), math.sin(psi), -math.sin(theta)])


def _finite(v: np.ndarray) -> np.ndarray:
    """비유한 성분을 0 으로.  입구에서 막아 뒤로 번지지 않게 한다."""
    return np.nan_to_num(np.asarray(v, dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)


def _compress(x: float) -> float:
    """부호 있는 거듭제곱 압축 `sign(x) * |x|^AIM_POWER` (`AIM_POWER` = 1/3).

    작은 값의 해상도를 키운다 -- 0.1 -> 0.464, 0.25 -> 0.630, 0.5 -> 0.794.
    쓰는 곳은 선회율 두 채널(9 · 24)뿐이다.  거기서 필요한 이유: 눈금이
    `OMEGA_REF_DEG_S`(40 deg/s)인데 이 기체가 실제로 낼 수 있는 최대 선회율이
    `TURN_MAX_DPS` 10.19 deg/s 라, 선형으로 두면 값이 전부 -0.25 ~ +0.25 안에 눌린다.
    """
    return math.copysign(abs(x) ** AIM_POWER, x)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


def action_deltas(action) -> tuple[float, float]:
    """행동 하나 -> (기수 델타 도, 속도 델타 kt).

    연속 행동 (두 칸 [-1, 1], 2026-11-20) 이면 교수님 `wvr/envs/base.py` `decode` 와 같은 식 --
    clip(a, -1, 1) x 격자 끝값 (float32 곱).  정수면 Discrete(9) 격자."""
    if np.ndim(action) > 0 and np.size(action) == 2:
        u = np.clip(np.asarray(action, dtype=np.float32).ravel(), -1.0, 1.0)
        sc = np.array([abs(_GRID[HEADING][-1]), abs(_GRID[SPEED][-1])], dtype=np.float32)
        d = (u * sc).tolist()
        return float(d[0]), float(d[1])
    a, out = int(action), dict.fromkeys(_AXES, 0.0)
    for c in reversed([c for c in _AXES if c in Task.channels]):
        g = _GRID[c]
        a, i = divmod(a, len(g))
        out[c] = g[i]
    return out[HEADING], out[SPEED]


class State:
    """39개 원시 채널 -> 정책이 읽는 49차원 (서버가 주는 9 개만 읽는다)."""

    dim = DIM

    def __init__(self, dt: float | None = None, t_max: float | None = None):
        """`dt` 한 스텝의 초, `t_max` 교전 제한시간.  기본은 환경 값."""
        if dt is None:
            from aircombat_gym.core.aircraft import DECISION_HZ
            dt = 1.0 / DECISION_HZ
        if t_max is None:
            t_max = Task.t_max
        self.dt, self.t_max = float(dt), float(t_max)
        self.reset()

    def reset(self) -> None:
        """새 교전.  누적을 전부 버린다."""
        self.dmg_to_opp = 0.0
        self.dmg_to_own = 0.0
        self.track = {"own": 0.0, "opp": 0.0}
        self.opp_turn = 0.0
        self.own_turn = 0.0
        self.opp_accel = 0.0
        self._yaw_hist: list[float] = []
        self._yaw_hist_own: list[float] = []
        self._prev_speed_opp: float | None = None
        self._prev_ata: tuple[float, float] | None = None
        self.ata_rate = (0.0, 0.0)
        self.steps = 0
        self._first = True
        self._prev_own_pos: np.ndarray | None = None
        self.new_episode = False
        # 마지막으로 본 (기수 도, 속도 kt) 와 오토파일럿 목표.  `note_action` 이
        # `__call__` 보다 먼저 불릴 수 있어(`wrappers.Shaped.step` 이 그 순서다)
        # 둘 다 여기서 만들어 둔다.
        self._now: tuple[float, float] = (0.0, 0.0)
        self._cmd: tuple[float, float] | None = None


    @staticmethod
    def _plane(d: dict, who: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(위치, 자세, 속도).  ENU/radian -> NED/degree."""
        return (
            _finite([d[f"{who}_y"], d[f"{who}_x"], -d[f"{who}_h"]]),
            _finite(np.degrees([d[f"{who}_phi"], d[f"{who}_theta"], d[f"{who}_psi"]])),
            _finite([d[f"{who}_vy"], d[f"{who}_vx"], -d[f"{who}_vz"]]),
        )

    @staticmethod
    def _geometry(own, opp) -> dict:
        """두 기체 상태에서 나오는 순간값 전부.  이력을 쓰지 않는다."""
        (op, orot, ov), (pp, prot, pv) = own, opp
        dp, dv = pp - op, pv - ov
        r = float(np.linalg.norm(dp))
        if not (r > 1e-6) or not math.isfinite(r):


            u, r = np.array([1.0, 0.0, 0.0]), 1e-6
        else:
            u = dp / r

        oth = math.degrees(math.atan(math.sin(math.radians(orot[1]))))
        pth = math.degrees(math.atan(math.sin(math.radians(prot[1]))))
        los_own = np.clip(body_from_world(orot[0], oth, orot[2]) @ u, -1.0, 1.0)
        los_opp = np.clip(body_from_world(prot[0], pth, prot[2]) @ (-u), -1.0, 1.0)


        tof = r / MUZZLE_MS
        aim = dp + dv * tof
        in_band = WEZ_R_MIN_M <= r <= WEZ_R_MAX_M
        lead_own = math.degrees(_angle_to(aim, nose_ned(orot)))
        lead_opp = math.degrees(_angle_to(-aim, nose_ned(prot)))
        closure = float(dp @ dv) / r
        # 조준점이 몸통 방향에서 벗어난 각.  tof 가 r 에 비례하므로 거리와 무관하게
        # atan(가로 상대속도 / (포구속도 + 접근율)) 이다.
        v_perp = (float(np.cross(dp, dv)[2])
                  / math.sqrt(max(float(dp[0]**2 + dp[1]**2), 1e-6)))
        lead_offset = math.degrees(math.atan2(v_perp, MUZZLE_MS + closure))

        # 시선각속도 omega = (dp x dv) / r^2 [rad/s].  이력 없이 한 스텝에서 나온다.
        # 내 body 프레임으로 돌려 오른쪽/아래 성분을 준다 -- 표적이 기수를 기준으로
        # 어느 쪽으로 흐르고 있는지다.  0 에 가까우면 조준이 수렴 중이고, 크면
        # 오버슛하거나 뒤처지고 있다는 뜻이다 (순수 추격의 고전적 실패 신호).
        omega = _finite(np.cross(dp, dv) / max(r * r, 1e-6))
        los_rate = body_from_world(orot[0], oth, orot[2]) @ omega

        # 특정 에너지 E = h + v^2 / 2g [m].  위치는 NED 라 고도는 -z 다.
        e_own = -float(op[2]) + float(ov @ ov) / (2.0 * G_MS2)
        e_opp = -float(pp[2]) + float(pv @ pv) / (2.0 * G_MS2)

        def _flow(rot, v):
            """(받음각, 옆미끄럼각) [deg].  body 프레임으로 돌린 속도벡터의 각.

            JSBSim `FGAuxiliary` 와 같은 식이다 -- alpha = atan2(w, u),
            beta = atan2(v, hypot(u, w)).  서버는 둘 다 안 주지만 자세와 속도벡터로
            정확히 복원된다: 시뮬의 `AircraftState.alpha` · `beta` 와 최대 0.00002 도
            차이다 (2026-09-17, 양 기체 3,000 표본).
            """
            vb = body_from_world(rot[0], rot[1], rot[2]) @ v
            u, w = float(vb[0]), float(vb[2])
            return (math.degrees(math.atan2(w, u)),
                    math.degrees(math.atan2(float(vb[1]), math.hypot(u, w))))

        def _load(rot):
            """하중배수 근사 n = 1/cos(뱅크).  고도가 잠긴 수평 선회에서 맞는다."""
            c = abs(math.cos(math.radians(rot[0])))
            return min(1.0 / c, 9.0) if c > 1e-3 else 9.0

        (alpha_own, beta_own), (alpha_opp, beta_opp) = _flow(orot, ov), _flow(prot, pv)
        return dict(
            own_pos=op, own_vel=ov, opp_pos=pp, opp_vel=pv, own_rot=orot,
            alpha_own_deg=alpha_own, alpha_opp_deg=alpha_opp,
            beta_own_deg=beta_own, beta_opp_deg=beta_opp,
            # 상승률 [m/s].  위치·속도가 NED 라 위로 가는 쪽이 -z 다.
            climb_own=-float(ov[2]), climb_opp=-float(pv[2]),
            load_own=_load(orot), load_opp=_load(prot),
            ata_own_deg=math.degrees(math.acos(_clip(float(los_own[0])))),
            los_rate_mag=float(np.linalg.norm(omega)),
            turn_max_own=max_turn_rate(float(np.linalg.norm(ov))),
            turn_max_opp=max_turn_rate(float(np.linalg.norm(pv))),
            los_rate_right=float(los_rate[1]),
            los_rate_down=float(los_rate[2]),
            energy_diff_m=e_own - e_opp,
            lead_own_deg=lead_own,
            lead_opp_deg=lead_opp,
            in_wez_own=in_band and lead_own <= WEZ_CONE_DEG,
            in_wez_opp=in_band and lead_opp <= WEZ_CONE_DEG,
            r=r, los_own=los_own, los_opp=los_opp, in_band=in_band,
            ata_opp_deg=math.degrees(math.acos(_clip(float(los_opp[0])))),
            closure_ms=closure,
            lead_offset_deg=lead_offset,
            speed_own=float(np.linalg.norm(ov)),
            speed_opp=float(np.linalg.norm(pv)),
            roll_opp=float(prot[0]),
            roll_own=float(orot[0]),
            yaw_opp=float(prot[2]),
            yaw_own=float(orot[2]),
        )


    def _accumulate(self, g: dict) -> None:
        """선회율(9) · HP(11·12) · 남은시간(13) · 조준시간(16·17) 을 갱신한다.  한 스텝에 한 번."""


        if self._first:
            self._first = False
            self._yaw_hist = [g["yaw_opp"]]
            self._yaw_hist_own = [g["yaw_own"]]
            self._prev_speed_opp = g["speed_opp"]
            self._prev_ata = (g["ata_own_deg"], g["ata_opp_deg"])
            return
        dt = self.dt
        self.steps += 1


        for who in ("own", "opp"):
            if g[f"in_wez_{who}"]:
                self.track[who] += dt
                if self.track[who] >= TRACK_LOCK_S:
                    d = FLAT_DAMAGE * dt
                    if who == "own":
                        self.dmg_to_opp = min(1.0, self.dmg_to_opp + d)
                    else:
                        self.dmg_to_own = min(1.0, self.dmg_to_own + d)
            else:
                self.track[who] = 0.0


        self.opp_turn = self._turn_rate(self._yaw_hist, g["yaw_opp"], dt)
        self.own_turn = self._turn_rate(self._yaw_hist_own, g["yaw_own"], dt)

        # 조준이 좁혀지는 속도.  "상대보다 빨리 상대 쪽으로 꺾는다" 를 그대로 잰 값이다.
        ata = (g["ata_own_deg"], g["ata_opp_deg"])
        if self._prev_ata is not None:
            self.ata_rate = tuple((a - b) / dt for a, b in zip(ata, self._prev_ata))
        self._prev_ata = ata

        # 상대의 가감속.  선회로 에너지를 버리는 순간이 여기서 보인다.
        v = g["speed_opp"]
        if self._prev_speed_opp is not None:
            self.opp_accel = (v - self._prev_speed_opp) / dt
        self._prev_speed_opp = v

    @staticmethod
    def _turn_rate(h: list, yaw: float, dt: float) -> float:
        """기수 이력에서 선회율 [deg/s].  4 점 후방차분, +-180 을 펴서 쌓는다.

        각속도는 서버가 주지 않는다 (`p, q, r` 은 실제 교전 서버에서 0 이다).
        기수각의 시간변화로 만드는 수밖에 없고, 그래서 두 기체 모두 같은 식을 쓴다.
        """
        d = (yaw - h[-1] + 180.0) % 360.0 - 180.0
        h.append(h[-1] + d)
        if len(h) > 4:
            h.pop(0)
        if len(h) >= 4:
            rate = (11.0 * h[-1] - 18.0 * h[-2] + 9.0 * h[-3] - 2.0 * h[-4]) / (6.0 * dt)
        elif len(h) == 3:
            rate = (3.0 * h[-1] - 4.0 * h[-2] + h[-3]) / (2.0 * dt)
        else:
            rate = (h[-1] - h[-2]) / dt
        return max(-OMEGA_REF_DEG_S, min(OMEGA_REF_DEG_S, rate))


    def channels(self, obs) -> dict[str, float]:
        """이름 붙인 49채널.  **누적을 건드리지 않는다** -- 디버깅과 로그용."""
        d = O.unpack(obs)
        g = self._geometry(self._plane(d, "own"), self._plane(d, "opp"))
        return dict(zip(NAMES, (float(x) for x in self._vector(g))))

    def __call__(self, obs) -> np.ndarray:
        """39개 원시 채널 -> 49차원.  **한 스텝에 한 번만 부른다** -- 누적이 진행된다."""
        d = O.unpack(obs)
        own, opp = self._plane(d, "own"), self._plane(d, "opp")


        jumped = (self._prev_own_pos is not None
                  and float(np.linalg.norm(own[0] - self._prev_own_pos))
                  > 5.0 * V_REF_MS * self.dt)
        if jumped:
            self.reset()
        self.new_episode = jumped
        self._prev_own_pos = own[0]
        self._now = (float(own[1][2]), float(np.linalg.norm(own[2])) / 0.514444)
        if self._cmd is None:
            self._cmd = self._now        # 리셋 직후 목표 = 현재 (`aircraft.py:55-56`)

        g = self._geometry(own, opp)
        self._accumulate(g)
        return self._vector(g)

    def note_action(self, action) -> None:
        """고른 행동으로 오토파일럿 목표를 따라간다 (`core/aircraft.py:61-72`).

        델타가 0 이 아니면 목표 = 지금 + 델타, 0 이면 목표를 **동결**한다.  목표는
        서버가 주지 않으므로 여기서 재구성한다.  `__call__` 다음, 환경에 행동을
        넘기기 전에 한 번 부른다.
        """
        dh, dv = action_deltas(action)
        psi, v = self._now
        cpsi, cv = self._cmd if self._cmd is not None else self._now
        if dh != 0.0:
            cpsi = (psi + dh + 180.0) % 360.0 - 180.0
        if dv != 0.0:
            cv = min(max(v + dv, V_MIN_KT), V_MAX_KT)
        self._cmd = (cpsi, cv)

    def _vector(self, g: dict) -> np.ndarray:
        """기하 + 현재 누적값 -> 49차원.  상태를 바꾸지 않는다.

        **각도를 어떻게 넣는가 (2026-09-17 정리).**  각은 +-180 에서 튀는 자리가
        있으면 sin·cos 쌍으로, 없으면 선형 스칼라로 둔다.  여기서 원 위의 점으로
        주는 것은 뱅크(20 · 21)와 상대 선회 원 방위(41 · 42) 둘뿐이고, 나머지는
        아래에 하나씩 이유를 적어 선형으로 남겼다 -- 절대 방위(yaw)는 애초에 어느
        채널에도 안 들어간다.  방위를 외우는 정책이 되면 시작 배치가 바뀌는 순간
        무너지기 때문이다.
        """
        o = np.empty(DIM, dtype=np.float32)
        o[0] = 2.0 / (1.0 + g["r"] / R_REF_M) - 1.0
        o[1] = g["los_own"][0]
        # 30 도 경계에 해상도가 가도록 압축하지 않는다 (sin 그대로).
        o[2] = g["los_own"][1]
        o[3] = g["los_own"][2]
        # 상대 기수에서 나까지의 각, 선형.  상대 30 도 콘이 2/3 에 놓인다.
        #
        # **여기는 sin·cos 로 안 바꾼다.**  `acos` 라 0 ~ 180 도로 접혀 있어 +-180
        # 에서 튀는 자리가 없고 (179 -> 180 -> 179 로 이어진다), cos 는 `los_opp[0]`
        # 그 자체이고 sin 은 부호 없는 `hypot(o[5], o[6])` 이라 쌍을 만들어 봐야
        # 5 · 6 번의 되풀이다.  선형이라야 30 도 콘이 2/3 라는 눈금이 유지된다.
        o[4] = 1.0 - 2.0 * g["ata_opp_deg"] / 180.0
        # 상대 body 프레임에서 내 방향의 오른쪽 / 아래 성분.  내 쪽(2, 3)과 같은 선형.
        o[5] = g["los_opp"][1]
        o[6] = g["los_opp"][2]
        o[7] = math.tanh(g["closure_ms"] / CLOSURE_REF_MS)
        # 조준점 리드각.  `atan2` 지만 분모가 포구속도 + 접근율이라 항상 양수고
        # (최대 접근율이 700 m/s 이므로 1050 - 700 > 0) 그래서 +-90 도 안에서만 논다 --
        # 튀는 자리가 없어 sin·cos 가 필요 없다.  실측 범위도 -13.8 ~ +21.4 도였다.
        o[8] = _clip(g["lead_offset_deg"] / WEZ_CONE_DEG)
        o[9] = _compress(_clip(self.opp_turn / OMEGA_REF_DEG_S))
        o[10] = _clip(2.0 * (g["speed_own"] - V_LO_MS)
                      / (V_HI_MS - V_LO_MS) - 1.0)
        o[11] = _clip(1.0 - self.dmg_to_own, 0.0, 1.0)
        o[12] = _clip(1.0 - self.dmg_to_opp, 0.0, 1.0)
        o[13] = _clip(1.0 - math.exp(
            -max(0.0, self.t_max - self.steps * self.dt) / TIME_TAU_S), 0.0, 1.0)
        # WEZ.  사거리 밖이면 -1, 안이면 조준점 리드각의 30 도 여유.  0 이상이면
        # 딜 조건을 충족한다 (`engagement.py:155`).
        o[14] = (_clip((WEZ_CONE_DEG - g["lead_own_deg"]) / WEZ_CONE_DEG)
                 if g["in_band"] else -1.0)
        o[15] = (_clip((WEZ_CONE_DEG - g["lead_opp_deg"]) / WEZ_CONE_DEG)
                 if g["in_band"] else -1.0)
        # 조준시간.  lock 진행도 -- 1 이면 딜이 들어가는 중, 끊기면 0.
        o[16] = _clip(self.track["own"] / TRACK_LOCK_S, 0.0, 1.0)
        o[17] = _clip(self.track["opp"] / TRACK_LOCK_S, 0.0, 1.0)
        # 오토파일럿 목표와 현재의 차.  "유지"(0 델타)가 무엇을 할지가 여기서 정해진다.
        #
        # 기수 오차는 감싼 각이지만 **sin·cos 로 안 바꾼다.**  격자가 +-30 도라 목표는
        # 항상 현재 기수의 30 도 안에 잡히고, 실측 1,500 스텝에서 범위가
        # -31.7 ~ +31.3 도였다 (한 스텝의 역선회가 얹힌 값).  +-180 근처로 갈 일이
        # 없으니 튀는 자리를 밟지 않는다.  눈금을 격자 폭(30 도)에 맞춰 두었으므로
        # |값| = 1 은 "방금 한 칸을 꽉 채워 명령했다" 는 뜻이다 -- 잘려서 잃는 정보가
        # 아니라 격자 자체의 모양이라, 실측 포화 24 % 를 보고도 눈금을 안 늘렸다.
        #
        # **직전 행동을 따로 안 넣는 이유도 여기 있다.**  오토파일럿이 기억하는 상태는
        # (목표 기수, 목표 속도) 뿐이고 이 두 채널이 바로 그것이다.  실측에서 이 채널에
        # 눈금을 되돌린 값과 직전 행동의 델타가 상관 0.96 / 0.97, 평균 차이 3.0 도 /
        # 0.6 kt 였고, 반올림만으로 직전 기수 명령이 89.6 % 복원된다.  게다가 정책은
        # 4 프레임을 쌓아 보므로(`my_network.FRAME_STACK`) 차분으로 나머지도 읽힌다 --
        # 원-핫 9 개를 더 넣는 것은 같은 값의 되풀이면서, 정책에게 제 직전 행동을
        # 그대로 베끼기 좋은 입력을 쥐여 주는 쪽이다.
        if self._cmd is None:
            o[18] = o[19] = 0.0
        else:
            o[18] = _clip(((self._cmd[0] - g["yaw_own"] + 180.0) % 360.0 - 180.0)
                          / CMD_HDG_REF_DEG)
            o[19] = _clip((self._cmd[1] - g["speed_own"] / 0.514444) / CMD_SPD_REF_KT)
        # 내 뱅크각.  각도를 원 위의 점으로 준다 -- sin 만 주면 30 도와 150 도가
        # 같은 값이 되어 뒤집힌 자세를 구분 못 하고, 도 단위로 주면 +-180 에서 튄다.
        # 표적이 기수 정면에 오면 2 · 3 번이 0 이 되어 뱅크가 안 보이던 자리를 메운다.
        roll = math.radians(g["roll_own"])
        o[20] = math.sin(roll)
        o[21] = math.cos(roll)
        # 시선각속도.  부호가 방향이므로 압축하지 않고 선형으로 둔다.
        o[22] = _clip(g["los_rate_right"] / LOS_RATE_REF)
        o[23] = _clip(g["los_rate_down"] / LOS_RATE_REF)
        # 내 선회율.  상대 것(9)과 같은 압축 -- 작은 값의 해상도를 살린다.
        o[24] = _compress(_clip(self.own_turn / OMEGA_REF_DEG_S))
        # 상대 속도.  내 것(10)과 같은 눈금이라 둘을 빼면 속도차가 된다.
        o[25] = _clip(2.0 * (g["speed_opp"] - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0)
        o[26] = math.tanh(g["energy_diff_m"] / ENERGY_REF_M)
        o[27] = math.tanh(self.opp_accel / ACCEL_REF_MS2)
        # 조준각 변화율.  음수 = 좁혀지는 중.  부호가 뜻을 가지므로 선형으로 둔다.
        o[28] = _clip(-self.ata_rate[0] / OMEGA_REF_DEG_S)
        o[29] = _clip(-self.ata_rate[1] / OMEGA_REF_DEG_S)
        # 낼 수 있는 선회율에서 시선각속도를 뺀 여유.  **음수면 조준을 물리적으로
        # 못 따라가고 오버슛한다** -- 이때는 각을 다투는 대신 기하를 바꿔야 한다.
        los_dps = math.degrees(g["los_rate_mag"])
        o[30] = _clip((g["turn_max_own"] - los_dps) / TURN_MAX_DPS)
        o[31] = _clip((g["turn_max_opp"] - los_dps) / TURN_MAX_DPS)
        # 선회율 우위.  속도만으로 정해지는 값이라 "지금 붙으면 각싸움에서 이기나" 다.
        o[32] = _clip((g["turn_max_own"] - g["turn_max_opp"]) / TURN_MAX_DPS)
        # 코너 속도 이탈.  0 이 최적, 부호는 빠른 쪽이 +.  느려도 빨라도 손해다.
        o[33] = _clip((g["speed_own"] / 0.514444 - CORNER_KT) / CORNER_REF_KT)
        o[34] = _clip((g["speed_opp"] / 0.514444 - CORNER_KT) / CORNER_REF_KT)
        # 받음각.  부호가 당기는/미는 방향이라 선형으로 둔다.  실측 범위가
        # -6.5 ~ +19.8 도로 한 자릿수 각이라 감싸는 자리가 없다 -- sin·cos 는 필요 없다.
        o[35] = _clip(g["alpha_own_deg"] / ALPHA_REF_DEG)
        o[36] = _clip(g["alpha_opp_deg"] / ALPHA_REF_DEG)
        # 하중배수.  1 g 가 0, 한계(6.5 g)가 1 이 되게 민다.
        o[37] = _clip((g["load_own"] - 1.0) / (N_REF - 1.0), 0.0, 1.0)
        o[38] = _clip((g["load_opp"] - 1.0) / (N_REF - 1.0), 0.0, 1.0)
        # 선회 원.  "그의 원 안에 갇혔나, 내가 그를 가뒀나" -- 사거리(1,500 m)와 선회
        # 반경(1,430 m)이 거의 같아서 이 판단이 곧 위치 우위다.
        #
        # 안팎 판정은 (d - r) / (d + r) 로 준다.  예전의 `clip((d - r) / r)` 은 중심에서
        # 반경의 두 배만 넘어가도 전부 +1 이라, 실측 1,500 스텝의 69 % / 81 % 가 정확히
        # 같은 값이었다 (교전 거리 평균 3.8 km, 상대 선회 반경 1.4 km).  이 꼴은 정의상
        # (-1, 1) 안에 있어 클리핑이 아예 없고, 부호가 뒤집히는 자리(d = r)와 단조성은
        # 그대로다 -- 작은 원(반경 400 m)에 대해서도 멀리서 기울기가 남는다.
        c_opp, r_opp, w_opp = turn_circle(g["opp_pos"], g["opp_vel"], self.opp_turn)
        c_own, r_own, w_own = turn_circle(g["own_pos"], g["own_vel"], self.own_turn)
        # 상대가 거의 안 돌면 "가둘 원이 없다"(+1) 쪽으로 **매끄럽게** 건너간다.
        # 예전에는 1 deg/s 에서 잘라 값이 0.15 부근에서 +1 로 튀었고 실측의 40 % 가
        # 그 가지였다 -- 입력의 40 % 가 점프였다.  `w` 가 그 구간을 잇는다.
        if c_opp is None:
            o[39] = 1.0
            o[41] = o[42] = 0.0
        else:
            d = float(np.linalg.norm(np.asarray(g["own_pos"])[:2] - c_opp[:2]))
            o[39] = w_opp * ((d - r_opp) / max(d + r_opp, 1e-6)) + (1.0 - w_opp)
            # 원 중심이 내 기수 기준 어디인가.  현을 가로지르려면 이쪽으로 꺾어야 한다.
            #
            # 오른쪽 성분만 주면 sin 만 주는 것과 같아서 **앞 45 도와 뒤 135 도가 같은
            # 값이 된다** -- 쫓아가야 할 때와 이미 지나쳐 되돌아야 할 때가 구분이 안
            # 된다.  뱅크(20 · 21)와 같은 이유로 앞뒤 성분(cos)을 짝지어 준다.
            to_c = np.asarray(c_opp) - np.asarray(g["own_pos"])
            n = float(np.linalg.norm(to_c))
            rot = g["own_rot"]
            if n > 1e-6:
                b = body_from_world(rot[0], rot[1], rot[2]) @ (to_c / n)
                # 원이 흐려지면 방향도 같이 0 으로 사라진다 -- 뜻 없는 중심을 가리키지 않게.
                o[41], o[42] = w_opp * float(b[1]), w_opp * float(b[0])
            else:
                o[41] = o[42] = 0.0
        if c_own is None:
            o[40] = 1.0
        else:
            d = float(np.linalg.norm(np.asarray(g["opp_pos"])[:2] - c_own[:2]))
            o[40] = w_own * ((d - r_own) / max(d + r_own, 1e-6)) + (1.0 - w_own)
        # 옆미끄럼각.  부호가 미끄러지는 방향이라 선형이다.  |beta| 가 실측 최대
        # 8.1 도라 감싸는 자리와는 거리가 멀다 -- 여기도 sin·cos 가 필요 없다.
        o[43] = _clip(g["beta_own_deg"] / BETA_REF_DEG)
        o[44] = _clip(g["beta_opp_deg"] / BETA_REF_DEG)
        # 상승률.  고도가 잠긴 과제지만 기동 중에는 +-14 m/s 까지 흔들린다.
        o[45] = math.tanh(g["climb_own"] / CLIMB_REF_MS)
        o[46] = math.tanh(g["climb_opp"] / CLIMB_REF_MS)
        # 양력 벡터(기체 -z 축) 정렬.  표적 방향의 옆·아래 성분을 그 크기로 나눈
        # 것이라 "롤을 어느 쪽으로 얼마나 해야 선회 평면이 표적을 무는가" 가 된다.
        # 2 · 3 번은 같은 두 성분의 **크기**고 이쪽은 **방향**이다 -- 이 과제는 고도가
        # 잠겨 시선 올려본각이 +-0.5 도 안인데도 뱅크가 -80 ~ +93 도로 흔들려서
        # (그리고 뱅크가 선회율만으로 정해지지도 않는다: 조정 선회 예측과 상관 0.73,
        # 평균 차이 29 도), 같은 LOS 라도 평면이 물었는지 아닌지가 갈린다.
        y_b, z_b = float(g["los_own"][1]), float(g["los_own"][2])
        h_b = math.hypot(y_b, z_b) + LIFT_EPS
        o[47] = -z_b / h_b
        o[48] = y_b / h_b


        np.nan_to_num(o, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(o, -1.0, 1.0, out=o)

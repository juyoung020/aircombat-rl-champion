"""관측 49 채널의 torch 배치판.  `student/my_observation.py` 와 **수치가 같다**.

원본은 판 하나를 파이썬 루프로 도는 `State` 다.  여기서는 B 개의 판을 한꺼번에
돌리므로, 원본이 인스턴스 속성으로 들고 있던 이력(선회율 4 점 이력, 직전 조준각,
직전 상대속도, 체력·조준시간 적분, 오토파일럿 목표)을 **전부 (B, ...) 텐서**로 든다.

    S          (B, 2, 9)  축 2 = [내 기체, 상대], 축 9 = 실제 교전 서버 패킷 순서
               [x, y, h, phi, theta, psi, vx, vy, vz]
               위치 [m] (ENU: east, north, MSL) / 자세 [rad] / 속도 [m/s] (ENU, vz 상승률)

**프레임이 섞여 있다.**  원본 `my_observation.State._plane` 이 위치·속도만
`[y, x, -h]` · `[vy, vx, -vz]` 로 NED 로 뒤집고 **각도는 라디안->도 변환만 한다**
(psi 가 북기준이라 NED yaw 와 이미 같다).  여기서도 똑같이 한다.

## 쓰는 법

    obs = BatchState(B, dt=0.05, t_max=200.0, device="cuda")
    obs.reset()                        # 전부 새 판
    v = obs(S)                         # (B, 49) float32 -- 한 스텝에 한 번만
    obs.note_action(a)                 # (B,) 행동 인덱스.  obs() 다음, 물리 전에
    ...                                # 물리 한 스텝
    obs.reset(done)                    # (B,) bool -- 끝난 판만 이력을 비운다
    v = obs(S_next)

`obs()` 는 원본 `State.__call__` 과 같이 **누적을 진행한다**.  누적 없이 값만
보려면 `obs.channels(S)` (원본 `State.channels` 에 해당, 상태를 안 건드린다).

리셋은 두 경로다.  `reset(mask)` 가 정식이고 (`wrappers.Shaped.reset` 에 해당),
원본이 갖고 있는 **위치 점프 감지**(한 스텝에 5 x 335 x dt m 이상)도 그대로 있다.

## CUDA 그래프

`reset` · `note_action` · `__call__` 은 전부 **그래프 캡처 안에서 돌게** 되어 있다
(`obs_graph_test.py` 가 eager 와 비트 단위로 대조한다).  그러려면 셋이 지켜져야 하고
이 파일은 셋을 다 지킨다 -- 물리 계층(`rbdyn.py`)이 세운 규약 그대로다.

1. 지속 상태는 **제자리로만** 갱신한다 (`copy_`/`add_`/`mul_`/`out=`).  `self.x = ...`
   재대입이 하나라도 있으면 캡처된 커널이 옛 주소를 읽어 **그래프에서만** 틀린다.
2. 리셋은 **마스크**로만 한다.  `.any()`/`.item()`/`nonzero()`/불리언 인덱싱은
   전부 호스트 동기화라 캡처를 깨뜨린다.
3. 상수 텐서는 **생성자에서** 만든다.  스텝 안의 `torch.tensor(..., device=)` 는
   호스트->디바이스 복사라 캡처가 거부된다.

부르는 쪽도 지킬 것이 하나 있다 -- `S`·`action`·`mask` 를 **고정된 디바이스 텐서**로
주고 `copy_` 로 갈아 끼워라.  `__call__` 이 돌려주는 (B,49) 도 **내부 버퍼**라,
다음 스텝까지 들고 있어야 하면 복사해야 한다.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- 상수
# `my_observation` 과 같아야 한다.  `assert_in_sync()` 가 확인한다.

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
    "los_rate_right", "los_rate_down",
    "own_turn_rate", "opp_speed", "energy_diff", "opp_accel",
    "ata_rate_own", "ata_rate_opp",
    "point_margin_own", "point_margin_opp",
    "turn_advantage", "corner_gap_own", "corner_gap_opp",
    "alpha_own", "alpha_opp", "load_own", "load_opp",
    "in_his_circle", "he_in_my_circle", "circle_bearing", "circle_ahead",
    "beta_own", "beta_opp", "climb_own", "climb_opp",
    "lift_align", "lift_side",
)
assert len(NAMES) == DIM

WEZ_CONE_DEG = 30.0
WEZ_R_MIN_M = 150.0
WEZ_R_MAX_M = 1500.0
MUZZLE_MS = 1050.0
TRACK_LOCK_S = 1.0
FLAT_DAMAGE = 0.33

R_REF_M = 1500.0
V_MIN_KT, V_MAX_KT = 300.0, 650.0
KT = 0.514444
V_LO_MS = V_MIN_KT * KT
V_HI_MS = V_MAX_KT * KT
V_REF_MS = 335.0

CLOSURE_REF_MS = 250.0
OMEGA_REF_DEG_S = 40.0
AIM_POWER = 1.0 / 3.0
TIME_TAU_S = 60.0
CMD_HDG_REF_DEG = 30.0
CMD_SPD_REF_KT = 20.0
LOS_RATE_REF = 0.15
ENERGY_REF_M = 1500.0
ACCEL_REF_MS2 = 5.0
G_MS2 = 9.80665

TURN_CURVE_KT = (300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0)
TURN_CURVE_DPS = (6.31, 7.11, 8.05, 9.01, 10.19, 9.71, 8.67)
CORNER_KT = 500.0
TURN_MAX_DPS = 10.19
CORNER_REF_KT = 200.0

ALPHA_REF_DEG = 15.0
N_REF = 6.5
BETA_REF_DEG = 10.0
CLIMB_REF_MS = 10.0
LIFT_EPS = 0.1

CIRCLE_MAX_M = 20_000.0
CIRCLE_MIN_DPS = 1.0

#: 행동 격자.  `aircombat_gym.wvr.actions` 와 같다.  태스크가 여는 축은
#: (heading, speed) 뿐이라 인덱스는 `a // 3` 이 기수, `a % 3` 이 속도다.
DELTA_HEADING_DEG = (-30.0, 0.0, 30.0)
DELTA_SPEED_KT = (-20.0, 0.0, 20.0)
# 잘게 자른 행동 격자 (`my_actions`, AIRCOMBAT_ACTION_GRID) 를 켠 프로세스는 칸 번호가 그 격자다 (`gpu/combat.py`)
import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402
_STUDENT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _STUDENT not in _sys.path:
    _sys.path.insert(0, _STUDENT)
import my_actions as _ACT                                   # noqa: E402
if _ACT.QUANT:
    DELTA_HEADING_DEG, DELTA_SPEED_KT = tuple(_ACT.H), tuple(_ACT.V)
N_HEADING, N_SPEED = len(DELTA_HEADING_DEG), len(DELTA_SPEED_KT)

DEG = 180.0 / math.pi
RAD = math.pi / 180.0


def assert_in_sync() -> None:
    """원본의 `NAMES` · `DIM` · 상수와 어긋나면 바로 터뜨린다."""
    import my_observation as M
    assert M.DIM == DIM and tuple(M.NAMES) == NAMES, "NAMES/DIM drift"
    for k in ("WEZ_CONE_DEG", "WEZ_R_MIN_M", "WEZ_R_MAX_M", "MUZZLE_MS",
              "TRACK_LOCK_S", "FLAT_DAMAGE", "R_REF_M", "V_LO_MS", "V_HI_MS",
              "V_REF_MS", "CLOSURE_REF_MS", "OMEGA_REF_DEG_S", "AIM_POWER",
              "TIME_TAU_S", "CMD_HDG_REF_DEG", "CMD_SPD_REF_KT", "LOS_RATE_REF",
              "ENERGY_REF_M", "ACCEL_REF_MS2", "G_MS2", "TURN_CURVE_KT",
              "TURN_CURVE_DPS", "CORNER_KT", "TURN_MAX_DPS", "CORNER_REF_KT",
              "ALPHA_REF_DEG", "N_REF", "BETA_REF_DEG", "CLIMB_REF_MS",
              "LIFT_EPS", "CIRCLE_MAX_M", "CIRCLE_MIN_DPS"):
        a, b = getattr(M, k), globals()[k]
        assert (tuple(a) if isinstance(a, tuple) else a) == b, f"{k} drift"


# ---------------------------------------------------------------- 작은 함수들

class _Slots:
    """`o[:, k] = x` 를 그대로 쓰면서 실제로는 리스트에 모으는 껍데기.

    채널 대입 49 줄을 원본 `_vector` 와 **같은 모양으로** 두면서 커널만 줄인다 --
    (B,49) 버퍼에 49 번 복사하는 대신 마지막에 `torch.stack` 한 번이다.
    """

    __slots__ = ("v",)

    def __init__(self, n: int):
        self.v = [None] * n

    def __setitem__(self, key, val):
        self.v[key[1]] = val


def _as_bool(mask, device, n):
    """마스크를 (n,) bool 디바이스 텐서로.  **`.any()` 같은 동기화를 하지 않는다.**"""
    m = torch.as_tensor(mask, device=device, dtype=torch.bool)
    return m.reshape(n)


def _clip(x, lo: float = -1.0, hi: float = 1.0):
    """원본 `_clip`.  **비유한값은 0 이다** (클리핑이 아니라 0)."""
    return torch.where(torch.isfinite(x), x.clamp(lo, hi), torch.zeros_like(x))


def _compress(x):
    """부호 있는 세제곱근 압축."""
    return torch.copysign(x.abs().pow(AIM_POWER), x)


def _wrap180(x):
    return torch.remainder(x + 180.0, 360.0) - 180.0


def _finite(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _w2b(roll_deg, pitch_deg, yaw_deg, v):
    """월드 벡터 `v` (..., 3) 를 body 로.  원본 `body_from_world` 의 전치와 같다.

    행렬을 만들지 않고 성분을 바로 쓴다 -- (B, 3, 3) 을 만들어 bmm 하는 것보다
    커널 수가 적고, 원본과 곱셈 순서가 같아 비트까지 맞는다.
    """
    r, p, y = roll_deg * RAD, pitch_deg * RAD, yaw_deg * RAD
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    b0 = cy * cp * vx + sy * cp * vy - sp * vz
    b1 = ((cy * sp * sr - sy * cr) * vx + (sy * sp * sr + cy * cr) * vy
          + cp * sr * vz)
    b2 = ((cy * sp * cr + sy * sr) * vx + (sy * sp * cr - cy * sr) * vy
          + cp * cr * vz)
    return torch.stack((b0, b1, b2), dim=-1)


def _nose_ned(rot_deg):
    """원본 `nose_ned`.  rot 은 (..., 3) [roll, pitch, yaw] 도."""
    psi, th = rot_deg[..., 2] * RAD, rot_deg[..., 1] * RAD
    return torch.stack((torch.cos(psi), torch.sin(psi), -torch.sin(th)), dim=-1)


def _angle_to(a, n):
    """두 벡터 사이 각 [rad].  원본 `_angle_to` 의 가드를 그대로 쓴다."""
    ra = a.norm(dim=-1)
    rn = n.norm(dim=-1)
    c = (a * n).sum(-1) / (ra * rn)
    ang = torch.acos(_clip(c))
    return torch.where((ra < 1e-6) | (rn < 1e-6),
                       torch.zeros_like(ang), ang)


def _cross(a, b):
    return torch.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), dim=-1)


def _interp(x, xs, ys):
    """`np.interp` 와 같다 -- 양 끝 밖은 끝값으로 고정."""
    i = torch.clamp(torch.searchsorted(xs, x.contiguous().detach(), right=True) - 1,
                    0, xs.numel() - 2)
    x0, x1 = xs[i], xs[i + 1]
    y0, y1 = ys[i], ys[i + 1]
    out = y0 + (x - x0) * (y1 - y0) / (x1 - x0)
    out = torch.where(x <= xs[0], ys[0].expand_as(out), out)
    return torch.where(x >= xs[-1], ys[-1].expand_as(out), out)


def max_turn_rate(v_ms, xs, ys):
    """이 속도에서 낼 수 있는 선회율 [deg/s].  원본 `max_turn_rate`."""
    return _interp(v_ms / KT, xs, ys)


def turn_circle(pos, vel, rate_dps):
    """수평 선회 원.  원본 `turn_circle` 의 배치판.

    되돌리는 것: (중심 (B,3), 반경 (B,), 실재도 w (B,), 원이 성립하나 (B,) bool).
    원본이 `None` 을 내는 자리(수평속도 < 1e-6)가 `ok=False` 다.
    """
    speed = vel[..., :2].norm(dim=-1)
    ok = speed >= 1e-6
    w = (rate_dps.abs() / CIRCLE_MIN_DPS).clamp(max=1.0)
    radius = (speed / (rate_dps.abs().clamp(min=1e-3) * RAD)).clamp(max=CIRCLE_MAX_M)
    # `math.copysign(1.0, rate_dps or 1.0)` -- 0.0 과 -0.0 은 둘 다 +1 이다.
    # 파이썬 실수를 `torch.where` 에 넘기지 않는다 (스칼라 텐서가 생겨 캡처에
    # 걸릴 수 있다).  산술만으로 +-1 을 만든다.
    sgn = 1.0 - 2.0 * (rate_dps < 0.0).to(vel.dtype)
    safe = speed.clamp(min=1e-6)
    side = torch.stack((-vel[..., 1], vel[..., 0],
                        torch.zeros_like(speed)), dim=-1) / safe[..., None]
    center = pos - side * (sgn * radius)[..., None]
    return center, radius, w, ok


# ---------------------------------------------------------------- 본체

class BatchState:
    """B 개 판의 49 채널.  원본 `my_observation.State` 와 채널 순서·값이 같다."""

    dim = DIM
    names = NAMES

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32,
                 hist_dtype=torch.float64):
        """`hist_dtype` 은 **기수 이력 전용** 정밀도다.  기본 float64 를 바꾸지 마라.

        이력은 +-180 을 펴서 쌓으므로 값이 **한 판 내내 자란다** (40 deg/s 로
        200 초면 8,000 도, 실측 최대 이 부근).  선회율은 그 큰 값 넷의
        4 점 차분이라 자릿수가 통째로 상쇄되고, 뒤에 1/(6 dt) = 3.3 배가 붙는다.
        float32 로 들면 8,000 도의 해상도 5e-4 도가 그대로 증폭돼 채널 9 · 24
        (눈금 +-1) 의 오차가 **5.5e-2** 까지 갔다 -- 눈금의 2.8 % 다.
        이력만 float64 로 들면 같은 자리가 4e-5 로 떨어진다.  텐서는 (B,4) 둘뿐이라
        나머지를 float32 로 돌리는 이득은 그대로다.
        """
        self.n = int(n)
        self.dt = float(dt)
        self.t_max = float(t_max)
        self.device = torch.device(device)
        self.dtype = dtype
        self.hist_dtype = dtype if dtype == torch.float64 else hist_dtype
        f = dict(device=self.device, dtype=dtype)
        # 상수는 **생성자에서만** 만든다.  스텝 안에서 `torch.tensor(..., device=)`
        # 를 부르면 스텝마다 호스트->디바이스 복사가 끼어 그래프 캡처가 거부된다.
        self._xs = torch.tensor(TURN_CURVE_KT, **f)
        self._ys = torch.tensor(TURN_CURVE_DPS, **f)
        self._hgrid = torch.tensor(DELTA_HEADING_DEG, **f)
        self._sgrid = torch.tensor(DELTA_SPEED_KT, **f)
        self._all = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self._zero = torch.zeros((), **f)

        z = lambda *s: torch.zeros(*s, **f)                     # noqa: E731
        self.dmg = z(self.n, 2)        # [상대에게 넣은, 내가 받은]
        self.track = z(self.n, 2)      # [own, opp]
        self.opp_turn, self.own_turn = z(self.n), z(self.n)
        self.opp_accel = z(self.n)
        self.ata_rate = z(self.n, 2)
        self.prev_ata = z(self.n, 2)
        self.prev_speed_opp = z(self.n)
        # 펴서 쌓은 기수 이력, 맨 뒤가 최신.  **여기만 float64 다** (위 참조).
        self.yaw_own = torch.zeros(self.n, 4, device=self.device,
                                   dtype=self.hist_dtype)
        self.yaw_opp = torch.zeros(self.n, 4, device=self.device,
                                   dtype=self.hist_dtype)
        self.yaw_n = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        self.steps = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        self.first = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self.prev_pos = z(self.n, 3)
        self.has_pos = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.now = z(self.n, 2)        # (기수 도, 속도 kt)
        self.cmd = z(self.n, 2)        # 오토파일럿 목표
        self.has_cmd = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.new_episode = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        # 출력 버퍼.  주소가 고정이라 그래프 replay 가 같은 자리에 쓴다.
        self._out = torch.zeros(self.n, DIM, device=self.device,
                                dtype=torch.float32)

    #: `data_ptr()` 이 불변이어야 하는 지속 상태.  `obs_graph_test.py` 가 본다.
    STATE = ("dmg", "track", "opp_turn", "own_turn", "opp_accel", "ata_rate",
             "prev_ata", "prev_speed_opp", "yaw_own", "yaw_opp", "yaw_n",
             "steps", "first", "prev_pos", "has_pos", "now", "cmd", "has_cmd",
             "new_episode", "_out")

    # -- 리셋 ---------------------------------------------------------------

    def reset(self, mask=None) -> None:
        """`mask` (B,) bool 인 판만 이력을 비운다.  None 이면 전부.

        원본 `State.reset` 과 같은 것을 버린다 -- 체력·조준시간 적분, 선회율
        이력, 직전 조준각·속도, 스텝수, 오토파일럿 목표, 직전 위치.

        **`.any()` · `nonzero()` · 불리언 인덱싱을 쓰지 않는다.**  전부 호스트
        동기화라 CUDA 그래프 캡처가 깨진다.  마스크가 전부 False 여도 커널은
        그대로 돌고 값만 안 바뀐다 -- 그것이 그래프가 요구하는 모양이다.
        상태는 **재대입하지 않고 제자리로만** 갱신한다 (`mul_`/`masked_fill_`/`out=`).
        """
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        keep = (~m).to(self.dtype)
        k2 = keep[:, None]
        self.dmg.mul_(k2)
        self.track.mul_(k2)
        self.opp_turn.mul_(keep)
        self.own_turn.mul_(keep)
        self.opp_accel.mul_(keep)
        self.ata_rate.mul_(k2)
        self.prev_ata.mul_(k2)
        self.prev_speed_opp.mul_(keep)
        self.yaw_own.mul_(k2)
        self.yaw_opp.mul_(k2)
        self.yaw_n.masked_fill_(m, 0)
        self.steps.masked_fill_(m, 0)
        self.first.logical_or_(m)
        self.prev_pos.mul_(k2)
        self.has_pos.logical_and_(~m)
        self.now.mul_(k2)
        self.cmd.mul_(k2)
        self.has_cmd.logical_and_(~m)

    # -- 행동 ---------------------------------------------------------------

    def note_action(self, action, mask=None) -> None:
        """고른 행동으로 오토파일럿 목표를 따라간다.  원본 `State.note_action`.

        `action` (B,) 정수.  `mask` 가 False 인 판은 건드리지 않는다 (행동을
        안 낸 판).  `__call__` **다음**, 물리를 밀기 **전에** 한 번 부른다.

        그래프 캡처 중에는 `action` 이 **이미 디바이스에 있는 텐서**여야 한다 --
        리스트나 numpy 를 넘기면 스텝마다 호스트->디바이스 복사가 끼어 캡처가
        거부된다.  넘길 텐서를 하나 잡아 두고 `copy_` 로 갈아 끼우면 된다.
        """
        a = torch.as_tensor(action, device=self.device,
                            dtype=torch.int64).reshape(self.n).clamp(min=0)
        dh = self._hgrid[torch.remainder(torch.div(a, N_SPEED, rounding_mode="floor"), N_HEADING)]
        dv = self._sgrid[torch.remainder(a, N_SPEED)]
        self.note_deltas(dh, dv, mask)

    def note_deltas(self, dh, dv, mask=None) -> None:
        """`note_action` 의 몸통 -- 기수 [deg] · 속도 [kt] 변화량을 그대로 받는다 (연속 행동, 2026-11-20).
        원본 `Combat` 처럼 0 이 아닌 채널만 목표를 바꾼다."""
        dh = dh.to(self.cmd.dtype).reshape(self.n)
        dv = dv.to(self.cmd.dtype).reshape(self.n)
        psi, v = self.now[:, 0], self.now[:, 1]
        base = torch.where(self.has_cmd[:, None], self.cmd, self.now)
        cpsi = torch.where(dh != 0.0, _wrap180(psi + dh), base[:, 0])
        cv = torch.where(dv != 0.0, (v + dv).clamp(V_MIN_KT, V_MAX_KT), base[:, 1])
        new = torch.stack((cpsi, cv), dim=-1)
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        torch.where(m[:, None], new, self.cmd, out=self.cmd)
        self.has_cmd.logical_or_(m)

    # -- 기하 ---------------------------------------------------------------

    def _plane(self, S):
        """(B,2,9) -> 위치·자세·속도 각 (B,2,3).  ENU/rad -> NED/deg.

        기수각은 **이력 정밀도로 한 번 더** 낸다 (`yaw_h`).  원본은 float32 관측을
        받아 `np.degrees` 를 float64 로 하므로, 라디안->도 변환을 float32 로
        하면 거기서만 1e-5 도가 생기고 4 점 차분이 그것을 133 배로 키운다.
        """
        pos = _finite(torch.stack((S[..., 1], S[..., 0], -S[..., 2]), dim=-1))
        rot = _finite(torch.stack((S[..., 3], S[..., 4], S[..., 5]), dim=-1) * DEG)
        vel = _finite(torch.stack((S[..., 7], S[..., 6], -S[..., 8]), dim=-1))
        yaw_h = _finite(S[..., 5].to(self.hist_dtype) * DEG)
        return pos, rot, vel, yaw_h

    def _geometry(self, pos, rot, vel, yaw_h) -> dict:
        """원본 `State._geometry`.  이력을 쓰지 않는다."""
        op, orot, ov = pos[:, 0], rot[:, 0], vel[:, 0]
        pp, prot, pv = pos[:, 1], rot[:, 1], vel[:, 1]
        dp, dv = pp - op, pv - ov
        r0 = dp.norm(dim=-1)
        bad = ~(r0 > 1e-6) | ~torch.isfinite(r0)
        r = torch.where(bad, torch.full_like(r0, 1e-6), r0)
        ux = torch.stack((torch.ones_like(r), torch.zeros_like(r),
                          torch.zeros_like(r)), dim=-1)
        u = torch.where(bad[:, None], ux, dp / r0.clamp(min=1e-30)[:, None])
        u = torch.where(torch.isfinite(u), u, ux)

        # 피치를 atan(sin(theta)) 로 누른다 -- 원본과 같은 자리에만 쓴다.
        oth = torch.atan(torch.sin(orot[:, 1] * RAD)) * DEG
        pth = torch.atan(torch.sin(prot[:, 1] * RAD)) * DEG
        los_own = _w2b(orot[:, 0], oth, orot[:, 2], u).clamp(-1.0, 1.0)
        los_opp = _w2b(prot[:, 0], pth, prot[:, 2], -u).clamp(-1.0, 1.0)

        tof = r / MUZZLE_MS
        aim = dp + dv * tof[:, None]
        in_band = (r >= WEZ_R_MIN_M) & (r <= WEZ_R_MAX_M)
        nose_own, nose_opp = _nose_ned(orot), _nose_ned(prot)
        lead_own = _angle_to(aim, nose_own) * DEG
        lead_opp = _angle_to(-aim, nose_opp) * DEG
        closure = (dp * dv).sum(-1) / r
        cr = _cross(dp, dv)
        v_perp = cr[:, 2] / torch.sqrt(
            (dp[:, 0] ** 2 + dp[:, 1] ** 2).clamp(min=1e-6))
        lead_offset = torch.atan2(v_perp, MUZZLE_MS + closure) * DEG

        omega = _finite(cr / (r * r).clamp(min=1e-6)[:, None])
        los_rate = _w2b(orot[:, 0], oth, orot[:, 2], omega)

        e_own = -op[:, 2] + (ov * ov).sum(-1) / (2.0 * G_MS2)
        e_opp = -pp[:, 2] + (pv * pv).sum(-1) / (2.0 * G_MS2)

        def flow(rt, v):
            vb = _w2b(rt[:, 0], rt[:, 1], rt[:, 2], v)
            a = torch.atan2(vb[:, 2], vb[:, 0]) * DEG
            b = torch.atan2(vb[:, 1], torch.hypot(vb[:, 0], vb[:, 2])) * DEG
            return a, b

        def load(rt):
            c = torch.cos(rt[:, 0] * RAD).abs()
            return torch.where(c > 1e-3, (1.0 / c.clamp(min=1e-30)).clamp(max=9.0),
                               torch.full_like(c, 9.0))

        alpha_own, beta_own = flow(orot, ov)
        alpha_opp, beta_opp = flow(prot, pv)
        speed_own, speed_opp = ov.norm(dim=-1), pv.norm(dim=-1)
        return dict(
            own_pos=op, own_vel=ov, opp_pos=pp, opp_vel=pv, own_rot=orot,
            alpha_own_deg=alpha_own, alpha_opp_deg=alpha_opp,
            beta_own_deg=beta_own, beta_opp_deg=beta_opp,
            climb_own=-ov[:, 2], climb_opp=-pv[:, 2],
            load_own=load(orot), load_opp=load(prot),
            ata_own_deg=torch.acos(_clip(los_own[:, 0])) * DEG,
            ata_opp_deg=torch.acos(_clip(los_opp[:, 0])) * DEG,
            los_rate_mag=omega.norm(dim=-1),
            turn_max_own=max_turn_rate(speed_own, self._xs, self._ys),
            turn_max_opp=max_turn_rate(speed_opp, self._xs, self._ys),
            los_rate_right=los_rate[:, 1], los_rate_down=los_rate[:, 2],
            energy_diff_m=e_own - e_opp,
            lead_own_deg=lead_own, lead_opp_deg=lead_opp,
            in_wez_own=in_band & (lead_own <= WEZ_CONE_DEG),
            in_wez_opp=in_band & (lead_opp <= WEZ_CONE_DEG),
            r=r, los_own=los_own, los_opp=los_opp, in_band=in_band,
            closure_ms=closure, lead_offset_deg=lead_offset,
            speed_own=speed_own, speed_opp=speed_opp,
            roll_own=orot[:, 0], yaw_own=orot[:, 2], yaw_opp=prot[:, 2],
            # 선회율 이력 전용 고정밀 기수각
            yaw_own_h=yaw_h[:, 0], yaw_opp_h=yaw_h[:, 1],
        )

    # -- 누적 ---------------------------------------------------------------

    def _turn_rate(self, buf, yaw):
        """4 점 후방차분 선회율 [deg/s].  원본 `State._turn_rate` 와 같다.

        `buf` (B,4) 는 +-180 을 펴서 쌓은 기수 이력이고 맨 뒤가 최신이다.
        이력 길이는 `self.yaw_n` 하나로 관리한다 (두 이력이 늘 같은 길이다).
        `yaw` 는 자기 dtype 그대로 들어오고 이력 정밀도로 올려서 쌓는다.
        """
        yaw = yaw.to(self.hist_dtype)
        last = buf[:, 3]
        new = last + _wrap180(yaw - last)
        buf = torch.cat((buf[:, 1:], new[:, None]), dim=1)
        dt = self.dt
        r4 = (11.0 * buf[:, 3] - 18.0 * buf[:, 2] + 9.0 * buf[:, 1]
              - 2.0 * buf[:, 0]) / (6.0 * dt)
        r3 = (3.0 * buf[:, 3] - 4.0 * buf[:, 2] + buf[:, 1]) / (2.0 * dt)
        r2 = (buf[:, 3] - buf[:, 2]) / dt
        n = (self.yaw_n + 1).clamp(max=4)
        rate = torch.where(n >= 4, r4, torch.where(n == 3, r3, r2))
        return buf, rate.clamp(-OMEGA_REF_DEG_S, OMEGA_REF_DEG_S).to(self.dtype)

    def _accumulate(self, g) -> None:
        """원본 `State._accumulate`.  한 스텝에 한 번.

        판의 첫 호출은 이력만 심고 아무것도 세지 않는다 (`self.first`).

        **상태는 전부 제자리 갱신이다** (`out=`/`copy_`/`add_`/`fill_`).
        재대입을 하나라도 남기면 CUDA 그래프가 옛 주소를 계속 읽어 **그래프
        모드에서만** 조용히 워밍업 값에 멈춘다.
        """
        first = self.first
        run = ~first
        dt = self.dt

        # -- 조준시간과 체력 --------------------------------------------------
        inw = torch.stack((g["in_wez_own"], g["in_wez_opp"]), dim=-1) & run[:, None]
        nt = torch.where(inw, self.track + dt, torch.zeros_like(self.track))
        hit = inw & (nt >= TRACK_LOCK_S)
        d = FLAT_DAMAGE * dt
        add = torch.where(hit, torch.full_like(self.dmg, d),
                          torch.zeros_like(self.dmg))
        nd = (self.dmg + add).clamp(max=1.0)
        torch.where(run[:, None], nd, self.dmg, out=self.dmg)
        torch.where(run[:, None], nt, self.track, out=self.track)

        # -- 선회율 -----------------------------------------------------------
        # `_turn_rate` 와 `seed_*` 는 둘 다 **새 텐서**를 만든다 (`cat`).  그래서
        # 아래 `out=self.yaw_*` 가 입력과 겹치지 않는다.
        bo, ro = self._turn_rate(self.yaw_opp, g["yaw_opp_h"])
        bw, rw = self._turn_rate(self.yaw_own, g["yaw_own_h"])
        seed_o = torch.cat((self.yaw_opp[:, :3], g["yaw_opp_h"][:, None]), dim=1)
        seed_w = torch.cat((self.yaw_own[:, :3], g["yaw_own_h"][:, None]), dim=1)
        torch.where(first[:, None], seed_o, bo, out=self.yaw_opp)
        torch.where(first[:, None], seed_w, bw, out=self.yaw_own)
        torch.where(run, ro, self.opp_turn, out=self.opp_turn)
        torch.where(run, rw, self.own_turn, out=self.own_turn)

        # -- 조준각 변화율과 상대 가감속 ---------------------------------------
        ata = torch.stack((g["ata_own_deg"], g["ata_opp_deg"]), dim=-1)
        rate = (ata - self.prev_ata) / dt
        torch.where(run[:, None], rate, self.ata_rate, out=self.ata_rate)
        self.prev_ata.copy_(ata)
        v = g["speed_opp"]
        acc = (v - self.prev_speed_opp) / dt
        torch.where(run, acc, self.opp_accel, out=self.opp_accel)
        self.prev_speed_opp.copy_(v)

        self.steps.add_(run.to(torch.int64))
        nn = (self.yaw_n + 1).clamp(max=4)
        torch.where(first, torch.ones_like(self.yaw_n), nn, out=self.yaw_n)
        self.first.fill_(False)

    # -- 49 채널 -------------------------------------------------------------

    def _vector(self, g) -> torch.Tensor:
        # 채널을 리스트에 모아 **한 번에** 쌓는다.  `o[:, k] = ...` 49 번은
        # 복사 커널 49 개인데, `stack` 은 배치 복사 커널 하나다.
        o = _Slots(DIM)
        zero = self._zero
        o[:, 0] = 2.0 / (1.0 + g["r"] / R_REF_M) - 1.0
        o[:, 1] = g["los_own"][:, 0]
        o[:, 2] = g["los_own"][:, 1]
        o[:, 3] = g["los_own"][:, 2]
        o[:, 4] = 1.0 - 2.0 * g["ata_opp_deg"] / 180.0
        o[:, 5] = g["los_opp"][:, 1]
        o[:, 6] = g["los_opp"][:, 2]
        o[:, 7] = torch.tanh(g["closure_ms"] / CLOSURE_REF_MS)
        o[:, 8] = _clip(g["lead_offset_deg"] / WEZ_CONE_DEG)
        o[:, 9] = _compress(_clip(self.opp_turn / OMEGA_REF_DEG_S))
        o[:, 10] = _clip(2.0 * (g["speed_own"] - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0)
        o[:, 11] = _clip(1.0 - self.dmg[:, 1], 0.0, 1.0)
        o[:, 12] = _clip(1.0 - self.dmg[:, 0], 0.0, 1.0)
        left = (self.t_max - self.steps.to(self.dtype) * self.dt).clamp(min=0.0)
        o[:, 13] = _clip(1.0 - torch.exp(-left / TIME_TAU_S), 0.0, 1.0)
        o[:, 14] = torch.where(g["in_band"],
                               _clip((WEZ_CONE_DEG - g["lead_own_deg"]) / WEZ_CONE_DEG),
                               zero - 1.0)
        o[:, 15] = torch.where(g["in_band"],
                               _clip((WEZ_CONE_DEG - g["lead_opp_deg"]) / WEZ_CONE_DEG),
                               zero - 1.0)
        o[:, 16] = _clip(self.track[:, 0] / TRACK_LOCK_S, 0.0, 1.0)
        o[:, 17] = _clip(self.track[:, 1] / TRACK_LOCK_S, 0.0, 1.0)
        c18 = _clip(_wrap180(self.cmd[:, 0] - g["yaw_own"]) / CMD_HDG_REF_DEG)
        c19 = _clip((self.cmd[:, 1] - g["speed_own"] / KT) / CMD_SPD_REF_KT)
        o[:, 18] = torch.where(self.has_cmd, c18, zero)
        o[:, 19] = torch.where(self.has_cmd, c19, zero)
        roll = g["roll_own"] * RAD
        o[:, 20] = torch.sin(roll)
        o[:, 21] = torch.cos(roll)
        o[:, 22] = _clip(g["los_rate_right"] / LOS_RATE_REF)
        o[:, 23] = _clip(g["los_rate_down"] / LOS_RATE_REF)
        o[:, 24] = _compress(_clip(self.own_turn / OMEGA_REF_DEG_S))
        o[:, 25] = _clip(2.0 * (g["speed_opp"] - V_LO_MS) / (V_HI_MS - V_LO_MS) - 1.0)
        o[:, 26] = torch.tanh(g["energy_diff_m"] / ENERGY_REF_M)
        o[:, 27] = torch.tanh(self.opp_accel / ACCEL_REF_MS2)
        o[:, 28] = _clip(-self.ata_rate[:, 0] / OMEGA_REF_DEG_S)
        o[:, 29] = _clip(-self.ata_rate[:, 1] / OMEGA_REF_DEG_S)
        los_dps = g["los_rate_mag"] * DEG
        o[:, 30] = _clip((g["turn_max_own"] - los_dps) / TURN_MAX_DPS)
        o[:, 31] = _clip((g["turn_max_opp"] - los_dps) / TURN_MAX_DPS)
        o[:, 32] = _clip((g["turn_max_own"] - g["turn_max_opp"]) / TURN_MAX_DPS)
        o[:, 33] = _clip((g["speed_own"] / KT - CORNER_KT) / CORNER_REF_KT)
        o[:, 34] = _clip((g["speed_opp"] / KT - CORNER_KT) / CORNER_REF_KT)
        o[:, 35] = _clip(g["alpha_own_deg"] / ALPHA_REF_DEG)
        o[:, 36] = _clip(g["alpha_opp_deg"] / ALPHA_REF_DEG)
        o[:, 37] = _clip((g["load_own"] - 1.0) / (N_REF - 1.0), 0.0, 1.0)
        o[:, 38] = _clip((g["load_opp"] - 1.0) / (N_REF - 1.0), 0.0, 1.0)

        # 선회 원 -----------------------------------------------------------
        c_opp, r_opp, w_opp, ok_opp = turn_circle(g["opp_pos"], g["opp_vel"],
                                                  self.opp_turn)
        c_own, r_own, w_own, ok_own = turn_circle(g["own_pos"], g["own_vel"],
                                                  self.own_turn)
        d_o = (g["own_pos"][:, :2] - c_opp[:, :2]).norm(dim=-1)
        v39 = w_opp * ((d_o - r_opp) / (d_o + r_opp).clamp(min=1e-6)) + (1.0 - w_opp)
        o[:, 39] = torch.where(ok_opp, v39, zero + 1.0)
        d_w = (g["opp_pos"][:, :2] - c_own[:, :2]).norm(dim=-1)
        v40 = w_own * ((d_w - r_own) / (d_w + r_own).clamp(min=1e-6)) + (1.0 - w_own)
        o[:, 40] = torch.where(ok_own, v40, zero + 1.0)
        to_c = c_opp - g["own_pos"]
        nrm = to_c.norm(dim=-1)
        rot = g["own_rot"]
        b = _w2b(rot[:, 0], rot[:, 1], rot[:, 2],
                 to_c / nrm.clamp(min=1e-30)[:, None])
        live = ok_opp & (nrm > 1e-6)
        o[:, 41] = torch.where(live, w_opp * b[:, 1], zero)
        o[:, 42] = torch.where(live, w_opp * b[:, 0], zero)

        o[:, 43] = _clip(g["beta_own_deg"] / BETA_REF_DEG)
        o[:, 44] = _clip(g["beta_opp_deg"] / BETA_REF_DEG)
        o[:, 45] = torch.tanh(g["climb_own"] / CLIMB_REF_MS)
        o[:, 46] = torch.tanh(g["climb_opp"] / CLIMB_REF_MS)
        y_b, z_b = g["los_own"][:, 1], g["los_own"][:, 2]
        h_b = torch.hypot(y_b, z_b) + LIFT_EPS
        o[:, 47] = -z_b / h_b
        o[:, 48] = y_b / h_b

        # 원본은 float64 로 계산한 값을 float32 칸에 하나씩 넣은 뒤(반올림)
        # `nan_to_num` -> `clip` 을 건다.  순서를 그대로 지킨다.
        out = self._out
        out.copy_(torch.stack(o.v, dim=1))
        torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0, out=out)
        return out.clamp_(-1.0, 1.0)

    # -- 진입점 -------------------------------------------------------------

    def _prep(self, S):
        S = torch.as_tensor(S, device=self.device, dtype=self.dtype)
        return S.reshape(self.n, 2, 9)

    def __call__(self, S) -> torch.Tensor:
        """(B,2,9) -> (B,49) float32.  **한 스텝에 한 번만** -- 누적이 진행된다.

        돌려주는 텐서는 **주소가 고정된 내부 버퍼**다 (그래프 replay 가 같은
        자리에 쓴다).  다음 스텝까지 들고 있어야 하면 복사해 둬라.
        """
        S = self._prep(S)
        pos, rot, vel, yaw_h = self._plane(S)
        own_pos = pos[:, 0]

        jumped = self.has_pos & ((own_pos - self.prev_pos).norm(dim=-1)
                                 > 5.0 * V_REF_MS * self.dt)
        self.reset(jumped)
        self.new_episode.copy_(jumped)
        self.prev_pos.copy_(own_pos)
        self.has_pos.fill_(True)
        self.now.copy_(torch.stack(
            (rot[:, 0, 2], vel[:, 0].norm(dim=-1) / KT), dim=-1))
        torch.where(self.has_cmd[:, None], self.cmd, self.now, out=self.cmd)
        self.has_cmd.fill_(True)

        g = self._geometry(pos, rot, vel, yaw_h)
        self._accumulate(g)
        return self._vector(g)

    def channels(self, S) -> torch.Tensor:
        """지금 누적으로 본 49 채널.  **누적을 안 건드린다** -- 디버깅·로그용.

        다만 출력 버퍼는 `__call__` 과 같은 것을 쓴다 -- 직전 `__call__` 결과를
        들고 있는 중이면 여기서 덮어쓰인다.  복사해 두고 불러라.
        """
        pos, rot, vel, yaw_h = self._plane(self._prep(S))
        return self._vector(self._geometry(pos, rot, vel, yaw_h))

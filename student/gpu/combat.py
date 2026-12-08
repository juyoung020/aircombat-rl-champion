"""GPU 배치 교전 엔진 -- 수천 판을 한 텐서에서 동시에 돌린다.

JSBSim 경로는 한 판씩 C++ 를 호출하므로 러너 28 개를 붙여도 약 4,200 steps/s 가
한계다.  여기서는 **판이 텐서의 한 축**이다: 판마다 도는 파이썬 루프가 하나도 없고,
`step()` 한 번이 B 판을 동시에 20 Hz 한 스텝 전진시킨다.

상태 계약 (고정, 바꾸지 않는다)
------------------------------
    S : (B, 2, 9)   float
        축 1 = [내 기체, 상대],  축 2 = [x, y, h, phi, theta, psi, vx, vy, vz]
        위치 [m] (ENU: east, north, MSL) / 자세 [rad] / 속도 [m/s] (ENU, vz=상승률)

    health : (B, 2)  1.0 -> 0.0
    track  : (B, 2)  [s] 끊기지 않고 사격해 온 시간
    t      : (B,)    [s] 판 경과 시간

이 9 개 순서는 대회 서버 패킷(`PlaneInfo`)과 같고, 관측·보상 담당이 이 계약만 보고
짤 수 있게 고정했다.  `aircombat_gym/wvr/obs.py` 의 `_PER_AIRCRAFT` 는 순서가 다르지만
(거기는 x,y,h,vx,vy,vz,...) 들어 있는 값 자체는 같은 것이다 -- 변환은 관측 쪽 몫이다.

무엇이 원본과 같아야 하나
-------------------------
**교전 규칙은 원본과 같아야 하고, 동역학은 아직 아니다.**  이 파일의 WEZ·피해·종료·
`ace` 봇은 `aircombat_gym/wvr/engagement.py`, `wvr/envs/base.py`, `wvr/baselines.py`
를 그대로 배치로 옮긴 것이고 `combat_verify.py` 가 원본 함수와 수치로 대조한다.  동역학은
`Dynamics` 프로토콜 뒤에 있고 지금 들어 있는 것은 임시(`TurnRateDynamics`)다 --
측정된 선회 성능으로 기수를 직접 돌리는 모델이라 과도응답이 없다.  6-DOF 담당이
내놓을 것을 그 프로토콜에 맞춰 넣으면 엔진의 나머지는 한 줄도 안 바뀐다
(`Dynamics` 독스트링과 `load_dynamics` 참고).

공개 API
--------
    eng = BatchEngine(n=4096, device="cuda")
    S = eng.reset(seed=0)                       # (B,2,9)
    S, info = eng.step(S, actions)              # actions: (B,2) long 또는 (B,2,3) float
    S, info = eng.step_vs_ace(S, my_actions)    # 상대 좌석은 ace 봇이 조종

    eng.enable_graph(mode="vs_ace")             # 한 스텝을 CUDA 그래프로
    S, info = eng.step_graph(my_actions)        # 그 뒤로는 이것만 (약 4 배 빠름)

    look_batch(S)          -- 교전 기하 전부 (B,2) 텐서 묶음
    ace_deltas(S, eng_out) -- ace 봇의 (dpsi, dv, dalt), (B,2,3)
    decode_action(idx)     -- Discrete(9) -> (dpsi_deg, dv_kt)

`info` 의 시간 축 -- 관측·보상 담당이 꼭 읽을 것
-----------------------------------------------
`step` 은 **auto-reset 한 뒤의** `S` 를 돌려준다 (끝난 판은 이미 새 판이다).
반면 `info["eng"]`, `info["health"]`, `info["track"]`, `info["t"]`,
`info["S_final"]` 은 전부 **리셋 직전**, 즉 그 판의 마지막 순간 값이다.

    보상·종료 처리   info 를 쓴다 (마지막 순간이 맞다)
    다음 관측        돌려받은 S 를 쓴다.  `done` 인 판은 기하가 info 와 다르므로
                     `look_batch(S)` 를 다시 불러야 한다 -- `eng.current_eng()`.

표준 VecEnv 와 같은 규약이다.  섞으면 판이 끝난 스텝에서만 조용히 틀린다.
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Protocol

import torch

# =============================================================================
# 상수 -- 전부 원본에서 가져온 값이고, 출처를 주석에 남긴다
# =============================================================================

FT = 0.3048
KT_TO_MS = 0.514444
G = 9.80665

DECISION_HZ = 20.0                    # core/aircraft.py:35
DT = 1.0 / DECISION_HZ

# --- 무기 (wvr/engagement.py) ---
MUZZLE_MS = 1050.0                    # M61A1 20 mm
WEZ_R_MIN = 150.0
WEZ_R_MAX = 1500.0
ASPECT_FLOOR = 0.15
DAMAGE_RATE = 1.0                     # 3요소 모델의 기준값 (진단용)

# --- 태스크 (wvr/envs/circular.py + student/my_env_config.py) ---
WEZ_CONE_DEG = 30.0
TRACK_LOCK_S = 1.0
FLAT_DAMAGE = 0.33                    # 잠금 이후 고정 0.33/s
#: 대회 피해 (12-01 밤 교수님 규칙, `templates/project_wvr/arena.aim_aspect_rate`): 1.0 x (1 - 조준오차/30) x (0.15 + 0.85 max(0, cos aa)),
#: 거리 요소 없음.  `AIRCOMBAT_DAMAGE=aimaspect` 면 `BatchEngine` 기본이 이것 (학습 · 검증 모두), 아니면 고정 0.33
AIM_ASPECT_DEFAULT = os.environ.get("AIRCOMBAT_DAMAGE", "aimaspect").strip().lower() in ("aimaspect", "aim_aspect", "match")
T_MAX_S = 200.0                       # my_env_config.TRAIN_T_MAX (채점은 120)
MUTUAL_HEALTH_TOL = 0.02              # wvr/envs/base.py:550
ARENA_R = 50_000.0

# --- 행동 격자 (wvr/actions.py) ---
DELTA_HEADING_DEG = (-30.0, 0.0, 30.0)
DELTA_SPEED_KT = (-20.0, 0.0, 20.0)
DELTA_ALT_FT = (-1000.0, 0.0, 1000.0)
ACTION_N = 9                          # heading 3 x speed 3, 수직은 닫혀 있다

# --- 잘게 자른 행동 격자 (`student/my_actions.py`, `AIRCOMBAT_ACTION_GRID`) ---
# 켜면 이 프로세스의 **칸 번호는 전부 그 격자**다 (학습자 · 리그 좌석 · 관측의 `note_action`).  9 칸 구성원은 리그가
# 실을 때 머리를 그 격자로 옮겨 앉힌다 (`league.StackedActor.load`).  끝값은 +-30 도 · +-20 kt 그대로라 아래
# `TURN_DEG` · `DV_KT` (ace 봇) 는 안 바뀐다.  환경 변수가 없으면 위 9 칸 그대로다.
_STUDENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _STUDENT not in sys.path:
    sys.path.insert(0, _STUDENT)
import my_actions as ACT                                    # noqa: E402

if ACT.QUANT:
    DELTA_HEADING_DEG, DELTA_SPEED_KT, ACTION_N = tuple(ACT.H), tuple(ACT.V), ACT.N
#: 속도 단계 수 -- 칸 번호 = 기수 자리 x N_SPEED + 속도 자리
N_SPEED = len(DELTA_SPEED_KT)

# --- 비행 포락선 (core/envelope.py) ---
V_MIN_KT, V_MAX_KT = 300.0, 650.0
ALT_MIN_FT, ALT_MAX_FT = 5000.0, 30000.0
N_RESERVE = 0.35
N_STRUCT = 9.0
_SPD_PTS = (250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0)
_ALT_PTS = (5000.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0)
_N_MAX_ROWS = (
    (3.16, 4.08, 5.04, 6.09, 7.26, 8.50, 9.00, 9.00, 9.00, 9.00),
    (2.81, 3.66, 4.56, 5.56, 6.68, 7.86, 8.05, 8.04, 8.22, 9.00),
    (2.47, 3.26, 4.09, 5.04, 6.09, 7.20, 7.05, 6.96, 7.37, 8.45),
    (2.14, 2.86, 3.63, 4.52, 5.50, 6.30, 6.10, 5.92, 6.55, 7.54),
    (1.83, 2.48, 3.18, 4.01, 4.92, 5.40, 5.14, 4.96, 5.78, 6.66),
    (1.56, 2.12, 2.75, 3.50, 4.33, 4.55, 4.25, 4.29, 5.06, 5.82),
)

# --- 상태 텐서 축 2 의 자리 ---
IX, IY, IH, IPHI, ITHETA, IPSI, IVX, IVY, IVZ = range(9)
S_DIM = 9

# --- 판정 코드 (info["outcome"]) ---
RUNNING, KILL, DIED, MUTUAL, TIMEOUT = 0, 1, 2, 3, 4
OUTCOME_NAMES = ("running", "kill", "died", "mutual", "timeout")

# --- 고도 띠 실격 (교수님 `templates/project_wvr/arena.py` `ArenaEnv.verdict`, 2026-11-16) ---
#: 기준 고도 [ft] (`arena.ALT_FT`) 와 띠 [ft] (`config.yaml altitude_band_ft`).  0 이면 끈다
ALT_REF_FT = 20_000.0
ALT_BAND_FT = float(os.environ.get("AIRCOMBAT_ALT_BAND_FT", "1000"))
#: 시간초과를 남은 체력으로 가른다 (교수님 말씀, 사용자 전달 2026-11-17): 많은 쪽이 이기고 같으면 무승부.
#: 0 이면 끈다 (원본 `DuelEnv` 는 시간초과 = 무승부)
TIMEOUT_BY_HEALTH = os.environ.get("AIRCOMBAT_TIMEOUT_BY_HEALTH", "1") != "0"


def timeout_by_health(outcome: torch.Tensor, health: torch.Tensor) -> torch.Tensor:
    """시간초과 판을 남은 체력으로 가른다 -- 내가 많으면 KILL, 적으면 DIED, 같으면 TIMEOUT 그대로."""
    if not TIMEOUT_BY_HEALTH:
        return outcome
    to = outcome == TIMEOUT
    ho, hf = health[:, 0], health[:, 1]
    o = torch.where(to & (ho > hf), torch.full_like(outcome, KILL), outcome)
    return torch.where(to & (ho < hf), torch.full_like(outcome, DIED), o)


def alt_band(outcome: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """아직 안 끝난 판에서 기체가 `ALT_REF_FT` 에서 `ALT_BAND_FT` 넘게 벗어나면 그쪽이 진다.

    `arena.verdict` 와 같은 순서 -- 이번 스텝에 격추 · 피격 · 동시 · 시간초과로 이미 끝난 판은 그대로,
    둘 다 벗어나면 동시, 나만 벗어나면 피격(DIED), 상대만 벗어나면 격추(KILL).  그래프 안전 (재대입 없음)."""
    if not ALT_BAND_FT:
        return outcome
    out = (S[:, :, IH] / 0.3048 - ALT_REF_FT).abs() > ALT_BAND_FT          # (B, 2)
    own, foe = out[:, 0], out[:, 1]
    run = outcome == RUNNING
    o = torch.where(run & own & foe, torch.full_like(outcome, MUTUAL), outcome)
    o = torch.where(run & own & ~foe, torch.full_like(outcome, DIED), o)
    return torch.where(run & foe & ~own, torch.full_like(outcome, KILL), o)


# --- 도주 (12-01 밤 교수님 `templates/project_wvr/fleeing.py` · `arena.ArenaEnv._flee_step`) ---
#: 다음 넷이 모두 맞는 동안 그 기체는 도주 중: 상대가 `FLEE_RANGE_M` 넘게 떨어져 있고, 거리가 벌어지고, 상대가 내 3-9 선 뒤
#: (내 ATA > 90 도), 상대는 나를 향한다 (상대 ATA < 90 도).  `FLEE_GRACE_S` 이하 끊김은 이어서 센다 (끊긴 시간 포함).
#: 한 번에 `FLEE_TIME_S` 를 채우면 도주한 판 -- 대회는 대진 (5 판) 에서 첫 번은 봐주고 둘째부터 그 순간 패.
#: 학습은 **학습자 (좌석 0) 의 도주를 매번 그 순간 패** 로 끝낸다 (`AIRCOMBAT_FLEE_LOSS`, 기본 1) -- 봐주는 한 번을 믿지 않게.
#: 상대 도주는 판을 끝내지 않는다 (대회도 첫 번은 이어 가니, 상대가 도망가면 맞혀서 이겨야 한다)
FLEE_LOSS = os.environ.get("AIRCOMBAT_FLEE_LOSS", "1") != "0"
FLEE_RANGE_M, FLEE_GRACE_S = 3000.0, 2.0
#: 도주로 치는 시간 [s] -- 대회 30 초.  12-02 사용자: 학습에서만 15 초 (`AIRCOMBAT_FLEE_TIME_S`) -- 쫓기면 곧게 가속해 달아나는 버릇
#: (처음 20 초는 상대가 사거리 밖이라 달아나는 값이 0, docs/추격_출발_진단_1202.md) 이 이득이 안 되게.  검증 서버는 이 값을 안 가져가 30 초 그대로
FLEE_TIME_S = float(os.environ.get("AIRCOMBAT_FLEE_TIME_S", "30"))
#: 12-02 사용자 "실격승을 이용 못 한다 -- 꼬리를 끝까지 따라가면 상대가 실격인데 일부러 내준다": 상대 (좌석 1) 도주도 시계로 세어
#: `FOE_FLEE_TIME_S` (대회 30 초) 를 채우면 그 순간 학습자 승 (KILL, 상대 실격) 으로 끝낸다 (`AIRCOMBAT_FOE_FLEE_WIN=1`).  대회는 한 대진에서
#: 첫 도주를 봐주고 둘째부터 그 순간 패 -- 학습은 학습자 도주처럼 매번 센다.  0 이면 옛 동작 (상대 도주는 판을 안 끝냄)
FOE_FLEE_WIN = os.environ.get("AIRCOMBAT_FOE_FLEE_WIN", "0") == "1"
FOE_FLEE_TIME_S = float(os.environ.get("AIRCOMBAT_FOE_FLEE_TIME_S", "30"))


# =============================================================================
# 작은 도우미
# =============================================================================

def wrap_pi(a: torch.Tensor) -> torch.Tensor:
    """(-pi, pi].  원본 `wvr/envs/base.py:71` 과 같은 식."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def _snap(want: torch.Tensor, step: float) -> torch.Tensor:
    """(-step, 0, +step) 중 가까운 것.  `baselines._snap` 그대로.

    경계는 원본과 같이 **열려** 있다 -- 정확히 0.5*step 이면 0 이다.
    """
    z = torch.zeros((), dtype=want.dtype, device=want.device)
    return torch.where(want > 0.5 * step, z + step,
                       torch.where(want < -0.5 * step, z - step, z))


#: `decode_action` 의 격자 두 개, 디바이스마다 한 벌.
_DELTA_GRIDS: dict = {}


def _delta_grids(device) -> tuple[torch.Tensor, torch.Tensor]:
    """`DELTA_HEADING_DEG` · `DELTA_SPEED_KT` 를 디바이스에 **한 번만** 올린다.

    🔴 값이 아니라 **동기화**를 고치는 것이다 (2026-09-23).  전에는 부를 때마다
    `torch.tensor(<파이썬 튜플>, device=cuda)` 로 새로 만들었는데, 그 호스트->
    디바이스 복사가 pageable 메모리라 **호스트 동기화**다.  `league.foe_deltas`
    가 롤아웃 스텝마다 `decode_action` 을 부르므로 이터당 192 회였다
    (`torch.cuda.set_sync_debug_mode` 로 셌다).  상수라 캐시해도 값이 같다.

    캐시가 채워지는 것은 그래프 캡처 **전** 예열에서다 (`GpuVec._capture` 가
    세 번 돌린다) -- 캡처 안에서 처음 만들면 그래프 풀의 메모리를 잡는다.
    """
    g = _DELTA_GRIDS.get(device)
    if g is None:
        g = (torch.tensor(DELTA_HEADING_DEG, dtype=torch.float32,
                          device=device),
             torch.tensor(DELTA_SPEED_KT, dtype=torch.float32, device=device))
        # 생성 커널 뜨기 (`gpu/kgen`, 가짜 텐서를 감싼 함수형 텐서 -- 형은 그냥 `torch.Tensor`) 안에서 처음 불리면
        # 담지 않는다 -- 담아 두면 뒤의 실제 호출이 가짜 격자를 읽어 깨진다
        _kg = sys.modules.get("gpu.kgen") or sys.modules.get("kgen")
        if not (_kg is not None and _kg.TRACING[0]):
            _DELTA_GRIDS[device] = g
    return g


def decode_action(idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Discrete(9) -> (기수 델타 [deg], 속도 델타 [kt]).

    `wvr/envs/base.py:489` 의 `decode` 와 **같은 인덱스 순서**다.  거기서는
    `_slot=[0,1]`, `_grid=[HEADING, SPEED]` 를 뒤집어 돌리므로 속도부터
    `divmod(a,3)` 를 먹는다: 즉 **기수가 상위 자리, 속도가 하위 자리**다.

        a = i_heading * 3 + i_speed

    `combat_verify.py` 가 9 개 전부를 원본 `decode` 와 대조한다.
    """
    h, v = _delta_grids(idx.device)
    i_h = torch.div(idx, N_SPEED, rounding_mode="floor")
    i_v = idx % N_SPEED
    return h[i_h], v[i_v]


def _interp1(xs: torch.Tensor, ys: torch.Tensor, x: torch.Tensor,
             lo: float, hi: float) -> torch.Tensor:
    """xs 를 따라 선형보간.  밖은 가장자리 값으로 고정 (`envelope._interp`).

    `lo`/`hi` 를 **파이썬 실수로 받는다.**  `float(xs[0])` 로 꺼내면 그것이
    GPU->CPU 동기화라 스텝마다 파이프라인이 멈추고, CUDA 그래프 캡처는 아예
    깨진다 (`cudaErrorStreamCaptureInvalidated`).
    """
    x = x.clamp(lo, hi)
    i = torch.bucketize(x, xs).clamp(1, xs.numel() - 1)
    x0 = xs[i - 1]
    t = (x - x0) / (xs[i] - x0)
    return ys[..., i - 1] + (ys[..., i] - ys[..., i - 1]) * t


# =============================================================================
# 교전 기하 -- `wvr/engagement.py:look` 의 배치판
# =============================================================================

def look_batch(S: torch.Tensor, cone_deg: float = WEZ_CONE_DEG,
               damage_rate: float = DAMAGE_RATE) -> dict[str, torch.Tensor]:
    """두 좌석의 교전 기하를 한 번에.  모든 값이 `(B, 2)`.

    `[:, 0]` 은 0 번 기체가 1 번을 보는 것, `[:, 1]` 은 그 반대다 -- 원본
    `Combat.observe()` 가 `look(red, blue)` 와 `look(blue, red)` 둘을 만드는 것과
    같다.  여기서는 `S.flip(1)` 로 상대 시점을 얻어 한 번에 계산한다.

    반환 키는 원본 `Engagement` 필드 이름을 그대로 쓰고, `lead_signed` 만 더 있다
    (원본에서는 `observe()` 가 계산한다, `base.py:179`).
    """
    me = S
    foe = S.flip(1)

    dx = foe[..., IX] - me[..., IX]
    dy = foe[..., IY] - me[..., IY]
    dz = foe[..., IH] - me[..., IH]
    r = torch.sqrt(dx * dx + dy * dy + dz * dz)
    # 원본은 r < 1e-6 이면 전부 0 인 Engagement 를 돌려준다.  나눗셈만 막고
    # 마지막에 마스크로 덮는다.
    degenerate = r < 1e-6
    r_safe = r.clamp_min(1e-6)

    # 총구선은 기수다 (속도 벡터가 아니다) -- engagement.py:131
    psi, theta = me[..., IPSI], me[..., ITHETA]
    nx, ny, nz = torch.sin(psi), torch.cos(psi), torch.sin(theta)
    n_norm = torch.sqrt(nx * nx + ny * ny + nz * nz).clamp_min(1e-6)

    fpsi, ftheta = foe[..., IPSI], foe[..., ITHETA]
    fx, fy, fz = torch.sin(fpsi), torch.cos(fpsi), torch.sin(ftheta)
    f_norm = torch.sqrt(fx * fx + fy * fy + fz * fz).clamp_min(1e-6)

    cos_ata = ((dx * nx + dy * ny + dz * nz) / (r_safe * n_norm)).clamp(-1.0, 1.0)
    ata = torch.acos(cos_ata)
    cos_aa = ((dx * fx + dy * fy + dz * fz) / (r_safe * f_norm)).clamp(-1.0, 1.0)
    aa = torch.acos(cos_aa)

    ata_signed = wrap_pi(torch.atan2(dx, dy) - psi)

    dvx = foe[..., IVX] - me[..., IVX]
    dvy = foe[..., IVY] - me[..., IVY]
    dvz = foe[..., IVZ] - me[..., IVZ]
    r_dot = (dx * dvx + dy * dvy + dz * dvz) / r_safe

    # 리드: 탄이 닿을 때 상대가 있을 자리.  직선 외삽.
    tof = r_safe / MUZZLE_MS
    ax = dx + dvx * tof
    ay = dy + dvy * tof
    az = dz + dvz * tof
    a_norm = torch.sqrt(ax * ax + ay * ay + az * az).clamp_min(1e-6)
    cos_lead = ((ax * nx + ay * ny + az * nz) / (a_norm * n_norm)).clamp(-1.0, 1.0)
    ata_lead = torch.acos(cos_lead)
    # 원본 `_angle_to` 는 조준 벡터 길이가 1e-6 미만이면 0 을 돌려준다
    ata_lead = torch.where(a_norm <= 1e-6, torch.zeros_like(ata_lead), ata_lead)

    lead_deg = ata_lead * (180.0 / math.pi)
    in_wez = (lead_deg <= cone_deg) & (r >= WEZ_R_MIN) & (r <= WEZ_R_MAX)

    f_aspect = ASPECT_FLOOR + (1.0 - ASPECT_FLOOR) * cos_aa.clamp_min(0.0)
    dmg = (damage_rate
           * (1.0 - lead_deg / cone_deg)
           * (1.0 - (r - WEZ_R_MIN) / (WEZ_R_MAX - WEZ_R_MIN))
           * f_aspect)
    dmg = torch.where(in_wez, dmg, torch.zeros_like(dmg))
    dmg_aa = damage_rate * (1.0 - lead_deg / cone_deg) * f_aspect
    dmg_aa = torch.where(in_wez, dmg_aa, torch.zeros_like(dmg_aa))

    lead_signed = wrap_pi(torch.atan2(ax, ay) - psi)

    # 거리 0 (원본은 여기서 전부 0 인 Engagement 를 돌려준다).  **조건 없이**
    # 덮는다 -- `if degenerate.any():` 로 거르면 그 한 줄이 GPU->CPU 동기화라
    # 스텝마다 파이프라인이 멈추고 CUDA 그래프 캡처도 깨진다.
    zero = torch.zeros_like(r)
    ata = torch.where(degenerate, zero, ata)
    aa = torch.where(degenerate, zero, aa)
    ata_signed = torch.where(degenerate, zero, ata_signed)
    ata_lead = torch.where(degenerate, zero, ata_lead)
    r_dot = torch.where(degenerate, zero, r_dot)
    dmg = torch.where(degenerate, zero, dmg)
    dmg_aa = torch.where(degenerate, zero, dmg_aa)
    ax = torch.where(degenerate, zero, ax)
    ay = torch.where(degenerate, zero, ay)
    in_wez = in_wez & ~degenerate
    # `lead_signed` 만 0 이 아니다.  원본에서 이것은 `look` 의 반환값이 아니라
    # `observe()` 가 조준점에서 다시 만드는 값이고(base.py:179), 퇴화하면
    # 조준점이 (0,0) 이라 `atan2(0,0) - psi = -psi` 가 된다.  0 으로 덮으면
    # 바로 거기서 `ace` 가 원본과 다른 기수 명령을 낸다 -- 실제로 그랬다.
    lead_signed = torch.where(degenerate, wrap_pi(-psi), lead_signed)

    return dict(ata=ata, ata_signed=ata_signed, ata_lead=ata_lead,
                lead_signed=lead_signed, aa=aa, r=r, r_dot=r_dot,
                in_wez=in_wez, damage_rate=dmg, damage_aa=dmg_aa, aim_dx=ax, aim_dy=ay)


# =============================================================================
# ace 봇 -- `wvr/baselines.py:153` 의 배치판
# =============================================================================

TURN_DEG = DELTA_HEADING_DEG[-1]        # 30
DV_KT = DELTA_SPEED_KT[-1]              # 20
DALT_FT = DELTA_ALT_FT[-1]              # 1000
#: ace 고도 고정 (12-01 사용자 "에이스가 자꾸 실격패해서 학습이 안 된다 -- 학습자처럼 고도 2 만 ft 로우 레벨 컨트롤러를 똑같이"):
#: 켜면 ace 의 고도 델타를 0 으로 -- 학습자와 같이 고도 목표가 출발 고도 (20,000 ft) 그대로다.  원본 `Ace.act` 는 상대 고도 차 x 2 를
#: 1,000 ft 단위로 따라가 고도 띠 (20,000 +- 1,000 ft) 를 넘어 실격된다.  끄면 원본과 같다 (`combat_verify` 대조용).
ACE_ALT_HOLD = os.environ.get("AIRCOMBAT_ACE_ALT_HOLD", "0") == "1"
ACE_CLOSE_M = 900.0


#: 꼬리 출발 판의 비율 (`AIRCOMBAT_TAIL_START_P`, 기본 0 = 교수님 출발만).  `_spawn` 머리말 참고.
TAIL_START_P = float(__import__("os").environ.get("AIRCOMBAT_TAIL_START_P", "0"))
#: 꼬리 출발 중 학습자 (좌석 0) 가 쫓기는 몫 · 뒤 기체 거리 범위 [m] (`AIRCOMBAT_TAIL_CHASED_P`, `AIRCOMBAT_TAIL_DIST_M="lo,hi"`)
TAIL_CHASED_P = float(__import__("os").environ.get("AIRCOMBAT_TAIL_CHASED_P", "0.5"))
TAIL_DIST_M = tuple(float(x) for x in __import__("os").environ.get("AIRCOMBAT_TAIL_DIST_M", "1500,3000").split(","))
#: 꼬리 출발에서 앞 기체 기수가 뒤 기체 시선에서 벗어나는 각 +- [도] (`AIRCOMBAT_TAIL_OFF_DEG`, 기본 20 = 정6시 근처).
#: 크게 (예: 100) 주면 뒤 기체가 앞 기체의 6 시부터 옆구리까지 겨누고 시작 -- 근거리 방어 · 측면 위협 출발 (12-01 극좌표 바둑판: 1 km 안 방어 · 측면 위협이 속도와 무관하게 반복해도 진다)
TAIL_OFF_DEG = float(__import__("os").environ.get("AIRCOMBAT_TAIL_OFF_DEG", "20"))
#: 출발 속도 무작위 판의 비율 (`AIRCOMBAT_SPAWN_SPEED_P`, 기본 0) -- 그 판은 두 기체 속도를 따로 U(`AIRCOMBAT_SPAWN_SPEED_KT` "lo,hi") 로
#: (12-01 사용자 "어디서 양력을 잃어도 빠져나오고, 빠르면 어디서나 이용하게" -- 속도 띠 극좌표 바둑판).  꼬리 출발 판에도 덮어쓴다
SPAWN_SPEED_P = float(__import__("os").environ.get("AIRCOMBAT_SPAWN_SPEED_P", "0"))
#: 꼬리 출발 판의 출발 속도 무작위 비율 (`AIRCOMBAT_SPAWN_SPEED_P_TAIL`, 없으면 `SPAWN_SPEED_P`) -- 12-01 Neon High 속도 분석: 근거리 + 속도 차 출발이
#: 따로 뽑으면 3 % 뿐 (빠르면 1 km 안 과선회, 400 kt 아래 깊은 저속이 진다) -> 근거리 판에 몰아 준다
SPAWN_SPEED_P_TAIL = float(__import__("os").environ.get("AIRCOMBAT_SPAWN_SPEED_P_TAIL", str(SPAWN_SPEED_P)))
#: 꼬리 출발 중 뒤 기체 기수도 무작위인 몫 (`AIRCOMBAT_TAIL_FREE_P`, 기본 0) -- 근거리 중립 · 정면 출발 (둘 다 안 겨눔 · 마주 봄)
TAIL_FREE_P = float(__import__("os").environ.get("AIRCOMBAT_TAIL_FREE_P", "0"))
SPAWN_SPEED_KT = tuple(float(x) for x in __import__("os").environ.get("AIRCOMBAT_SPAWN_SPEED_KT", "364,649").split(","))
#: 대회 5 판 출발 (12-01 밤 교수님 `config.yaml` scenarios) 중 나란히 (= 위 arena) 가 아닌 둘 -- 추격 · 정면 -- 을 섞는 비율
#: (`AIRCOMBAT_MATCH5_P`, 기본 0).  그 판 중 `AIRCOMBAT_MATCH5_HEADON_P` (기본 1/3) 는 정면 (+-5 km 동서로 정확히 마주 봄, 450 kt,
#: 흔들림 없음), 나머지는 추격 (2 km 앞뒤 동향, 기수 따로 +-10 도, 두 속도 450 kt x 한 배수 U(0.9, 1.1)) -- 학습자가 쫓는 판 · 쫓기는 판 반반.
#: 정면은 학습자 자리 (서 · 동) 반반.  다른 배치 (꼬리 · 속도 무작위) 를 덮는다
MATCH5_P = float(__import__("os").environ.get("AIRCOMBAT_MATCH5_P", "0"))
MATCH5_HEADON_P = float(__import__("os").environ.get("AIRCOMBAT_MATCH5_HEADON_P", str(1.0 / 3.0)))
#: 대회 추격 · 정면 판의 학습자 자리 몫 (`AIRCOMBAT_MATCH5_SIDE_P`, 기본 0.5) -- 추격은 학습자가 **쫓기는** 몫 (0 = 늘 쫓음 ·
#: 1 = 늘 쫓김), 정면은 학습자가 동쪽인 몫.  12-03 출발별 파인튜닝 (추격 한 역할만 학습)
MATCH5_SIDE_P = float(__import__("os").environ.get("AIRCOMBAT_MATCH5_SIDE_P", "0.5"))
#: 출발 위치 흔들기 (교수님 config `randomize.position_m` 과 같은 뜻) -- 꼬리 · 무작위가 아닌 판 (나란히 · 추격 · 정면) 의
#: 두 기체 x · y 를 따로 +-이만큼 [m] (`AIRCOMBAT_START_POS_M`, 기본 0).  대회는 0 이지만 학습은 어느 자리에서나 이기게 흔든다
START_POS_M = float(__import__("os").environ.get("AIRCOMBAT_START_POS_M", "0"))
#: 흔든 추격 출발의 가장 가까운 거리 [m] -- 사거리 (WEZ_R_MAX 1.5 km) 밖.  공식 추격은 2 km
CHASE_MIN_M = WEZ_R_MAX + 100.0
#: 아무 데서나 출발 (12-02 사용자 "어느 위치에서나 강건하게 이겨야 한다") 의 비율 (`AIRCOMBAT_RAND_START_P`, 기본 0) -- 다른 배치를 다 덮는다.
#: 학습자는 경기장 중심에서 `AIRCOMBAT_RAND_CENTER_M` (기본 20 km) 안 아무 데나 (면적 균등), 상대는 학습자에게서
#: `AIRCOMBAT_RAND_DIST_M` "lo,hi" (기본 500,10000 m, 로그 균등 -- 가까운 판을 넉넉히) 아무 방위, 두 기수 따로 아무 방향,
#: 두 속도 따로 U(`AIRCOMBAT_SPAWN_SPEED_KT`)
RAND_START_P = float(__import__("os").environ.get("AIRCOMBAT_RAND_START_P", "0"))
#: 대회 공식 출발 그대로 (12-02 사용자 "제출인데 어떻게든 끌어올려야") -- 대회 한 대진의 흔들림은 모든 대진이 같다 (교수님 `match.py`
#: 기본 `--seed0 1000000`, 배치 j 의 씨앗 1,000,000 + j 로 `arena.initial`).  나란히 판 · 대회 추격 판 중 이 몫
#: (`AIRCOMBAT_MATCH5_EXACT_P`, 기본 0) 은 흔들림 · 위치 흔들기 없이 그 값 그대로 (정면은 원래 흔들림 없음).  학습자 자리 (서 · 동 / 쫓기 · 쫓기기) 는 그대로 반반
MATCH5_EXACT_P = float(__import__("os").environ.get("AIRCOMBAT_MATCH5_EXACT_P", "0"))
#: 대회 한 대진 그대로 고정 (12-02 스위스 토너먼트, `AIRCOMBAT_MATCH5_SCHED=1`) -- 출발 행 r 이 r % 3 = 0 나란히 · 1 추격 · 2 정면,
#: 모두 공식 출발값 그대로, 좌석 0 이 공식 red 자리 (나란히 서쪽 북향 · 추격 뒤 기체 · 정면 서쪽).  `MATCH5_P` · `MATCH5_EXACT_P` > 0 이
#: 필요하고 (그 갈래를 탄다) 꼬리 · 속도 무작위 · 위치 흔들기 · 아무 데서나는 0 이어야 한다.  검증 짝 출발 (`val_kernel._reset`) 은
#: 행 하나를 좌석 그대로 · 맞바꿔 두 판으로 쓰므로 6 판 = 나란히 · 나란히 바꿈 · 추격 · 추격 바꿈 · 정면 · (정면 바꿈)
MATCH5_SCHED = __import__("os").environ.get("AIRCOMBAT_MATCH5_SCHED", "0") == "1"
#: 공식 출발값 (`templates/project_wvr` config.yaml scenarios, 씨앗 1,000,000 · 1,000,001) -- 기수 [도] 서쪽 기체 · 동쪽 기체, 속도 [kt]
OFFICIAL_ABEAM = (3.7528277776835033, 189.8528764238464, 441.9609925176274)
OFFICIAL_CHASE = (84.42399027776544, 93.01107799600038, 435.6243683262333)
RAND_CENTER_M = float(__import__("os").environ.get("AIRCOMBAT_RAND_CENTER_M", "20000"))
RAND_DIST_M = tuple(float(x) for x in __import__("os").environ.get("AIRCOMBAT_RAND_DIST_M", "500,10000").split(","))


def rules_summary(eng=None) -> str:
    """학습 · 검증 시작 줄에 찍는 대회 규칙 설정 (12-02 사용자 "세팅부터 확실히") -- 피해 · 출발 몫 · 도주 · 시간 · 고도 띠."""
    aa = getattr(eng, "aim_aspect", AIM_ASPECT_DEFAULT) if eng is not None else AIM_ASPECT_DEFAULT
    dmg = "조준 x 후방 (대회)" if aa else f"고정 {getattr(eng, 'flat_damage', FLAT_DAMAGE)} /s (옛 학습)"
    # 덮는 순서: 꼬리 -> 대회 추격 · 정면 -> 아무 데서나 (나중 것이 앞을 덮는다)
    p_rand = RAND_START_P
    p_m5 = (1.0 - p_rand) * MATCH5_P
    p_tail = (1.0 - p_rand) * (1.0 - MATCH5_P) * TAIL_START_P
    p_abeam = (1.0 - p_rand) * (1.0 - MATCH5_P) * (1.0 - TAIL_START_P)
    sp = getattr(eng, "spawn", "?")
    side = "" if MATCH5_SIDE_P == 0.5 else f" (추격 중 학습자 쫓김 {MATCH5_SIDE_P:.0%} · 정면 동쪽 {MATCH5_SIDE_P:.0%})"
    return (f"규칙: 피해 {dmg} · 출발 ({sp}) 나란히 {p_abeam:.1%} · 추격 {p_m5 * (1 - MATCH5_HEADON_P):.1%} · 정면 {p_m5 * MATCH5_HEADON_P:.1%}{side}"
            f" · 꼬리 {p_tail:.1%} · 아무 데서나 {p_rand:.1%} (위치 +-{START_POS_M:g} m, 속도 무작위 {SPAWN_SPEED_P:g}/{SPAWN_SPEED_P_TAIL:g},"
            f" 대회 공식 출발 그대로 {MATCH5_EXACT_P:g} -> 나란히 {p_abeam * MATCH5_EXACT_P:.1%} · 추격 {p_m5 * (1 - MATCH5_HEADON_P) * MATCH5_EXACT_P:.1%}"
            f" · 정면 {p_m5 * MATCH5_HEADON_P * MATCH5_EXACT_P:.1%})"
            f" · 학습자 도주 {f'{FLEE_TIME_S:g} 초에 패' if FLEE_LOSS else '끔'}"
            f" · 상대 도주 {f'{FOE_FLEE_TIME_S:g} 초에 학습자 승 (상대 실격)' if FLEE_LOSS and FOE_FLEE_WIN else '판 안 끝냄'} · 시간 {getattr(eng, 't_max', T_MAX_S):g} 초 체력 판정 {'켬' if TIMEOUT_BY_HEALTH else '끔'}"
            f" · 고도 띠 +-{ALT_BAND_FT:g} ft")


def ace_deltas(S: torch.Tensor,
               eng: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    """ace 봇의 세 델타.  `(B, 2, 3)` = (기수 deg, 속도 kt, 고도 ft).

    원본 `Ace.act` 를 한 줄씩 옮긴 것이다:

        turn = _snap(degrees(lead_signed) * 4.0, 30)
        dv   = +20            (r > 900)
             =   0            (range_rate > -20 and r > 400)
             = -20            (그 밖)
        dalt = _snap(alt_diff_ft * 2.0, 1000)

    **고도 채널이 열려 있다.**  원본에서 봇의 3-튜플은 `TaskEnv.decode` 를 거치지
    않고 `Combat.step` 으로 바로 들어가므로(`base.py:471`), 학습자가 못 쓰는
    고도 명령을 봇은 쓴다.  같은 결정을 내려면 이쪽도 그래야 한다.
    """
    if eng is None:
        eng = look_batch(S)
    turn = _snap(eng["lead_signed"] * (180.0 / math.pi) * 4.0, TURN_DEG)

    r, rdot = eng["r"], eng["r_dot"]
    dv = torch.where(
        r > ACE_CLOSE_M,
        torch.full_like(r, DV_KT),
        torch.where((rdot > -20.0) & (r > 400.0),
                    torch.zeros_like(r),
                    torch.full_like(r, -DV_KT)))

    h_ft = S[..., IH] / FT
    alt_diff = h_ft.flip(1) - h_ft          # 상대 고도 - 내 고도 [ft]
    dalt = torch.zeros_like(alt_diff) if ACE_ALT_HOLD else _snap(alt_diff * 2.0, DALT_FT)
    return torch.stack((turn, dv, dalt), dim=-1)


# =============================================================================
# 동역학 -- 인터페이스와 임시 구현
# =============================================================================

class Dynamics(Protocol):
    """엔진이 동역학에 요구하는 전부.  여기만 갈아 끼우면 된다.

    엔진은 `S` 와 체력·추적·시계만 들고 있다.  명령 목표(psi_cmd 등)처럼 기체
    내부에만 있는 상태는 **동역학이 직접 들고** 있어야 한다 -- 적합된 모델이
    무엇을 들고 있어야 할지는 엔진이 알 수 없기 때문이다 (뱅크 적분기, 받음각
    래그, 추력 상태 등 무엇이든 될 수 있다).

    호출 규약:
        reset(S, mask)  mask 가 True 인 판의 내부 상태를 S 에 맞춰 초기화.
                        mask=None 이면 전부.
        step(S, dpsi_deg, dv_kt, dalt_ft) -> S_next
                        입력 모두 (B,2) / (B,2,9).  0.05 초 한 스텝.
                        **델타 0 은 "목표를 얼어붙인다"** (core/aircraft.py 머리말):
                        목표를 현재 상태로 다시 유도하면 오차가 0 이 되어
                        아무것도 기체를 붙잡지 않는다 -- 측정된 함정이다.
    """

    def reset(self, S: torch.Tensor, mask: torch.Tensor | None = None) -> None: ...

    def step(self, S: torch.Tensor, dpsi_deg: torch.Tensor,
             dv_kt: torch.Tensor, dalt_ft: torch.Tensor) -> torch.Tensor: ...


class TurnRateDynamics:
    """**임시 구현.**  측정된 선회 성능으로 기수를 직접 돌린다.

    쓰는 것은 `core/envelope.py` 의 `N_MAX_TABLE` 과 `level_turn_rate_deg_s` 식
    뿐이다: `omega = g sqrt(n^2-1) / V`, `n = n_max(V,h) - N_RESERVE`.  이 식은
    포락선 문서에 적힌 실측 선회율을 그대로 재현한다 (20,000 ft 에서 300 kt
    8.4 deg/s, 500 kt 12.8, 650 kt 10.3).

    **없는 것**: 뱅크를 세우는 과도구간(실측 약 5 초), 선회 중 고도 손실의
    정확한 크기, 받음각 래그, 추력 비선형.  가속도·시정수는 전부 아래
    `_P` 의 눈대중 값이고 `dynamics_params.json` 이 덮어쓸 자리다.

    그래서 이 모델로 학습한 정책은 **JSBSim 에서 그대로 통하지 않는다.**  지금
    이것이 있는 이유는 교전 규칙과 속도를 검증할 수 있게 하기 위해서다.
    """

    #: 적합 대상 파라미터.  이름이 `dynamics_params.json` 의 키다.
    _P = dict(
        accel_max_ms2=3.0,      # 최대 가속 [m/s^2] (AB, 20k ft)
        decel_max_ms2=6.0,      # 최대 감속 [m/s^2] (아이들 + 항력)
        tau_speed_s=4.0,        # 속도 1차 지연 [s]
        turn_drag_ms2=2.5,      # 최대 선회 중 추가로 깎이는 가속도 [m/s^2]
        hdot_max_ms=60.0,       # 최대 상승/하강률 [m/s]
        tau_alt_s=6.0,          # 고도 1차 지연 [s]
        turn_rate_scale=1.0,    # 선회율 배율 (과도구간 대신 쓰는 손잡이)
        alpha_ref_rad=0.06,     # 200 m/s, 1 g 에서의 받음각
    )

    def __init__(self, n: int, device="cuda", dtype=torch.float32,
                 params: dict | None = None) -> None:
        self.n = n
        self.device = torch.device(device)
        self.dtype = dtype
        self.p = dict(self._P)
        if params:
            self.p.update({k: float(v) for k, v in params.items() if k in self._P})
        z = torch.zeros((n, 2), device=self.device, dtype=dtype)
        self.psi_cmd = z.clone()
        self.v_cmd = z.clone()          # [m/s]
        self.alt_cmd = z.clone()        # [m]
        self._spd = torch.tensor(_SPD_PTS, device=self.device, dtype=dtype)
        self._alt = torch.tensor(_ALT_PTS, device=self.device, dtype=dtype)
        self._tbl = torch.tensor(_N_MAX_ROWS, device=self.device, dtype=dtype)

    # --- 포락선 -------------------------------------------------------------

    def n_max(self, v_kt: torch.Tensor, h_ft: torch.Tensor) -> torch.Tensor:
        """`envelope.n_max` 의 배치판 (속도·고도 이중 선형)."""
        flat_v = v_kt.reshape(-1)
        flat_h = h_ft.reshape(-1)
        # 먼저 6 개 고도 행 각각을 속도로 보간 -> (6, N)
        rows = _interp1(self._spd, self._tbl, flat_v, _SPD_PTS[0], _SPD_PTS[-1])
        h = flat_h.clamp(_ALT_PTS[0], _ALT_PTS[-1])
        j = torch.bucketize(h, self._alt).clamp(1, self._alt.numel() - 1)
        k = torch.arange(flat_v.numel(), device=self.device)
        h0 = self._alt[j - 1]
        t = (h - h0) / (self._alt[j] - h0)
        lo, hi = rows[j - 1, k], rows[j, k]
        return (lo + (hi - lo) * t).clamp_max(N_STRUCT).reshape(v_kt.shape)

    def turn_rate(self, v_ms: torch.Tensor, h_m: torch.Tensor) -> torch.Tensor:
        """지금 낼 수 있는 선회율 [rad/s].  `envelope.level_turn_rate_deg_s`."""
        n = (self.n_max(v_ms / KT_TO_MS, h_m / FT) - N_RESERVE).clamp_min(1.05)
        w = G * torch.sqrt((n * n - 1.0).clamp_min(0.0)) / v_ms.clamp_min(1.0)
        return w * self.p["turn_rate_scale"]

    # --- Dynamics 프로토콜 ---------------------------------------------------

    def reset(self, S: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        psi = S[..., IPSI]
        v = torch.sqrt(S[..., IVX] ** 2 + S[..., IVY] ** 2 + S[..., IVZ] ** 2)
        h = S[..., IH]
        if mask is None:
            self.psi_cmd.copy_(psi)
            self.v_cmd.copy_(v)
            self.alt_cmd.copy_(h)
        else:
            # 제자리 쓰기.  CUDA 그래프가 같은 주소를 다시 읽어야 한다.
            m = mask.unsqueeze(-1)
            self.psi_cmd.copy_(torch.where(m, psi, self.psi_cmd))
            self.v_cmd.copy_(torch.where(m, v, self.v_cmd))
            self.alt_cmd.copy_(torch.where(m, h, self.alt_cmd))

    def step(self, S: torch.Tensor, dpsi_deg: torch.Tensor,
             dv_kt: torch.Tensor, dalt_ft: torch.Tensor) -> torch.Tensor:
        p = self.p
        psi = S[..., IPSI]
        h = S[..., IH]
        vx, vy, vz = S[..., IVX], S[..., IVY], S[..., IVZ]
        v = torch.sqrt(vx * vx + vy * vy + vz * vz).clamp_min(1.0)

        # 델타 0 = 목표 동결 (core/aircraft.py:66-72 와 같은 의미).
        # 전부 제자리 쓰기 -- 버퍼 주소가 고정이라야 CUDA 그래프를 뜰 수 있다.
        self.psi_cmd.copy_(torch.where(
            dpsi_deg != 0.0, wrap_pi(psi + dpsi_deg * (math.pi / 180.0)),
            self.psi_cmd))
        self.v_cmd.copy_(torch.where(
            dv_kt != 0.0,
            (v / KT_TO_MS + dv_kt).clamp(V_MIN_KT, V_MAX_KT) * KT_TO_MS, self.v_cmd))
        self.alt_cmd.copy_(torch.where(
            dalt_ft != 0.0,
            (h / FT + dalt_ft).clamp(ALT_MIN_FT, ALT_MAX_FT) * FT, self.alt_cmd))

        # --- 기수: 낼 수 있는 선회율로 목표를 향해 --------------------------
        w_max = self.turn_rate(v, h)
        err = wrap_pi(self.psi_cmd - psi)
        step_max = w_max * DT
        d_psi = err.clamp(-step_max, step_max)
        psi_new = wrap_pi(psi + d_psi)
        turn_frac = (d_psi.abs() / step_max.clamp_min(1e-9)).clamp(0.0, 1.0)

        # --- 속도: 1차 지연 + 선회 항력 --------------------------------------
        a = ((self.v_cmd - v) / p["tau_speed_s"]).clamp(-p["decel_max_ms2"],
                                                        p["accel_max_ms2"])
        a = a - p["turn_drag_ms2"] * turn_frac
        v_new = (v + a * DT).clamp(V_MIN_KT * KT_TO_MS, V_MAX_KT * KT_TO_MS)

        # --- 고도 -------------------------------------------------------------
        hdot = ((self.alt_cmd - h) / p["tau_alt_s"]).clamp(-p["hdot_max_ms"],
                                                           p["hdot_max_ms"])
        h_new = h + hdot * DT

        # --- 자세: 선회율에서 뱅크, 상승률에서 피치 ---------------------------
        gamma = torch.asin((hdot / v_new).clamp(-1.0, 1.0))
        omega = d_psi / DT
        phi = torch.atan2(omega * v_new, torch.full_like(omega, G))
        n_load = 1.0 / torch.cos(phi).clamp_min(0.1)
        alpha = (p["alpha_ref_rad"] * n_load * (200.0 / v_new) ** 2).clamp(0.0, 0.35)
        theta = gamma + alpha

        vh = v_new * torch.cos(gamma)
        vx_new = torch.sin(psi_new) * vh
        vy_new = torch.cos(psi_new) * vh
        out = torch.empty_like(S)
        # 사다리꼴 적분.  전진 오일러는 선회 중 반경을 눈에 띄게 키운다.
        out[..., IX] = S[..., IX] + 0.5 * (vx + vx_new) * DT
        out[..., IY] = S[..., IY] + 0.5 * (vy + vy_new) * DT
        out[..., IH] = h_new
        out[..., IPHI] = phi
        out[..., ITHETA] = theta
        out[..., IPSI] = psi_new
        # 임시 모델에는 옆미끄럼이 없다 -- 지상 항적이 곧 기수다
        out[..., IVX] = vx_new
        out[..., IVY] = vy_new
        out[..., IVZ] = hdot
        return out


#: 기본 동역학.  `"full"` 은 진짜 6-DOF (`combat_plant.FullDynamics`),
#: `"turn_rate"` 는 아래 임시 모델이다.  임시 쪽은 지우지 않는다 -- 교전 규칙만
#: 건드리는 실험이나 CPU 에서 빨리 돌려 보는 데 쓴다 (6-DOF 의 1/30 비용).
DEFAULT_DYNAMICS = "full"


def load_dynamics(n: int, device="cuda", dtype=torch.float32,
                  model: str | None = None, path: str | None = None):
    """동역학 하나 만든다.

        model="full"       aero + propulsion + flcs + autopilot + rbdyn (기본)
        model="turn_rate"  임시.  측정된 선회율로 기수를 직접 돌린다

    `dynamics_params.json` 이 있으면 `turn_rate` 의 계수를 덮어쓴다.  파일에
    `{"model": ...}` 가 있으면 그것이 기본값을 이긴다.

    엔진은 `Dynamics` 프로토콜만 보므로, 여기 분기를 하나 더 만드는 것 말고는
    엔진 코드를 건드릴 일이 없다.
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "dynamics_params.json")
    params = None
    file_model = None
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        params = blob.get("params", blob)
        file_model = blob.get("model")
    model = model or file_model or DEFAULT_DYNAMICS
    if model == "turn_rate":
        return TurnRateDynamics(n, device=device, dtype=dtype, params=params)
    if model == "full":
        # 지연 임포트.  `combat_plant` 가 다섯 모듈을 끌어오므로, 임시 동역학만
        # 쓰는 쪽(테스트·CPU 실험)이 그 비용을 안 물게 한다.
        #
        # 이 파일은 `combat`, `student.gpu.combat`, `gpu.combat` 세 이름으로 다
        # 임포트된다 (호출자마다 sys.path 를 다르게 잡는다).  어느 쪽이든 되게
        # 폴더를 경로에 넣고 평평한 이름으로 읽는다.
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        from combat_plant import FullDynamics
        dyn = FullDynamics(n, device=device, dtype=dtype)
        if fused_fdm_enabled(dyn.device):
            import fused_fdm
            fused_fdm.attach(dyn)
            # 판 auto-reset 도 커널로 -- 끝난 기체만 일한다 (`gpu/fused_reset.py`).
            # 끄기 `AIRCOMBAT_FUSED_RESET=0`.
            import fused_reset
            if fused_reset.ENABLED and fused_reset.supported(dyn):
                fused_reset.attach(dyn)
        return dyn
    raise ValueError(f"모르는 동역학 모델 {model!r} (full / turn_rate)")


#: 결정 한 스텝(목표 + 물리 6 서브스텝)을 **CUDA 커널 하나**로 도는가 (`gpu/fused_fdm.py`).
#:
#: 기본 켜짐 (cuda 일 때만).  torch 경로와 같은 식을 줄 단위로 옮긴 것이고
#: `fdm_verify --check --fused` (JSBSim 프레임 대조, fp64) 가 torch 경로와 같은 숫자로
#: 통과한다.  torch fp64 대비 결정 한 스텝 상대오차 1e-15.  환경 65,472 에서
#: `dyn.step` 24.2 -> 0.27 ms (짝지은 A/B).  끄려면 `AIRCOMBAT_FUSED_FDM=0`.
FUSED_FDM = os.environ.get("AIRCOMBAT_FUSED_FDM", "1") != "0"


def fused_fdm_enabled(device) -> bool:
    return FUSED_FDM and torch.device(device).type == "cuda"


# =============================================================================
# 배치 엔진
# =============================================================================

class BatchEngine:
    """B 판을 동시에 돌린다.  판마다 도는 파이썬 루프는 없다.

    한 스텝의 순서는 원본 `Combat.step` 과 같다:

        1. 두 기체를 움직인다
        2. t += dt
        3. 움직인 **뒤의** 기하로 교전을 계산한다
        4. in_wez 면 track += dt, track >= lock 이면 체력 -= 0.33*dt
           아니면 track = 0 (체력은 돌아오지 않는다)
        5. 판정

    3 번이 순서상 중요하다: 원본은 `ac.step()` 이후에 `observe()` 를 부르므로
    피해는 **이번 스텝에 도착한 위치**에서 계산된다.
    """

    def __init__(self, n: int, device="cuda", dtype=torch.float32,
                 seed: int = 0, dynamics=None, model: str | None = None,
                 t_max: float = T_MAX_S, cone_deg: float = WEZ_CONE_DEG,
                 track_lock: float = TRACK_LOCK_S,
                 flat_damage: float | None = FLAT_DAMAGE,
                 aim_aspect: bool | None = None,
                 swap_p: float = 0.7, auto_reset: bool = True,
                 reset_mode: str = "auto",
                 separation_m: float = 609.6, heading_jitter_deg: float = 10.0,
                 own_speed_kt: tuple[float, float] = (300.0, 600.0),
                 foe_speed_kt: float = 325.0, alt_ft: float = 20_000.0,
                 spawn: str = "abeam", arena_x_m: float = 5000.0,
                 arena_speed_kt: float = 450.0, arena_speed_frac: float = 0.10) -> None:
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = dtype
        self.t_max = float(t_max)
        self.cone_deg = float(cone_deg)
        self.track_lock = float(track_lock)
        #: 대회 피해 (조준 x 후방) 면 고정 피해는 안 쓴다
        self.aim_aspect = AIM_ASPECT_DEFAULT if aim_aspect is None else bool(aim_aspect)
        self.flat_damage = None if self.aim_aspect else flat_damage
        self.swap_p = float(swap_p)
        self.auto_reset = bool(auto_reset)
        self.separation_m = float(separation_m)
        self.jitter_deg = float(heading_jitter_deg)
        self.own_speed_kt = own_speed_kt
        self.foe_speed_kt = float(foe_speed_kt)
        #: 배치 -- "abeam" (대회) 또는 "arena" (교수님 기말 배틀, `my_env_config.Task._arena`)
        self.spawn = str(spawn)
        self.arena_x_m = float(arena_x_m)
        self.arena_speed_kt = float(arena_speed_kt)
        self.arena_speed_frac = float(arena_speed_frac)
        self.alt_ft = float(alt_ft)

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.dyn = dynamics if dynamics is not None else load_dynamics(
            self.n, device=self.device, dtype=dtype, model=model)

        # 끝난 판을 다시 뽑는 두 가지 방법.  결과는 같고 비용이 다르다.
        #
        #   "index"       끝난 판만 골라 다시 뽑는다.  싸지만 `done.any()` 와
        #                 `nonzero()` 가 GPU->CPU **동기화**를 건다.
        #   "branchless"  매 스텝 B 판을 전부 다시 뽑아 `where` 로 덮는다.
        #                 낭비처럼 보이지만 동기화가 한 번도 없어서 CUDA 에서
        #                 훨씬 빠르다 -- 여기 커널은 전부 작아서 병목이 계산이
        #                 아니라 **커널 실행 대기**이기 때문이다.  실측 배치
        #                 4096 에서 0.9M -> 4.4M steps/s.
        #
        # "auto" 는 cuda 면 branchless, cpu 면 index.
        if reset_mode == "auto":
            reset_mode = ("branchless" if self.device.type == "cuda" else "index")
        if reset_mode not in ("index", "branchless"):
            raise ValueError(f"reset_mode {reset_mode!r}")
        self.reset_mode = reset_mode

        self.S = torch.zeros((self.n, 2, S_DIM), device=self.device, dtype=dtype)
        self.health = torch.ones((self.n, 2), device=self.device, dtype=dtype)
        self.track = torch.zeros((self.n, 2), device=self.device, dtype=dtype)
        self.t = torch.zeros((self.n,), device=self.device, dtype=dtype)
        # 시계는 **정수 스텝**으로 센다.  float32 에 0.05 를 4,000 번 더하면
        # 200.0076 이 되어(0.15 스텝) 시간초과가 한 스텝 일찍 걸릴 수 있다.
        # 원본은 float64 누적이라 정확히 4,000 스텝에서 걸린다.
        self.n_step = torch.zeros((self.n,), device=self.device, dtype=torch.int32)
        self._timeout_steps = int(math.ceil(self.t_max * DECISION_HZ - 1e-9))
        # 동기화를 피하려고 텐서로 센다.  `int(eng.episodes)` 는 그때만 동기화.
        self.episodes = torch.zeros((), device=self.device, dtype=torch.int64)
        #: 학습자 (좌석 0) 도주 시계 · 끊긴 시간 [s] (`FLEE_LOSS`)
        self.flee_run = torch.zeros((self.n,), device=self.device, dtype=dtype)
        self.flee_gap = torch.zeros((self.n,), device=self.device, dtype=dtype)
        #: 상대 (좌석 1) 도주 시계 · 끊긴 시간 [s] (`FOE_FLEE_WIN`)
        self.foe_flee_run = torch.zeros((self.n,), device=self.device, dtype=dtype)
        self.foe_flee_gap = torch.zeros((self.n,), device=self.device, dtype=dtype)
        # 3)~5) (기하 · 무기 장부 · 판정) 를 CUDA 커널 하나로 (`gpu/fused_combat.py`, torch 판과
        # 비트 동일).  cuda 에서 기본 켬, 끄기 `AIRCOMBAT_FUSED_COMBAT=0`.
        self._fused_combat = False
        if self.device.type == "cuda":
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            import fused_combat as _FCB
            self._fused_combat = _FCB.ENABLED and _FCB.supported(self)
        self._graph = None
        self._graph_mode = None
        self._act_buf = None
        self._graph_info = None

    # --- 배치 ---------------------------------------------------------------

    def _u(self, shape, lo: float, hi: float) -> torch.Tensor:
        return torch.rand(shape, generator=self.gen, device=self.device,
                          dtype=self.dtype) * (hi - lo) + lo

    def _spawn_draws(self, k: int) -> list:
        """`_spawn` 이 쓰는 난수 U(0, 1) 를 원본 순서 그대로 (기수 둘, 속도, 교대 [, 꼬리 여섯]).
        생성 커널 (`gpu/kgen`) 은 난수를 못 내므로 난수만 밖에서 뽑아 `_spawn_from` 에 넘긴다 -- 같은 생성기 ·
        같은 순서 · 같은 크기라 값이 같다."""
        g, dev, dt = self.gen, self.device, self.dtype

        def r(d=dt):
            return torch.rand((k,), generator=g, device=dev, dtype=d)
        d = [r(), r(), r(), torch.rand((k,), generator=g, device=dev)]
        if TAIL_START_P > 0.0:
            d += [torch.rand((k,), generator=g, device=dev), torch.rand((k,), generator=g, device=dev),
                  r(), r(), r(), r()]
            if TAIL_FREE_P > 0.0:
                d += [torch.rand((k,), generator=g, device=dev), r()]
        if SPAWN_SPEED_P > 0.0 or SPAWN_SPEED_P_TAIL > 0.0:
            d += [torch.rand((k,), generator=g, device=dev), r(), r()]
        i5 = len(d)
        if MATCH5_P > 0.0:
            d += [torch.rand((k,), generator=g, device=dev), torch.rand((k,), generator=g, device=dev),
                  torch.rand((k,), generator=g, device=dev), r(), r(), r()]
        if START_POS_M > 0.0:
            d += [r(), r(), r(), r()]
        if RAND_START_P > 0.0:
            d += [torch.rand((k,), generator=g, device=dev), r(), r(), r(), r(), r(), r(), r(), r()]
        if MATCH5_EXACT_P > 0.0:
            d += [torch.rand((k,), generator=g, device=dev)]
        if MATCH5_SCHED:
            if not (MATCH5_P > 0.0 and MATCH5_EXACT_P > 0.0) or TAIL_START_P > 0.0 or SPAWN_SPEED_P > 0.0                     or SPAWN_SPEED_P_TAIL > 0.0 or START_POS_M > 0.0 or RAND_START_P > 0.0:
                raise ValueError("AIRCOMBAT_MATCH5_SCHED: MATCH5_P · MATCH5_EXACT_P > 0, 꼬리 · 속도 무작위 · 위치 흔들기 · 아무 데서나 0")
            kind = torch.arange(k, device=dev) % 3                          # 0 나란히 · 1 추격 · 2 정면
            one = lambda t: torch.ones_like(t)                              # noqa: E731
            d[3] = one(d[3])                                                # 교대 없음 -- 좌석 0 이 서쪽 (-5 km)
            d[i5] = torch.where(kind == 0, one(d[i5]), torch.zeros_like(d[i5]))           # 대회 추격 · 정면 갈래
            d[i5 + 1] = torch.where(kind == 2, torch.zeros_like(d[i5 + 1]), one(d[i5 + 1]))   # 정면
            d[i5 + 2] = one(d[i5 + 2])                                      # 좌석 0 = 쫓는 기체 · 정면 서쪽
            d[-1] = torch.zeros_like(d[-1])                                 # 공식 출발값 그대로
        return d

    def _spawn(self, k: int) -> torch.Tensor:
        """ABEAM 배치 k 판.  `my_env_config.Task._abeam` 과 같은 규칙.

        좌우 609.6 m, 기수는 정반대(서쪽 북향 / 동쪽 남향)에 +-10 도 흔들기,
        한쪽 U(300,600) kt / 다른 쪽 325 kt, 둘 다 20,000 ft.  그런 다음
        `SWAP_P = 0.7` 로 두 기체의 조건을 통째로 맞바꾼다 -- ABEAM 은 좌석이
        대칭이 아니라서, 바꾸면 학습자가 불리한 쪽(325 kt 고정)을 받는다.

        난수 소비 **순서**는 원본과 같게 뽑지만(기수 둘, 속도, 교대) 스트림
        자체는 다르다 -- numpy Generator 와 torch Generator 는 같은 수열을
        내지 않는다.  같은 씨앗이 같은 판을 준다는 보장은 이 엔진 안에서만이다.
        """
        return self._spawn_from(k, self._spawn_draws(k))

    def _spawn_from(self, k: int, draws: list) -> torch.Tensor:
        """`_spawn` 의 난수 뒤 부분 (`draws` = `_spawn_draws(k)`).  행마다라 생성 커널로 뜬다 (`_post_engage`)."""
        it = iter(draws)

        def u(lo, hi):                       # `_u` 와 같은 식 (난수만 미리 뽑았다)
            return next(it) * (hi - lo) + lo
        S = torch.zeros((k, 2, S_DIM), device=self.device, dtype=self.dtype)
        j = self.jitter_deg
        psi0 = u(-j, j) * (math.pi / 180.0)
        psi1 = (180.0 + u(-j, j)) * (math.pi / 180.0)
        if self.spawn == "arena":
            # 교수님 기말 배틀: (-5 km, 0) 북향 / (+5 km, 0) 남향, 둘 다 450 kt x 한 배수 U(0.9, 1.1)
            fr = self.arena_speed_frac
            v0 = u(1.0 - fr, 1.0 + fr) * (self.arena_speed_kt * KT_TO_MS)
            v1 = v0.clone()
            half = self.arena_x_m
        else:
            v0 = u(*self.own_speed_kt) * KT_TO_MS
            v1 = torch.full((k,), self.foe_speed_kt * KT_TO_MS,
                            device=self.device, dtype=self.dtype)
            half = 0.5 * self.separation_m
        x0 = torch.full((k,), -half,
                        device=self.device, dtype=self.dtype)
        x1 = -x0
        h = torch.full((k,), self.alt_ft * FT, device=self.device, dtype=self.dtype)

        swap = next(it) < self.swap_p
        px = torch.where(swap, x1, x0)
        qx = torch.where(swap, x0, x1)
        ppsi = torch.where(swap, psi1, psi0)
        qpsi = torch.where(swap, psi0, psi1)
        pv = torch.where(swap, v1, v0)
        qv = torch.where(swap, v0, v1)

        py = torch.zeros_like(px)
        qy = torch.zeros_like(qx)
        if TAIL_START_P > 0.0:
            # 꼬리 잡힌 / 잡은 출발 (2026-11-21, 그림자 다이브 학습용): 일부 판은 한 대가 1.5~3 km 뒤에서
            # 앞 기체를 겨눈 채 시작한다.  절반은 좌석 0 (학습자) 이 쫓기고, 절반은 쫓는다.  교수님 대회 출발은 안 바뀐다.
            tail = next(it) < TAIL_START_P
            chased = next(it) < TAIL_CHASED_P
            hd = u(-math.pi, math.pi)
            d = u(*TAIL_DIST_M)
            off = u(-TAIL_OFF_DEG, TAIL_OFF_DEG) * (math.pi / 180.0)
            vt = u(420.0, 520.0) * KT_TO_MS
            fx, fy = torch.zeros_like(d), torch.zeros_like(d)          # 앞 기체
            bx, by = -torch.sin(hd) * d, -torch.cos(hd) * d             # 뒤 기체 (앞 기체를 향한다)
            fpsi, bpsi = hd + off, hd
            if TAIL_FREE_P > 0.0:
                free = next(it) < TAIL_FREE_P                           # 뒤 기체 기수도 무작위 -- 근거리 중립 · 정면
                bpsi = torch.where(free, hd + u(-math.pi, math.pi), bpsi)
            px = torch.where(tail, torch.where(chased, fx, bx), px)
            py = torch.where(tail, torch.where(chased, fy, by), py)
            qx = torch.where(tail, torch.where(chased, bx, fx), qx)
            qy = torch.where(tail, torch.where(chased, by, fy), qy)
            ppsi = torch.where(tail, torch.where(chased, fpsi, bpsi), ppsi)
            qpsi = torch.where(tail, torch.where(chased, bpsi, fpsi), qpsi)
            pv = torch.where(tail, vt, pv)
            qv = torch.where(tail, vt, qv)
        if SPAWN_SPEED_P > 0.0 or SPAWN_SPEED_P_TAIL > 0.0:
            # 출발 속도 무작위 (12-01) -- 두 기체 따로, 우리 모델이 학습 때 낸 속도 범위 안 (리플레이 800 판 분위 0.5 % 364 · 99.5 % 649 kt).
            # 꼬리 (근거리) 출발은 `SPAWN_SPEED_P_TAIL`, 나머지 (대회 출발) 는 `SPAWN_SPEED_P`
            ps = torch.full_like(pv, SPAWN_SPEED_P)
            if TAIL_START_P > 0.0:
                ps = torch.where(tail, torch.full_like(pv, SPAWN_SPEED_P_TAIL), ps)
            sr = next(it) < ps
            va = u(*SPAWN_SPEED_KT) * KT_TO_MS
            vb = u(*SPAWN_SPEED_KT) * KT_TO_MS
            pv = torch.where(sr, va, pv)
            qv = torch.where(sr, vb, qv)
        if MATCH5_P > 0.0:
            # 대회 추격 · 정면 출발 (12-01 밤) -- 교수님 config: 추격 red (-1 km, 0) · blue (+1 km, 0) 둘 다 동향 (90 도),
            # 정면 red (-5 km, 0) 동향 · blue (+5 km, 0) 서향.  `m5` 판만 덮는다
            m5 = next(it) < MATCH5_P
            ho = next(it) < MATCH5_HEADON_P
            side = next(it) < MATCH5_SIDE_P                             # 추격: 학습자가 쫓긴다 · 정면: 학습자가 동쪽
            j0 = u(-10.0, 10.0) * (math.pi / 180.0)
            j1 = u(-10.0, 10.0) * (math.pi / 180.0)
            vm = u(0.9, 1.1) * (450.0 * KT_TO_MS)
            east = torch.full_like(px, 0.5 * math.pi)
            # 추격: 쫓는 쪽 x = -1000, 쫓기는 쪽 +1000 (학습자 = 좌석 0 = p)
            c_px = torch.where(side, torch.full_like(px, 1000.0), torch.full_like(px, -1000.0))
            # 정면: 학습자 서쪽이면 (-5 km, 동향), 동쪽이면 (+5 km, 서향)
            h_px = torch.where(side, torch.full_like(px, 5000.0), torch.full_like(px, -5000.0))
            h_ppsi = torch.where(side, east + math.pi, east)
            px = torch.where(m5, torch.where(ho, h_px, c_px), px)
            qx = torch.where(m5, -torch.where(ho, h_px, c_px), qx)
            py = torch.where(m5, torch.zeros_like(py), py)
            qy = torch.where(m5, torch.zeros_like(qy), qy)
            ppsi = torch.where(m5, torch.where(ho, h_ppsi, east + j0), ppsi)
            qpsi = torch.where(m5, torch.where(ho, h_ppsi + math.pi, east + j1), qpsi)
            v450 = torch.full_like(pv, 450.0 * KT_TO_MS)
            pv = torch.where(m5, torch.where(ho, v450, vm), pv)
            qv = torch.where(m5, torch.where(ho, v450, vm), qv)
        exact = None
        if MATCH5_EXACT_P > 0.0 and self.spawn == "arena":
            # 대회 공식 출발 그대로 -- 나란히 판 (꼬리 · 대회 추격 · 정면 아닌 판) 과 대회 추격 판의 일부.  난수는 맨 뒤에 뽑았다 (앞 순서 그대로)
            ex = draws[-1] < MATCH5_EXACT_P
            notail = ~tail if TAIL_START_P > 0.0 else torch.ones_like(ex)
            if MATCH5_P > 0.0:
                ab = ex & notail & ~m5
                ch = ex & m5 & ~ho
            else:
                ab = ex & notail
                ch = torch.zeros_like(ex)
            d2r = math.pi / 180.0
            # 나란히: 서쪽 기체 (x < 0) 가 공식 red 자리, 동쪽이 blue 자리
            west_p = px < 0.0
            aw, ae, av = OFFICIAL_ABEAM
            ppsi = torch.where(ab, torch.where(west_p, torch.full_like(ppsi, aw * d2r), torch.full_like(ppsi, ae * d2r)), ppsi)
            qpsi = torch.where(ab, torch.where(west_p, torch.full_like(qpsi, ae * d2r), torch.full_like(qpsi, aw * d2r)), qpsi)
            pv = torch.where(ab, torch.full_like(pv, av * KT_TO_MS), pv)
            qv = torch.where(ab, torch.full_like(qv, av * KT_TO_MS), qv)
            # 대회 추격: 쫓는 기체 (x = -1 km) 가 공식 red 자리, 앞 기체 (+1 km) 가 blue 자리
            cw, ce, cv = OFFICIAL_CHASE
            west_c = px < 0.0
            ppsi = torch.where(ch, torch.where(west_c, torch.full_like(ppsi, cw * d2r), torch.full_like(ppsi, ce * d2r)), ppsi)
            qpsi = torch.where(ch, torch.where(west_c, torch.full_like(qpsi, ce * d2r), torch.full_like(qpsi, cw * d2r)), qpsi)
            pv = torch.where(ch, torch.full_like(pv, cv * KT_TO_MS), pv)
            qv = torch.where(ch, torch.full_like(qv, cv * KT_TO_MS), qv)
            exact = ab | ch | (ex & m5 & ho if MATCH5_P > 0.0 else torch.zeros_like(ex))
        if START_POS_M > 0.0:
            # 위치 흔들기 -- 꼬리 출발 (상대 기하가 핵심) · 공식 출발 그대로 판은 빼고
            jx0, jy0 = u(-START_POS_M, START_POS_M), u(-START_POS_M, START_POS_M)
            jx1, jy1 = u(-START_POS_M, START_POS_M), u(-START_POS_M, START_POS_M)
            keep = tail if TAIL_START_P > 0.0 else torch.zeros_like(px, dtype=torch.bool)
            if MATCH5_P > 0.0:
                keep = keep & ~m5
            if exact is not None:
                keep = keep | exact
            px = torch.where(keep, px, px + jx0)
            py = torch.where(keep, py, py + jy0)
            qx = torch.where(keep, qx, qx + jx1)
            qy = torch.where(keep, qy, qy + jy1)
            if MATCH5_P > 0.0:
                # 12-02 사용자 "뷰어 2 초만 뜬다": 흔든 추격이 사거리 (WEZ_R_MAX 1.5 km) 안에서 시작하면 첫 프레임부터 조준이라 2 초 만에 격추 --
                # 공식 추격은 정확히 2 km (위치 흔들기 0) 라 없는 판.  두 기체 사이를 가운데 그대로 두고 CHASE_MIN_M 까지만 늘린다
                cj = m5 & ~ho & ~keep
                ddx, ddy = qx - px, qy - py
                dist = torch.sqrt(ddx * ddx + ddy * ddy).clamp_min(1.0)
                k = torch.where(cj & (dist < CHASE_MIN_M), (CHASE_MIN_M / dist - 1.0) * 0.5, torch.zeros_like(dist))
                px, py, qx, qy = px - k * ddx, py - k * ddy, qx + k * ddx, qy + k * ddy
        if RAND_START_P > 0.0:
            # 아무 데서나 -- 학습자 위치 (중심 원 안 면적 균등) · 상대 거리 (로그 균등) · 방위 · 두 기수 · 두 속도 모두 따로
            rnd = next(it) < RAND_START_P
            rc = torch.sqrt(u(0.0, 1.0)) * RAND_CENTER_M
            ac = u(-math.pi, math.pi)
            lo, hi = RAND_DIST_M
            dd = torch.exp(u(math.log(lo), math.log(hi)))
            br = u(-math.pi, math.pi)
            h0 = u(-math.pi, math.pi)
            h1 = u(-math.pi, math.pi)
            va = u(*SPAWN_SPEED_KT) * KT_TO_MS
            vb = u(*SPAWN_SPEED_KT) * KT_TO_MS
            ox, oy = rc * torch.sin(ac), rc * torch.cos(ac)
            px = torch.where(rnd, ox, px)
            py = torch.where(rnd, oy, py)
            qx = torch.where(rnd, ox + dd * torch.sin(br), qx)
            qy = torch.where(rnd, oy + dd * torch.cos(br), qy)
            ppsi = torch.where(rnd, h0, ppsi)
            qpsi = torch.where(rnd, h1, qpsi)
            pv = torch.where(rnd, va, pv)
            qv = torch.where(rnd, vb, qv)
        S[:, 0, IX], S[:, 1, IX] = px, qx
        S[:, 0, IY], S[:, 1, IY] = py, qy
        S[:, 0, IH] = h
        S[:, 1, IH] = h
        S[:, 0, IPSI], S[:, 1, IPSI] = wrap_pi(ppsi), wrap_pi(qpsi)
        S[:, 0, IVX] = torch.sin(ppsi) * pv
        S[:, 0, IVY] = torch.cos(ppsi) * pv
        S[:, 1, IVX] = torch.sin(qpsi) * qv
        S[:, 1, IVY] = torch.cos(qpsi) * qv
        return S

    @torch.no_grad()
    def reset(self, n: int | None = None, seed: int | None = None) -> torch.Tensor:
        """전체 초기화.  `(B, 2, 9)` 를 돌려준다."""
        if n is not None and int(n) != self.n:
            raise ValueError(
                f"배치 크기는 생성자에서 정한다 (지금 {self.n}, 요청 {n}).  "
                f"동역학이 판마다 내부 상태를 들고 있어서 도중에 못 바꾼다.")
        if seed is not None:
            if self.gen is None:
                torch.manual_seed(int(seed))
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))
            else:
                self.gen.manual_seed(int(seed))
        self.S.copy_(self._spawn(self.n))
        self.health.fill_(1.0)
        self.track.zero_()
        self.t.zero_()
        self.n_step.zero_()
        self.flee_run.zero_()
        self.flee_gap.zero_()
        self.foe_flee_run.zero_()
        self.foe_flee_gap.zero_()
        self.dyn.reset(self.S, None)
        return self.S

    @torch.no_grad()
    def _reset_where(self, mask: torch.Tensor) -> None:
        """끝난 판만 그 자리에서 다시 뽑는다 (auto-reset).  `reset_mode` 참고.

        전부 제자리 쓰기다 -- 버퍼 주소가 스텝마다 바뀌면 CUDA 그래프가 옛
        주소를 계속 읽는다.
        """
        if self.reset_mode == "branchless":
            self._reset_rows(mask, self._spawn_draws(self.n))
            self.dyn.reset(self.S, mask)
            return
        self.episodes.add_(mask.sum())
        k = int(mask.sum())              # <- 여기가 동기화 지점이다
        if k == 0:
            return
        idx = mask.nonzero(as_tuple=True)[0]
        self.S[idx] = self._spawn(k)
        self.health[idx] = 1.0
        self.track[idx] = 0.0
        self.t[idx] = 0.0
        self.n_step[idx] = 0
        self.flee_run[idx] = 0.0
        self.flee_gap[idx] = 0.0
        self.foe_flee_run[idx] = 0.0
        self.foe_flee_gap[idx] = 0.0
        self.dyn.reset(self.S, mask)

    def _reset_rows(self, mask: torch.Tensor, draws: list) -> None:
        """branchless auto-reset 의 엔진 몫 (동역학 리셋 `dyn.reset` 앞).  `draws` = `_spawn_draws(n)`."""
        self.episodes.add_(mask.sum())
        fresh = self._spawn_from(self.n, draws)
        m1 = mask.view(-1, 1, 1)
        m2 = mask.view(-1, 1)
        self.S.copy_(torch.where(m1, fresh, self.S))
        self.health.copy_(torch.where(m2, torch.ones_like(self.health),
                                      self.health))
        self.track.copy_(torch.where(m2, torch.zeros_like(self.track),
                                     self.track))
        self.t.copy_(torch.where(mask, torch.zeros_like(self.t), self.t))
        self.n_step.copy_(torch.where(mask, torch.zeros_like(self.n_step),
                                      self.n_step))
        self.flee_run.copy_(torch.where(mask, torch.zeros_like(self.flee_run), self.flee_run))
        self.flee_gap.copy_(torch.where(mask, torch.zeros_like(self.flee_gap), self.flee_gap))
        self.foe_flee_run.copy_(torch.where(mask, torch.zeros_like(self.foe_flee_run), self.foe_flee_run))
        self.foe_flee_gap.copy_(torch.where(mask, torch.zeros_like(self.foe_flee_gap), self.foe_flee_gap))

    def _phys_ok(self) -> bool:
        """물리 · 시계 · 교전 판정 묶음 커널 (`gpu/fused_phys.py`) 을 쓸 수 있나 (붙인 동역학 커널 · 교전 커널 · 판 2 기체)."""
        ok = getattr(self, "_phys", None)
        if ok is None:
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            import fused_phys as _FPH
            ok = self._phys = bool(_FPH.supported(self))
        return ok

    def _clock(self, S2: torch.Tensor) -> None:
        """물리 뒤: 새 상태를 싣고 시계를 한 스텝 (행마다 -- 생성 커널 하나, `gpu/kgen`)."""
        self.S.copy_(S2)
        self.n_step.add_(1)
        self.t.copy_(self.n_step.to(self.dtype) * DT)

    #: `_clock` · `_post_engage` 가 읽고 쓰는 엔진 상태 (`gpu/kgen` 이 이것만 상태로 들어 올린다)
    ROW_STATE = ("S", "health", "track", "t", "n_step", "episodes", "flee_run", "flee_gap", "foe_flee_run", "foe_flee_gap")

    def _flee(self, S2, outcome):
        """학습자 (좌석 0) 도주 시계를 한 스텝 (교수님 `_flee_step` 과 같은 규칙) -- 아직 안 끝난 판에서 `FLEE_TIME_S` 를 채우면 DIED."""
        if not FLEE_LOSS:
            return outcome
        dx = S2[:, 1, IX] - S2[:, 0, IX]
        dy = S2[:, 1, IY] - S2[:, 0, IY]
        dz = S2[:, 1, IH] - S2[:, 0, IH]
        r = torch.sqrt(dx * dx + dy * dy + dz * dz)
        rdot = (dx * (S2[:, 1, IVX] - S2[:, 0, IVX]) + dy * (S2[:, 1, IVY] - S2[:, 0, IVY])
                + dz * (S2[:, 1, IVZ] - S2[:, 0, IVZ])) / r.clamp_min(1e-6)
        # 기수 (sin psi, cos psi, sin theta) 와 시선의 내적 부호 = ATA 가 90 도보다 작은가
        c0 = dx * torch.sin(S2[:, 0, IPSI]) + dy * torch.cos(S2[:, 0, IPSI]) + dz * torch.sin(S2[:, 0, ITHETA])
        c1 = -(dx * torch.sin(S2[:, 1, IPSI]) + dy * torch.cos(S2[:, 1, IPSI]) + dz * torch.sin(S2[:, 1, ITHETA]))
        on = (r > FLEE_RANGE_M) & (rdot > 0.0) & (c0 < 0.0) & (c1 > 0.0)
        was = self.flee_run > 0.0
        run = torch.where(on, self.flee_run + self.flee_gap + DT, self.flee_run)
        gap = torch.where(on, torch.zeros_like(self.flee_gap),
                          torch.where(was, self.flee_gap + DT, torch.zeros_like(self.flee_gap)))
        broke = (~on) & (gap > FLEE_GRACE_S)
        run = torch.where(broke, torch.zeros_like(run), run)
        gap = torch.where(broke, torch.zeros_like(gap), gap)
        self.flee_run.copy_(run)
        self.flee_gap.copy_(gap)
        fled = (run >= FLEE_TIME_S - 1e-4) & (outcome == RUNNING)
        outcome = torch.where(fled, torch.full_like(outcome, DIED), outcome)
        if FOE_FLEE_WIN:
            # 상대 도주: 3 km 넘음 · 벌어짐 · 학습자가 상대 3-9 선 뒤 (상대 기수가 학습자와 반대, c1 < 0) · 학습자가 상대를 겨눔 (c0 > 0)
            on2 = (r > FLEE_RANGE_M) & (rdot > 0.0) & (c1 < 0.0) & (c0 > 0.0)
            was2 = self.foe_flee_run > 0.0
            run2 = torch.where(on2, self.foe_flee_run + self.foe_flee_gap + DT, self.foe_flee_run)
            gap2 = torch.where(on2, torch.zeros_like(self.foe_flee_gap),
                               torch.where(was2, self.foe_flee_gap + DT, torch.zeros_like(self.foe_flee_gap)))
            broke2 = (~on2) & (gap2 > FLEE_GRACE_S)
            run2 = torch.where(broke2, torch.zeros_like(run2), run2)
            gap2 = torch.where(broke2, torch.zeros_like(gap2), gap2)
            self.foe_flee_run.copy_(run2)
            self.foe_flee_gap.copy_(gap2)
            fled2 = (run2 >= FOE_FLEE_TIME_S - 1e-4) & (outcome == RUNNING)
            outcome = torch.where(fled2, torch.full_like(outcome, KILL), outcome)
        return outcome

    def _post_engage(self, S2, done, outcome, hc, draws):
        """교전 판정 커널 (`fused_combat.engage`) 뒤의 행마다 부분: 고도 띠 · 시간초과 체력 판정, 시계 사본,
        branchless auto-reset 의 엔진 몫 (`draws` 가 있을 때).  `(done, outcome, t 사본)`."""
        if ALT_BAND_FT or TIMEOUT_BY_HEALTH or FLEE_LOSS:
            outcome = timeout_by_health(self._flee(S2, alt_band(outcome, S2)), hc)
            done = outcome != RUNNING
        tc = self.t.clone()
        if draws is not None:
            self._reset_rows(done, draws)
        return done, outcome, tc

    # --- 한 스텝 -------------------------------------------------------------

    def _deltas(self, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B,2) long 인덱스도, (B,2,3) 실수 델타도 받는다.

        봇은 후자다 -- 원본에서 봇의 3-튜플은 `decode` 를 거치지 않는다.
        """
        if actions.dtype in (torch.int32, torch.int64, torch.long):
            dpsi, dv = decode_action(actions)
            return (dpsi.to(self.dtype), dv.to(self.dtype),
                    torch.zeros_like(dpsi, dtype=self.dtype))
        a = actions.to(self.dtype)
        return a[..., 0], a[..., 1], a[..., 2]

    @torch.no_grad()
    def step(self, S: torch.Tensor | None, actions) -> tuple[torch.Tensor, dict]:
        """20 Hz 한 스텝.

        `S` 는 엔진이 들고 있는 것을 그대로 돌려줘도 되고(`eng.step(S, a)`),
        `None` 을 줘도 된다.  주면 그것으로 갈아 끼운다 -- 명령 목표 같은 기체
        내부 상태는 `self.dyn` 이 들고 있으므로 S 만 바꿔치기하는 것은
        "위치를 옮긴다" 는 뜻이지 "다른 판으로 갈아탄다" 는 뜻이 아니다.

        `actions` 는 `(B,2)` long (Discrete(9)) 또는 `(B,2,3)` float (원시 델타).
        축 1 의 0 번이 내 기체, 1 번이 상대다.
        """
        if S is not None and S is not self.S:
            self.S.copy_(S)
        phys = (self._fused_combat and torch.is_tensor(actions) and actions.is_floating_point()
                and tuple(actions.shape) == (self.n, 2, 3) and self._phys_ok())
        if phys:
            # 1) 움직인다 2) 시계 3)~5) 교전 판정 -- 커널 하나 (`gpu/fused_phys.py`, 아래 셋과 비트 같음)
            import fused_phys as _FPH
            S2, eng, done, outcome, hc, tc, dealt = _FPH.step(self, actions.to(self.dtype))
        else:
            dpsi, dv, dalt = self._deltas(actions)
            # 1) 움직인다   2) 시계
            S2 = self.dyn.step(self.S, dpsi, dv, dalt)

        if self._fused_combat:
            if not phys:
                self._clock(S2)
                # 3)~5) 를 커널 하나로 -- 아래 torch 판과 비트까지 같다 (`gpu/fused_combat.py`)
                import fused_combat as _FCB
                eng, done, outcome, hc, tc, dealt = _FCB.engage(self)
            # 판정 뒤 · auto-reset 의 행마다 부분은 `_post_engage` 하나 (생성 커널), 난수만 밖에서 (같은 순서)
            br = self.auto_reset and self.reset_mode == "branchless"
            done, outcome, t_c = self._post_engage(S2, done, outcome, hc,
                                                   self._spawn_draws(self.n) if br else None)
            info = dict(eng=eng, done=done, outcome=outcome, health=hc, track=tc,
                        t=t_c, damage_dealt=dealt, S_final=S2)
            if self.auto_reset:
                if br:
                    self.dyn.reset(self.S, done)
                else:
                    self._reset_where(done)
            return self.S, info

        self.S.copy_(S2)
        self.n_step.add_(1)
        self.t.copy_(self.n_step.to(self.dtype) * DT)

        # 3) 움직인 뒤의 기하
        eng = look_batch(self.S, self.cone_deg)

        # 4) 무기 장부.  둘 다 무장이다.
        in_wez = eng["in_wez"]
        self.track.copy_(torch.where(in_wez, self.track + DT,
                                     torch.zeros_like(self.track)))
        rate = (eng["damage_aa"] if self.aim_aspect
                else eng["damage_rate"] if self.flat_damage is None
                else torch.full_like(self.track, self.flat_damage))
        firing = in_wez & (self.track >= self.track_lock)
        dealt = torch.where(firing, rate * DT, torch.zeros_like(rate))
        # 내가 입힌 피해는 **상대** 체력에서 깎인다
        self.health.copy_((self.health - dealt.flip(1)).clamp_min(0.0))

        # 5) 판정.  `DuelEnv.verdict` (base.py:582) 를 좌석 0 기준으로.
        h_own, h_foe = self.health[:, 0], self.health[:, 1]
        dead_own, dead_foe = h_own <= 0.0, h_foe <= 0.0
        timeout = self.n_step >= self._timeout_steps
        outcome = torch.zeros_like(self.t, dtype=torch.int64)
        outcome = torch.where(timeout, torch.full_like(outcome, TIMEOUT), outcome)
        # 아래 세 줄의 순서가 원본의 if/elif 순서다 -- 나중 것이 앞을 덮는다
        outcome = torch.where(dead_own & ~dead_foe,
                              torch.where(h_foe <= MUTUAL_HEALTH_TOL,
                                          torch.full_like(outcome, MUTUAL),
                                          torch.full_like(outcome, DIED)), outcome)
        outcome = torch.where(dead_foe & ~dead_own,
                              torch.where(h_own <= MUTUAL_HEALTH_TOL,
                                          torch.full_like(outcome, MUTUAL),
                                          torch.full_like(outcome, KILL)), outcome)
        outcome = torch.where(dead_foe & dead_own,
                              torch.full_like(outcome, MUTUAL), outcome)
        outcome = timeout_by_health(self._flee(S2, alt_band(outcome, S2)), self.health)
        done = outcome != RUNNING

        # `S_final` 은 이번 스텝이 끝난 자리(리셋 전)다.  체력·추적·시계도
        # 리셋 전 값을 복사해 둔다 -- 아래 auto-reset 이 버퍼를 덮어쓴다.
        info = dict(eng=eng, done=done, outcome=outcome,
                    health=self.health.clone(), track=self.track.clone(),
                    t=self.t.clone(), damage_dealt=dealt, S_final=S2)

        if self.auto_reset:
            # `done.any()` 로 거르지 않는다 -- 그 한 줄이 GPU->CPU 동기화다.
            # "index" 모드는 어차피 안에서 동기화하므로 손해가 없다.
            self._reset_where(done)
        return self.S, info

    @torch.no_grad()
    def step_vs_ace(self, S: torch.Tensor | None,
                    actions) -> tuple[torch.Tensor, dict]:
        """좌석 0 은 주어진 행동, 좌석 1 은 ace 봇.

        `actions` 는 `(B,)` long (Discrete(9)) 또는 `(B,3)` float 델타.
        원본과 같이 **두 조종사 모두 같은 스냅샷에서 결정한다** -- 봇의 시야를
        반 스텝 새것으로 주면 거울 대칭이 깨진다(`base.py:450-467`, ace 대 ace
        가 100 판 내리 한쪽만 졌던 버그).
        """
        if S is not None and S is not self.S:
            self.S.copy_(S)
        foe = ace_deltas(self.S)[:, 1]                       # (B,3)
        mine = self._own_deltas(actions)
        return self.step(None, torch.stack((mine, foe.to(self.dtype)), dim=1))

    def _own_deltas(self, actions: torch.Tensor) -> torch.Tensor:
        """`(B,)` long 또는 `(B,3)` float -> `(B,3)` float 델타."""
        if actions.dtype in (torch.int32, torch.int64, torch.long):
            dpsi, dv = decode_action(actions)
            return torch.stack((dpsi.to(self.dtype), dv.to(self.dtype),
                                torch.zeros_like(dpsi, dtype=self.dtype)), -1)
        return actions.to(self.dtype)

    # --- CUDA 그래프 ----------------------------------------------------------
    #
    # Windows 에서 이 엔진의 병목은 계산이 아니라 **커널 실행 대기**다.  한 스텝이
    # 200 개 남짓한 작은 커널인데 WDDM 을 거치는 실행 비용이 커널당 20 us 대라,
    # 배치를 키워도 스텝 시간이 거의 안 줄어든다 (측정: 배치 256 이나 4096 이나
    # 4,000 us).  그래프로 뜨면 그 200 번이 한 번의 재생으로 줄어든다.
    #
    # torch.compile(mode="reduce-overhead") 이 같은 일을 하지만, 이 환경에는
    # triton 이 없어서(Windows) 쓸 수 없다 -- 그래서 손으로 뜬다.

    @torch.no_grad()
    def enable_graph(self, mode: str = "raw", warmup: int = 3) -> None:
        """한 스텝을 CUDA 그래프로 떠 둔다.  이후 `step_graph()` 로 재생한다.

        `mode="raw"`      행동 버퍼가 `(B,2,3)` -- 두 좌석 다 바깥에서 준다
        `mode="vs_ace"`   행동 버퍼가 `(B,3)` -- 상대 좌석은 그래프 **안에서**
                          ace 봇이 만든다 (봇 계산까지 한 번의 재생에 들어간다)
        `mode="mix_ace"`  행동 버퍼가 `(B,2,3)` 이고, `eng.ace_mask` `(B,2)` 가
                          켜진 자리만 그래프 **안에서** ace 가 몬다.  나머지는
                          버퍼 그대로다.

        `mix_ace` 는 리그용이다.  배치 안에 여러 상대를 섞어 태우면서 그중
        몇 좌석만 ace 로 두고 싶을 때, `ace_deltas` 를 그래프 **밖에서** 부르면
        커널 실행 대기만으로 스텝당 2.4 ms 가 붙는다 (좌석 몇 개만 잘라 불러도
        거의 안 준다 -- 비용이 원소 수가 아니라 커널 개수에 붙기 때문이다).
        안에 넣으면 사실상 공짜다.  `ace_mask` 는 **캡처 뒤에도 그냥 덮어쓰면
        된다** -- 좌석을 재배정할 때 다시 캡처할 필요가 없다.

        제약 세 가지, 전부 그래프의 본질에서 나온다:

          * 모든 상태가 **고정 주소**여야 한다.  그래서 이 파일의 상태 갱신은
            전부 `copy_`/`add_` 다.  동역학을 갈아 끼울 때도 같아야 한다 --
            `self.psi_cmd = torch.where(...)` 로 쓰면 그래프는 옛 버퍼를 계속
            읽고, 기체는 영원히 첫 스텝을 반복한다.
          * **동기화가 없어야** 한다.  그래서 `reset_mode` 를 branchless 로
            강제한다 (index 모드는 `nonzero()` 로 크기가 바뀐다).
          * 난수는 **기본 생성기**여야 한다.  사용자 생성기는 캡처가 못 잡으므로
            `self.gen` 을 None 으로 돌린다.

        `step_graph` 가 돌려주는 info 텐서는 **그래프 풀의 것**이라 다음 재생에
        덮어써진다.  다음 스텝 전에 쓰거나 복사해라.
        """
        if self.device.type != "cuda":
            raise RuntimeError("CUDA 그래프는 cuda 에서만 뜬다")
        if mode not in ("raw", "vs_ace", "mix_ace"):
            raise ValueError(f"mode {mode!r}")
        self.reset_mode = "branchless"
        self.gen = None                    # 기본 생성기로 (캡처 가능)
        self._graph_mode = mode
        shape = (self.n, 3) if mode == "vs_ace" else (self.n, 2, 3)
        self._act_buf = torch.zeros(shape, device=self.device, dtype=self.dtype)
        if mode == "mix_ace":
            # 어느 (판, 좌석)을 ace 가 모는가.  **캡처 뒤에도 바꿀 수 있다** --
            # 그래프는 이 버퍼의 주소를 읽으므로 `eng.ace_mask.copy_(...)` 면
            # 다시 캡처할 필요가 없다.  리그가 사이클마다 좌석을 재배정할 때
            # 쓰라고 이렇게 뒀다.
            self.ace_mask = torch.zeros((self.n, 2), dtype=torch.bool,
                                        device=self.device)

        def body():
            if mode == "vs_ace":
                foe = ace_deltas(self.S)[:, 1]
                acts = torch.stack((self._act_buf, foe.to(self.dtype)), dim=1)
            elif mode == "mix_ace":
                acts = torch.where(self.ace_mask.unsqueeze(-1),
                                   ace_deltas(self.S).to(self.dtype),
                                   self._act_buf)
            else:
                acts = self._act_buf
            return self.step(None, acts)[1]

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                body()
        torch.cuda.current_stream().wait_stream(s)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_info = body()
        self.reset(seed=None)              # 워밍업이 어지럽힌 상태를 되돌린다

    @torch.no_grad()
    def step_graph(self, actions: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """그래프 한 번 재생.  `enable_graph` 의 mode 에 맞는 행동을 준다."""
        if self._graph is None:
            raise RuntimeError("enable_graph() 를 먼저 불러라")
        if self._graph_mode == "vs_ace":
            self._act_buf.copy_(self._own_deltas(actions))
        elif actions.dtype in (torch.int32, torch.int64, torch.long):
            # (B,2) long -> 두 좌석 델타.  `mix_ace` 면 ace 좌석 자리의 값은
            # 그래프 안에서 덮이므로 아무 값이나 들어 있어도 된다.
            dpsi, dv = decode_action(actions)
            self._act_buf[..., 0] = dpsi.to(self.dtype)
            self._act_buf[..., 1] = dv.to(self.dtype)
            self._act_buf[..., 2] = 0.0
        else:
            self._act_buf.copy_(actions)
        self._graph.replay()
        return self.S, self._graph_info

    # --- 편의 ----------------------------------------------------------------

    def current_eng(self) -> dict[str, torch.Tensor]:
        """지금 `S` 의 교전 기하.  auto-reset 이 지나간 **뒤**의 값이다.

        `step` 이 준 `info["eng"]` 는 리셋 **전**(그 판의 마지막 순간)이므로,
        다음 스텝의 관측을 만들 때는 이것을 써야 한다.
        """
        return look_batch(self.S, self.cone_deg)

    def memory_mb(self) -> float:
        """엔진 + 동역학이 붙들고 있는 지속 텐서의 합 [MB]."""
        tot = sum(t.numel() * t.element_size() for t in
                  (self.S, self.health, self.track, self.t, self.n_step))
        dyn_mb = getattr(self.dyn, "memory_mb", None)
        return tot / 1e6 + (dyn_mb() if callable(dyn_mb) else 0.0)

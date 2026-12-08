"""출발별 하이브리드 관측 (판 2 · 8 · 9 · 11 · 13) -- 학습과 같은 코드를 그대로 싣는다 (`student/my_submit.py` 가 만든다, 손으로 고치지 말 것).

`State()(obs)` -> 정책 입력 438 칸 = 관측 389 | 특권 18 (0, 정책망이 가린다) | 39 채널 가공 25 | 양력 예산 6, fp16 반올림.
고른 행동은 `note_action(a)` 로 알려 준다 (관측에 직전 명령 칸이 있다).
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np

# --- my_network 에서 ExtraV5 가 읽는 값 ---
_NET = types.SimpleNamespace()
_NET.PRIV_DIM = 18
_NET.EXTRA_DIMS = {5: 25, 6: 31, 7: 39, 8: 31}
_NET.ARENA_R_M = 50000.0
_NET.T_REF_S = 180.0
_NET.FUEL0_LBS = 3000.0
_NET.FUEL_RATE_LBS = 90.74
_NET.FUEL_MAX_LBS = 12954.0
_NET.EMPTY_LBS = 17630.0


def _mass_ratio(t_s):
    """경과 시간 [s] -> 무게 비율 (최대 무게 = 1).  numpy · torch 둘 다 받는다."""
    fuel = (_NET.FUEL0_LBS + _NET.FUEL_RATE_LBS * t_s)
    fuel = fuel.clip(max=_NET.FUEL_MAX_LBS) if hasattr(fuel, "clip") else min(_NET.FUEL_MAX_LBS, fuel)
    return (_NET.EMPTY_LBS + fuel) / (_NET.EMPTY_LBS + _NET.FUEL_MAX_LBS)


_NET.mass_ratio = _mass_ratio


# --- my_selfplay.ExtraV5 그대로 ---
class ExtraV5:
    """관측 판 5 의 뒤 43 칸 -- 교수님 배틀 관측 39 채널만으로 만든다 (제출 경로 `policy.Policy` 도 이것을 쓴다).

        [ 0, 18)  특권 (가치망 전용, 정책망은 가린다) -- 여기서는 0
        [18, 43)  39 채널 가공 25 칸 (`my_network` v5 머리말, `gpu/vec.GpuVec._fill_v5` 와 같은 식)

    무게 비율의 경과 시간은 판 시작부터 센 결정 수 x 0.05 s (`new_episode` 에서 0).
    """

    def __init__(self, version: int = 5) -> None:
        self.steps = 0
        self.version = int(version)

    def reset(self) -> None:
        self.steps = 0

    def __call__(self, obs, new_episode: bool) -> np.ndarray:
        N = _NET
        from aircombat_gym.core.envelope import n_max
        from aircombat_gym.wvr import obs as O
        if new_episode:
            self.steps = 0
        d = O.unpack(obs)
        t = self.steps * 0.05
        self.steps += 1
        out = np.zeros(N.PRIV_DIM + N.EXTRA_DIMS[self.version], dtype=np.float64)

        def put(i, vals):
            out[i:i + len(vals)] = vals

        for w, i in (("own", 18), ("opp", 24)):
            put(i, np.tanh([d[f"{w}_p"], d[f"{w}_q"], d[f"{w}_r"]]))
            put(i + 3, np.tanh(np.array([d[f"{w}_nx"], d[f"{w}_ny"], d[f"{w}_nz"]]) / 3.0))
        put(30, [d["own_health"], d["opp_health"], d["own_health"] - d["opp_health"]])
        put(33, np.tanh([d["own_track_time"], d["opp_track_time"]]))
        put(35, [d["own_in_wez"], d["opp_in_wez"]])
        put(37, [d["own_dist_to_boundary"] / N.ARENA_R_M, d["opp_dist_to_boundary"] / N.ARENA_R_M])
        ang = math.atan2(-d["own_x"], -d["own_y"]) - d["own_psi"]
        put(39, [math.sin(ang), math.cos(ang)])
        put(41, [d["t_remaining"] / N.T_REF_S, N.mass_ratio(t)])
        if self.version in (6, 7, 8):
            # 오토파일럿 양력 예산 (`gpu/vec.GpuVec._fill_env` 와 같은 식)
            nm, nz, om = [], [], []
            for w in ("own", "opp"):
                v = max(1.0, math.sqrt(d[f"{w}_vx"] ** 2 + d[f"{w}_vy"] ** 2 + d[f"{w}_vz"] ** 2))
                m = n_max(v / 0.514444, d[f"{w}_h"] / 0.3048)
                nm.append(m)
                nz.append(d[f"{w}_nz"])
                om.append(9.80665 * math.sqrt(max(0.0, m * m - 1.0)) / v)
            put(43, [nm[0] / 9.0, nm[1] / 9.0, math.tanh(nm[0] - 0.35 - nz[0]),
                     math.tanh(nm[1] - 0.35 - nz[1]), om[0] * 5.0, om[1] * 5.0])
        if self.version == 7:
            # 참값 가공 8 칸 (`gpu/vec.GpuVec._fill_dyn` 과 같은 식) -- 선회율 · Ps · 가속도 · 곡률, 나 · 상대
            vals = []
            for w in ("own", "opp"):
                phi, th, psi = d[f"{w}_phi"], d[f"{w}_theta"], d[f"{w}_psi"]
                vx, vy, vz = d[f"{w}_vx"], d[f"{w}_vy"], d[f"{w}_vz"]
                v = max(1.0, math.sqrt(vx * vx + vy * vy + vz * vz))
                vh = max(1.0, math.hypot(vx, vy))
                vn, ve, vd = vy, vx, -vz
                cph, sph, cth, sth = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th)
                cps, sps = math.cos(psi), math.sin(psi)
                u = cth * cps * vn + cth * sps * ve - sth * vd
                w_ = (sph * sth * cps - cph * sps) * vn + (sph * sth * sps + cph * cps) * ve + sph * cth * vd
                w2 = (cph * sth * cps + sph * sps) * vn + (cph * sth * sps - sph * cps) * ve + cph * cth * vd
                # 관측 nz 는 수평비행 +1 (= -비력 z) -- 몸체 비력 = (nx, ny, -nz)
                fv = (d[f"{w}_nx"] * u + d[f"{w}_ny"] * w_ - d[f"{w}_nz"] * w2) / v
                psidot = (d[f"{w}_q"] * sph + d[f"{w}_r"] * cph) / max(abs(cth), 0.05) * (1.0 if cth >= -1e-9 else -1.0)
                vals.append((psidot * 5.0, math.tanh(v * fv * 0.01),
                             math.tanh(9.80665 * (fv - vz / v) * 0.1), math.tanh(psidot / vh * 1500.0)))
            put(49, [x for k in range(4) for x in (vals[0][k], vals[1][k])])
        return out.astype(np.float32)


_SOURCES = [
    ('my_env_config', r'''"""env 환경설정 -- 태스크, 스폰, 러너."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

from aircombat_gym.wvr.baselines import Circler
from aircombat_gym.wvr.envs.base import DuelEnv, Initial
from aircombat_gym.wvr.envs.circular import CircularTargetEnv as TASK


ACTION_MODE = "discrete"


# Ryzen 9 9950X (16코어 32스레드) 에서 잰 값 (2026-09-16).  학습 프로세스 torch
# 스레드 4, 배치는 롤아웃의 1/4.
#
# 처음(LSTM 스텝 루프가 있던 CPU 학습): 러너 16 1,055 / 24 1,643 / 28 1,410 steps/s -> 24.
#
# 28 을 고른 측정 (2026-09-16, **LSTM 가속 + 업데이트 GPU + 롤아웃 CPU + 상대 직접
# 순전파** 였을 때.  기록·파일 셀프플레이를 포함한 실제 조건, 10 이터):
#
#     러너 16  2,660    20  3,161    24  3,342 / 3,362 / 3,468    28  3,625 / 3,620 / 3,714
#     러너 30  3,567    32  3,617
#
# 2026-09-17 에 LSTM 을 걷어냈으므로 **이 표는 다시 재지 않았다** -- 절대값은 바뀌었을
# 수 있고, 여기서 읽을 것은 "28 근처에 꼭대기가 있다" 는 모양이다.
# 업데이트가 가벼워져 병목이 러너 쪽으로 옮겨 가 28 이 가장 빠르다.  30 부터는 러너가
# 학습 프로세스와 코어를 다퉈 한 스텝 대기가 길어진다.
#
# **이 값을 바꿔도 따라 고칠 상수가 없다.**  `my_network.BATCH_SIZE` 는 `N_STEPS *
# N_RUNNERS // 4` 로 계산되고, 간격 상수는 스텝이 아니라 **이터** 기준이다
# (`my_selfplay.SNAPSHOT_EVERY_IT`, `my_resume.EVERY_IT`).  스텝 단위로 남은 것은
# `my_network.TOTAL_STEPS` 하나뿐이라 그것만 손으로 맞춘다.
N_RUNNERS = 28


# "subproc" 는 러너를 별도 프로세스로 띄운다.  JSBSim 은 C++ 계산이라 한 프로세스
# 안에서는 직렬로 돌 수밖에 없다 -- DummyVecEnv 의 for 문이 그것이다.
VEC = "subproc"





@dataclass(frozen=True)
class Spawn:
    """한 판의 초기 조건."""

    range_m: tuple[float, float] = (1500.0, 4000.0)
    heading_cone_deg: float = 90.0
    own_speed_kt: tuple[float, float] = (300.0, 600.0)
    foe_speed_kt: float = 325.0
    alt_ft: float = 20_000.0
    foe_turn_deg_s: tuple[float, float] = (1.0, 5.0)
    # "circular" 는 상대 주위 임의 방위, "abeam" 은 좌우로 나란히 -- 서로의
    # 3/9 라인에 놓고 기수는 정반대.  아래 셋은 abeam 전용.
    #
    # 🔴 **대회 스폰은 abeam 이다.**  교수님이 스폰을 지금 학습 상태(`ABEAM`)로
    # 쓴다고 했다 (사용자 확인, 2026-09-21).  이 주석이 전에 "circular 가 채점이
    # 쓰는 배치" 라고 적고 있었고, 그걸 믿고 학습 환경 승률(92 %)이 부풀려졌다고
    # 잘못 결론냈다가 되돌렸다.  아래 기본값 "circular" 는 **클래스 기본값일 뿐**이고
    # 학습·대회는 `ABEAM` 을 쓴다 (`ABEAM = Spawn(layout="abeam")`).
    layout: str = "circular"
    separation_m: float = 609.6             # 2000 ft
    heading_jitter_deg: float = 10.0        # fair.py:63
    # "arena" -- 교수님 기말 배틀 (`templates/project_wvr/config.yaml`, 2026-11-16) 그대로:
    # 빨강 (-5 km, 0) 북향, 파랑 (+5 km, 0) 남향, 둘 다 450 kt 를 한 배수 U(0.9, 1.1) 로, 기수 +-10 도.
    arena_x_m: float = 5000.0
    arena_speed_kt: float = 450.0
    arena_speed_frac: float = 0.10


DEFAULT_SPAWN = Spawn()

#: 학습 판의 제한시간 [초].  교수님 기말 배틀은 **120 초** -- 교수님 코드(`DuelEnv.t_max`, 4083282)와
#: 같다 (수업에서 120 또는 180 이라 했고 사용자 판단 120, 2026-11-17).  끝나면 남은 체력으로 승패.
TRAIN_T_MAX = 120.0

#: 대회(AIPilot) 배치.  좌우 2000 ft (`fair.py:82` 의 abeam 머지를 좁힌 것).
ABEAM = Spawn(layout="abeam")
#: 교수님 기말 배틀 배치 (`templates/project_wvr/config.yaml`).
ARENA = Spawn(layout="arena")
#: 학습 · 맞대결이 쓰는 배치.  GPU 엔진(`gpu/combat.BatchEngine`)도 이것을 따른다.
TRAIN_SPAWN = ARENA


#: 고도 띠 실격 (교수님 `project_wvr` 규칙, `config.yaml altitude_band_ft: 1000`).  GPU 엔진은
#: `gpu/combat.ALT_BAND_FT` 가 같은 값을 쓴다 (같은 환경변수).  0 이면 끈다
ALT_REF_FT = 20_000.0
ALT_BAND_FT = float(os.environ.get("AIRCOMBAT_ALT_BAND_FT", "1000"))
#: 기총 피해 (12-01 밤 교수님 대회 규칙): 조준 x 후방 (`templates/project_wvr/arena.aim_aspect_rate`) -- 교수님 `AimAspectCombat` 을
#: 그대로 쓴다.  `AIRCOMBAT_DAMAGE=flat` 이면 옛 학습 규칙 (고정 0.33 /s).  GPU `gpu/combat.AIM_ASPECT_DEFAULT` 와 같은 환경변수
AIM_ASPECT = os.environ.get("AIRCOMBAT_DAMAGE", "aimaspect").strip().lower() in ("aimaspect", "aim_aspect", "match")
#: 시간초과는 남은 체력으로 가른다 (교수님 말씀, 2026-11-17).  GPU `gpu/combat.TIMEOUT_BY_HEALTH` 와 같은 환경변수
TIMEOUT_BY_HEALTH = os.environ.get("AIRCOMBAT_TIMEOUT_BY_HEALTH", "1") != "0"


def _aim_aspect_combat():
    """교수님 `templates/project_wvr/arena.py` 의 `AimAspectCombat` (조준 x 후방 피해)."""
    import sys
    from pathlib import Path
    d = str(Path(__file__).resolve().parent.parent / "templates" / "project_wvr")
    if d not in sys.path:
        sys.path.insert(0, d)
    import arena
    return arena.AimAspectCombat


class Task(TASK):
    """스폰을 `Spawn`에서 읽는 태스크."""

    spawn: Spawn = DEFAULT_SPAWN
    selfplay: bool = False
    #: 셀프플레이 판마다 50 % 로 두 기체의 시작 조건을 맞바꾼다 (2026-09-16).
    #: ABEAM 은 좌석이 대칭이 아니다 -- 학습자는 늘 서쪽·북향·300~600 kt, 상대는
    #: 동쪽·남향·325 kt.  λ 비교 맞대결에서 같은 정책이 red 로 74 % 이기고 blue 로는
    #: 37 % (시간초과 58 %) 였다.  좌석을 바꾸는 대신 시작 조건을 바꾸는 것은
    #: `seat="blue" == seat="red" with the starting geometry swapped`
    #: (`wvr/envs/base.py:320-323`, 거울 대칭 오차 0.0) 이라 같은 효과이고, 기록·관측
    #: 경로가 좌석을 몰라도 되기 때문이다.  `my_h2h.py` 는 좌석을 직접 바꾸므로 끈다.
    swap_seats: bool = True
    #: 이번 판에 맞바꿨나.  판 기록(`episodes_*.jsonl` 의 `swapped`)에 남는다.
    swapped: bool = False

    def __init__(self, *a, spawn: Spawn | None = None, selfplay: bool = False,
                 t_max: float | None = None, **kw):
        if spawn is not None:
            self.spawn = spawn
        self.selfplay = selfplay
        if t_max is not None:
            self.t_max = float(t_max)      # 인스턴스에만.  클래스 기본값은 채점용이다
        if AIM_ASPECT:
            self.flat_damage = None        # `Combat` 이 여기서 읽는다 (교수님 `ArenaEnv` 와 같은 길)
        super().__init__(*a, **kw)
        if AIM_ASPECT:
            # 교수님 `arena.AimAspectCombat` 그대로 -- 기체를 다시 싣지 않게 클래스만 바꾼다 (교수님 코드와 같은 방법)
            self._combat.__class__ = _aim_aspect_combat()

    def verdict(self, c):
        """셀프플레이면 결투 판정(`DuelEnv.verdict`)을 쓴다.

        원본 `CircularTargetEnv` 는 기본 판정이라 **상대 체력부터** 보므로, 같은 틱에
        둘 다 0 이 되면 `kill` 이다 (`wvr/envs/base.py:429-432`).  Circler 는 조준을
        안 하니 문제가 없었지만 셀프플레이 상대는 쏜다 -- 2026-09-16 실행에서 격추로
        기록된 52 판 중 7 판이 내 체력 0 이었고, 보상은 온전한 승리(+1)였다.
        결투 판정은 둘 다 죽거나 살아남은 쪽 체력이 0.02 이하면 `mutual` 이다.
        """
        ended, won, reason = (DuelEnv.verdict(self, c) if self.selfplay
                              else super().verdict(c))
        if ended and reason == "timeout" and TIMEOUT_BY_HEALTH:
            # 남은 체력이 많은 쪽이 이긴다, 같으면 무승부 (시간초과 그대로)
            h_me, h_op = c.health[self.seat], c.health[self.foe_seat]
            if h_me > h_op:
                return True, True, "kill"
            if h_me < h_op:
                return True, False, "died"
        if ended or not ALT_BAND_FT:
            return ended, won, reason
        # 고도 띠 실격 -- 교수님 `templates/project_wvr/arena.py` `ArenaEnv.verdict` 와 같은 순서
        out = {s: abs(c.ac[s].state.h_ft - ALT_REF_FT) > ALT_BAND_FT for s in ("red", "blue")}
        if out[self.seat] and out[self.foe_seat]:
            return True, False, "mutual"
        if out[self.seat]:
            return True, False, "died"
        if out[self.foe_seat]:
            return True, True, "kill"
        return False, None, ""

    def sample(self, rng):
        """한 판을 뽑는다.  `circular.py:73-90`과 rng 소비 순서가 같다."""
        s = self.spawn
        if s.layout == "abeam":
            return self._abeam(rng, s)
        if s.layout == "arena":
            return self._arena(rng, s)
        r = rng.uniform(*s.range_m)
        bearing = rng.uniform(-math.pi, math.pi)
        bx, by = r * math.sin(bearing), r * math.cos(bearing)
        toward_foe = math.atan2(-bx, -by)
        cone = math.radians(s.heading_cone_deg)
        psi = toward_foe + rng.uniform(-cone, cone)
        ic = Initial(
            "circular",
            ((bx, by), (0.0, 0.0)),
            (math.degrees(psi), 0.0),
            (rng.uniform(*s.own_speed_kt), s.foe_speed_kt),
            (s.alt_ft, s.alt_ft),
        )
        return self._maybe_swap(rng, ic, self._foe_for(rng, s))

    def _arena(self, rng, s):
        """교수님 기말 배틀 배치 (`project_wvr/arena.initial` 과 같은 규칙).

        빨강 (-x, 0) 북향, 파랑 (+x, 0) 남향, 기수는 각자 +-`heading_jitter_deg`, 속도는 둘 다
        `arena_speed_kt` 에 **한 배수** U(1 - frac, 1 + frac).  배치가 대칭이라 맞바꾸기는 반반이다.
        """
        j = s.heading_jitter_deg
        f = rng.uniform(1.0 - s.arena_speed_frac, 1.0 + s.arena_speed_frac)
        v = s.arena_speed_kt * f
        ic = Initial(
            "arena",
            ((-s.arena_x_m, 0.0), (+s.arena_x_m, 0.0)),
            (0.0 + rng.uniform(-j, j), 180.0 + rng.uniform(-j, j)),
            (v, v),
            (s.alt_ft, s.alt_ft),
        )
        foe = self._foe_for(rng, s)
        self.swapped = False
        if self.selfplay and self.swap_seats and rng.random() < 0.5:
            sw = lambda pair: (pair[1], pair[0])                    # noqa: E731
            ic = Initial(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
            self.swapped = True
        return ic, foe

    def _abeam(self, rng, s):
        """좌우로 나란한 배치.  `fair.py:82-108` 을 `separation_m` 으로 좁힌 것.

        서쪽 기체는 북(0도), 동쪽 기체는 남(180도) -- 기수는 정반대이고 서로가
        상대의 3/9 라인에 앉는다.  누구도 상대를 보고 있지 않으니 먼저 돌려야 한다.

        동/서로 놓는다.  남/북으로 놓으면 두 기체가 서로 다른 위도에 앉아
        같은 문제가 아니게 된다 -- `fair.py:92-99` 가 측정해 둔 함정이다.

        `fair.py` 는 이 배치를 10,000 m 로 쓴다.  2,000 m 에서는 200 판이 전부
        무승부였기 때문인데(선회 반경 1,070 m 짜리 원 둘이 서로의 선회 안으로
        못 들어간다), 우리 609.6 m 는 그 반경 안쪽이라 해당되지 않는다.
        """
        j = s.heading_jitter_deg
        ic = Initial(
            "abeam",
            ((-0.5 * s.separation_m, 0.0), (+0.5 * s.separation_m, 0.0)),
            (0.0 + rng.uniform(-j, j), 180.0 + rng.uniform(-j, j)),
            (rng.uniform(*s.own_speed_kt), s.foe_speed_kt),
            (s.alt_ft, s.alt_ft),
        )
        return self._maybe_swap(rng, ic, self._foe_for(rng, s))

    #: 두 기체의 초기 조건을 맞바꿀 확률.  바꾸면 학습자가 **불리한 쪽**(325 kt 고정)을
    #: 받는다 -- ABEAM 은 좌석이 대칭이 아니라 안 바꾼 쪽이 300~600 kt 를 받는다.
    #:
    #: 0.5 -> 0.7 (2026-09-16 19:30).  절반씩 봤는데도 불리한 쪽만 못 배웠다.  ace 상대
    #: 맞대결에서 유리한 좌석은 80 % 로 BC 와 같은데(80 %), 불리한 좌석은 8 % 로 BC 의
    #: 24 % 에 한참 못 미쳤다.  전체 44승 50패의 적자가 전부 거기서 난다.  유리한 좌석은
    #: 보상을 얻기 쉬워 학습이 그쪽으로 쏠리므로, 어려운 쪽에 시간을 더 준다.
    SWAP_P = 0.7

    def _maybe_swap(self, rng, ic, foe):
        """셀프플레이면 `SWAP_P` 로 두 기체의 위치·기수·속도·고도를 맞바꾼다.

        난수는 상대를 고른 **뒤에** 뽑는다 -- 그 앞의 소비 순서(배치, 선회율)를 그대로 둔다.
        """
        self.swapped = False
        if self.selfplay and self.swap_seats and rng.random() < self.SWAP_P:
            sw = lambda pair: (pair[1], pair[0])
            ic = Initial(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
            self.swapped = True
        return ic, foe

    def _foe_for(self, rng, s):
        """상대 한 명.  셀프플레이면 풀에서, 아니면 `Circler`.

        rng 소비 순서를 배치와 무관하게 맞추려고 선회율은 풀을 쓰든 안 쓰든 뽑는다.
        """
        rate = rng.uniform(*s.foe_turn_deg_s)
        if rng.random() < 0.5:
            rate = -rate
        if not self.selfplay:
            return Circler(rate)
        # 지연 임포트여야 한다 -- `my_selfplay` 가 `my_observation` 을 거쳐 이 모듈로
        # 돌아온다.  채점 경로는 selfplay=False 라 이 줄에 닿지 않는다.
        import my_selfplay
        return my_selfplay.foe(self, rng, rate)


def make_task(spawn: Spawn | None = None, seed: int | None = None,
              selfplay: bool = False, t_max: float | None = None) -> Task:
    """설정이 반영된 태스크 환경 하나."""
    return Task(action_mode=ACTION_MODE, seed=seed, spawn=spawn,
                selfplay=selfplay, t_max=t_max)
'''),
    ('my_observation', r'''"""관측 설계 -- 49차원."""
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
'''),
    ('my_observation_v2', r'''"""관측 v2 -- 의 "좌표계에 담은 벡터" 구조를 우리 규칙으로 옮기고, 서버 9 값에서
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
'''),
    ('my_observation_v3', r'''"""관측 v3 -- v2 343 칸을 **그대로(순서 불변)** 두고 뒤에 46 칸을 붙인 것.  389 차원.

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
'''),
    ('my_observation_v8', r'''"""관측 판 8 = 판 3 관측(389 칸)과 같고 고도 칸 두 개(나 · 상대)만 다르다 (2026-11-19, 사용자 결정).

판 3 · 6 · 7: tanh((고도 - 19,000 ft) / 1,000 ft) -- 아래 실격선 근처가 가장 가파르다.
판 8:         clamp((고도 - 19,000 ft) / 2,000 ft, 0, 1) -- 고도 띠(20,000 +- 1,000 ft) 를 0 ~ 1 직선으로.
몸통 · 가공 칸 · 특권은 판 6 과 같다 (`my_network.V8Policy`).
"""
from my_observation_v3 import *  # noqa: F401,F403
from my_observation_v3 import DIM, NAMES  # noqa: F401
import my_observation_v3 as _V3

VERSION = 3          # 계산 경로는 판 3 그대로 (`gpu/fused_obs` 가 version 3 커널을 쓴다)


class State(_V3.State):
    alt_linear = True
'''),
    ('my_observation_v9', r'''"""관측 판 9 -- 판 8 (정책 입력 420 칸) 이 담은 정보를 100 칸 이하의 합성 칸으로 다시 짠 것.

설계 · 칸 표 · 검증 숫자는 `docs/관측_판9_설계.md`.  여기는 CPU 참조 구현이다.

    정책 입력   `DIM` 칸 (`NAMES`)                 -- `State()(obs)` 가 낸다
    가치망 전용 `PRIV_DIM` 칸 (`PRIV_NAMES`)        -- 학습 엔진만 채운다, CPU 는 0 (`with_priv`)

## 원칙

  * **좌표계는 하나** -- 내 기수 수평 좌표계 (x 내 수평 기수, y 오른쪽, z 아래).  같은 벡터를 좌표계 6 개로
    되풀이하지 않는다.  상대가 나를 보는 방위 두 칸만 상대 기수 수평 좌표계다 (꼬리를 잡혔는지 바로 읽힌다).
  * **기말 환경이 주는 39 채널을 그대로 쓴다** -- 각속도 p · q · r, 하중배수 nx · ny · nz, 체력, 조준 유지 시간,
    남은 시간은 차분 · 재구성 대신 채널의 실제 값이다.
  * **각도는 한 번만** -- 감기는 각 (뱅크, 상대 기수 방위) 만 sin · cos 쌍, 나머지는 좌표 성분이나 눈금 하나.
  * **고도 · 상승률 · G 는 선형 눈금** -- "몇 초 뒤 고도" 가 칸들의 선형 결합으로 나온다.
  * **명령 칸은 오토파일럿이 실제로 반응하는 눈금** -- 교수님 오토파일럿은 `뱅크 목표 = clip(20 x 기수 오차,
    +-최대 뱅크)` 라 기수 오차 약 4 도부터는 전부 최대 뱅크다.  기수 명령은 4 도 눈금 (뱅크 목표 비율), 속도 명령은
    5 kt 눈금 (스로틀이 끝에 붙는 오차) 으로 넣는다 -- 행동 격자가 9 칸이든 잘게 자른 격자 (`my_actions`) 든
    같은 칸으로 읽힌다.  상대 명령 추정도 세 값으로 자르지 않은 연속값이다.
  * **기억은 꼭 필요한 만큼** -- 2 초 평균 (상대 기동 · 조준 추세), 8 · 30 초 평균 (원 선회 · 교착), 시계 2 개.

## 계산은 판 8 `State` 를 안에 들고 재사용한다

검증이 끝난 식 (무기 모델 리드각, 조준 시계, 선회 원, 최근접, 등가속 예측, 상대 행동 추정, 긴 기억) 을 다시 쓰지
않는다 -- 안의 판 8 `State` 가 한 스텝 돌고, 판 9 는 그 결과 (389 칸의 이름 붙은 값, 기하 `g`, 누적) 와 39 채널에서
칸을 만든다.  계약은 판 8 과 같다: `State()(obs)` 한 스텝 한 번, `note_action(a)` 는 그 다음 · 행동을 넘기기 전에
한 번, 새 판은 위치 점프로 스스로 감지 (`new_episode`), `reset()`.

`note_action(a)` 는 판 8 과 같은 것을 받는다 -- 교수님 9 칸 번호, 또는 `[-1, 1]` 두 칸 배열 (continuous 모드,
x 30 도 · x 20 kt).  잘게 자른 격자의 칸 번호는 `my_actions.unit_table()[칸]` 으로 풀어 넘긴다.  도 · kt 값을 바로
알릴 때는 `note_deltas(기수 변화 [deg], 속도 변화 [kt])`.
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.wvr import obs as O

import my_observation_v2 as V2
import my_observation_v3 as V3
import my_observation_v8 as V8
from my_observation_v2 import WEZ_CONE_DEG, heading_frame

VERSION = 9
FT_M = 0.3048
KT_MS = 0.514444

# ---------------------------------------------------------------- 눈금
#
# 실측은 교수님 엔진 판 기록 (1,152 판 154 만 스텝, `tools_obs9/record.py`) 의 분위수다
# (`docs/관측_판9_설계.md` 4 절, `tools_obs9/stats.py`).

#: 고도 띠 [ft].  (고도 - 20,000) / 1,000 -- 아래 실격선 -1, 위 실격선 +1.  선형.
ALT_CENTER_FT = 20000.0
ALT_BAND_FT = 1000.0
#: 상승률 [m/s].  선형, / 100 (실측 0.1 ~ 99.9 % -89 ~ +70, 최저 -176 -- 그림자 다이브.  출력은 +-1.5 에서 자른다).
#: 고도 칸과 둘 다 선형이라 "t 초 뒤 고도 띠 위치 = alt + climb x (t x 100 / 304.8)" 가 선형 결합이다.
CLIMB_REF_MS = 100.0
#: 롤 각속도 p [rad/s] tanh (실측 최대 3.4), 피치 각속도 q [rad/s] 선형 (실측 최대 0.59).
P_REF = 1.5
Q_REF = 0.6
#: 선회율 (기수 방위 변화율) [rad/s].  tanh, 0.25 rad/s = 14.3 deg/s 가 0.76 (당기는 순간 q 가 튀어 0.5 를 넘는다).
TURN_REF = 0.25
#: 하중배수.  ny 선형 / 1.5 (실측 최대 1.44), nz 선형 / 8 (실측 -3.9 ~ 7.6).
NY_REF = 1.5
NZ_REF = 8.0
#: 낼 수 있는 선회율 [deg/s] (`my_observation_v3.turn_rate_deg_s`, 300 ~ 650 kt 에서 8.4 ~ 12.8).
TURN_MAX_REF_DPS = 13.0
#: 비에너지 변화율 Ps [m/s].  tanh.
PS_REF_MS = 150.0
#: 시선 각속도 [rad/s].  tanh.  1,000 m 에서 가로 상대속도 150 m/s 가 0.15.
LOS_RATE_REF = 0.15
#: 원뿔 여유 = (30 도 - 리드각) / 60 도.  원뿔 끝 0, 정조준 +0.5, 리드각 90 도 넘으면 -1.
CONE_REF_DEG = 60.0
#: 남은 시간 [s] / 120 (기말 배틀 제한 시간).
T_REF_S = 120.0
#: 오토파일럿 기수 고리의 비례 이득 (`aircombat_gym/core/control/autopilot.py` `k_psi`, 수동 동기 --
#: `tools_obs9/check.py` 가 같은지 본다).  뱅크 목표 = clip(K_PSI x 기수 오차, +-최대 뱅크).
K_PSI = 20.0
#: 기수 명령 눈금 [deg] -- 뱅크 목표가 끝에 붙는 변화량 (20 x 4 = 80 도).  1 도 0.25, 2.5 도 0.625, 3.5 도 0.875,
#: 4 도 이상 1.  속도 명령 눈금 [kt] -- 스로틀 (0.45 + 0.1 x 오차) 이 끝에 붙는 변화량.
ACT_HDG_REF_DEG = 4.0
ACT_SPD_REF_KT = 5.0
#: 상대 추력 - 항력 추정 [m/s^2] 의 눈금.  tanh.  판 3 추정기가 +-2 를 문턱으로 쓴다 (2 가 0.46).
OPP_THRUST_REF = 4.0

_I8 = {n: i for i, n in enumerate(V8.NAMES)}


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------- 칸 이름
#
# 묶음 (이름, 칸들).  순서가 관측 인덱스다.

_AIRCRAFT = ("speed", "alt", "climb", "roll_sin", "roll_cos", "pitch", "alpha", "beta",
             "p", "q", "turn_rate", "ny", "nz", "ps", "turn_max")

GROUPS = (
    ("기하", (
        "range", "range_rate",
        "los_x", "los_y", "los_z",
        "los_rate_az", "los_rate_el",
        "opp_hdg_cos", "opp_hdg_sin",
        "me_from_opp_x", "me_from_opp_y",
        "lead_offset", "energy_diff",
    )),
    ("나", tuple(f"own_{n}" for n in _AIRCRAFT)),
    ("상대", tuple(f"opp_{n}" for n in _AIRCRAFT)),
    ("무기 · 판정", (
        "hp_own", "hp_opp",
        "track_own", "track_opp",
        "cone_own", "cone_opp",
        "since_wez_own", "since_wez_opp",
        "t_remaining",
    )),
    ("전술", (
        "t_point_own", "t_point_opp",
        "t_cpa", "d_cpa",
        "pred2_dist", "pred2_x", "pred2_y",
        "in_his_circle", "he_in_my_circle", "circle_bearing", "circle_ahead",
        "lift_align", "lift_side",
    )),
    ("내 명령", (
        "cmd_bank", "cmd_heading_err", "cmd_speed_err",
        "act1_hdg", "act1_spd", "act2_hdg", "act2_spd",
        "act_mean_hdg", "act_mean_spd",
    )),
    ("상대 명령 추정", (
        "opp_cmd_bank", "opp_cmd_thrust",
        "opp_cmd_bank_mean", "opp_cmd_thrust_mean",
    )),
    ("기억", (
        "mem2_opp_nz", "mem2_opp_turn",
        "mem2_ata_rate_own", "mem2_ata_rate_opp",
        "mem2_los_rate", "mem2_ps_own", "mem2_ps_opp",
        "lmem8_range", "lmem30_range", "lmem30_range_rate",
        "lmem8_ata_own", "lmem30_ata_own", "lmem8_ata_opp", "lmem30_ata_opp",
        "los_turn_net", "los_turn_abs",
    )),
)

NAMES = tuple(n for _g, ns in GROUPS for n in ns)
DIM = len(NAMES)
assert len(set(NAMES)) == DIM
assert DIM <= 100, DIM

#: 판 첫 스텝에 **정확히 0** 인 칸 (이력이 필요한 값) -- 직전 수, 상대 명령 추정, 시계, 기억.
FIRST_ZERO_IDX = tuple(NAMES.index(n) for n in NAMES
                       if n.startswith(("act", "opp_cmd_", "since_wez_", "mem2_", "lmem", "los_turn_")))

#: 가치망 전용 특권 칸 -- 정책 입력에 세지 않는다.  학습 엔진의 참값이고 CPU (채점 · 맞대결) 에서는 0 이다.
#: 버퍼 배치는 [정책 `DIM` | 특권 `PRIV_DIM`], 정책망은 앞 `DIM` 칸만 받는다.  눈금은 내 명령 칸과 같다
#: (기수 변화 / 4 도 · 속도 변화 / 5 kt 를 +-1 로 자름, 목표 오차는 `cmd_*` 와 같은 식).
PRIV_NAMES = (
    tuple(f"priv_opp_act{k}_{ch}" for k in range(1, 6) for ch in ("hdg", "spd"))
    + ("priv_opp_cmd_bank", "priv_opp_cmd_heading_err", "priv_opp_cmd_speed_err", "priv_opp_alt_cmd_err")
)
PRIV_DIM = len(PRIV_NAMES)


def with_priv(x: np.ndarray) -> np.ndarray:
    """정책 입력 `DIM` 칸 뒤에 특권 칸 (0) 을 붙인 학습 버퍼 한 줄."""
    return np.concatenate((np.asarray(x, dtype=np.float32), np.zeros(PRIV_DIM, dtype=np.float32)))


# ---------------------------------------------------------------- 본체

class _Core(V8.State):
    """판 8 `State` 그대로 -- 이번 스텝의 기하 `g` 와, 자르기 전의 상대 명령 추정을 남겨 둔다."""

    g: dict | None = None

    def reset(self) -> None:
        super().reset()
        #: 상대 명령 추정 (행 0 = t-2 스텝): [명령 뱅크 / 최대 뱅크, 추력 - 항력 m/s^2].  판 3 추정기가
        #: {-1, 0, +1} 로 자르기 전의 값이다 (`my_observation_v3.State._accumulate3` 의 `b` 와 `_prev_s`).
        self.opp_cmd = np.zeros((V3.OPP_HIST_LEN, 2))

    def _accumulate3(self, g: dict, first: bool) -> None:
        if not first:
            est = (0.0, 0.0)
            if self.steps >= 2:
                phi = math.degrees(float(g["prot"][0]))
                p = V3._wrap180(phi - self._prev_phi) / self.dt
                mb = V3.max_bank_deg(g["speed_opp"] / KT_MS, -float(g["pp"][2]) / FT_M)
                est = ((phi + V3.EST_T1_S * p + V3.EST_T2_S2 * (p - self._prev_p) / self.dt) / mb, self._prev_s)
            self.opp_cmd[1:] = self.opp_cmd[:-1].copy()
            self.opp_cmd[0] = est
        super()._accumulate3(g, first)

    def _vector(self, g: dict, v1: np.ndarray) -> np.ndarray:
        self.g = g
        return super()._vector(g, v1)


class State:
    """39 개 원시 채널 -> 정책 입력 `DIM` 칸 (float32, fp16 반올림, NaN · inf 없음)."""

    dim = DIM
    version = VERSION
    #: 내는 칸의 이름 (순서 = 출력 인덱스)
    names = NAMES

    def __init__(self, dt: float | None = None, t_max: float | None = None):
        self.core = _Core(dt=dt, t_max=t_max)
        self.dt = self.core.dt
        self.new_episode = False

    def reset(self) -> None:
        """새 교전.  누적을 전부 버린다."""
        self.core.reset()
        self.new_episode = False

    def note_action(self, action) -> None:
        """고른 행동을 알린다 (오토파일럿 목표 추적 + 행동 이력).  `__call__` 다음에 한 번."""
        self.core.note_action(action)

    def note_deltas(self, dh_deg: float, dv_kt: float) -> None:
        """고른 행동을 값으로 알린다 -- 기수 변화 [deg], 속도 변화 [kt] (교수님 continuous 해석과 같은 float32 곱)."""
        self.core.note_action(np.array([dh_deg / V2.HIST_HDG_REF_DEG, dv_kt / V2.HIST_SPD_REF_KT], dtype=np.float32))

    def __call__(self, obs) -> np.ndarray:
        x8 = self.core(obs)
        self.new_episode = self.core.new_episode
        v = self._features(O.unpack(obs), self.core.g, x8)
        o = np.array([v[n] for n in self.names], dtype=np.float64)
        o = np.nan_to_num(o, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(o, -1.5, 1.5, out=o)
        return o.astype(np.float16).astype(np.float32)

    # -- 한 기체의 운동 (39 채널의 실제 각속도 · 하중배수) -------------------------

    @staticmethod
    def _kin(d: dict, tag: str, n: np.ndarray, v_ned: np.ndarray, x8) -> dict:
        phi, th = float(d[f"{tag}_phi"]), float(d[f"{tag}_theta"])
        p, q, r = float(d[f"{tag}_p"]), float(d[f"{tag}_q"]), float(d[f"{tag}_r"])
        nx, ny, nz = float(d[f"{tag}_nx"]), float(d[f"{tag}_ny"]), float(d[f"{tag}_nz"])
        spd = max(1.0, float(np.linalg.norm(v_ned)))
        cth = math.cos(th)
        # 기수 방위 변화율 (3-2-1 오일러): psi_dot = (q sin phi + r cos phi) / cos theta
        psidot = (q * math.sin(phi) + r * math.cos(phi)) / max(abs(cth), 0.05) * (1.0 if cth >= 0.0 else -1.0)
        # 비력 (nx, ny, -nz) [g] 의 속도 방향 성분 -> Ps = v (f . v_hat)
        vb = n @ v_ned
        fv = (nx * float(vb[0]) + ny * float(vb[1]) - nz * float(vb[2])) / spd
        return {
            f"{tag}_speed": float(x8[_I8[f"{tag}_speed"]]),
            f"{tag}_alt": (float(d[f"{tag}_h"]) / FT_M - ALT_CENTER_FT) / ALT_BAND_FT,
            f"{tag}_climb": float(d[f"{tag}_vz"]) / CLIMB_REF_MS,
            f"{tag}_roll_sin": math.sin(phi), f"{tag}_roll_cos": math.cos(phi),
            f"{tag}_pitch": math.sin(th),
            f"{tag}_alpha": float(x8[_I8[f"alpha_{tag}"]]), f"{tag}_beta": float(x8[_I8[f"beta_{tag}"]]),
            f"{tag}_p": math.tanh(p / P_REF), f"{tag}_q": q / Q_REF,
            f"{tag}_turn_rate": math.tanh(psidot / TURN_REF),
            f"{tag}_ny": ny / NY_REF, f"{tag}_nz": nz / NZ_REF,
            f"{tag}_ps": math.tanh(spd * fv / PS_REF_MS),
            f"{tag}_turn_max": V3.turn_rate_deg_s(spd / KT_MS, float(d[f"{tag}_h"]) / FT_M) / TURN_MAX_REF_DPS,
        }

    # -- 전 칸 ---------------------------------------------------------------

    def _features(self, d: dict, g: dict, x8: np.ndarray) -> dict:
        c = self.core
        x = lambda name: float(x8[_I8[name]])                      # noqa: E731  판 8 의 이름 붙은 값
        v: dict[str, float] = {}

        # --- 기하: 내 기수 수평 좌표계 ---
        u, r, dp, dv = g["u"], g["r"], g["dp"], g["dv"]
        los = heading_frame(float(g["orot"][2])) @ u
        om = np.cross(dp, dv) / max(r * r, 1e-6)                    # 시선 각속도 벡터 (NED) [rad/s]
        ch = max(math.hypot(float(u[0]), float(u[1])), 1e-3)
        el_rate = -(float(om[0]) * float(u[1]) - float(om[1]) * float(u[0])) / ch
        dpsi = float(g["prot"][2]) - float(g["orot"][2])
        me = heading_frame(float(g["prot"][2])) @ (-u)
        v.update({
            "range": x("range"), "range_rate": x("range_rate"),
            "los_x": float(los[0]), "los_y": float(los[1]), "los_z": float(los[2]),
            "los_rate_az": math.tanh(float(om[2]) / LOS_RATE_REF),
            "los_rate_el": math.tanh(el_rate / LOS_RATE_REF),
            "opp_hdg_cos": math.cos(dpsi), "opp_hdg_sin": math.sin(dpsi),
            "me_from_opp_x": float(me[0]), "me_from_opp_y": float(me[1]),
            "lead_offset": x("v1_lead_offset"), "energy_diff": x("energy_diff"),
        })

        # --- 나 · 상대 ---
        v.update(self._kin(d, "own", g["n_own"], g["ov"], x8))
        v.update(self._kin(d, "opp", g["n_opp"], g["pv"], x8))

        # --- 무기 · 판정 (39 채널의 실제 체력 · 조준 시간) ---
        v.update({
            "hp_own": float(d["own_health"]), "hp_opp": float(d["opp_health"]),
            "track_own": math.tanh(float(d["own_track_time"])),
            "track_opp": math.tanh(float(d["opp_track_time"])),
            "cone_own": _clip((WEZ_CONE_DEG - g["lead_own"]) / CONE_REF_DEG),
            "cone_opp": _clip((WEZ_CONE_DEG - g["lead_opp"]) / CONE_REF_DEG),
            "since_wez_own": x("since_wez_own"), "since_wez_opp": x("since_wez_opp"),
            "t_remaining": float(d["t_remaining"]) / T_REF_S,
        })

        # --- 전술 합성 (판 8 의 검증된 값) ---
        v.update({
            "t_point_own": x("t_point_own"), "t_point_opp": x("t_point_opp"),
            "t_cpa": x("t_cpa"), "d_cpa": x("d_cpa"),
            "pred2_dist": x("pred2_dist"), "pred2_x": x("pred2_hdg_x"), "pred2_y": x("pred2_hdg_y"),
            "in_his_circle": x("v1_in_his_circle"), "he_in_my_circle": x("v1_he_in_my_circle"),
            "circle_bearing": x("v1_circle_bearing"), "circle_ahead": x("v1_circle_ahead"),
            "lift_align": x("lift_align"), "lift_side": x("lift_side"),
        })

        # --- 내 명령: 오토파일럿 목표 오차와 직전 수들 (기수 4 도 · 속도 5 kt 눈금) ---
        yaw, v_kt = c._now
        cpsi, cv = c._cmd if c._cmd is not None else c._now
        e_hdg = (cpsi - yaw + 180.0) % 360.0 - 180.0
        mb = V3.max_bank_deg(v_kt, float(d["own_h"]) / FT_M)
        act = np.clip(c.hist / (ACT_HDG_REF_DEG, ACT_SPD_REF_KT), -1.0, 1.0)      # (10, 2), 행 0 = 직전 수
        v.update({
            "cmd_bank": _clip(K_PSI * e_hdg / mb),
            "cmd_heading_err": x("cmd_heading_err"), "cmd_speed_err": x("cmd_speed_err"),
            "act1_hdg": float(act[0, 0]), "act1_spd": float(act[0, 1]),
            "act2_hdg": float(act[1, 0]), "act2_spd": float(act[1, 1]),
            "act_mean_hdg": float(act[:, 0].mean()), "act_mean_spd": float(act[:, 1].mean()),
        })

        # --- 상대 명령 추정 (판 3 추정기의 자르기 전 값, 행 0 = t-2 스텝) ---
        ob = np.clip(c.opp_cmd[:, 0], -1.0, 1.0)
        ot = np.tanh(c.opp_cmd[:, 1] / OPP_THRUST_REF)
        v.update({
            "opp_cmd_bank": float(ob[0]), "opp_cmd_thrust": float(ot[0]),
            "opp_cmd_bank_mean": float(ob.mean()), "opp_cmd_thrust_mean": float(ot.mean()),
        })

        # --- 기억 ---
        v.update({
            "mem2_opp_nz": x("mem2_opp_nz"), "mem2_opp_turn": x("mem2_opp_turn"),
            "mem2_ata_rate_own": x("mem2_ata_rate_own"), "mem2_ata_rate_opp": x("mem2_ata_rate_opp"),
            "mem2_los_rate": x("mem2_los_rate_right"),
            "mem2_ps_own": x("mem2_ps_own"), "mem2_ps_opp": x("mem2_ps_opp"),
            "lmem8_range": x("lmem8_range"), "lmem30_range": x("lmem30_range"),
            "lmem30_range_rate": x("lmem30_range_rate"),
            "lmem8_ata_own": x("lmem8_ata_own"), "lmem30_ata_own": x("lmem30_ata_own"),
            "lmem8_ata_opp": x("lmem8_ata_opp"), "lmem30_ata_opp": x("lmem30_ata_opp"),
            "los_turn_net": x("los_turn_net"), "los_turn_abs": x("los_turn_abs"),
        })
        return v
'''),
    ('my_observation_v11', r'''"""관측 판 11 (11-30 계획 T4-2 · T4-3 · T5-2) -- 판 9 의 94 칸 뒤에 14 칸.  CPU (제출 · 맞대결) 판, 배치판은 `gpu/obs_v11.py`.

판 9 `State` 를 그대로 돌리고 (`my_observation_v9`), 원시 39 채널과 판 9 가 남긴 상대 명령 추정으로 아래 14 칸을 붙인다.
학습 버퍼 배치는 판 9 와 같다: [관측 108 | 가치망 특권 14] (특권 칸은 판 9 그대로).

    # 고도 (T4-3) -- 첫 교차 승패의 88 % 를 가르는 +-150 ft 고도 차를 고해상도로, 고도 띠 실격선까지 여유를 선 가까이에서 촘촘히
    94  dalt_fine      tanh((상대 고도 - 내 고도) [ft] / 200)          + 상대가 위
    95  own_band_lo    tanh((내 고도 - 19,000 ft) / 300)               아래 실격선까지
    96  own_band_hi    tanh((21,000 ft - 내 고도) / 300)               위 실격선까지
    97  opp_band_lo    tanh((상대 고도 - 19,000 ft) / 300)             상대를 아래 실격선으로 몰 수 있나
    # 경계 (T4-2) -- 경기장 반경 50 km.  판정에는 쓰이지 않는다 (docs/앞으로의_계획_1130.md 3 부 1)
    98  own_bnd        tanh((50 km - 원점에서 내 거리) / 10 km)
    99  opp_bnd        tanh((50 km - 원점에서 상대 거리) / 10 km)
    100 ctr_x          경기장 중심 방향의 앞 성분 (내 기수 수평 좌표계)
    101 ctr_y          오른쪽 성분                                    좌우 반전에서 부호 반대
    # 여러 시간 척도의 상대 명령 (T5-2) -- 판 9 의 상대 명령 추정 (자르기 전 값, `opp_cmd_bank` 와 같은 식) 의 1 · 4 · 10 초 전
    102 opp_cmd_bank_1s   103 opp_cmd_thrust_1s   104 opp_cmd_bank_4s   105 opp_cmd_thrust_4s   106 opp_cmd_bank_10s   107 opp_cmd_thrust_10s
                   판 시작 뒤 그만큼 지나지 않았으면 0.  뱅크 칸은 좌우 반전에서 부호 반대

`k` 초 전 = 이번 호출을 포함해 판 안에서 `k x 20 + 1` 번째 전 호출의 값 (배치판의 고리 버퍼와 같은 규칙).
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.wvr import obs as O

import my_observation_v9 as V9

VERSION = 11
ARENA_R_M = 50_000.0
BND_REF_M = 10_000.0
DALT_REF_FT = 200.0
BAND_LO_FT, BAND_HI_FT, BAND_REF_FT = 19_000.0, 21_000.0, 300.0
#: 상대 명령 이력에서 꺼내는 시차 [스텝] -- 1 · 4 · 10 초 (20 Hz)
LAGS = (20, 80, 200)
HIST_LEN = LAGS[-1] + 1

EXTRA = ("dalt_fine", "own_band_lo", "own_band_hi", "opp_band_lo", "own_bnd", "opp_bnd", "ctr_x", "ctr_y") + tuple(
    f"opp_cmd_{c}_{s}" for s in ("1s", "4s", "10s") for c in ("bank", "thrust"))
NAMES = V9.NAMES + EXTRA
DIM = len(NAMES)
PRIV_NAMES = V9.PRIV_NAMES
PRIV_DIM = V9.PRIV_DIM
FIRST_ZERO_IDX = getattr(V9, "FIRST_ZERO_IDX", None)
with_priv = V9.with_priv


def extra_cells(d: dict, lagged) -> np.ndarray:
    """원시 채널 dict (`O.unpack`) 와 시차별 상대 명령 추정 [(뱅크, 추력 - 항력), ...] -> 14 칸 (float64, 자르기 전)."""
    h0, h1 = d["own_h"] / V9.FT_M, d["opp_h"] / V9.FT_M
    r0 = math.hypot(d["own_x"], d["own_y"])
    r1 = math.hypot(d["opp_x"], d["opp_y"])
    if r0 > 1.0:
        rel = math.atan2(-d["own_x"], -d["own_y"]) - d["own_psi"]
        cx, cy = math.cos(rel), math.sin(rel)
    else:
        cx, cy = 1.0, 0.0
    out = [math.tanh((h1 - h0) / DALT_REF_FT),
           math.tanh((h0 - BAND_LO_FT) / BAND_REF_FT), math.tanh((BAND_HI_FT - h0) / BAND_REF_FT),
           math.tanh((h1 - BAND_LO_FT) / BAND_REF_FT),
           math.tanh((ARENA_R_M - r0) / BND_REF_M), math.tanh((ARENA_R_M - r1) / BND_REF_M), cx, cy]
    for b, s in lagged:
        out += [min(1.0, max(-1.0, b)), math.tanh(s / V9.OPP_THRUST_REF)]
    return np.asarray(out, dtype=np.float64)


class State(V9.State):
    """39 개 원시 채널 -> 정책 입력 108 칸 (float32, fp16 반올림)."""

    dim = DIM
    version = VERSION
    names = NAMES

    def reset(self) -> None:
        super().reset()
        self._oc: list = []

    def __call__(self, obs) -> np.ndarray:
        if not hasattr(self, "_oc"):
            self._oc = []
        # 판 9 `State.__call__` 그대로 -- 칸 이름만 판 9 의 94 칸 (`self.names` 는 108 칸이라)
        x8 = self.core(obs)
        self.new_episode = self.core.new_episode
        v = self._features(O.unpack(obs), self.core.g, x8)
        x9 = np.array([v[n] for n in V9.NAMES], dtype=np.float64)
        x9 = np.nan_to_num(x9, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(x9, -1.5, 1.5, out=x9)
        x9 = x9.astype(np.float16).astype(np.float32)
        if self.new_episode:
            self._oc = []
        self._oc.append(self.core.opp_cmd[0].copy())
        if len(self._oc) > HIST_LEN:
            del self._oc[0]
        n = len(self._oc)
        lagged = [tuple(self._oc[-1 - k]) if n > k else (0.0, 0.0) for k in LAGS]
        e = extra_cells(O.unpack(obs), lagged)
        e = np.nan_to_num(e, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(e, -1.5, 1.5, out=e)
        return np.concatenate((x9, e.astype(np.float16).astype(np.float32)))
'''),
    ('my_observation_v13', r'''"""관측 판 13 (12-02 사용자) -- 판 11 의 108 칸 뒤에 "이 판이 대회 다섯 출발 중 어느 것인가" 7 칸.  CPU (제출 · 맞대결) 판,
배치판은 `gpu/obs_v13.py`.

판의 **첫 관측** 위치 · 기수로 출발을 하나 고르고 판 끝까지 그대로 둔다 -- 정책이 출발마다 다른 전술을 익히게 (사용자
"스폰 1 ~ 5 번을 두고 첫 시작 위치로 어디인지, 그 번호마다 오버피팅").  학습 버퍼 배치는 판 11 과 같다:
[관측 115 | 가치망 특권 14].

    108 spawn_abeam_w      나란히 -- 서쪽에서 출발 (교수님 빨강 자리: 서쪽 5 km 북쪽 향함)
    109 spawn_abeam_e      나란히 -- 동쪽에서 출발 (빨강 · 파랑 자리가 바뀐 쪽: 동쪽 5 km 남쪽 향함)
    110 spawn_chase_behind 추격 -- 내가 뒤 (쫓는다)
    111 spawn_chase_ahead  추격 -- 내가 앞 (쫓긴다)
    112 spawn_headon       정면
    113 spawn_other        그 외 (바둑판 · 아무 데서나)
    114 spawn_side         나란히일 때 상대가 내 오른쪽 +1 · 왼쪽 -1, 나머지 0.  좌우 반전에서 부호 반대

나란히는 서 · 동 어느 쪽이든 내 눈에 보이는 상황 (상대가 오른쪽 10 km, 반대 방향) 이 같다 -- 그래도 사용자 요청대로 자리 둘을
따로 둔다.  분류는 수평 기하만 쓴다 (거리 · 상대 방위 · 기수 차) -- 문턱이 넓어 교수님 흔들림 (기수 +-10 도, 위치 0) 과 우리
학습 흔들림 (위치 +-300 m) 에서 갈리지 않는다.
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.wvr import obs as O

import my_observation_v11 as V11

VERSION = 13
EXTRA = ("spawn_abeam_w", "spawn_abeam_e", "spawn_chase_behind", "spawn_chase_ahead", "spawn_headon", "spawn_other",
         "spawn_side")
NAMES = V11.NAMES + EXTRA
DIM = len(NAMES)
PRIV_NAMES = V11.PRIV_NAMES
PRIV_DIM = V11.PRIV_DIM
FIRST_ZERO_IDX = V11.FIRST_ZERO_IDX
with_priv = V11.with_priv

#: 출발 분류 문턱 -- 나란히 · 정면은 10 km, 추격은 2 km
FAR_LO_M, FAR_HI_M = 7_000.0, 13_000.0
NEAR_LO_M, NEAR_HI_M = 800.0, 3_500.0
BEAM_TOL_DEG = 35.0            # | |상대 방위| - 90 | 가 이 안이면 옆
OPP_HDG_DEG = 145.0            # | 기수 차 | 가 이 밖이면 반대 방향
SAME_HDG_DEG = 35.0            # | 기수 차 | 가 이 안이면 같은 방향
AHEAD_DEG = 45.0               # 상대 방위가 이 안이면 앞, 180 - 이것 밖이면 뒤
HEADON_DEG = 35.0              # 정면: 상대가 내 기수 이 안 · 나도 상대 기수 이 안
N_CLASS = 6
DEG = 180.0 / math.pi


def _wrap(a: float) -> float:
    """[-pi, pi] -- atan2(sin, cos) (배치판과 같은 식)."""
    return math.atan2(math.sin(a), math.cos(a))


def classify(ox: float, oy: float, opsi: float, fx: float, fy: float, fpsi: float) -> tuple[int, float]:
    """내 (x, y, psi) 와 상대 (x, y, psi) -> (출발 번호 0 ~ 5, 상대 쪽 +-1 / 0)."""
    dx, dy = fx - ox, fy - oy
    r = math.sqrt(dx * dx + dy * dy)
    brg = _wrap(math.atan2(dx, dy) - opsi) * DEG               # 상대 방위, + 오른쪽
    rel = abs(_wrap(fpsi - opsi) * DEG)                        # 기수 차
    me = abs(_wrap(math.atan2(-dx, -dy) - fpsi) * DEG)          # 상대 기수에서 본 내 방위
    far = FAR_LO_M < r < FAR_HI_M
    near = NEAR_LO_M < r < NEAR_HI_M
    if far and abs(abs(brg) - 90.0) < BEAM_TOL_DEG and rel > OPP_HDG_DEG:
        return (0 if ox < 0.0 else 1), (1.0 if brg >= 0.0 else -1.0)
    if near and rel < SAME_HDG_DEG and abs(brg) < AHEAD_DEG:
        return 2, 0.0
    if near and rel < SAME_HDG_DEG and abs(brg) > 180.0 - AHEAD_DEG:
        return 3, 0.0
    if far and abs(brg) < HEADON_DEG and me < HEADON_DEG:
        return 4, 0.0
    return 5, 0.0


def spawn_cells(d: dict) -> np.ndarray:
    """원시 채널 dict (`O.unpack`) -> 7 칸 float32 (원-핫 6 + 상대 쪽)."""
    k, side = classify(d["own_x"], d["own_y"], d["own_psi"], d["opp_x"], d["opp_y"], d["opp_psi"])
    out = np.zeros(N_CLASS + 1, dtype=np.float32)
    out[k] = 1.0
    out[N_CLASS] = side
    return out


class State(V11.State):
    """39 개 원시 채널 -> 정책 입력 115 칸 (float32, fp16 반올림 -- 새 7 칸은 0 · +-1 이라 그대로)."""

    dim = DIM
    version = VERSION
    names = NAMES

    def reset(self) -> None:
        super().reset()
        self._sp = None

    def __call__(self, obs) -> np.ndarray:
        x = super().__call__(obs)
        if self.new_episode or getattr(self, "_sp", None) is None:
            self._sp = spawn_cells(O.unpack(obs))
        return np.concatenate((x, self._sp))
'''),
]


def _install():
    """실은 소스를 원래 모듈 이름으로 `sys.modules` 에 올린다 (서로 `import my_observation_v2 as V2` 처럼 부른다)."""
    for name, src in _SOURCES:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "_SUBMISSION", False):
            continue
        mod = types.ModuleType(name)
        mod.__file__ = __file__
        mod._SUBMISSION = True
        sys.modules[name] = mod
        exec(compile(src, f"<submission {name}>", "exec"), mod.__dict__)


_install()

from aircombat_gym.core.aircraft import DECISION_HZ   # noqa: E402
from aircombat_gym.wvr import obs as _O               # noqa: E402

import my_observation as _V1      # noqa: E402
import my_observation_v2 as _V2   # noqa: E402
import my_observation_v8 as _V8   # noqa: E402
import my_observation_v9 as _V9   # noqa: E402
import my_observation_v11 as _V11  # noqa: E402
import my_observation_v13 as _V13  # noqa: E402


class StateV2:
    """관측 판 2 (343 칸) + 가치망 특권 18 칸 (0), fp16 반올림 -- `my_network.policy_input` 과 같다."""

    def __init__(self):
        self.obs = _V2.State()
        self._pad = np.zeros(_NET.PRIV_DIM, dtype=np.float32)

    def __call__(self, obs) -> np.ndarray:
        x = np.concatenate((np.asarray(self.obs(obs), dtype=np.float32), self._pad))
        return x.astype(np.float16).astype(np.float32)

    def note_action(self, a) -> None:
        self.obs.note_action(a)


class StateV8:
    """관측 판 8 + 뒤 칸 (특권 18 · 39 채널 가공 25 · 양력 예산 6), fp16 반올림 -- 단독 판 8 제출과 같다."""

    def __init__(self):
        self.obs = _V8.State()
        self.extra = ExtraV5(8)

    def __call__(self, obs) -> np.ndarray:
        x = self.obs(obs)
        x = np.concatenate((np.asarray(x, dtype=np.float32), self.extra(obs, self.obs.new_episode)))
        return x.astype(np.float16).astype(np.float32)

    def note_action(self, a) -> None:
        self.obs.note_action(a)


class StateV9:
    """관측 판 9 · 11 · 13 + 가린 특권 칸 (0) -- 단독 판 9 · 11 · 13 제출과 같다."""

    def __init__(self, mod):
        self.obs = mod.State()
        self._pad = np.zeros(_V9.PRIV_DIM, dtype=np.float32)

    def __call__(self, obs) -> np.ndarray:
        return np.concatenate((self.obs(obs), self._pad))

    def note_action(self, a) -> None:
        self.obs.note_action(a)


def make_state(version: int):
    v = int(version)
    if v == 2:
        return StateV2()
    if v == 8:
        return StateV8()
    return StateV9({9: _V9, 11: _V11, 13: _V13}[v])


class Route:
    """판 첫 관측의 출발 갈래 -- 0 나란히 (그 밖 출발 포함) · 1 추격 쫓음 · 2 추격 쫓김 · 3 정면.

    분류는 판 13 관측의 출발 칸 (`spawn_cells`, 판 13 출발별 머리와 같은 칸 2 · 3 · 4).  새 판은 내 위치가
    한 스텝에 5 x V_REF x dt 보다 크게 튈 때 (관측 `State` 들의 새 판 문턱과 같은 식)."""

    def __init__(self):
        self.lim = 5.0 * _V1.V_REF_MS * (1.0 / DECISION_HZ)
        self.prev = None
        self.k = 0
        self.cells = None

    def __call__(self, obs) -> int:
        d = _O.unpack(obs)
        p = _V2.State._plane(d, "own")[0]
        if self.prev is None or float(np.linalg.norm(p - self.prev)) > self.lim:
            self.cells = _V13.spawn_cells(d)
            c = self.cells
            self.k = 1 if c[2] > 0.5 else 2 if c[3] > 0.5 else 3 if c[4] > 0.5 else 0
        self.prev = p
        return self.k

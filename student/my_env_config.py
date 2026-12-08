"""env 환경설정 -- 태스크, 스폰, 러너."""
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

#: 다른 대회 배치.  좌우 2000 ft (`fair.py:82` 의 abeam 머지를 좁힌 것).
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

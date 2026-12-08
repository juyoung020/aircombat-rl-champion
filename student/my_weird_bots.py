"""처음 보는 이상한 전략 봇 (2026-11-21) -- 학부생 대회에서 나올 법한 굳은 · 이상한 행동을 흉내 낸 스크립트 상대.

`import my_weird_bots` 만 하면 교수님 `baselines.BY_NAME` 에 이름이 더해진다 (원본 파일은 안 고친다).
`my_h2h` · `my_gauntlet` 에서 `--opp runner=runner` 처럼 바로 쓴다.  전부 수평 (고도 명령 0), 행동은 격자
(기수 +-30 도 · 속도 +-20 kt) 라 교수님 환경 그대로 돈다.

    runner      상대를 꼬리 쪽에 두고 최고 속도로 도망만 (무승부 노림)
    staller     속도를 줄이고 한쪽으로 계속 돈다 (느린 선회 고집)
    randomer    1~3 초마다 아무 격자 행동이나 (훈련 덜 된 정책)
    weaver      상대 쪽으로 가며 3 초마다 좌우로 꺾는다 (지그재그)
    lagger      상대 뒤 30 도를 겨누며 2 km 를 유지 (따라만 다님)
    hider       60 초 도망 뒤 추격 (시간 끌다 막판 공격)
    breaker     위협받으면 공격자 쪽으로 꺾어 정면으로, 아니면 추격 (방어 선회형)
"""
from __future__ import annotations

import math

import numpy as _np

from aircombat_gym.wvr import baselines as _B
from aircombat_gym.wvr.baselines import BY_NAME, CORNER_KT, DV, TURN, Bot, DECISION_HZ


def _away(info) -> float:
    """상대를 꼬리에 두는 쪽으로 (시선의 반대)."""
    a = info["ata_signed"]
    want = a - math.copysign(math.pi, a) if abs(a) > 1e-6 else math.pi
    return _B._snap(math.degrees(want) * 4.0, TURN)


class Runner(Bot):
    name = "runner"

    def act(self, info, obs=None):
        return (_away(info), DV, 0.0)


class Staller(Bot):
    name = "staller"

    def reset(self):
        self.side = 1.0

    def act(self, info, obs=None):
        return (self.side * TURN, -DV if info["own_speed"] > 330.0 else 0.0, 0.0)


class Randomer(Bot):
    name = "randomer"

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else _np.random.default_rng()

    def reset(self):
        self.hold, self.a = 0, (0.0, 0.0, 0.0)

    def act(self, info, obs=None):
        if self.hold <= 0:
            self.hold = int(DECISION_HZ * self.rng.uniform(1.0, 3.0))
            self.a = (float(self.rng.choice([-TURN, 0.0, TURN])), float(self.rng.choice([-DV, 0.0, DV])), 0.0)
        self.hold -= 1
        return self.a


class Weaver(Bot):
    name = "weaver"

    def reset(self):
        self.k = 0

    def act(self, info, obs=None):
        self.k += 1
        if (self.k // int(3 * DECISION_HZ)) % 2 == 0:
            side = 1.0
        else:
            side = -1.0
        if abs(info["ata_signed"]) > math.radians(60):          # 너무 벗어나면 다시 상대 쪽
            return (self._turn(info["ata_signed"]), DV, 0.0)
        return (side * TURN, DV if info["own_speed"] < CORNER_KT else 0.0, 0.0)


class Lagger(Bot):
    name = "lagger"

    def act(self, info, obs=None):
        a = info["ata_signed"]
        lag = a - math.copysign(math.radians(30), a)              # 상대 뒤쪽을 겨눈다
        dv = DV if info["range"] > 2500 else (-DV if info["range"] < 1500 else 0.0)
        return (self._turn(lag), dv, 0.0)


class Hider(Bot):
    name = "hider"

    def reset(self):
        self.k = 0

    def act(self, info, obs=None):
        self.k += 1
        if self.k < 60 * DECISION_HZ:
            return (_away(info), DV, 0.0)
        return (self._turn(info["ata_signed"]), DV if info["own_speed"] < CORNER_KT else 0.0, 0.0)


class Breaker(Bot):
    name = "breaker"

    def act(self, info, obs=None):
        threatened = info["range"] < 3000.0 and info["aa"] > math.radians(120.0)
        if threatened:                                           # 공격자 쪽으로 꺾어 정면 교차로
            return (self._turn(info["ata_signed"], gain=10.0), 0.0, 0.0)
        return (self._turn(info["ata_signed"]), DV if info["own_speed"] < CORNER_KT else 0.0, 0.0)


WEIRD = (Runner, Staller, Randomer, Weaver, Lagger, Hider, Breaker)
for _c in WEIRD:
    BY_NAME.setdefault(_c.name, _c)


class BreakTurn(Bot):
    """시험용 (11-22): 계속 한쪽으로 최대 선회 + 가속 -- 꼬리 잡혔을 때 브레이크 선회로 고도가 얼마나 빠지나."""
    name = "breakturn"

    def act(self, info, obs=None):
        return (TURN, DV, 0.0)


class Reverser(Bot):
    """시험용 (11-22): 1.5 초마다 좌우 최대 선회 반전 + 가속 -- 관전 통찰의 '반전으로 통제 하강' 매크로."""
    name = "reverser"

    def reset(self):
        self.k = 0

    def act(self, info, obs=None):
        self.k += 1
        side = 1.0 if (self.k // int(1.5 * DECISION_HZ)) % 2 == 0 else -1.0
        return (side * TURN, DV, 0.0)


for _c in (BreakTurn, Reverser):
    BY_NAME.setdefault(_c.name, _c)


import my_bt  # noqa: E402,F401  -- 룰베이스 BT (`bt`) 도 같은 이름표에 더한다 (my_h2h · my_gauntlet 이 이 모듈만 임포트한다)
import my_bt2  # noqa: E402,F401  -- 룰베이스 BT v2 (`bt2`)
import my_bt3  # noqa: E402,F401  -- 룰베이스 BT v3 (`bt3`)
import my_bt4  # noqa: E402,F401  -- 룰베이스 BT v4 (`bt4`)
import my_holdout_bots  # noqa: E402,F401  -- 성역 홀드아웃 규칙 봇 (`hb_*`, 11-30 T2-1, 평가 전용)

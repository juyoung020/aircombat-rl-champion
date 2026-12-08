"""성역 홀드아웃 규칙 봇 (11-30 계획 T2-1) -- **학습에 절대 넣지 않는** 평가 전용 상대.

`import my_holdout_bots` 로 교수님 `baselines.BY_NAME` 에 이름이 더해진다 (`my_weird_bots` 가 임포트한다).
CPU (교수님 환경 · `my_h2h` · `my_buckets`) 에만 있다 -- GPU 학습의 룰베이스 좌석 (`gpu/script_bots`) 은 bt2 · bt3 · bt4 만 알아
이 봇들이 학습 상대로 섞여 들어갈 길이 없다.  출력은 연속 델타 (기수 +-30 도 · 속도 +-20 kt, 고도 0) -- 봇은 늘 파랑 좌석이다.

    hb_low    저고도 선착형 -- bt4 의 강하 접근을 `dive_f` 값으로 고정 (크게 비껴 내려가 낮게 오래 머문다).
              학습의 bt4 는 기본 `hunt` (`DIVE_V`) 라 이 값 묶음과는 붙어 본 적이 없다
    hb_flee   순수 도주형 -- 상대를 꼬리에 두고 최고 속도.  4 km 안으로 들어오면 시선에 직각 (빔) 으로 꺾고,
              상대가 내 정면 15 도 · 1.5 km 안에 들어올 때만 겨눈다 (무피해 무승부를 노리는 꼴)
    hb_late   지연 선회형 -- 25 도 비껴 정면으로 들어와 교차를 지나도 5 초를 곧게 날다가 반대쪽으로 최대 선회, 그 뒤 리드 추격
    hb_boom   고에너지 붐앤줌형 -- 늘 가속.  상대가 앞 40 도 · 3 km 안일 때만 리드로 한 번 지나가며 쏘고,
              지나치면 6 초 벌린 뒤 얕은 선회 (기수 델타 3.5 도 = 뱅크 약 70 도) 로 돌아온다 -- 에너지를 지킨다
"""
from __future__ import annotations

import math

from aircombat_gym.wvr.baselines import BY_NAME, Bot, DECISION_HZ

TURN, DV = 30.0, 20.0


def _steer(err_rad: float, gain: float = 4.0, cap: float = TURN) -> float:
    """오차 각 -> 기수 델타 [도] (연속, +-cap).  0 이면 아주 작은 값 -- 0 은 '목표 유지' 라 지금 기수를 잡지 못한다."""
    d = max(-cap, min(cap, math.degrees(err_rad) * gain))
    return d if abs(d) > 1e-3 else 1e-3


def _away(ata_signed: float) -> float:
    """상대를 꼬리에 두는 쪽 각 (시선의 반대)."""
    return ata_signed - math.copysign(math.pi, ata_signed) if abs(ata_signed) > 1e-6 else math.pi


class HoldoutLow(Bot):
    name = "hb_low"

    def reset(self):
        import my_bt4
        self.bt = my_bt4.RuleBT4(tactic="dive_f")

    def act(self, info=None, obs=None):
        if not hasattr(self, "bt"):
            self.reset()
        dh, dv = self.bt.act(obs)
        return (float(dh), float(dv), 0.0)


class HoldoutFlee(Bot):
    name = "hb_flee"

    def act(self, info=None, obs=None):
        a, r = info["ata_signed"], info["range"]
        if abs(a) < math.radians(15.0) and r < 1500.0:            # 상대가 정면 가까이 -- 그때만 겨눈다
            return (_steer(info["lead_signed"], 6.0), 0.0, 0.0)
        if r < 4000.0:                                            # 빔 -- 시선에 직각, 가까운 쪽으로
            beam = a - math.copysign(math.pi / 2.0, a)
            return (_steer(beam, 4.0), DV, 0.0)
        return (_steer(_away(a), 4.0), DV, 0.0)


class HoldoutLate(Bot):
    name = "hb_late"

    def reset(self):
        self.passed_k, self.k, self.side = None, 0, 1.0

    def act(self, info=None, obs=None):
        if not hasattr(self, "k"):
            self.reset()
        self.k += 1
        a, r, rr = info["ata_signed"], info["range"], info["range_rate"]
        if self.passed_k is None:
            if rr > 0.0 and r < 3000.0:                            # 교차를 지났다
                self.passed_k = self.k
                self.side = -1.0 if a > 0 else 1.0                 # 상대가 지나간 쪽의 반대로 돈다 (늦은 반전)
            else:
                off = a - self.side * math.radians(25.0)            # 상대를 25 도 비껴 둔다
                return (_steer(off, 4.0), DV if info["own_speed"] < 500.0 else 0.0, 0.0)
        if self.k - self.passed_k < 5 * DECISION_HZ:               # 5 초 곧게
            return (1e-3, DV, 0.0)
        if abs(a) > math.radians(60.0) and self.k - self.passed_k < 25 * DECISION_HZ:
            return (self.side * TURN, 0.0 if info["own_speed"] > 480.0 else DV, 0.0)
        return (_steer(info["lead_signed"], 5.0), DV if info["own_speed"] < 500.0 else 0.0, 0.0)


class HoldoutBoom(Bot):
    name = "hb_boom"

    def reset(self):
        self.mode, self.k, self.t0 = "IN", 0, 0

    def act(self, info=None, obs=None):
        if not hasattr(self, "mode"):
            self.reset()
        self.k += 1
        a, r, rr = info["ata_signed"], info["range"], info["range_rate"]
        if self.mode == "IN":
            if abs(a) < math.radians(40.0) and r < 3000.0:
                self.mode = "PASS"
            return (_steer(a, 3.0, cap=3.5), DV, 0.0)              # 얕게 휘어 들어온다 (에너지 유지)
        if self.mode == "PASS":
            if (rr > 0.0 and r < 2000.0) or abs(a) > math.radians(90.0):
                self.mode, self.t0 = "OUT", self.k
            return (_steer(info["lead_signed"], 6.0), DV, 0.0)
        if self.mode == "OUT":
            if self.k - self.t0 >= 6 * DECISION_HZ:
                self.mode = "IN"
            return (_steer(_away(a), 4.0, cap=3.5), DV, 0.0)
        return (1e-3, DV, 0.0)


HOLDOUT_BOTS = (HoldoutLow, HoldoutFlee, HoldoutLate, HoldoutBoom)
for _c in HOLDOUT_BOTS:
    BY_NAME.setdefault(_c.name, _c)

#: 성역 홀드아웃 v1 (11-30) -- 규칙 봇 4 + 학습 풀 (`hunt/s65/rivals`) 에 없는 다른 계보 모델 6.  모델은 경로 (zip), 봇은 이름
HOLDOUT_V1 = (
    "hb_low", "hb_flee", "hb_late", "hb_boom",
    "C:/aircombat-ab/hunt/s66/snaps/s66_it4000.zip",      # 관측 판 10 · 보상 판 11 계보 (s65 80,600 에서 갈라짐)
    "C:/aircombat-ab/hunt/s66/snaps/s66_it6500.zip",
    "C:/aircombat-ab/hunt/s66/snaps/s66_it9300.zip",
    "C:/aircombat-ab/hunt/h1/snaps/h1_2247.zip",          # 검증 상대 경쟁 이전 계보
    "C:/aircombat-ab/hunt/w256/snaps/w256_it2100.zip",    # 11-19 폭 비교 (처음부터)
    "C:/aircombat-ab/hunt/w128/snaps/w128_it5700.zip",
)

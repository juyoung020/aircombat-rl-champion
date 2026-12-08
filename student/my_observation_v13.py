"""관측 판 13 (12-02 사용자) -- 판 11 의 108 칸 뒤에 "이 판이 대회 다섯 출발 중 어느 것인가" 7 칸.  CPU (제출 · 맞대결) 판,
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

"""관측 판 11 (11-30 계획 T4-2 · T4-3 · T5-2) -- 판 9 의 94 칸 뒤에 14 칸.  CPU (제출 · 맞대결) 판, 배치판은 `gpu/obs_v11.py`.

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

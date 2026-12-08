"""배치 관측 판 11 (`my_observation_v11` 의 배치판) -- 판 9 의 94 칸 + 14 칸 = 108 칸.

판 9 `BatchState` 를 그대로 쓰고 (`snap` -> 판 8 호출 -> `post` -> `compose`), `post` 에서 상대 명령 추정 (판 9 `opp_cmd[:, 0]`)
을 판마다의 밀기 이력 (`_ring` (n, 201, 2), 행 0 = 이번 호출) 맨 앞에 밀고 `compose` 에서 20 · 80 · 200 번째 행 (1 · 4 · 10 초 전) 을 읽는다.
전역 쓰기 위치를 두지 않는다 -- 생성 커널 (`gpu/kgen`, 판 하나 = 스레드 하나) 에서 판마다 같은 식이 되게 (판 9 `opp_cmd` 와 같은 밀기).
판 시작 뒤 그만큼 지나지 않은 환경은 0 (`steps >= 시차`).
대조: `gpu/obs_v11_verify.py` (CPU `State` 대 배치판).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import my_observation_v11 as M11                             # noqa: E402
from gpu import obs_v9 as G9                                 # noqa: E402

M = M11
DIM = M11.DIM
NAMES = M11.NAMES
PRIV_DIM = M11.PRIV_DIM
VERSION = G9.VERSION
CORE_DIM = G9.CORE_DIM
TRUTH = G9.TRUTH
TRUTH_IDX = G9.TRUTH_IDX
_I8 = G9._I8
_HIST0 = G9._HIST0
M9 = G9.M9


def push_ring(ring, opp_cmd) -> None:
    """상대 명령 추정 이력 한 칸 밀기 -- 행 0 = 이번 호출 (`opp_cmd[:, 0]`, 판 9 `post` 뒤 값).  `val_cuda` 의 조립 커널 뒤에도 부른다."""
    ring.copy_(torch.cat((opp_cmd[:, :1].to(ring.dtype), ring[:, :-1]), dim=1))


def extras(S, ring, steps, dt) -> torch.Tensor:
    """판 11 의 뒤 14 칸 (B, 14) float32 -- `S` (B, 2, 9) 그 좌석 시점, `ring` 이력, `steps` 판 안 앞 호출 수."""
    n = S.shape[0]
    S = S.reshape(n, 2, 9).to(dt)
    h = S[..., 2] / M9.FT_M                                              # (B, 2) ft
    xy = S[..., :2]
    rr = torch.sqrt((xy * xy).sum(-1))                                   # (B, 2)
    rel = torch.atan2(-xy[:, 0, 0], -xy[:, 0, 1]) - S[:, 0, 5]
    far = rr[:, 0] > 1.0
    cx = torch.where(far, torch.cos(rel), torch.ones_like(rel))
    cy = torch.where(far, torch.sin(rel), torch.zeros_like(rel))
    cols = [torch.tanh((h[:, 1] - h[:, 0]) / M11.DALT_REF_FT),
            torch.tanh((h[:, 0] - M11.BAND_LO_FT) / M11.BAND_REF_FT),
            torch.tanh((M11.BAND_HI_FT - h[:, 0]) / M11.BAND_REF_FT),
            torch.tanh((h[:, 1] - M11.BAND_LO_FT) / M11.BAND_REF_FT),
            torch.tanh((M11.ARENA_R_M - rr[:, 0]) / M11.BND_REF_M),
            torch.tanh((M11.ARENA_R_M - rr[:, 1]) / M11.BND_REF_M), cx, cy]
    for k in M11.LAGS:                                                   # k 번 전 호출 -- 판 시작 뒤 그만큼 안 지났으면 0
        ok = (steps >= k).to(dt)
        cols.append(ring[:, k, 0].to(dt).clamp(-1.0, 1.0) * ok)
        cols.append(torch.tanh(ring[:, k, 1].to(dt) / M9.OPP_THRUST_REF) * ok)
    e = torch.stack(cols, 1).to(torch.float32)
    torch.nan_to_num(e, nan=0.0, posinf=1.0, neginf=-1.0, out=e)
    return e.clamp_(-1.5, 1.5)


class BatchState(G9.BatchState):
    """B 개 판의 판 11 관측.  호출은 판 8 의 389 칸, `compose` 가 108 칸 (판 9 94 칸 + 14 칸)."""

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32, hist_dtype=None):
        super().__init__(n, dt=dt, t_max=t_max, device=device, dtype=dtype, hist_dtype=hist_dtype)
        f = dict(device=self.device, dtype=dtype)
        #: 상대 명령 추정 이력 (n, HIST_LEN, 2), 행 0 = 이번 호출 -- `post` 가 한 칸씩 민다
        self._ring = torch.zeros(self.n, M11.HIST_LEN, 2, **f)
        self._o9 = torch.zeros(self.n, DIM, device=self.device, dtype=torch.float32)

    STATE = G9.BatchState.STATE + ("_ring",)

    def reset(self, mask=None) -> None:
        super().reset(mask)
        from gpu.obs_v2 import _as_bool
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        self._ring.mul_((~m).to(self.dtype)[:, None, None])

    def post(self, S) -> None:
        super().post(S)
        push_ring(self._ring, self.opp_cmd)

    def compose(self, S, x, pqr, nv, health, track, t_rem, cmd=None, out=None) -> torch.Tensor:
        o = self._o9 if out is None else out
        super().compose(S, x, pqr, nv, health, track, t_rem, cmd=cmd, out=o)
        o[:, G9.DIM:DIM].copy_(extras(S, self._ring, self.steps, self.dtype))   # 판 13 은 뒤에 출발 7 칸이 더 있다
        return o

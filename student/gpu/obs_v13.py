"""관측 판 13 배치판 -- 판 11 의 108 칸 + 출발 7 칸 (`my_observation_v13`).  판의 첫 호출 (`steps == 0`) 에 `S` 로 출발을 고르고
판 끝까지 그대로 둔다.  분류식은 CPU 판과 같은 식 (atan2 로 감싸기, 같은 문턱)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import my_observation_v13 as M13                             # noqa: E402
from gpu import obs_v11 as G11                               # noqa: E402

DIM = M13.DIM
NAMES = M13.NAMES
PRIV_DIM = M13.PRIV_DIM
PRIV_NAMES = M13.PRIV_NAMES
CORE_DIM = G11.CORE_DIM
N_SP = M13.N_CLASS + 1
DEG = 180.0 / math.pi


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def spawn_cells(S: torch.Tensor) -> torch.Tensor:
    """`S` (B, 2, 9) 그 좌석 시점 -> (B, 7) float32 (`my_observation_v13.spawn_cells` 의 배치판)."""
    ox, oy, opsi = S[:, 0, 0], S[:, 0, 1], S[:, 0, 5]
    fx, fy, fpsi = S[:, 1, 0], S[:, 1, 1], S[:, 1, 5]
    dx, dy = fx - ox, fy - oy
    r = torch.sqrt(dx * dx + dy * dy)
    brg = _wrap(torch.atan2(dx, dy) - opsi) * DEG
    abrg = torch.abs(brg)
    rel = torch.abs(_wrap(fpsi - opsi) * DEG)
    me = torch.abs(_wrap(torch.atan2(-dx, -dy) - fpsi) * DEG)
    far = (r > M13.FAR_LO_M) & (r < M13.FAR_HI_M)
    near = (r > M13.NEAR_LO_M) & (r < M13.NEAR_HI_M)
    beam = far & (torch.abs(abrg - 90.0) < M13.BEAM_TOL_DEG) & (rel > M13.OPP_HDG_DEG)
    same = near & (rel < M13.SAME_HDG_DEG)
    behind = ~beam & same & (abrg < M13.AHEAD_DEG)
    ahead = ~beam & same & (abrg > 180.0 - M13.AHEAD_DEG)
    head = ~beam & ~behind & ~ahead & far & (abrg < M13.HEADON_DEG) & (me < M13.HEADON_DEG)
    other = ~beam & ~behind & ~ahead & ~head
    west = ox < 0.0
    side = torch.where(brg >= 0.0, torch.ones_like(brg), -torch.ones_like(brg))
    cols = [beam & west, beam & ~west, behind, ahead, head, other]
    out = [c.to(torch.float32) for c in cols]
    out.append(torch.where(beam, side, torch.zeros_like(side)).to(torch.float32))
    return torch.stack(out, 1)


def spawn_update(bs, S: torch.Tensor) -> torch.Tensor:
    """판 첫 호출 행만 출발 칸을 새로 고르고 (`bs._sp`) 돌려준다.  `val_cuda` 의 조립 커널 뒤에도 부른다."""
    S = S.reshape(bs.n, 2, 9).to(bs.dtype)
    first = (bs.steps == 0)[:, None]
    bs._sp.copy_(torch.where(first, spawn_cells(S), bs._sp))
    return bs._sp


class BatchState(G11.BatchState):
    """B 개 판의 판 13 관측.  `compose` 가 115 칸 (판 11 108 칸 + 출발 7 칸)."""

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32, hist_dtype=None):
        super().__init__(n, dt=dt, t_max=t_max, device=device, dtype=dtype, hist_dtype=hist_dtype)
        #: 판의 출발 칸 (n, 7) -- 판 첫 호출에 정해진다
        self._sp = torch.zeros(self.n, N_SP, device=self.device, dtype=torch.float32)
        self._o9 = torch.zeros(self.n, DIM, device=self.device, dtype=torch.float32)

    STATE = G11.BatchState.STATE + ("_sp",)

    def compose(self, S, x, pqr, nv, health, track, t_rem, cmd=None, out=None) -> torch.Tensor:
        o = super().compose(S, x, pqr, nv, health, track, t_rem, cmd=cmd, out=out)
        o[:, G11.DIM:].copy_(spawn_update(self, S))
        return o

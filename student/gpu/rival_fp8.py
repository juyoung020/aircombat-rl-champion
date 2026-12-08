"""라이벌 묶음 (`league.RivalGroup`) 순전파를 **구성원마다 가중치 한 번만 읽게** (11-29).

칸이 2,888 개인데 구성원은 1,803 개라, 칸마다 쌓은 `baddbmm` 은 같은 가중치를 칸 수만큼 읽었다 (병목이 가중치 읽기다).
같은 구성원의 칸은 좌석표에서 이어 붙어 있으므로 (`League.seat_plan` 이 구성원 순서로 칸을 깐다) 구성원 u 의 행 구간
`[r0[u], r0[u] + rn[u])` 을 행 타일로 나눈 **(구성원, 행 타일) 짝**을 구성원 순서로 펴서 프로그램 축 0 (가장 빨리 바뀌는 축)
에 둔다 -- 같은 구성원 · 같은 출력 타일의 행 타일들이 잇달아 돌아 가중치 조각을 VRAM 에서 한 번 읽고 나머지는 L2 에서 읽는다
(전에는 행 타일이 가장 바깥이라 모든 구성원을 한 바퀴 돈 뒤 다시 읽었다 -- 묶음 가중치 1.7 GB > L2 48 MB).
첫 층은 정규화 `clamp((x - shift[u]) * scale[u])` 를 커널 안에서 (fp32, 같은 순서) 해서 행마다 펼친 표 · 원소별 커널 다섯을 없앤다.
정밀도는 bf16 가중치 · bf16 입력 · fp32 누적 (FP8 은 argmax 일치 76 ~ 85 % 라 버렸다).  끄기 `AIRCOMBAT_RIVAL_UNIQ=0`.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _layer(h_ptr, w_ptr, b_ptr, o_ptr, pu_ptr, pr_ptr, pe_ptr, sh_ptr, sc_ptr, N, KD,
           sh_m, sw_k, sw_d, so_m, CLIP,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TANH: tl.constexpr, RES: tl.constexpr,
           OUT_F32: tl.constexpr, NORM: tl.constexpr):
    p = tl.program_id(0)                      # (구성원, 행 타일) 짝 -- 구성원 순서
    pid_n = tl.program_id(1)
    u = tl.load(pu_ptr + p)
    rs = tl.load(pr_ptr + p)                  # 이 타일 첫 행 (전체 행 번호)
    re = tl.load(pe_ptr + p)                  # 이 구성원 끝 행 (전체, 미포함)
    rm = rs + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < re
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    wb = w_ptr + u.to(tl.int64) * sw_k
    for d0 in range(0, KD, BK):
        dd = d0 + rk
        dm = dd < KD
        a = tl.load(h_ptr + rm[:, None].to(tl.int64) * sh_m + dd[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
        if NORM:
            shv = tl.load(sh_ptr + u * KD + dd, mask=dm, other=0.0)
            scv = tl.load(sc_ptr + u * KD + dd, mask=dm, other=0.0)
            a = (a.to(tl.float32) - shv[None, :]) * scv[None, :]
            a = tl.minimum(tl.maximum(a, -CLIP), CLIP)
        w = tl.load(wb + dd[:, None] * sw_d + rn[None, :], mask=dm[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a.to(tl.bfloat16), w.to(tl.bfloat16))
    bb = tl.load(b_ptr + u * N + rn, mask=rn < N, other=0.0).to(tl.float32)
    y = acc + bb[None, :]
    if TANH:
        y = _tanh(y)
    om = mm[:, None] & (rn[None, :] < N)
    if RES:
        r = tl.load(h_ptr + rm[:, None].to(tl.int64) * sh_m + rn[None, :], mask=om, other=0.0).to(tl.float32)
        y = y + r
    if OUT_F32:
        tl.store(o_ptr + rm[:, None].to(tl.int64) * so_m + rn[None, :], y, mask=om)
    else:
        tl.store(o_ptr + rm[:, None].to(tl.int64) * so_m + rn[None, :], y.to(tl.bfloat16), mask=om)


class UniqBody:
    """`StackedActor` (구성원마다 한 벌, U 벌) + 행 구간표.  `logits(x (R, >= D))` -> `(R, 머리 칸)` fp32."""

    BM = 64

    def __init__(self, inner, r0, rn, row_u):
        self.inner = inner
        dev = inner.W[0].device
        pu, pr, pe = [], [], []
        for u, (a, c) in enumerate(zip(r0, rn)):
            for t in range(0, c, self.BM):
                pu.append(u); pr.append(a + t); pe.append(a + c)
        self.pu = torch.as_tensor(pu, dtype=torch.int32, device=dev)
        self.pr = torch.as_tensor(pr, dtype=torch.int32, device=dev)
        self.pe = torch.as_tensor(pe, dtype=torch.int32, device=dev)
        self.P = len(pu)
        self.row_u = torch.as_tensor(row_u, dtype=torch.long, device=dev)     # 행 -> 구성원 (연속 행동 표준편차용)
        self.U = len(r0)
        self.W = [w.contiguous() for w in inner.W]                             # (U, in, out) bf16
        self.b = [b.reshape(b.shape[0], -1).contiguous() for b in inner.b]     # (U, out)
        self.res = bool(inner.res)
        self.norm = inner.shift is not None
        if self.norm:
            self.sh = inner.shift.reshape(self.U, -1).float().contiguous()      # (U, D)
            self.sc = inner.scale.reshape(self.U, -1).float().contiguous()
            self.clip = float(inner.clip)
        else:
            self.sh = self.sc = self.b[0]                                       # 안 쓰는 자리
            self.clip = 0.0

    def logits(self, x):
        h = x if x.stride(-1) == 1 else x.contiguous()
        if not self.norm and h.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            h = h.float()
        R = h.shape[0]
        n_layers = len(self.W)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            last = i == n_layers - 1
            N, KD = w.shape[2], w.shape[1]
            o = torch.empty(R, N, device=h.device, dtype=torch.float32 if last else torch.bfloat16)
            BN = 32 if N <= 32 else 128
            _layer[(self.P, triton.cdiv(N, BN))](h, w, b, o, self.pu, self.pr, self.pe, self.sh, self.sc, N, KD,
                                                 h.stride(0), w.stride(0), w.stride(1), o.stride(0), self.clip,
                                                 BM=self.BM, BN=BN, BK=64, TANH=not last,
                                                 RES=(self.res and 0 < i < n_layers - 1), OUT_F32=last,
                                                 NORM=(i == 0 and self.norm), num_warps=4, num_stages=3)
            h = o
        return h

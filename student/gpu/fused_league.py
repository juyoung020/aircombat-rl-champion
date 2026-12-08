"""얼린 상대 좌석(`league.StackedActor`)의 순전파를 Triton 커널로 -- bf16 (선택 fp8).

`StackedActor.logits` 는 좌석 K 개(리그 48)의 actor 를 fp32 `baddbmm` 셋으로 돈다.  학습은
`allow_tf32=True` 라 실제로는 TF32 이고, tanh 두 번이 (K, m, 1024) fp32 활성값(268 MB)을
왕복한다.  여기서는 좌석 축을 grid 의 둘째 축으로 둔 **묶음 GEMM** 에 bias+tanh 를 에필로그로
합친다 (`fused_mlp` 와 같은 타일).  정규화(좌석마다 얼린 통계)도 커널 하나다.

    fused_league.attach(actor)      # actor.logits / actor.load 를 바꿔 끼운다 (인스턴스)

**상대의 행동 분포가 조금 바뀐다** (TF32 -> bf16 몸통).  학습자 자신의 ratio 와는 무관하다.
기본 켬 기준(TF32 대비 argmax 일치 >= 99.5 %, 평균 KL <= 1e-3, 실제 롤아웃 상태)을 재서
넘었다: 실제 v2 체크포인트 5 개 x 48 좌석, 20 시점 x 65,472 행에서 **일치 99.85 %, KL 5.5e-8**
(TF32 자신이 fp32 와 KL 7e-10), `act()` 8.13 -> 2.8 ms.  끄기 `AIRCOMBAT_FUSED_LEAGUE=0`.
v1 상대(정규화 버퍼 없음)는 원래 경로로 돈다.

v3 상대 (1024 x 4 + 잔차, `StackedActor.res`) 는 같은 bf16 커널을 층마다 부르고 둘째 층부터 에필로그가
잔차를 더한다 (`RES`: C = R + tanh(A B^T + b)).  FP8 몸통 스위치(`AIRCOMBAT_LEAGUE_FP8`)는 v2 두 층
전용이다 -- v3 는 켜도 bf16 로 돈다 (기본 끔, 기준 미달이라 스위치로만 남긴 것).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

BF16 = torch.bfloat16
F8 = torch.float8_e4m3fn

#: 🔴 얼린 상대 몸통을 **FP8 e4m3** 로 (블랙웰 sm_120 텐서코어, bf16 의 두 배 처리량).
#: 상대의 행동 분포가 bf16 판보다 조금 더 바뀐다 -- 기본 켬 기준(TF32 대비 argmax 일치 >= 99.5 %,
#: 평균 KL <= 1e-3, 실제 v2 체크포인트 · 실제 롤아웃 상태)을 재서 정한다.  `AIRCOMBAT_LEAGUE_FP8=1`.
#:   층 0 입력  정규화 관측 [-clip, clip] -> 고정 스케일 448/clip (amax 패스 없음)
#:   층 1 입력  tanh 출력 [-1, 1]         -> 고정 스케일 448 -- 층 0 에필로그가 바로 e4m3 로 쓴다
#:   가중치     출력 뉴런(행)마다 스케일 (load 때 한 번)
#:   머리       그대로 (bf16 입력, TF32 점곱) -- 9 칸이라 싸고, logits 의 마지막 반올림을 안 늘린다
#: 값: "0" 끔 (기본) / "l1" 둘째 층만 (1024x1024, 몸통 FLOPs 의 74 %) / "all" 두 층 다.
FP8 = {"1": "l1"}.get(os.environ.get("AIRCOMBAT_LEAGUE_FP8", "0"),
                      os.environ.get("AIRCOMBAT_LEAGUE_FP8", "0"))
if FP8 not in ("0", "l1", "all"):
    raise ValueError(f"AIRCOMBAT_LEAGUE_FP8={FP8!r} -- 0 / l1 / all")

#: 버려지는 좌석(ace -- 행동을 ace 봇이 덮는다, 고정 정책 v2 -- 따로 쌓은 v2 묶음이 덮는다)의
#: 몸통을 건너뛴다 (`actor.skip`, 리그가 채운다).  끄기 `AIRCOMBAT_LEAGUE_SKIP_ACE=0`.
SKIP_ACE = os.environ.get("AIRCOMBAT_LEAGUE_SKIP_ACE", "1") != "0"


@triton.jit
def _tanh(x):
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _bmm_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, M, N, K,
                sab, sam, sak, sbb, sbn, sbk, scb, scm, scn, sbias,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
                TANH: tl.constexpr, F32DOT: tl.constexpr, OUT_Q: tl.constexpr = 0.0,
                skip_ptr=None, SKIP: tl.constexpr = 0, r_ptr=None, RES: tl.constexpr = False):
    """좌석마다 C[s] = epi(A[s] @ B[s]^T + bias[s]).  s = program_id(1).

    RES 면 C[s] = R[s] + tanh(...) (v3 잔차 -- R 은 C 와 같은 stride).

    SKIP 1: skip[s] 인 좌석은 곧장 끝난다 (출력 안 씀).  SKIP 2: 그 좌석 출력은 0 (머리 -- 버려질
    logits 가 유한해야 표본 뽑기가 안 깨진다)."""
    pid = tl.program_id(0)
    s = tl.program_id(1)
    if SKIP == 1:
        if tl.load(skip_ptr + s) != 0:
            return
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    if SKIP == 2:
        if tl.load(skip_ptr + s) != 0:
            c0 = c_ptr + s * scb + rm[:, None] * scm + rn[None, :] * scn
            tl.store(c0, tl.zeros((BM, BN), dtype=tl.float32).to(c_ptr.dtype.element_ty),
                     mask=mm[:, None] & mn[None, :])
            return
    a = a_ptr + s * sab + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + s * sbb + rn[None, :] * sbn + rk[:, None] * sbk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = rk + k * BK
        av = tl.load(a, mask=mm[:, None] & (kk[None, :] < K), other=0.0)
        bv = tl.load(b, mask=mn[None, :] & (kk[:, None] < K), other=0.0)
        if F32DOT:
            acc = tl.dot(av.to(tl.float32), bv.to(tl.float32), acc, input_precision="tf32")
        else:
            acc = tl.dot(av, bv, acc)
        a += BK * sak
        b += BK * sbk
    acc = acc + tl.load(bias_ptr + s * sbias + rn, mask=mn, other=0.0)[None, :]
    if TANH:
        acc = _tanh(acc)
    if RES:
        acc += tl.load(r_ptr + s * scb + rm[:, None] * scm + rn[None, :] * scn,
                       mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
    c = c_ptr + s * scb + rm[:, None] * scm + rn[None, :] * scn
    if OUT_Q > 0:           # 다음 층이 FP8 이면 e4m3 (x OUT_Q) 로 바로 쓴다
        tl.store(c, (acc * OUT_Q).to(tl.float8e4nv), mask=mm[:, None] & mn[None, :])
    else:
        tl.store(c, acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit
def _norm_kernel(x_ptr, sh_ptr, sc_ptr, out_ptr, M, D, DP, sxs, sxm, sss, sos, som,
                 CLIP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                 skip_ptr=None, SKIP: tl.constexpr = 0):
    """좌석마다 out = clip((x - shift[s]) * scale[s]) -> bf16, 폭 DP (뒤는 0)."""
    pm = tl.program_id(0)
    s = tl.program_id(1)
    if SKIP == 1:
        if tl.load(skip_ptr + s) != 0:
            return
    rm = pm * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    for k0 in range(0, DP, BK):
        kk = k0 + rk
        inb = kk < D
        x = tl.load(x_ptr + s * sxs + rm[:, None] * sxm + kk[None, :],
                    mask=(rm[:, None] < M) & inb[None, :], other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + s * sss + kk, mask=inb, other=0.0)
        sc = tl.load(sc_ptr + s * sss + kk, mask=inb, other=0.0)
        z = (x - sh[None, :]) * sc[None, :]
        z = tl.minimum(tl.maximum(z, -CLIP), CLIP)
        z = tl.where(inb[None, :], z, 0.0)
        tl.store(out_ptr + s * sos + rm[:, None] * som + kk[None, :], z.to(tl.bfloat16),
                 mask=(rm[:, None] < M) & (kk[None, :] < DP))


@triton.jit
def _norm8_kernel(x_ptr, sh_ptr, sc_ptr, out_ptr, M, D, DP, sxs, sxm, sss, sos, som,
                  CLIP: tl.constexpr, QS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """`_norm_kernel` 과 같은 식, 출력만 e4m3 (x QS)."""
    pm = tl.program_id(0)
    s = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    for k0 in range(0, DP, BK):
        kk = k0 + rk
        inb = kk < D
        x = tl.load(x_ptr + s * sxs + rm[:, None] * sxm + kk[None, :],
                    mask=(rm[:, None] < M) & inb[None, :], other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + s * sss + kk, mask=inb, other=0.0)
        sc = tl.load(sc_ptr + s * sss + kk, mask=inb, other=0.0)
        z = (x - sh[None, :]) * sc[None, :]
        z = tl.minimum(tl.maximum(z, -CLIP), CLIP)
        z = tl.where(inb[None, :], z, 0.0)
        tl.store(out_ptr + s * sos + rm[:, None] * som + kk[None, :], (z * QS).to(tl.float8e4nv),
                 mask=(rm[:, None] < M) & (kk[None, :] < DP))


@triton.jit
def _bmm8_kernel(a_ptr, b_ptr, sb_ptr, bias_ptr, c_ptr, M, N, K,
                 sab, sam, sak, sbb, sbn, sbk, scb, scm, scn, sbias,
                 INV_A: tl.constexpr, OUT_Q: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    """좌석마다 C[s] = tanh(A[s] @ B[s]^T * (sb[s] / QA) + bias[s]).  A·B 는 e4m3.

    OUT_Q > 0 이면 C 를 e4m3 (x OUT_Q) 로, 0 이면 bf16 으로 쓴다.
    """
    pid = tl.program_id(0)
    s = tl.program_id(1)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    a = a_ptr + s * sab + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + s * sbb + rn[None, :] * sbn + rk[:, None] * sbk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = rk + k * BK
        av = tl.load(a, mask=mm[:, None] & (kk[None, :] < K), other=0.0)
        bv = tl.load(b, mask=mn[None, :] & (kk[:, None] < K), other=0.0)
        acc = tl.dot(av, bv, acc)
        a += BK * sak
        b += BK * sbk
    sb = tl.load(sb_ptr + s * sbias + rn, mask=mn, other=0.0)
    acc = acc * INV_A * sb[None, :]
    acc = acc + tl.load(bias_ptr + s * sbias + rn, mask=mn, other=0.0)[None, :]
    acc = _tanh(acc)
    c = c_ptr + s * scb + rm[:, None] * scm + rn[None, :] * scn
    if OUT_Q > 0:
        tl.store(c, (acc * OUT_Q).to(tl.float8e4nv), mask=mm[:, None] & mn[None, :])
    else:
        tl.store(c, acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])


def _q8_rows(w):
    """(K, N, D) -> (e4m3 (K, N, D), 스케일 (K, N)) : w ~= q * s[..., None]  (출력 뉴런마다)."""
    s = w.float().abs().amax(-1).clamp(min=1e-12) / 448.0
    return (w.float() / s[..., None]).to(F8).contiguous(), s.contiguous()


def _pad(k: int, p: int = 32) -> int:
    return ((k + p - 1) // p) * p


class FusedActor:
    """`StackedActor` 하나에 붙는다.  `load` 뒤에 bf16 가중치 사본을 다시 만든다."""

    def __init__(self, actor) -> None:
        self.actor = actor
        self._orig_load = actor.load
        self._orig_logits = actor.logits
        self.ready = False
        #: v1 상대(정규화 버퍼 없음, 196 폭)는 옮기지 않았다 -- 원래 경로로 돈다
        self.supported = True

    def rebuild(self) -> None:
        a = self.actor
        # 판 12 (LayerNorm · SiLU 몸통, 11-30) 는 이 tanh 커널이 못 돈다 -- 원래 `StackedActor.logits` (LN 갈래) 로.
        # 붙여 두면 LN 을 건너뛴 tanh 로 돌고 큰 배치에서 잘못된 주소를 읽어 롤아웃이 죽었다 (s69 첫 롤아웃 접근 위반)
        # 출발별 머리 (12-02, `StackedActor.route`) 도 원래 경로로 -- 이 커널은 갈래 고르기를 모른다
        if a.shift is None or len(a.W) < 3 or getattr(a, "lnw", None) is not None or getattr(a, "route", 0):
            self.supported, self.ready = False, False
            return
        self.supported = True
        self.res = bool(getattr(a, "res", False))
        W0 = a.W[0]                                   # (K, D, 1024)
        K, D, H = W0.shape
        self.D, self.DP = D, _pad(D)
        w0 = torch.zeros(K, H, self.DP, device=W0.device, dtype=BF16)
        w0[:, :, :D] = W0.transpose(1, 2).to(BF16)  # (K, 1024, DP) -- (N, K) 모양
        self.w0 = w0.contiguous()
        #: 둘째 층부터 몸통 (v2 하나, v3 셋) -- (K, 1024, 1024) bf16
        self.ws = [W.transpose(1, 2).contiguous().to(BF16) for W in a.W[1:-1]]
        self.bs = [b.reshape(K, -1).contiguous().float() for b in a.b[1:-1]]
        self.w1, self.b1 = self.ws[0], self.bs[0]
        self.w2 = a.W[-1].transpose(1, 2).contiguous().float()   # (K, 9, 1024) fp32 (머리)
        self.b0 = a.b[0].reshape(K, -1).contiguous().float()
        self.b2 = a.b[-1].reshape(K, -1).contiguous().float()
        self.sh = a.shift.reshape(K, -1).contiguous().float()
        self.sc = a.scale.reshape(K, -1).contiguous().float()
        # FP8 몸통은 v2 두 층 전용 (위 머리말)
        self.fp8 = FP8 if FP8 != "0" and not self.res and len(self.ws) == 1 else ""
        if self.fp8 == "all":
            w0f = torch.zeros(K, H, self.DP, device=W0.device, dtype=torch.float32)
            w0f[:, :, :D] = W0.transpose(1, 2).float()
            self.w0q, self.s0 = _q8_rows(w0f)
        if self.fp8:
            self.w1q, self.s1 = _q8_rows(a.W[1].transpose(1, 2))
        self.ready = True

    def load(self, sds) -> None:
        self._orig_load(sds)
        self.rebuild()

    def logits(self, x):
        """`x` (K, m, D) -> (K, m, 9) fp32."""
        a = self.actor
        if not self.ready:
            self.rebuild()
        if not self.supported:
            return self._orig_logits(x)
        K, m, D = x.shape
        H = self.w1.shape[1]
        if self.fp8:
            return self._logits8(x)
        # 🔴 버려지는 좌석(ace -- 행동은 그래프 안의 ace 봇이 덮는다, `League.bind_actors`) 은
        # 몸통을 안 돌고 logits 0 (균등) 을 낸다.  다른 좌석 값 · 표본은 그대로다 (좌석마다 따로 계산,
        # 표본 난수는 행마다 따로).  `actor.skip` 이 없으면 전 좌석.
        sk = getattr(a, "skip", None) if SKIP_ACE else None
        if sk is not None and sk.shape[0] != K:
            sk = None
        kw1 = dict(skip_ptr=sk, SKIP=1) if sk is not None else {}
        kw2 = dict(skip_ptr=sk, SKIP=2) if sk is not None else {}
        xn = torch.empty(K, m, self.DP, device=x.device, dtype=BF16)
        _norm_kernel[(triton.cdiv(m, 64), K)](
            x, self.sh, self.sc, xn, m, self.D, self.DP, x.stride(0), x.stride(1),
            self.sh.stride(0), xn.stride(0), xn.stride(1), CLIP=float(a.clip), BM=64, BK=128,
            num_warps=4, **kw1)
        h = xn
        for i, (w, b) in enumerate(zip([self.w0] + self.ws, [self.b0] + self.bs)):
            o = torch.empty(K, m, H, device=x.device, dtype=BF16)
            kr = dict(r_ptr=h, RES=True) if self.res and i > 0 else {}
            _bmm_kernel[(triton.cdiv(m, 128) * triton.cdiv(H, 256), K)](
                h, w, b, o, m, H, h.shape[2], h.stride(0), h.stride(1), h.stride(2),
                w.stride(0), w.stride(1), w.stride(2), o.stride(0), o.stride(1), o.stride(2),
                b.stride(0), BM=128, BN=256, BK=64, GM=8, TANH=True, F32DOT=False,
                num_warps=8, num_stages=3, **kw1, **kr)
            h = o
        n_out = self.w2.shape[1]
        z = torch.empty(K, m, n_out, device=x.device, dtype=torch.float32)
        _bmm_kernel[(triton.cdiv(m, 128) * triton.cdiv(n_out, 16), K)](
            h, self.w2, self.b2, z, m, n_out, H, h.stride(0), h.stride(1), h.stride(2),
            self.w2.stride(0), self.w2.stride(1), self.w2.stride(2), z.stride(0), z.stride(1),
            z.stride(2), self.b2.stride(0), BM=128, BN=16, BK=64, GM=8, TANH=False, F32DOT=True,
            num_warps=4, num_stages=2, **kw2)
        return z


def _logits8(self, x):
    """FP8 몸통 (`FP8`).  "all": 정규화(e4m3) -> 층 0 (e4m3 -> tanh -> e4m3) -> 층 1 (-> tanh ->
    bf16) -> 머리.  "l1": 정규화(bf16) -> 층 0 (bf16 -> tanh -> e4m3) -> 층 1 (e4m3) -> 머리."""
    a = self.actor
    K, m, D = x.shape
    H = self.w1.shape[1]
    h8 = torch.empty(K, m, H, device=x.device, dtype=F8)
    h = torch.empty(K, m, H, device=x.device, dtype=BF16)
    layers = [(h8, self.w1q, self.s1, self.b1, h, 1.0 / 448.0, 0.0)]
    if self.fp8 == "all":
        qs = 448.0 / float(a.clip)
        xn = torch.empty(K, m, self.DP, device=x.device, dtype=F8)
        _norm8_kernel[(triton.cdiv(m, 64), K)](
            x, self.sh, self.sc, xn, m, D, self.DP, x.stride(0), x.stride(1), self.sh.stride(0),
            xn.stride(0), xn.stride(1), CLIP=float(a.clip), QS=qs, BM=64, BK=128, num_warps=4)
        layers.insert(0, (xn, self.w0q, self.s0, self.b0, h8, 1.0 / qs, 448.0))
    else:
        xn = torch.empty(K, m, self.DP, device=x.device, dtype=BF16)
        _norm_kernel[(triton.cdiv(m, 64), K)](
            x, self.sh, self.sc, xn, m, D, self.DP, x.stride(0), x.stride(1), self.sh.stride(0),
            xn.stride(0), xn.stride(1), CLIP=float(a.clip), BM=64, BK=128, num_warps=4)
        _bmm_kernel[(triton.cdiv(m, 128) * triton.cdiv(H, 256), K)](
            xn, self.w0, self.b0, h8, m, H, xn.shape[2], xn.stride(0), xn.stride(1), xn.stride(2),
            self.w0.stride(0), self.w0.stride(1), self.w0.stride(2), h8.stride(0), h8.stride(1),
            h8.stride(2), self.b0.stride(0), BM=128, BN=256, BK=64, GM=8, TANH=True, F32DOT=False,
            OUT_Q=448.0, num_warps=8, num_stages=3)
    for inp, w, sc, b, out, inv, oq in layers:
        _bmm8_kernel[(triton.cdiv(m, 128) * triton.cdiv(H, 256), K)](
            inp, w, sc, b, out, m, H, inp.shape[2], inp.stride(0), inp.stride(1), inp.stride(2),
            w.stride(0), w.stride(1), w.stride(2), out.stride(0), out.stride(1), out.stride(2),
            b.stride(0), INV_A=inv, OUT_Q=oq, BM=128, BN=256, BK=128, GM=8,
            num_warps=8, num_stages=3)
    n_out = self.w2.shape[1]
    z = torch.empty(K, m, n_out, device=x.device, dtype=torch.float32)
    _bmm_kernel[(triton.cdiv(m, 128) * triton.cdiv(n_out, 16), K)](
        h, self.w2, self.b2, z, m, n_out, H, h.stride(0), h.stride(1), h.stride(2),
        self.w2.stride(0), self.w2.stride(1), self.w2.stride(2), z.stride(0), z.stride(1),
        z.stride(2), self.b2.stride(0), BM=128, BN=16, BK=64, GM=8, TANH=False, F32DOT=True,
        num_warps=4, num_stages=2)
    return z


FusedActor._logits8 = _logits8


def attach(actor) -> FusedActor:
    f = FusedActor(actor)
    actor.load = f.load
    actor.logits = f.logits
    actor._fused = f
    if actor.W:
        f.rebuild()
    return f


# =============================================================================
# 자체 검사 -- 합성 v2 상대 48 좌석: 행동 일치율, KL, 속도 (TF32 판 대비)
# =============================================================================

def selftest(K: int = 48, m: int = 1364, D: int = 343, v3: bool = False) -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import league as L
    import my_network as N
    torch.backends.cuda.matmul.allow_tf32 = True
    g = torch.Generator().manual_seed(0)
    sds = []
    if v3:          # 1024 x 4 + 잔차 (`my_network.ResTanhMLP` 키)
        keys = tuple(L.StackedActor.RES_KEY.format(i, t) for i in range(4) for t in ("weight", "bias"))
        keys += ("action_net.weight", "action_net.bias")
        shapes = ((1024, D + N.PRIV_DIM),) + ((1024, 1024),) * 3 + ((9, 1024),)
    else:
        keys = L.StackedActor.KEYS
        shapes = ((1024, D + N.PRIV_DIM), (1024, 1024), (9, 1024))
    print(f"  얼린 상대 {'v3 (1024 x 4 + 잔차)' if v3 else 'v2'} {K} 좌석 x {m} 행")
    for k in range(K):
        sd = {}
        for (wk, bk), (o, i) in zip(zip(keys[::2], keys[1::2]), shapes):
            sd[wk] = torch.randn(o, i, generator=g) / i ** 0.5 * 2.0
            sd[bk] = torch.randn(o, generator=g) * 0.1
        keep = torch.ones(D + N.PRIV_DIM, dtype=torch.bool)
        keep[D:] = False
        sd[L.StackedActor.NORM_KEYS[0]] = torch.randn(D + N.PRIV_DIM, generator=g)
        sd[L.StackedActor.NORM_KEYS[1]] = torch.rand(D + N.PRIV_DIM, generator=g) + 0.5
        sd[L.StackedActor.NORM_KEYS[2]] = keep
        sds.append(sd)
    ref = L.StackedActor("cuda")
    ref.load(sds)
    fz = L.StackedActor("cuda")
    fz.load(sds)
    attach(fz)
    x = torch.randn(K, m, D, device="cuda").half()
    with torch.no_grad():
        z0 = ref.logits(x)                   # TF32 (지금 학습 경로)
        torch.backends.cuda.matmul.allow_tf32 = False
        z32 = ref.logits(x)                  # fp32 기준
        torch.backends.cuda.matmul.allow_tf32 = True
        z1 = fz.logits(x)
    for tag, z in (("TF32 (지금)", z0), ("bf16 커널", z1)):
        lp, lq = torch.log_softmax(z32, -1), torch.log_softmax(z, -1)
        kl = float((lp.exp() * (lp - lq)).sum(-1).mean())
        agree = float((z32.argmax(-1) == z.argmax(-1)).float().mean())
        print(f"  {tag:12s} fp32 대비 logits 최대차 {float((z - z32).abs().max()):.2e}  "
              f"argmax 일치 {100 * agree:.3f} %  KL {kl:.2e}")

    def t(fn, n=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(n):
            e0.record(); fn(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        return ts[n // 2]
    with torch.no_grad():
        for i in range(3):
            a, b = t(lambda: ref.logits(x)), t(lambda: fz.logits(x))
            print(f"  쌍 {i}: TF32 baddbmm {a:.3f} ms   bf16 커널 {b:.3f} ms   ({a / b:.2f} 배)")


if __name__ == "__main__":
    import sys
    selftest(v3="--v3" in sys.argv)

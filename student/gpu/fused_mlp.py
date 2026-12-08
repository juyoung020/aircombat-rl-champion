"""v2 몸통(Linear+tanh 두 층) · v3 몸통(1024 x 4 + 잔차) + 머리(행동·가치·aux)를 Triton 커널로 --
순전파·역전파 전부.  몸통은 층 목록 + 잔차 여부로 일반화했다 (아래 "몸통 L 층" 절, 2026-09-26).

`precision_v2` (bf16 autocast + `torch.compile` 스텝 전체) 다음 단계다.  거기서 경사
한 번 26 ms 중 **절반이 GEMM 이 아니었다**:

    몸통 bf16 GEMM 10 개                      50 %   (피크 82 TF 근처 -- 남길 것 없다)
    tanh / tanh_backward / add (fp32 잠재)     26 %   (65536 x 1024 fp32 = 268 MB 씩 왕복)
    머리 GEMM (fp32/TF32, 잠재를 머리마다 따로)  18 %
    bias 경사 sum                              3 %

몸통 출력을 fp32 로 되돌린 뒤(`_to_fp32`) 머리 네 개가 **각자** 그 268 MB 를 읽고,
역전파에서 경사를 각자 268 MB 씩 써서 더한다.  여기서는:

  * 잠재는 **bf16 그대로** 둔다 (값이 이미 bf16 정밀도다 -- tanh 가 bf16 GEMM 뒤에 있다).
  * bias + tanh 는 GEMM **에필로그**에서 fp32 누산기에 바로 건다 (autocast 는 bf16 로
    반올림한 뒤 tanh 를 건다 -- 여기가 더 정확하다).
  * 머리 넷(행동 9 + aux, 가치 1 + aux)은 몸통마다 **한 커널**, fp32 누산.
  * 역전파의 `dZ = dOut @ Wh` 와 `* (1 - Z^2)` 와 bias 경사 부분합이 **한 커널**.
  * 층 사이 `dH1 = dPre2 @ W2` 도 에필로그에서 `* (1 - H1^2)` + bias 부분합.

타일 구성은 **고정**이다 (자동조정 안 함).  그래서 같은 행은 배치 크기와 무관하게
비트까지 같은 logits 를 낸다 -- 롤아웃(환경 수)과 갱신(미니배치)이 다른 M 으로 불러도
PPO 첫 미니배치 ratio 가 정확히 1 이다 (cuBLAS 는 M 에 따라 커널을 바꿔 그렇지 않다).

    python gpu/fused_mlp.py            속도(짝 A/B) + 정확도 + ratio=1 + 그래프 캡처
    python gpu/fused_mlp.py --v3 --fp8 all+acc16      v3 합성, 학습 기본 FP8
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

BF16 = torch.bfloat16
F32 = torch.float32

# 몸통 GEMM 타일 (sm_120 실측: 128x256x64, warps 8, stages 3 = 89 TF, cuBLAS mm 보다 빠르다)
_BM, _BN, _BK, _GM, _NW, _NS = 128, 256, 64, 8, 8, 3


@triton.jit
def _tanh(x):
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _mm_kernel(a_ptr, b_ptr, bias_ptr, t_ptr, c_ptr, part_ptr,
               M, N, K,
               sam, sak, sbn, sbk, scm, scn, stm, stn,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
               EPI: tl.constexpr, HAS_BIAS: tl.constexpr, F32DOT: tl.constexpr,
               amax_ptr=None, AMAX: tl.constexpr = False,
               tq_ptr=None, tqs_ptr=None, stq=0, TQ: tl.constexpr = 0, TQ_FIXED: tl.constexpr = 0.0,
               TQ_MAX: tl.constexpr = 448.0,
               cnt_ptr=None, HAS_CNT: tl.constexpr = False,
               q8_ptr=None, sq8=0, Q8: tl.constexpr = False, Q8S: tl.constexpr = 448.0,
               r_ptr=None, RES: tl.constexpr = False, to_ptr=None, TOUT: tl.constexpr = False,
               go_ptr=None, GOUT: tl.constexpr = False):
    """C = epi(A @ B^T).  A (M,K), B (N,K) (임의 stride).  fp32 누산.

    잔차 몸통 (v3, `RES`/`TOUT`/`GOUT` -- R · TOUT · GOUT 는 C 와 같은 stride):
      EPI 1 + RES   C = R + tanh(acc + bias),  TOUT 면 tanh 몫도 bf16 로 (역전파의 1 - t^2)
      EPI 2 + RES   acc += R (경사 흐름 g_{k+1}),  GOUT 면 그 합을 bf16 로 쓰고 나서 (1 - T^2)

    Q8 면 (EPI 1) 출력의 e4m3 사본 q8 = e4m3(bf16(C) * 448) 도 쓴다 -- `mm8(a8=True)` 가 그대로
    읽는다.  `mm8` 이 bf16 을 읽어 즉석 변환하던 것과 같은 식이라 값이 비트까지 같다.

    EPI 0  C = acc (+ bias)
    EPI 1  C = tanh(acc + bias)                    -- 순전파 층
    EPI 2  C = acc * (1 - T^2), 열 부분합 -> part  -- tanh 를 거슬러 가는 역전파

    HAS_CNT 면 앞 `*cnt_ptr` 행만 쓴다 (디바이스 값 -- 그래프 안에서 호스트가 몰라도 된다).
    그 뒤 행 타일은 곧장 끝나고, 걸친 타일의 꼬리 행은 쓰레기다 (부르는 쪽이 안 읽는다).
    행 하나의 값은 그대로다 -- 누산 순서가 행 자리·M 과 무관하다 (`--selftest` 가 비트로 건다).
    """
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    if HAS_CNT:
        if pm * BM >= tl.load(cnt_ptr):
            return
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    a = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + rn[None, :] * sbn + rk[:, None] * sbk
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
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + rn, mask=mn, other=0.0)[None, :]
    if EPI == 1:
        acc = _tanh(acc)
        if RES:
            acc = _res_fwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, to_ptr, TOUT)
    if EPI == 2:
        if RES or GOUT:
            acc = _res_bwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, RES, go_ptr, GOUT)
        t = tl.load(t_ptr + rm[:, None] * stm + rn[None, :] * stn,
                    mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
        acc = acc * (1.0 - t * t)
        acc = tl.where(mm[:, None] & mn[None, :], acc, 0.0)
        tl.store(part_ptr + pm * N + rn, tl.sum(acc, axis=0), mask=mn)
        if AMAX:
            tl.atomic_max(amax_ptr, tl.max(tl.max(tl.abs(acc), axis=1), axis=0))
    c = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c, acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])
    if Q8:
        q = (acc.to(c_ptr.dtype.element_ty).to(tl.float32) * Q8S).to(tl.float8e4nv)
        tl.store(q8_ptr + rm[:, None] * sq8 + rn[None, :], q, mask=mm[:, None] & mn[None, :])
    _tq_store(acc, rm, rn, mm, mn, pm, N, tq_ptr, tqs_ptr, stq, TQ, TQ_FIXED, TQ_MAX)


@triton.jit
def _res_fwd(t, rm, rn, mm, mn, scm, scn, r_ptr, to_ptr, TOUT: tl.constexpr):
    """잔차 순전파 에필로그: (TOUT 면 tanh 몫 t 를 bf16 로 쓰고) R + t."""
    msk = mm[:, None] & mn[None, :]
    off = rm[:, None] * scm + rn[None, :] * scn
    if TOUT:
        tl.store(to_ptr + off, t.to(to_ptr.dtype.element_ty), mask=msk)
    return tl.load(r_ptr + off, mask=msk, other=0.0).to(tl.float32) + t


@triton.jit
def _res_bwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, RES: tl.constexpr, go_ptr, GOUT: tl.constexpr):
    """잔차 역전파 에필로그: g_k = [g_{k+1} +] dA_{k+1} W_{k+1}  (GOUT 면 그것을 쓴다).

    RES 없이 GOUT 만이면 맨 위 (머리 dgrad) -- g_L = dOut @ Wh 를 쓰기만 한다."""
    msk = mm[:, None] & mn[None, :]
    off = rm[:, None] * scm + rn[None, :] * scn
    if RES:
        acc = acc + tl.load(r_ptr + off, mask=msk, other=0.0).to(tl.float32)
    if GOUT:
        tl.store(go_ptr + off, acc.to(go_ptr.dtype.element_ty), mask=msk)
    return acc


@triton.jit
def _q8_kernel(x_ptr, amax_ptr, out_ptr, M, N, sxm, som, BM: tl.constexpr, BN: tl.constexpr):
    """out = e4m3(x * 448 / amax) -- `mm8` 의 즉석 변환과 같은 식 (FP8 dgrad 의 A 연산자)."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    sc = 448.0 / tl.maximum(tl.load(amax_ptr), 1e-30)
    x = tl.load(x_ptr + rm[:, None] * sxm + rn[None, :], mask=msk, other=0.0)
    tl.store(out_ptr + rm[:, None] * som + rn[None, :], (x.to(tl.float32) * sc).to(tl.float8e4nv),
             mask=msk)


@triton.jit
def _tq_store(acc, rm, rn, mm, mn, pm, N, tq_ptr, tqs_ptr, stq,
              TQ: tl.constexpr, TQ_FIXED: tl.constexpr, TQ_MAX: tl.constexpr = 448.0):
    """FP8 wgrad 용 **전치 e4m3 사본**을 에필로그에서 바로 쓴다: tq[n, m] = q(acc[m, n]).

    TQ 1  고정 스케일 `TQ_FIXED` (tanh 출력 448, 정규화 관측 448/clip)
    TQ 2  (행 블록 BM, 열) 마다 스케일 -- tqs[pm, n] = max_m |acc| / 448  (역전파 경사)
    wgrad 커널은 축약축(= 배치 M)이 연속인 두 연산자를 받아야 FP8 텐서코어를 탄다
    (FP8 은 ldmatrix 전치가 없다).  bf16 값을 다시 읽어 옮기는 패스를 따로 두지 않는다.
    """
    if TQ == 1:
        q = (acc * TQ_FIXED).to(tl.float8e4nv)
        tl.store(tq_ptr + rn[None, :] * stq + rm[:, None], q, mask=mm[:, None] & mn[None, :])
    if TQ == 2:
        a = tl.where(mm[:, None] & mn[None, :], acc, 0.0)
        s = tl.maximum(tl.max(tl.abs(a), axis=0), 1e-30) * (1.0 / TQ_MAX)
        tl.store(tqs_ptr + pm * N + rn, s, mask=mn)
        q = (a / s[None, :]).to(tl.float8e4nv)
        tl.store(tq_ptr + rn[None, :] * stq + rm[:, None], q, mask=mm[:, None] & mn[None, :])


@triton.jit
def _mm8_kernel(a_ptr, b_ptr, sb_ptr, amax_ptr, bias_ptr, t_ptr, c_ptr, part_ptr,
                M, N, K,
                sam, sak, sbn, sbk, scm, scn, stm, stn,
                A_FIXED: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
                EPI: tl.constexpr, HAS_BIAS: tl.constexpr,
                tq_ptr=None, tqs_ptr=None, stq=0, TQ: tl.constexpr = 0, TQ_FIXED: tl.constexpr = 0.0,
                TQ_MAX: tl.constexpr = 448.0,
                cnt_ptr=None, HAS_CNT: tl.constexpr = False, A8: tl.constexpr = False,
                ACC16: tl.constexpr = False, AMAXQ: tl.constexpr = 448.0,
                q8_ptr=None, sq8=0, Q8: tl.constexpr = False, Q8S: tl.constexpr = 448.0,
                r_ptr=None, RES: tl.constexpr = False, to_ptr=None, TOUT: tl.constexpr = False,
                go_ptr=None, GOUT: tl.constexpr = False, amo_ptr=None, AMAXO: tl.constexpr = False):
    """`_mm_kernel` 의 FP8 판 (잔차 RES/TOUT/GOUT 도 같다.  AMAXO 면 EPI 2 출력의 |max| 를
    `amo_ptr` 에 -- 다음 층 dgrad 의 텐서 스케일, 잔차 몸통의 dgrad 사슬).  A8 면 A 가 이미 e4m3 (스케일은 같은 규칙) -- 변환 없이 읽는다.  A 는 bf16 로 읽어 **루프 안에서** e4m3 로 (스케일 A_FIXED,
    0 이면 `448 / amax[0]`), B 는 미리 e4m3 (N 축 스케일 `sb`).  누산 fp32, 에필로그 같다."""
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    if HAS_CNT:
        if pm * BM >= tl.load(cnt_ptr):
            return
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    if A_FIXED > 0:
        a_scale = A_FIXED
    else:
        a_scale = AMAXQ / tl.maximum(tl.load(amax_ptr), 1e-30)
    a = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + rn[None, :] * sbn + rk[:, None] * sbk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = rk + k * BK
        av = tl.load(a, mask=mm[:, None] & (kk[None, :] < K), other=0.0)
        if not A8:
            av = (av.to(tl.float32) * a_scale).to(tl.float8e4nv)
        bv = tl.load(b, mask=mn[None, :] & (kk[:, None] < K), other=0.0)
        if ACC16:
            # 두 단계 누산: BK 조각 안은 fp16 누산기 (GeForce Blackwell 에서 fp32 누산의 약 1.4 배),
            # 조각 사이는 fp32.  연산자 상한을 줄여 (FP8_ACC16_Q) 조각 합이 fp16 을 못 넘게 한다.
            acc += tl.dot(av, bv, out_dtype=tl.float16).to(tl.float32)
        else:
            acc = tl.dot(av, bv, acc)
        a += BK * sak
        b += BK * sbk
    sb = tl.load(sb_ptr + rn, mask=mn, other=0.0)
    acc = acc * (1.0 / a_scale) * sb[None, :]
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + rn, mask=mn, other=0.0)[None, :]
    if EPI == 1:
        acc = _tanh(acc)
        if RES:
            acc = _res_fwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, to_ptr, TOUT)
    if EPI == 2:
        if RES or GOUT:
            acc = _res_bwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, RES, go_ptr, GOUT)
        t = tl.load(t_ptr + rm[:, None] * stm + rn[None, :] * stn,
                    mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
        acc = acc * (1.0 - t * t)
        acc = tl.where(mm[:, None] & mn[None, :], acc, 0.0)
        tl.store(part_ptr + pm * N + rn, tl.sum(acc, axis=0), mask=mn)
        if AMAXO:
            tl.atomic_max(amo_ptr, tl.max(tl.max(tl.abs(acc), axis=1), axis=0))
    c = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c, acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])
    if Q8:
        q = (acc.to(c_ptr.dtype.element_ty).to(tl.float32) * Q8S).to(tl.float8e4nv)
        tl.store(q8_ptr + rm[:, None] * sq8 + rn[None, :], q, mask=mm[:, None] & mn[None, :])
    _tq_store(acc, rm, rn, mm, mn, pm, N, tq_ptr, tqs_ptr, stq, TQ, TQ_FIXED, TQ_MAX)


@triton.jit
def _wg8_kernel(a_ptr, sa_ptr, b_ptr, sb_ptr, out_ptr, N1, N2, M, sam, sbn, CHUNK,
                INV: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr, SBLK: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ACC16: tl.constexpr = False):
    """FP8 wgrad 부분합: out[s] = sum_{m in chunk s} A[:, m] B[:, m]^T.

    A (N1, M) · B (N2, M) 는 e4m3, 축약축 m 이 연속 (`_tq_store` 가 만든 전치 사본).
    SA/SB 면 (m 블록 SBLK, 행) 스케일을 블록마다 곱한다 (블록 스케일 FP8).  고정 스케일은 INV.
    """
    pid = tl.program_id(0)
    s = tl.program_id(1)
    npn = tl.cdiv(N2, BN)
    p1 = pid // npn
    p2 = pid % npn
    rm = p1 * BM + tl.arange(0, BM)
    rn = p2 * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m1 = rm < N1
    m2 = rn < N2
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = s * CHUNK
    for k in range(0, CHUNK, BK):
        kk = k0 + k + rk
        inb = kk < M
        av = tl.load(a_ptr + rm[:, None] * sam + kk[None, :], mask=m1[:, None] & inb[None, :], other=0.0)
        bv = tl.load(b_ptr + rn[None, :] * sbn + kk[:, None], mask=m2[None, :] & inb[:, None], other=0.0)
        if ACC16:
            p = tl.dot(av, bv, out_dtype=tl.float16).to(tl.float32)
        else:
            p = tl.dot(av, bv)
        if SA or SB:
            blk = (k0 + k) // SBLK
            live = k0 + k < M
            if SA:
                p = p * tl.load(sa_ptr + blk * N1 + rm, mask=m1 & live, other=0.0)[:, None]
            if SB:
                p = p * tl.load(sb_ptr + blk * N2 + rn, mask=m2 & live, other=0.0)[None, :]
        acc += p
    acc = acc * INV
    tl.store(out_ptr + s * N1 * N2 + rm[:, None] * N2 + rn[None, :], acc,
             mask=m1[:, None] & m2[None, :])


@triton.jit
def _qt_kernel(x_ptr, out_ptr, M, K, sxm, som, SCALE: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr):
    """out[k, m] = e4m3(x[m, k] * SCALE) -- 정규화 관측의 전치 FP8 사본 (dW1 용)."""
    pm = tl.program_id(0)
    pk = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rk = pk * BK + tl.arange(0, BK)
    msk = (rm[:, None] < M) & (rk[None, :] < K)
    x = tl.load(x_ptr + rm[:, None] * sxm + rk[None, :], mask=msk, other=0.0).to(tl.float32)
    tl.store(out_ptr + rk[None, :] * som + rm[:, None], (x * SCALE).to(tl.float8e4nv), mask=msk)


#: 🔴 FP8 실험 스위치 (기본 끔 -- 학습 수치를 바꾸므로 제안 항목이다).
#:   fwd    둘째 층 순전파를 e4m3 로 (tanh 출력 = 고정 스케일 448, W2 는 행 스케일).  롤아웃과
#:          갱신이 같은 커널이라 ratio = 1 은 그대로다.
#:   dgrad  둘째 층 역전파 dH1 = dPre2 @ W2 를 e4m3 로 (dPre2 는 텐서 하나 스케일 -- 그 amax 는
#:          머리 역전파 커널의 에필로그가 atomic max 로 낸다, 별도 패스 없음).
#:   wgrad  몸통 가중치 경사 dW2 = dPre2^T H1, dW1 = dPre1^T X 를 e4m3 로.  연산자는 앞 커널
#:          에필로그가 전치 FP8 사본으로 같이 써 둔다 (`_tq_store`): H1 은 고정 448, X 는
#:          448/clip, dPre 는 (128 행 블록, 열) 스케일 -- 블록 스케일이라 텐서 하나 스케일보다
#:          정확하다.  롤아웃(순전파)은 안 바뀐다.
FP8 = dict(fwd=False, dgrad=False, wgrad=False, fwd1=False)

#: `--v2-fp8` 값 -> FP8 켬 목록
FP8_MODES = {"off": (), "dgrad": ("dgrad",), "wgrad": ("wgrad",),
             "dgrad+wgrad": ("dgrad", "wgrad"), "fwd+dgrad": ("fwd", "dgrad"),
             "all": ("fwd", "dgrad", "wgrad"),
             # 🔴 첫 층 순전파도 e4m3 (정규화 관측 입력이 고정 스케일 cap/clip 로 e4m3 가 된다 -- 롤아웃
             # logits 가 all 보다 더 바뀐다, 기본 끔.  `fwd1`)
             "all1": ("fwd", "dgrad", "wgrad", "fwd1")}


def set_fp8(mode: str) -> None:
    """`FP8_MODES` 이름 또는 `fwd,dgrad,wgrad` 쉼표 목록.  끝에 `+acc16` 이 붙으면 fp16 두 단계
    누산도 켠다 (`ACC16`).  안 붙으면 끈다 -- 단 `AIRCOMBAT_FP8_ACC16=1` 이면 늘 켠다 (실험용)."""
    acc = mode.endswith("+acc16")
    if acc:
        mode = mode[:-len("+acc16")]
    ACC16[0] = acc or os.environ.get("AIRCOMBAT_FP8_ACC16", "0") == "1"
    on = FP8_MODES[mode] if mode in FP8_MODES else tuple(t for t in mode.split(",") if t)
    bad = set(on) - set(FP8)
    if bad:
        raise ValueError(f"FP8 모드 {mode!r}: 모르는 항목 {sorted(bad)}")
    for k in FP8:
        FP8[k] = k in on


#: 🔴 FP8 GEMM 을 **fp16 두 단계 누산**으로 (기본 끔 -- 학습 수치를 바꾼다).  GeForce Blackwell
#: (sm_120) 은 FP8 fp32 누산이 절반 속도라 (순수 GEMM 190 TF) fp16 누산기(270 TF)가 1.4 배 빠르다.
#: fp16 조각 합이 넘치지 않게 연산자 상한을 448 에서 `FP8_ACC16_Q` = (활성 쪽, 가중치/상대 쪽) 로
#: 줄인다 -- BK 64 조각 최댓값 64 x qa x qb < 65504.  켜기 `AIRCOMBAT_FP8_ACC16=1`.
ACC16 = [os.environ.get("AIRCOMBAT_FP8_ACC16", "0") == "1"]
FP8_ACC16_Q = (32.0, 16.0)
#: 🔴 fp16 누산 판의 커널은 K 조각(BK)이 **64 를 넘으면 안 된다** -- 64 x 32 x 16 = 32,768 이 넘침
#: 없음의 보장이다 (BK 128 이면 65,536 > 65,504).  `MM8A8_16`, `MM8B`(= BLK_K), `WG8_16` 의 BK.


def _q():
    """(활성 쪽 상한, 상대 쪽 상한) -- fp16 누산이면 `FP8_ACC16_Q`, 아니면 448 둘."""
    return FP8_ACC16_Q if ACC16[0] else (448.0, 448.0)


def fp8_mode() -> str:
    on = tuple(k for k in FP8 if FP8[k])
    tag = "+acc16" if ACC16[0] and on else ""
    for name, v in FP8_MODES.items():
        if v == on:
            return name + tag
    return ",".join(on) + tag


#: 전치 FP8 사본의 스케일 블록 (행) -- 만드는 커널의 BM 과 같아야 한다.
SBLK = 128
assert _BM == SBLK


def _t8(M: int, N: int, device):
    """(N, M) e4m3 전치 사본 버퍼.  행 폭은 16 B 정렬."""
    return torch.empty(N, (M + 15) // 16 * 16, device=device, dtype=torch.float8_e4m3fn)


def _tq_args(tq, tqs, fixed: float, tmax: float = 448.0) -> dict:
    if tq is None:
        return {}
    return dict(tq_ptr=tq, tqs_ptr=tqs, stq=tq.stride(0), TQ=2 if tqs is not None else 1,
                TQ_FIXED=float(fixed), TQ_MAX=float(tmax))


def _quant_rows(w, qmax: float = 448.0):
    """(N, K) fp32 -> (e4m3 (N, K), 스케일 (N,)) : w ~= q * s[:, None].  행 최댓값 -> qmax."""
    s = w.detach().abs().amax(1).clamp(min=1e-12) / qmax
    # K 연속 (행 우선) 으로 -- W^T 를 넘기면 view 라 열 우선이 되는데, FP8 MMA 는 B 가 K 연속이어야
    # 전치 없이 탄다 (`mm8b` 는 K 연속을 가정한다).  값은 같다.
    return (w.detach() / s[:, None]).to(torch.float8_e4m3fn).contiguous(), s.contiguous()


@triton.jit
def _mm8b_kernel(a_ptr, sa_ptr, b_ptr, sb_ptr, t_ptr, c_ptr, part_ptr,
                 M, N, K, sam, ssa, sbn, stm, stn, scm, scn,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
                 ACC16: tl.constexpr,
                 tq_ptr=None, tqs_ptr=None, stq=0, TQ: tl.constexpr = 0, TQ_FIXED: tl.constexpr = 0.0,
                 TQ_MAX: tl.constexpr = 448.0,
                 r_ptr=None, RES: tl.constexpr = False, go_ptr=None, GOUT: tl.constexpr = False,
                 OUT: tl.constexpr = True,
                 aq_ptr=None, aqs_ptr=None, saq=0, sas=0, AQ: tl.constexpr = False,
                 AQB: tl.constexpr = 64, AQMAX: tl.constexpr = 448.0):
    """블록 스케일 FP8 dgrad (EPI 2): C = (A @ B^T) * (1 - T^2), 열 부분합, 전치 사본.

    잔차 몸통 (v3): RES 면 (1 - T^2) 전에 R (경사 흐름) 을 더하고 GOUT 면 그 합을 쓴다.
    AQ 면 C 를 다음 dgrad 의 A 연산자로 -- (행, AQB 칸) 블록 스케일 e4m3 (`heads_back` 의 aq/aqs
    와 같은 꼴) 로도 쓴다.  OUT 이 거짓이면 bf16 C 는 안 쓴다 (FP8 wgrad 면 아무도 안 읽는다).

    A (M,K) e4m3 는 (행, K 조각 BK) 마다 스케일 sa[m, k // BK] (`heads_back` 의 `aq`/`aqs`),
    B (N,K) e4m3 는 행 스케일 sb[n].  조각마다 점곱(ACC16 면 fp16 누산기)을 fp32 로 올리면서
    행 스케일을 곱한다 -- DeepSeek-V3 의 세밀 스케일 + 승격.  승격 곱이 스케일 곱을 겸해 공짜다.
    """
    pid = tl.program_id(0)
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
    a = a_ptr + rm[:, None] * sam + rk[None, :]
    b = b_ptr + rn[None, :] * sbn + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = rk + k * BK
        av = tl.load(a, mask=mm[:, None] & (kk[None, :] < K), other=0.0)
        bv = tl.load(b, mask=mn[None, :] & (kk[:, None] < K), other=0.0)
        sa = tl.load(sa_ptr + rm * ssa + k, mask=mm, other=0.0)
        if ACC16:
            p = tl.dot(av, bv, out_dtype=tl.float16).to(tl.float32)
        else:
            p = tl.dot(av, bv)
        acc += p * sa[:, None]
        a += BK
        b += BK
    acc = acc * tl.load(sb_ptr + rn, mask=mn, other=0.0)[None, :]
    if RES or GOUT:
        acc = _res_bwd(acc, rm, rn, mm, mn, scm, scn, r_ptr, RES, go_ptr, GOUT)
    t = tl.load(t_ptr + rm[:, None] * stm + rn[None, :] * stn,
                mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
    acc = acc * (1.0 - t * t)
    acc = tl.where(mm[:, None] & mn[None, :], acc, 0.0)
    tl.store(part_ptr + pm * N + rn, tl.sum(acc, axis=0), mask=mn)
    if OUT:
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])
    if AQ:
        # 다음 dgrad 의 A: 행마다 AQB 칸 블록 스케일 (타일 BN 안에 블록 BN / AQB 개)
        a = tl.abs(acc)
        blk = tl.arange(0, BN) // AQB
        rs = tl.zeros((BM, BN), dtype=tl.float32)
        for j in tl.static_range(BN // AQB):
            sj = tl.maximum(tl.max(tl.where(blk[None, :] == j, a, 0.0), axis=1), 1e-30) * (1.0 / AQMAX)
            cj = pn * (BN // AQB) + j
            tl.store(aqs_ptr + rm * sas + cj, sj, mask=mm & (cj * AQB < N))
            rs = tl.where(blk[None, :] == j, sj[:, None], rs)
        tl.store(aq_ptr + rm[:, None] * saq + rn[None, :], (acc / rs).to(tl.float8e4nv),
                 mask=mm[:, None] & mn[None, :])
    _tq_store(acc, rm, rn, mm, mn, pm, N, tq_ptr, tqs_ptr, stq, TQ, TQ_FIXED, TQ_MAX)


#: `_mm8b_kernel` 타일.  BK 는 `heads_back` 열 블록(= A 스케일 조각) 과 같아야 한다 (`BLK_K`).
BLK_K = 64
MM8B = dict(BN=128, warps=4, stages=3)
#: 다음 dgrad 용 블록 스케일 출력(`aq_out`, 잔차 몸통의 dgrad 사슬)이 붙은 판.  열 타일 = 스케일 조각
#: 64 칸이면 행 최댓값이 타일 하나에서 끝난다 -- BN 128 (조각 둘을 where 로 가르기) 은 spill 로
#: 1.32 ms, 이쪽은 0.98 ms (M 65,536 x 1024 x 1024, sm_120 실측).  열 합(bias 경사)만 끝자리가 갈린다.
MM8B_AQ = dict(BN=64, warps=4, stages=3)


def mm8b(aq, aqs, bq, sb, t, tq=None, tqs=None, res=None, gout=None, aq_out=None,
         out: bool = True):
    """블록 스케일 FP8 dgrad: ([res +] aq @ bq^T) * (1 - t^2) -> (bf16 (M,N) | None, 열 합).

    잔차 몸통: `res` 경사 흐름을 더하고 `gout` 에 그 합을 쓴다.  `aq_out` = (e4m3 (M,N),
    스케일 (M, N/BLK_K)) 를 주면 결과를 다음 dgrad 의 A 연산자로도 쓴다.  `out` 거짓이면 bf16 없음.
    """
    M, K = aq.shape
    N = bq.shape[0]
    c = MM8B_AQ if aq_out is not None else MM8B
    o = torch.empty(M, N, device=aq.device, dtype=BF16) if out else None
    ob = o if out else t
    part = torch.empty(triton.cdiv(M, _BM), N, device=aq.device, dtype=F32)
    kw = {}
    if res is not None:
        _same(res, ob)
        kw.update(r_ptr=res, RES=True)
    if gout is not None:
        _same(gout, ob)
        kw.update(go_ptr=gout, GOUT=True)
    if aq_out is not None:
        q8, qs = aq_out
        assert c["BN"] % BLK_K == 0
        kw.update(aq_ptr=q8, aqs_ptr=qs, saq=q8.stride(0), sas=qs.stride(0), AQ=True, AQB=BLK_K,
                  AQMAX=_q()[0])
    if not out:
        kw.update(OUT=False)
    _mm8b_kernel[_grid(M, N, _BM, c["BN"])](
        aq, aqs, bq, sb, t, ob, part, M, N, K, aq.stride(0), aqs.stride(0), bq.stride(0),
        t.stride(0), t.stride(1), ob.stride(0), ob.stride(1),
        BM=_BM, BN=c["BN"], BK=BLK_K, GM=_GM, ACC16=ACC16[0],
        num_warps=c["warps"], num_stages=c["stages"], **_tq_args(tq, tqs, _q()[0], _q()[0]), **kw)
    return o, part.sum(0)


def _same(a, b) -> None:
    """잔차 에필로그의 R / TOUT / GOUT 는 출력 C 와 같은 모양 · stride 를 가정한다."""
    if a.shape != b.shape or a.stride() != b.stride():
        raise ValueError(f"잔차 텐서 모양 {tuple(a.shape)}/{a.stride()} != 출력 "
                         f"{tuple(b.shape)}/{b.stride()}")


#: `_mm8_kernel` 타일 (BM 은 전치 사본 블록 SBLK 와 같아야 해 고정) -- sm_120 실측으로 고른다
MM8 = dict(BN=128, BK=64, warps=4, stages=2)               # A 가 bf16 (즉석 변환)
MM8A8 = dict(BN=128, BK=64, warps=4, stages=3)              # A 가 이미 e4m3 (첫 층 에필로그 사본)
MM8A8_16 = dict(BN=128, BK=64, warps=4, stages=2)           # fp16 두 단계 누산 (all+acc16), 실측


@triton.jit
def _qf_kernel(x_ptr, out_ptr, M, N, sxm, som, SC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """out = e4m3(x * SC) (고정 스케일) -- 첫 층 FP8 의 A 연산자."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(x_ptr + rm[:, None] * sxm + rn[None, :], mask=msk, other=0.0)
    tl.store(out_ptr + rm[:, None] * som + rn[None, :], (x.to(tl.float32) * SC).to(tl.float8e4nv),
             mask=msk)


def quant_fixed(x, scale: float):
    """x (M,N) bf16 -> e4m3 (x * scale), 같은 배치."""
    M, N = x.shape
    out = torch.empty(M, N, device=x.device, dtype=torch.float8_e4m3fn)
    _qf_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 128))](
        x, out, M, N, x.stride(0), out.stride(0), SC=float(scale), BM=64, BN=128, num_warps=4)
    return out


def quant8(x, amax):
    """x (M,N) bf16 -> e4m3 (x * 448 / amax[0]).  `mm8(a8=True, amax=amax)` 의 A."""
    M, N = x.shape
    out = torch.empty(M, N, device=x.device, dtype=torch.float8_e4m3fn)
    _q8_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 128))](
        x, amax, out, M, N, x.stride(0), out.stride(0), BM=64, BN=128, num_warps=4)
    return out


def mm8(a, bq, sb, bias=None, t=None, amax=None, fixed: float = 0.0, epi: int = 1, out_dtype=BF16,
        tq=None, tqs=None, cnt=None, q8=None, tq_fixed=None, res=None, tout=None, gout=None,
        amaxo=None, q8s=None):
    """A (M,K) bf16 -> e4m3 (고정 스케일 또는 amax), B (N,K) e4m3 + 스케일.  EPI 는 `_mm_kernel` 과 같다.

    잔차 몸통: `res`/`tout` (EPI 1), `res`/`gout` (EPI 2) 는 `_mm_kernel` 머리말.  `amaxo` (1,) fp32 는
    EPI 2 출력 |max| (다음 dgrad 의 A 텐서 스케일).  `q8s` = q8 사본 스케일 (기본 활성 쪽 상한).
    """
    M, K = a.shape
    N = bq.shape[0]
    c = ((MM8A8_16 if ACC16[0] else MM8A8) if a.dtype == torch.float8_e4m3fn else MM8)
    if ACC16[0] and c["BK"] > 64:
        raise ValueError("fp16 누산 판은 BK <= 64 (FP8_ACC16_Q 넘침 보장)")
    out = torch.empty(M, N, device=a.device, dtype=out_dtype)
    part = torch.empty(triton.cdiv(M, _BM), N, device=a.device, dtype=F32) if epi == 2 else out
    kw = _res_args(out, res, tout, gout)
    if amaxo is not None:
        kw.update(amo_ptr=amaxo, AMAXO=True)
    _mm8_kernel[_grid(M, N, _BM, c["BN"])](
        a, bq, sb, amax if amax is not None else sb, bias if bias is not None else sb,
        t if t is not None else a, out, part, M, N, K, a.stride(0), a.stride(1),
        bq.stride(0), bq.stride(1), out.stride(0), out.stride(1),
        t.stride(0) if t is not None else 0, t.stride(1) if t is not None else 0,
        A_FIXED=float(fixed), BM=_BM, BN=c["BN"], BK=c["BK"], GM=_GM, EPI=epi,
        HAS_BIAS=bias is not None, cnt_ptr=cnt, HAS_CNT=cnt is not None,
        A8=a.dtype == torch.float8_e4m3fn, ACC16=ACC16[0], AMAXQ=_q()[0],
        q8_ptr=q8, sq8=q8.stride(0) if q8 is not None else 0, Q8=q8 is not None,
        Q8S=_q()[0] if q8s is None else float(q8s),
        num_warps=c["warps"], num_stages=c["stages"],
        **_tq_args(tq, tqs, _q()[0] if tq_fixed is None else tq_fixed, _q()[0]), **kw)
    return (out, part.sum(0)) if epi == 2 else out


def _res_args(out, res, tout, gout) -> dict:
    """잔차 에필로그 인자 (`_mm_kernel` / `_mm8_kernel`) -- R · TOUT · GOUT 는 out 과 같은 꼴."""
    kw = {}
    if res is not None:
        _same(res, out)
        kw.update(r_ptr=res, RES=True)
    if tout is not None:
        _same(tout, out)
        kw.update(to_ptr=tout, TOUT=True)
    if gout is not None:
        _same(gout, out)
        kw.update(go_ptr=gout, GOUT=True)
    return kw


#: wgrad FP8 타일 (sm_120 실측으로 고른다 -- `_wg8_bench`)
WG8 = dict(BM=128, BN=128, BK=64, warps=4, stages=3, waves=8)
WG8_16 = dict(BM=128, BN=64, BK=64, warps=4, stages=3, waves=16)   # all+acc16, 실측 0.665 -> 0.614 ms


def wg8(at, sa, bt, sb, M: int, inv: float, split: int = 0):
    """at (N1, M) · bt (N2, M) e4m3 (축약축 연속) -> at @ bt^T (N1, N2) fp32.

    sa / sb 는 (M/SBLK, N) 블록 스케일 또는 None (그러면 고정 스케일, 합쳐서 `inv` 로 되돌린다).
    split-K 부분합 후 합산 (결정적).
    """
    N1, N2 = at.shape[0], bt.shape[0]
    c = WG8_16 if ACC16[0] else WG8
    if ACC16[0] and c["BK"] > 64:
        raise ValueError("fp16 누산 판은 BK <= 64 (FP8_ACC16_Q 넘침 보장)")
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    tiles = triton.cdiv(N1, BM) * triton.cdiv(N2, BN)
    S = split or max(1, min(64, triton.cdiv(c["waves"] * 70, tiles)))
    chunk = triton.cdiv(triton.cdiv(M, S), SBLK) * SBLK
    S = triton.cdiv(M, chunk)
    part = torch.empty(S, N1, N2, device=at.device, dtype=F32)
    _wg8_kernel[(tiles, S)](
        at, sa if sa is not None else at, bt, sb if sb is not None else bt, part,
        N1, N2, M, at.stride(0), bt.stride(0), chunk,
        INV=float(inv), SA=sa is not None, SB=sb is not None, SBLK=SBLK,
        BM=BM, BN=BN, BK=BK, ACC16=ACC16[0], num_warps=c["warps"], num_stages=c["stages"])
    return part.sum(0) if S > 1 else part[0]


def quant_t(x, scale: float):
    """x (M, K) -> (K, M) e4m3 (x * scale)."""
    M, K = x.shape
    out = _t8(M, K, x.device)
    _qt_kernel[(triton.cdiv(M, 64), triton.cdiv(K, 64))](
        x, out, M, K, x.stride(0), out.stride(0), SCALE=float(scale), BM=64, BK=64, num_warps=4)
    return out


@triton.jit
def _wgrad_kernel(g_ptr, z_ptr, out_ptr, M, H, N, sgm, sgh, szm, szn,
                  BH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
    """부분합 out[s] = G[chunk s]^T @ Z[chunk s].  G (M,H) fp32, Z (M,N) bf16.  split-K."""
    pn = tl.program_id(0)
    s = tl.program_id(1)
    rh = tl.arange(0, BH)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BH, BN), dtype=tl.float32)
    k0 = s * CHUNK
    for k in range(0, CHUNK, BK):
        kk = k0 + k + rk
        gv = tl.load(g_ptr + kk[None, :] * sgm + rh[:, None] * sgh,
                     mask=(rh[:, None] < H) & (kk[None, :] < M), other=0.0)
        zv = tl.load(z_ptr + kk[:, None] * szm + rn[None, :] * szn,
                     mask=(kk[:, None] < M) & (rn[None, :] < N), other=0.0).to(tl.float32)
        acc = tl.dot(gv, zv, acc, input_precision="tf32")
    tl.store(out_ptr + s * H * N + rh[:, None] * N + rn[None, :], acc,
             mask=(rh[:, None] < H) & (rn[None, :] < N))


@triton.jit
def _hback_kernel(g_ptr, wh_ptr, z_ptr, out_ptr, bpart_ptr, wpart_ptr, amax_ptr,
                  M, N, H, sgm, sgh, swh, swn, szm, szn, som, son, CHUNK,
                  BM: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr, AMAX: tl.constexpr,
                  WBF16: tl.constexpr = False, tq_ptr=None, tqs_ptr=None, stq=0, TQ: tl.constexpr = 0, TQ_FIXED: tl.constexpr = 0.0,
                  TQ_MAX: tl.constexpr = 448.0,
                  aq_ptr=None, aqs_ptr=None, saq=0, sas=0, AQ: tl.constexpr = False,
                  OUT: tl.constexpr = True, GBF16: tl.constexpr = False,
                  t_ptr=None, TSEP: tl.constexpr = False, go_ptr=None, GOUT: tl.constexpr = False):
    """머리 역전파 셋을 한 커널로 -- 행 조각(CHUNK) 하나 x 열 타일(BN) 하나를 맡아 행 블록을 돈다.

        dPre2[m, n] = (dOut[m, :] @ Wh[:, n]) * (1 - Z[m, n]^2)     (bf16 로 쓴다)
        db2 부분합  = sum_m dPre2[m, n]                               (조각마다 하나)
        dWh 부분합  = sum_m dOut[m, :]^T Z[m, n]                       (조각마다 하나)

    예전에는 `dgrad_tanh` (EPI 2) 와 `heads_wgrad` 가 Z (M x 1024 bf16 = 128 MB) 를 **따로** 읽었고,
    bias 부분합은 행 블록마다 (M/128 x N) 를 써서 torch 가 다시 더했다.  여기서는 Z 타일을 한 번
    읽어 셋을 다 낸다.  dOut @ Wh 의 점곱은 `_mm_kernel` F32DOT 와 같은 모양(행 블록 128, K 한 번)이라
    dPre2 는 비트까지 같다.  FP8 wgrad 전치 사본 (`_tq_store`, 128 행 블록 스케일) 도 행 블록마다 쓴다.

    잔차 몸통 (v3): 마지막 층 출력 Z = h_L 은 tanh 가 아니다 -- 미분은 tanh 몫 T (`TSEP`, Z 와 같은
    stride) 로 하고 dWh 는 Z 로 한다.  GOUT 면 dZ = dOut @ Wh (경사 흐름 g_L, (M, N) 연속) 도 쓴다.
    """
    pn = tl.program_id(0)
    s = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN)
    rh = tl.arange(0, BH)
    mn = rn < N
    mh = rh < H
    w = tl.load(wh_ptr + rh[:, None] * swh + rn[None, :] * swn,
                mask=mh[:, None] & mn[None, :], other=0.0)                        # (BH, BN)
    if GBF16:
        wb = w.to(tl.bfloat16)
    bacc = tl.zeros((BN,), dtype=tl.float32)
    wacc = tl.zeros((BH, BN), dtype=tl.float32)
    amx = 0.0
    r0 = s * CHUNK
    # 끝을 M 에서 자른다 -- 통째로 M 밖인 행 블록을 돌면 `_tq_store` 의 블록 스케일 쓰기
    # (tqs[r // BM]) 가 버퍼 밖을 쓴다 (한 번 그렇게 dWh 한 줄을 깼다).
    hi = tl.minimum(r0 + CHUNK, M)
    for r in range(r0, hi, BM):
        rm = r + tl.arange(0, BM)
        mm = rm < M
        g = tl.load(g_ptr + rm[:, None] * sgm + rh[None, :] * sgh,
                    mask=mm[:, None] & mh[None, :], other=0.0)                    # (BM, BH)
        if GBF16:
            # acc16 판: dPre2 가 어차피 e4m3 로 가므로 dZ 점곱을 bf16 입력으로 (tf32 보다 가볍다)
            gb = g.to(tl.bfloat16)
            acc = tl.dot(gb, wb)
        else:
            acc = tl.dot(g, w, input_precision="tf32")                             # (BM, BN)
        zb = tl.load(z_ptr + rm[:, None] * szm + rn[None, :] * szn,
                     mask=mm[:, None] & mn[None, :], other=0.0)
        zt = zb.to(tl.float32)
        if GOUT:
            tl.store(go_ptr + rm[:, None] * N + rn[None, :], acc.to(go_ptr.dtype.element_ty),
                     mask=mm[:, None] & mn[None, :])
        if TSEP:
            tt = tl.load(t_ptr + rm[:, None] * szm + rn[None, :] * szn,
                         mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
            acc = acc * (1.0 - tt * tt)
        else:
            acc = acc * (1.0 - zt * zt)
        acc = tl.where(mm[:, None] & mn[None, :], acc, 0.0)
        if OUT:
            tl.store(out_ptr + rm[:, None] * som + rn[None, :] * son,
                     acc.to(out_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])
        if AQ:
            # dgrad A 연산자: 행마다 이 열 블록(BN 칸 = dgrad 의 K 조각) 스케일 -- aqs[m, pn]
            rs = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-30) * (1.0 / TQ_MAX)
            tl.store(aqs_ptr + rm * sas + pn, rs, mask=mm)
            tl.store(aq_ptr + rm[:, None] * saq + rn[None, :],
                     (acc / rs[:, None]).to(tl.float8e4nv), mask=mm[:, None] & mn[None, :])
        bacc += tl.sum(acc, axis=0)
        if AMAX:
            amx = tl.maximum(amx, tl.max(tl.max(tl.abs(acc), axis=1), axis=0))
        _tq_store(acc, rm, rn, mm, mn, r // BM, N, tq_ptr, tqs_ptr, stq, TQ, TQ_FIXED, TQ_MAX)
        if GBF16:
            wacc = tl.dot(tl.trans(gb), zb, wacc)
        elif WBF16:
            wacc = tl.dot(tl.trans(g.to(tl.bfloat16)), zb, wacc)                   # (BH, BN)
        else:
            wacc = tl.dot(tl.trans(g), zt, wacc, input_precision="tf32")
    tl.store(bpart_ptr + s * N + rn, bacc, mask=mn)
    tl.store(wpart_ptr + s * H * N + rh[:, None] * N + rn[None, :], wacc,
             mask=mh[:, None] & mn[None, :])
    if AMAX:
        tl.atomic_max(amax_ptr, amx)


#: 머리 역전파를 `_hback_kernel` 하나로 (끄면 `dgrad_tanh` + `heads_wgrad` 둘).  끄기
#: `AIRCOMBAT_HEADS_BACK=0`.
import os as _os
HEADS_BACK = _os.environ.get("AIRCOMBAT_HEADS_BACK", "1") != "0"


#: `_hback_kernel` 타일 (sm_120 실측으로 고른다)
HB = dict(BN=32, warps=4, stages=1, waves=16, wbf16=True)
#: 블록 스케일 dgrad 판 (`aq`): 열 타일 = A 스케일 조각 BLK_K
HB_AQ = dict(HB, BN=64, warps=8,
             gbf16=os.environ.get("AIRCOMBAT_HB_GBF16", "1") == "1")   # dZ 점곱 bf16 (기본 켬, 끄기 =0)


def heads_back(g, wh, z, amax=None, tq=None, tqs=None, split: int = 0, aq=None, aqs=None,
               out: bool = True, bn: int = 0, t=None, gout=None):
    """g (M,H) fp32 = dOut, wh (H,N) fp32, z (M,N) bf16 -> (dPre2 (M,N) bf16, db2 (N,), dWh (H,N)).

    잔차 몸통: `t` = 마지막 층 tanh 몫 (미분용, z 와 같은 모양), `gout` (M,N) bf16 = dOut @ Wh.
    """
    M, H = g.shape
    N = wh.shape[1]
    hb = HB_AQ if aq is not None else HB
    BM, BN = 128, (bn or hb["BN"])
    BH = max(16, triton.next_power_of_2(H))
    nt = triton.cdiv(N, BN)
    S = split or max(1, min(128, triton.cdiv(hb["waves"] * 70, nt)))
    chunk = triton.cdiv(triton.cdiv(M, S), BM) * BM
    S = triton.cdiv(M, chunk)
    o = torch.empty(M, N, device=g.device, dtype=BF16) if out else g
    bpart = torch.empty(S, N, device=g.device, dtype=F32)
    wpart = torch.empty(S, H, N, device=g.device, dtype=F32)
    kw = _tq_args(tq, tqs, 0.0, _q()[0])
    if aq is not None:
        kw.update(aq_ptr=aq, aqs_ptr=aqs, saq=aq.stride(0), sas=aqs.stride(0), AQ=True)
        kw.setdefault("TQ_MAX", _q()[0])
    if t is not None:
        _same(t, z)
        kw.update(t_ptr=t, TSEP=True)
    if gout is not None:
        assert gout.is_contiguous() and gout.shape == z.shape
        kw.update(go_ptr=gout, GOUT=True)
    _hback_kernel[(nt, S)](
        g, wh, z, o, bpart, wpart, amax if amax is not None else bpart,
        M, N, H, g.stride(0), g.stride(1), wh.stride(0), wh.stride(1), z.stride(0), z.stride(1),
        o.stride(0) if out else 0, o.stride(1) if out else 0, chunk,
        BM=BM, BN=BN, BH=BH, AMAX=amax is not None, WBF16=hb["wbf16"], OUT=out,
        GBF16=hb.get("gbf16", False),
        num_warps=hb["warps"],
        num_stages=hb["stages"], **kw)
    return (o if out else None), bpart.sum(0), wpart.sum(0)


@triton.jit
def _norm_kernel(x_ptr, sh_ptr, sc_ptr, keep_ptr, out_ptr, M, K, KP, sxm, som,
                 CLIP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                 idx_ptr=None, cnt_ptr=None, GATHER: tl.constexpr = False):
    """out[:, :K] = where(keep, clip((x - shift) * scale), 0) -> bf16,  out[:, K:KP] = 0.

    GATHER 면 out 의 행 r (< *cnt_ptr) 이 x 의 행 idx[r] 이다 (`compact` 가 낸 목록).
    """
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    if GATHER:
        cnt = tl.load(cnt_ptr)
        if pm * BM >= cnt:
            return
        live = rm < cnt
        src = tl.load(idx_ptr + rm, mask=live, other=0)
    else:
        live = rm < M
        src = rm
    for k0 in range(0, KP, BK):
        kk = k0 + rk
        inb = kk < K
        x = tl.load(x_ptr + src[:, None] * sxm + kk[None, :],
                    mask=live[:, None] & inb[None, :], other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + kk, mask=inb, other=0.0)
        sc = tl.load(sc_ptr + kk, mask=inb, other=0.0)
        kp = tl.load(keep_ptr + kk, mask=inb, other=0)
        z = (x - sh[None, :]) * sc[None, :]
        z = tl.minimum(tl.maximum(z, -CLIP), CLIP)
        z = tl.where((kp[None, :] != 0) & inb[None, :], z, 0.0)
        tl.store(out_ptr + rm[:, None] * som + kk[None, :], z.to(tl.bfloat16),
                 mask=live[:, None] & (kk[None, :] < KP))


@triton.jit
def _norm2_kernel(x_ptr, rows_ptr, sh1, sc1, kp1, o1, sh2, sc2, kp2, o2, M, K, KP, sxm, so1, so2,
                  CLIP: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                  t1=None, t2=None, st1=0, st2=0, XT: tl.constexpr = False, XS: tl.constexpr = 1.0):
    """`_norm_kernel` 둘(정책·가치 몸통)을 한 번 읽기로.  `ROWS` 면 x 의 행을 `rows[m]` 로
    모은다 (갱신 미니배치: 버퍼에서 바로 -- gather 를 따로 안 돈다).  식은 `_norm_kernel` 과
    같은 순서라 값이 비트까지 같다."""
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mr = rm < M
    if ROWS:
        src = tl.load(rows_ptr + rm, mask=mr, other=0).to(tl.int64)
    else:
        src = rm.to(tl.int64)
    rk = tl.arange(0, BK)
    for k0 in range(0, KP, BK):
        kk = k0 + rk
        inb = kk < K
        x = tl.load(x_ptr + src[:, None] * sxm + kk[None, :],
                    mask=mr[:, None] & inb[None, :], other=0.0).to(tl.float32)
        st = mr[:, None] & (kk[None, :] < KP)
        sh = tl.load(sh1 + kk, mask=inb, other=0.0)
        sc = tl.load(sc1 + kk, mask=inb, other=0.0)
        kp = tl.load(kp1 + kk, mask=inb, other=0)
        z = (x - sh[None, :]) * sc[None, :]
        z = tl.minimum(tl.maximum(z, -CLIP), CLIP)
        z = tl.where((kp[None, :] != 0) & inb[None, :], z, 0.0)
        tl.store(o1 + rm[:, None] * so1 + kk[None, :], z.to(tl.bfloat16), mask=st)
        if XT:
            # dW1 의 B 연산자: e4m3(bf16(z) * XS) 를 전치로 -- `quant_t(o1, XS)` 와 같은 식
            q = (z.to(tl.bfloat16).to(tl.float32) * XS).to(tl.float8e4nv)
            tl.store(t1 + kk[None, :] * st1 + rm[:, None], q, mask=st)
        sh = tl.load(sh2 + kk, mask=inb, other=0.0)
        sc = tl.load(sc2 + kk, mask=inb, other=0.0)
        kp = tl.load(kp2 + kk, mask=inb, other=0)
        z = (x - sh[None, :]) * sc[None, :]
        z = tl.minimum(tl.maximum(z, -CLIP), CLIP)
        z = tl.where((kp[None, :] != 0) & inb[None, :], z, 0.0)
        tl.store(o2 + rm[:, None] * so2 + kk[None, :], z.to(tl.bfloat16), mask=st)
        if XT:
            q = (z.to(tl.bfloat16).to(tl.float32) * XS).to(tl.float8e4nv)
            tl.store(t2 + kk[None, :] * st2 + rm[:, None], q, mask=st)


#: 입력 폭을 이 배수로 채운다.  343 처럼 8 의 배수가 아니면 bf16 행이 16 B 정렬이 안 돼
#: L1 GEMM 이 3.25 ms (정렬 시 ~0.5 ms), cuBLAS dW1 이 align1 커널로 떨어진다.
PAD = 32


def padded(k: int) -> int:
    return ((k + PAD - 1) // PAD) * PAD


def normalize(obs, shift, scale, keep, clip: float = 10.0, idx=None, cnt=None):
    """관측 정규화 (`my_network.ObsNorm` 과 같은 식) -> bf16, 폭은 `padded(K)` (뒤는 0).

    `ObsNorm.forward`:  where(keep, clamp((obs.float() - shift) * scale, +-clip), 0)

    `idx`/`cnt` (`compact` 의 출력) 를 주면 행 `idx[:cnt]` 만 모아 앞에서부터 채운다.
    """
    M, K = obs.shape
    KP = padded(K)
    _CLIP[0] = float(clip)
    out = torch.empty(M, KP, device=obs.device, dtype=BF16)
    if keep.dtype == torch.bool:
        keep = keep.to(torch.uint8)
    _norm_kernel[(triton.cdiv(M, 64),)](
        obs, shift, scale, keep, out, M, K, KP, obs.stride(0), out.stride(0),
        CLIP=clip, BM=64, BK=128, idx_ptr=idx, cnt_ptr=cnt, GATHER=idx is not None,
        num_warps=4)
    return out


def normalize2(x, rows, a: tuple, b: tuple, clip: float = 10.0, xt: bool = False):
    """몸통 둘의 정규화를 한 커널로 -- `normalize(x, *a)`, `normalize(x, *b)` 와 비트까지 같다.

    `rows` (M,) int64 가 있으면 `x` 는 (N, K) 버퍼 전체이고 행 `rows` 만 모아 정규화한다
    (`x[rows]` 를 따로 만들지 않는다).  a / b = (shift, scale, keep).
    """
    K = x.shape[1]
    M = rows.shape[0] if rows is not None else x.shape[0]
    KP = padded(K)
    _CLIP[0] = float(clip)
    o1 = torch.empty(M, KP, device=x.device, dtype=BF16)
    o2 = torch.empty(M, KP, device=x.device, dtype=BF16)
    k1 = a[2].to(torch.uint8) if a[2].dtype == torch.bool else a[2]
    k2 = b[2].to(torch.uint8) if b[2].dtype == torch.bool else b[2]
    kw = {}
    t1 = t2 = None
    if xt:
        # FP8 wgrad 의 dW1 B 연산자 (x 의 전치 e4m3) 를 같이 쓴다 -- `_Body` 가 `quant_t` 로 x 를
        # 다시 읽지 않게.  스케일은 `_Body.forward` 의 `ctx.xs` 와 같은 식.
        t1, t2 = _t8(M, KP, x.device), _t8(M, KP, x.device)
        kw = dict(t1=t1, t2=t2, st1=t1.stride(0), st2=t2.stride(0), XT=True, XS=_q()[1] / float(clip))
    _norm2_kernel[(triton.cdiv(M, 64),)](
        x, rows if rows is not None else x, a[0], a[1], k1, o1, b[0], b[1], k2, o2,
        M, K, KP, x.stride(0), o1.stride(0), o2.stride(0),
        CLIP=clip, ROWS=rows is not None, BM=64, BK=128, num_warps=4, **kw)
    if xt:
        return o1, o2, t1, t2
    return o1, o2


def _grid(M, N, BM, BN):
    return (triton.cdiv(M, BM) * triton.cdiv(N, BN),)


def mm_tanh(x, w, b, tq=None, cnt=None, q8=None, res=None, tout=None, q8s=None, tqf=None):
    """tanh(x @ w^T + b).  x (M,K) bf16, w (N,K) bf16, b (N,) fp32 -> (M,N) bf16.

    `tq` (N, M) e4m3 를 주면 출력의 전치 FP8 사본도 쓴다 (고정 스케일 448 -- tanh).
    `cnt` (디바이스 int32 (1,)) 를 주면 앞 cnt 행만 계산한다 (`_mm_kernel` HAS_CNT).
    잔차 몸통: `res` 를 더하고 (res + tanh(...)), `tout` 에 tanh 몫을 쓴다.  `q8s` / `tqf` 는
    q8 · 전치 사본의 고정 스케일 (기본 활성 쪽 / 상대 쪽 상한 -- 출력 상한이 1 일 때).
    """
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=BF16)
    _mm_kernel[_grid(M, N, _BM, _BN)](
        x, w, b, x, y, y, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        y.stride(0), y.stride(1), 0, 0,
        BM=_BM, BN=_BN, BK=_BK, GM=_GM, EPI=1, HAS_BIAS=True, F32DOT=False,
        cnt_ptr=cnt, HAS_CNT=cnt is not None,
        q8_ptr=q8, sq8=q8.stride(0) if q8 is not None else 0, Q8=q8 is not None,
        Q8S=_q()[0] if q8s is None else float(q8s),
        num_warps=_NW, num_stages=_NS, **_tq_args(tq, None, _q()[1] if tqf is None else tqf),
        **_res_args(y, res, tout, None))
    return y


def heads(z, wh, bh, cnt=None):
    """z (M,1024) bf16 @ wh (H,1024) fp32 ^T + bh -> (M,H) fp32 (tf32 점곱, fp32 누산)."""
    M, K = z.shape
    H = wh.shape[0]
    out = torch.empty(M, H, device=z.device, dtype=F32)
    BN = max(16, triton.next_power_of_2(H))
    _mm_kernel[_grid(M, H, 128, BN)](
        z, wh, bh, z, out, out, M, H, K, z.stride(0), z.stride(1), wh.stride(0), wh.stride(1),
        out.stride(0), out.stride(1), 0, 0,
        BM=128, BN=BN, BK=64, GM=8, EPI=0, HAS_BIAS=True, F32DOT=True,
        cnt_ptr=cnt, HAS_CNT=cnt is not None,
        num_warps=4, num_stages=2)
    return out


def dgrad_tanh(g, w_t, t, f32dot: bool, amax=None, tq=None, tqs=None, res=None, gout=None):
    """(g @ w_t^T) * (1 - t^2) -> bf16, 그리고 열 합(= bias 경사) fp32.

    g (M,K), w_t (N,K) (= 원래 W 의 전치), t (M,N) bf16 (그 층의 tanh 출력).
    잔차 몸통: `res` (경사 흐름) 를 (1 - t^2) 전에 더하고 `gout` 에 그 합을 쓴다.
    """
    M, K = g.shape
    N = w_t.shape[0]
    out = torch.empty(M, N, device=g.device, dtype=BF16)
    BM, BN, BK = (128, 128, 64) if f32dot else (_BM, _BN, _BK)
    part = torch.empty(triton.cdiv(M, BM), N, device=g.device, dtype=F32)
    _mm_kernel[_grid(M, N, BM, BN)](
        g, w_t, g, t, out, part, M, N, K, g.stride(0), g.stride(1),
        w_t.stride(0), w_t.stride(1), out.stride(0), out.stride(1), t.stride(0), t.stride(1),
        BM=BM, BN=BN, BK=BK, GM=8, EPI=2, HAS_BIAS=False, F32DOT=f32dot,
        amax_ptr=amax, AMAX=amax is not None,
        num_warps=8, num_stages=1 if f32dot else _NS, **_tq_args(tq, tqs, 0.0, _q()[0]),
        **_res_args(out, res, None, gout))
    return out, part.sum(0)


def heads_wgrad(g, z, chunk: int = 2048):
    """g (M,H) fp32, z (M,N) bf16 -> g^T @ z (H,N) fp32.  split-K 부분합 후 합산 (결정적)."""
    M, H = g.shape
    N = z.shape[1]
    S = triton.cdiv(M, chunk)
    BH = max(16, triton.next_power_of_2(H))
    part = torch.empty(S, H, N, device=g.device, dtype=F32)
    _wgrad_kernel[(triton.cdiv(N, 128), S)](
        g, z, part, M, H, N, g.stride(0), g.stride(1), z.stride(0), z.stride(1),
        BH=BH, BN=128, BK=64, CHUNK=chunk, num_warps=4, num_stages=2)
    return part.sum(0)


# =============================================================================
# 몸통 L 층 (v2 = 2 층, v3 = 4 층 + 잔차)                     v3 일반화 2026-09-26
# =============================================================================
#
# 몸통 하나는 nn.Linear 목록 `lins` 와 잔차 여부 `res` 다.
#
#     res 거짓 (v2)   h_1 = tanh(W_1 x + b_1),  h_{k+1} = tanh(W_{k+1} h_k + b_{k+1})
#     res 참   (v3)   h_1 = tanh(W_1 x + b_1),  h_{k+1} = h_k + tanh(W_{k+1} h_k + b_{k+1})
#
# v2 는 L = 2, res 거짓으로 **옛 두 층 코드와 같은 커널을 같은 인자로** 부른다 (값 비트 동일 --
# 옛 파일과 대조했다, `docs/학습_루프_속도.md` 12 절).
#
# 잔차 몸통의 FP8: h_k 의 절댓값 상한은 k (tanh k 개의 합) 라 고정 스케일을 `bound` 로 나눈다 --
# 다음 층 A 연산자 사본 `q8` 은 (활성 쪽 상한) / k, dW 전치 사본은 (상대 쪽 상한) / k.  fp16 두 단계
# 누산(acc16)의 넘침 보장(64 x 32 x 16 < 65504)이 그대로 선다.
#
# 역전파 (잔차):  g_L = dOut @ Wh,   dA_k = g_k * (1 - t_k^2),   g_{k-1} = g_k + dA_k @ W_k
# `g` (경사 흐름) 는 bf16 로 둔다 -- dA 가 이미 bf16 (FP8 dgrad 면 e4m3) 이라 그보다 거칠지 않다
# (fp32 로 두어 재 보면 합성 경사 cos 0.9999762 -> 0.9999768 -- 차이가 없다).
# t_k (tanh 몫) 는 순전파 에필로그가 따로 쓴다 (h_k - h_{k-1} 로 되살리면 bf16 반올림이 섞인다).


def bound(i: int, res: bool) -> float:
    """층 i (0 부터) 출력의 절댓값 상한 -- tanh 면 1, 잔차면 i + 1."""
    return float(i + 1) if res else 1.0


def _prep_ok(prep, x, L: int) -> bool:
    return (prep is not None and prep["kp"] == x.shape[1] and prep["L"] == L
            and (not FP8["fwd"] or L < 2 or ("wq1" in prep and prep.get("q") == _q()))
            and (not FP8["fwd1"] or ("w1q" in prep and prep.get("q") == _q())))


def _fwd(x, ws, bs, wh, bh, res: bool = False, cnt=None, hts=None, prep=None, keep: bool = False,
         keep_h: bool = False):
    """몸통 L 층 + 머리 -- `_Body.forward` 와 `body_heads_where` 가 **같은 이 함수**를 탄다.

    ws / bs: 층별 fp32 가중치 · bias.  돌려주는 것: (머리 출력 (M,H) fp32, hs, ts, wbs) --
    hs[i] = 층 i 출력 (bf16), ts[i] = 그 tanh 몫 (잔차가 아니면 hs[i] 자신, 잔차면 `keep` 일 때만
    따로 -- 역전파용), wbs = bf16 가중치.  `cnt` 를 주면 앞 cnt 행만 (나머지 행은 쓰레기).
    잔차 몸통은 `keep_h` 가 아니면 다 쓴 h 를 바로 놓는다 (hs 의 그 자리는 None -- 롤아웃 · FP8
    wgrad 갱신은 마지막 h 만 읽는다.  층 넷을 다 들고 있으면 몸통당 0.5 GB 가 더 선다).
    `hts` 는 FP8 wgrad 의 전치 사본 자리 (층 0 .. L-2 출력).  `prep` (`prep_body`) 를 주면 가중치
    변환(패딩 · bf16 · e4m3)을 다시 안 한다 -- 같은 값이다.
    """
    L = len(ws)
    qa, qb = _q()
    if _prep_ok(prep, x, L):
        wbs = [prep[f"wb{i}"] for i in range(L)]
    else:
        prep = None
        w1 = ws[0]
        if x.shape[1] != w1.shape[1]:            # 입력이 `padded` 폭이면 W1 도 0 으로 채운다
            w1 = torch.nn.functional.pad(w1, (0, x.shape[1] - w1.shape[1]))
        wbs = [w1.to(BF16)] + [w.to(BF16) for w in ws[1:]]
    M = x.shape[0]
    fwd8 = FP8["fwd"]
    hq = None
    if fwd8 and L > 1:
        hq = torch.empty(M, ws[0].shape[0], device=x.device, dtype=torch.float8_e4m3fn)
    ht0 = hts[0] if hts is not None and L > 1 else None
    if FP8["fwd1"]:
        # 첫 층도 e4m3: 정규화 관측 (|x| <= clip) 을 고정 스케일 cap/clip 로, W1 은 행 스케일.
        # 롤아웃·갱신이 같은 `_fwd` 라 ratio = 1 은 그대로.
        xs1 = qa / _CLIP[0]
        if prep is not None:
            w1q, s1 = prep["w1q"], prep["s1"]
        else:
            w1p = ws[0]
            if x.shape[1] != w1p.shape[1]:
                w1p = torch.nn.functional.pad(w1p, (0, x.shape[1] - w1p.shape[1]))
            w1q, s1 = _quant_rows(w1p, qb)
        h = mm8(quant_fixed(x, xs1), w1q, s1, bias=bs[0], fixed=xs1, epi=1, cnt=cnt,
                tq=ht0, tq_fixed=qb, q8=hq)
    else:
        # FP8 fwd 면 둘째 층 A 연산자를 첫 층 에필로그가 e4m3 로 바로 쓴다 (mm8 즉석 변환과 비트 동일)
        h = mm_tanh(x, wbs[0], bs[0], tq=ht0, cnt=cnt, q8=hq)
    hs, ts = [h], [h if keep or not res else None]
    for i in range(1, L):
        last = i == L - 1
        b_in, b_out = bound(i - 1, res), bound(i, res)
        nq = (torch.empty(M, ws[i].shape[0], device=x.device, dtype=torch.float8_e4m3fn)
              if fwd8 and not last else None)
        ht = hts[i] if hts is not None and not last else None
        r = hs[-1] if res else None
        tout = torch.empty(M, ws[i].shape[0], device=x.device, dtype=BF16) if res and keep else None
        extra = {}
        if nq is not None:
            extra.update(q8=nq, q8s=qa / b_out)
        if fwd8:
            if prep is not None:
                wq, sq = prep[f"wq{i}"], prep[f"sq{i}"]
            else:
                wq, sq = _quant_rows(ws[i], qb)
            if ht is not None:
                extra.update(tq=ht, tq_fixed=qb / b_out)
            h = mm8(hq, wq, sq, bias=bs[i], fixed=qa / b_in, epi=1, cnt=cnt, res=r, tout=tout,
                    **extra)
        else:
            if ht is not None:
                extra.update(tq=ht, tqf=qb / b_out)
            h = mm_tanh(hs[-1], wbs[i], bs[i], cnt=cnt, res=r, tout=tout, **extra)
        hq = nq
        if res and not keep_h:
            hs[-1] = r = None                    # 다음 층 잔차로 쓰고 끝났다
        hs.append(h)
        ts.append(tout if res else h)
    return heads(hs[-1], wh, bh, cnt=cnt), hs, ts, wbs


class _Body(torch.autograd.Function):
    """x (M,K1) bf16 -> 몸통 L 층 -> 머리 (M,H) fp32.  파라미터는 fp32 마스터.

    apply(x, wh, bh, xt, res, W_1, b_1, ..., W_L, b_L).
    """

    @staticmethod
    def forward(ctx, x, wh, bh, xt, res, *wb):
        ws, bs = list(wb[0::2]), list(wb[1::2])
        L = len(ws)
        ctx.L, ctx.res, ctx.k1 = L, bool(res), ws[0].shape[1]
        # FP8 wgrad: 역전파가 쓸 전치 e4m3 사본을 순전파 에필로그가 같이 쓴다 (갱신 때만 --
        # 롤아웃은 경사가 없어 `needs_input_grad` 가 거짓이다.  bf16 출력은 그대로라 logits 무관).
        wg = FP8["wgrad"] and any(ctx.needs_input_grad)
        M = x.shape[0]
        hts = [_t8(M, ws[i].shape[0], x.device) for i in range(L - 1)] if wg else None
        out, hs, ts, wbs = _fwd(x, ws, bs, wh, bh, res=res, hts=hts, keep=True, keep_h=not wg)
        ctx.fp8_dgrad = FP8["dgrad"]
        ctx.wg = wg
        if wg:
            ctx.xs = _q()[1] / _CLIP[0]
            xin = xt if xt is not None else quant_t(x, ctx.xs)
            # FP8 wgrad 면 dW 가 전치 사본을 읽으므로 bf16 h 는 마지막(머리 dWh)만 둔다
            # (잔차면 `_fwd` 가 이미 놓았다)
            keep_h = [None] * (L - 1) + [hs[-1]]
        else:
            xin, hts = x, [None] * (L - 1)
            keep_h = hs
        ctx.save_for_backward(xin, wh, *keep_h, *ts, *hts, *wbs, *ws)
        return out

    @staticmethod
    def backward(ctx, dout):
        L, res, wg = ctx.L, ctx.res, ctx.wg
        sv = ctx.saved_tensors
        xin, wh = sv[0], sv[1]
        o = 2
        hs = list(sv[o:o + L]); o += L
        ts = list(sv[o:o + L]); o += L
        hts = list(sv[o:o + L - 1]); o += L - 1
        wbs = list(sv[o:o + L]); o += L
        ws = list(sv[o:o + L])
        dout = dout.contiguous()
        M = dout.shape[0]
        dev = dout.device
        qa, qb = _q()
        nb = triton.cdiv(M, SBLK)

        def tbuf(n: int):
            if not wg:
                return None, None
            return _t8(M, n, dev), torch.empty(nb, n, device=dev, dtype=F32)

        dg8 = ctx.fp8_dgrad
        amax = torch.zeros(1, device=dev, dtype=F32) if dg8 else None
        z = hs[-1]
        tz = ts[-1] if res else None                      # 잔차면 미분은 tanh 몫으로
        nL = ws[-1].shape[0]
        g = torch.empty(M, nL, device=dev, dtype=BF16) if res and L > 1 else None
        dT, sT = tbuf(nL)
        blk = HEADS_BACK and dg8 and ACC16[0]
        dq = dqs = None
        if blk:
            # 블록 스케일 dgrad (ACC16 판): dA 는 bf16 없이 (행, BLK_K 칸) 스케일 e4m3 하나만
            dq = torch.empty(M, nL, device=dev, dtype=torch.float8_e4m3fn)
            dqs = torch.empty(M, triton.cdiv(nL, BLK_K), device=dev, dtype=F32)
            dA, db, dwh = heads_back(dout, wh, z, tq=dT, tqs=sT, aq=dq, aqs=dqs,
                                     out=not wg, bn=BLK_K, t=tz, gout=g)
        elif HEADS_BACK:
            dA, db, dwh = heads_back(dout, wh, z, amax=amax, tq=dT, tqs=sT, t=tz, gout=g)
        else:
            dA, db = dgrad_tanh(dout, wh.t(), z if tz is None else tz, f32dot=True, amax=amax,
                                tq=dT, tqs=sT, gout=g)             # (M,1024) bf16
            dwh = heads_wgrad(dout, z)
        dbh = dout.sum(0)
        dW, dB = [None] * L, [None] * L
        dB[L - 1] = db
        for k in range(L - 1, 0, -1):
            # dW_k = dA_k^T h_{k-1}
            if wg:
                dW[k] = wg8(dT, sT, hts[k - 1], None, M, bound(k - 1, res) / qb)
            else:
                dW[k] = torch.mm(dA.t(), hs[k - 1], out_dtype=F32)
            # 한 층 아래로: g_{k-1} = [g_k +] dA_k W_k,   dA_{k-1} = g_{k-1} (1 - t_{k-1}^2)
            n = ws[k - 1].shape[0]
            chain = k - 1 >= 1                            # 아래에 dgrad 가 하나 더 있다
            gn = torch.empty(M, n, device=dev, dtype=BF16) if res and chain else None
            dT2, sT2 = tbuf(n)
            if dg8:
                wtq, st = _quant_rows(ws[k].t(), qb)                  # W_k^T 행 = dH 의 열
                if blk:
                    aq2 = ((torch.empty(M, n, device=dev, dtype=torch.float8_e4m3fn),
                            torch.empty(M, triton.cdiv(n, BLK_K), device=dev, dtype=F32))
                           if chain else None)
                    dA2, db2 = mm8b(dq, dqs, wtq, st, t=ts[k - 1], tq=dT2, tqs=sT2,
                                    res=g, gout=gn, aq_out=aq2,
                                    out=not wg)
                    dq, dqs = aq2 if chain else (None, None)
                else:
                    # A (dA) 는 bf16 을 읽어 즉석 변환한다 -- 텐서 스케일(amax)이 앞 커널이 끝나야
                    # 나오므로 미리 e4m3 로 못 쓴다.  따로 `quant8` 패스를 돌면 0.26 ms 로 더 느리다.
                    amax2 = torch.zeros(1, device=dev, dtype=F32) if chain else None
                    dA2, db2 = mm8(dA, wtq, st, t=ts[k - 1], amax=amax, epi=2, tq=dT2, tqs=sT2,
                                   res=g, gout=gn, amaxo=amax2)
                    amax = amax2
            else:
                dA2, db2 = dgrad_tanh(dA, wbs[k].t(), ts[k - 1], f32dot=False, tq=dT2, tqs=sT2,
                                      res=g, gout=gn)             # (M,1024) bf16
            dB[k - 1] = db2
            dA, g, dT, sT = dA2, gn, dT2, sT2
        if wg:
            dW[0] = wg8(dT, sT, xin, None, M, 1.0 / ctx.xs)        # xin = 전치 e4m3 사본
        else:
            dW[0] = torch.mm(dA.t(), xin, out_dtype=F32)
        if dW[0].shape[1] != ctx.k1:
            dW[0] = dW[0][:, :ctx.k1]
        grads = [None, dwh, dbh, None, None]
        for w_, b_ in zip(dW, dB):
            grads += [w_, b_]
        return tuple(grads)


#: 정규화 관측의 절댓값 상한 (`normalize` 의 clip) -- dW1 FP8 스케일 448/clip.
_CLIP = [10.0]


def _cat_heads(head_ws, head_bs):
    wh = torch.cat(head_ws, 0) if len(head_ws) > 1 else head_ws[0]
    bh = torch.cat(head_bs, 0) if len(head_bs) > 1 else head_bs[0]
    return wh, bh


def body_raw(x, lins, head_ws, head_bs, xt=None, prep=None, res: bool = False):
    """`body_heads` 와 같은데 머리 출력 (M, sum H) 를 **자르지 않고** 돌려준다 (융합 손실용).
    `xt` = `normalize2(..., xt=True)` 가 같이 쓴 x 의 전치 e4m3 (FP8 wgrad 의 dW1 B 연산자)."""
    if prep is not None and not torch.is_grad_enabled():
        return _apply(x, lins, None, None, prep, res=res)
    wh, bh = _cat_heads(head_ws, head_bs)
    return _apply(x, lins, wh, bh, xt=xt, res=res)


def prep_body(lins, head_ws, head_bs, kp: int) -> dict:
    """롤아웃 동안 안 바뀌는 가중치 변환을 한 번에 -- `_fwd` 가 스텝마다 하던 것과 같은 연산.

    몸통 하나에 패딩 W1 (bf16), 층별 bf16, (FP8 fwd 면) 둘째 층부터 e4m3 + 행 스케일, (fwd1 면)
    W1 e4m3, 머리 가중치 · bias 잇기.  키는 평평하다 (`wb{i}`, `wq{i}`, `sq{i}`) --
    `fused_policy.FusedV2.prepare` 가 롤아웃 첫머리에 부르고 고정 버퍼에 제자리로 베낀다.
    """
    with torch.no_grad():
        w1 = lins[0].weight
        k1 = w1.shape[1]
        if kp != k1:
            w1 = torch.nn.functional.pad(w1, (0, kp - k1))
        d = dict(L=len(lins), wb0=w1.to(BF16),
                 wh=torch.cat(head_ws, 0) if len(head_ws) > 1 else head_ws[0].detach().clone(),
                 bh=torch.cat(head_bs, 0) if len(head_bs) > 1 else head_bs[0].detach().clone())
        for i, l in enumerate(lins[1:], 1):
            d[f"wb{i}"] = l.weight.to(BF16)
        if FP8["fwd1"]:
            d["q"] = _q()
            d["w1q"], d["s1"] = _quant_rows(w1, d["q"][1])
        if FP8["fwd"]:
            # 양자화 상한은 지금 모드의 것 (`_q()` -- fp16 누산 acc16 이면 448 이 아니다).  `_fwd`
            # 가 쓸 때 모드가 같은지 다시 본다 (다르면 그 자리에서 새로 한다).
            d["q"] = _q()
            for i, l in enumerate(lins[1:], 1):
                d[f"wq{i}"], d[f"sq{i}"] = _quant_rows(l.weight, d["q"][1])
    return d


def _wb(lins) -> list:
    out = []
    for l in lins:
        out += [l.weight, l.bias]
    return out


def _apply(x, lins, wh, bh, prep=None, xt=None, res: bool = False):
    """경사가 꺼져 있으면(롤아웃 · 부트스트랩) autograd Function 을 **타지 않는다** -- 같은 `_fwd`.

    `no_grad` 안에서도 `ctx.needs_input_grad` 는 파라미터의 `requires_grad` 를 따라 참이라,
    `_Body.forward` 가 FP8 wgrad 용 전치 사본(`h1t` 에필로그, `quant_t(x)`)을 롤아웃마다 만들고
    있었다 (값은 안 바뀌고 버려진다).  logits 는 비트까지 같다 (`--selftest` 의 ratio = 1)."""
    if not torch.is_grad_enabled():
        if prep is not None:
            wh, bh = prep["wh"], prep["bh"]
        return _fwd(x, [l.weight for l in lins], [l.bias for l in lins], wh, bh, res=res,
                    prep=prep)[0]
    return _Body.apply(x, wh, bh, xt, bool(res), *_wb(lins))


def body_heads(x, lins, head_ws, head_bs, prep=None, res: bool = False):
    """정규화된 입력 `x` (bf16) 를 몸통 (`lins` 는 nn.Linear 목록) + 머리 여럿으로.

    `head_ws` / `head_bs` 는 머리별 (가중치, bias) -- 한 커널로 돌리려고 여기서 잇고,
    결과를 머리별로 잘라 돌려준다 (자르기는 view 라 공짜, 경사는 cat 이 되돌려 나눈다).
    """
    if prep is not None and not torch.is_grad_enabled():
        out = _apply(x, lins, None, None, prep, res=res)
    else:
        wh, bh = _cat_heads(head_ws, head_bs)
        out = _apply(x, lins, wh, bh, res=res)
    sizes = [w.shape[0] for w in head_ws]
    return torch.split(out, sizes, dim=1)


# =============================================================================
# 가린 행만 -- 잘린 판의 부트스트랩 V                          (2026-09-23, 롤아웃)
# =============================================================================
#
# 롤아웃은 스텝마다 잘린 판(시간초과)에 `gamma * V(terminal_obs)` 를 더한다.  예전에는 V 를
# **모든 행**(65,472)에서 냈다 -- 가치 몸통 한 벌 = 스텝당 3 ms, 롤아웃의 15 %.  시간초과는
# 스텝당 한 줌이다 (판 하나 4,000 스텝).  행 수를 호스트가 알면 동기화라 그래프·비동기가 깨지므로
# **개수는 디바이스에 둔다**: 한 프로그램이 마스크를 훑어 행 목록과 개수를 쓰고(`_compact_kernel`),
# 정규화 커널이 그 행만 모으고(GATHER), GEMM 은 개수 뒤 타일에서 곧장 끝난다(HAS_CNT).  격자는
# 전 행 크기 그대로라 한 스텝에 전 판이 한꺼번에 시간초과가 나도(리셋 직후 판이 나란히 가는
# 첫 4,000 스텝) 넘치지 않는다.
#
# 🔴 값은 비트까지 같다 -- 행 하나의 누산 순서는 행 자리·M 과 무관하다 (위 `_mm_kernel` 머리말의
# ratio = 1 과 같은 성질).  `--selftest` 의 "부트스트랩 V 가린 행" 이 전 행 판과 비트로 건다.


@triton.jit
def _compact_kernel(m_ptr, n, idx_ptr, cnt_ptr, BLOCK: tl.constexpr):
    """프로그램 하나: idx[:cnt] = nonzero(m) (오름차순), cnt = sum(m)."""
    base = tl.full((), 0, tl.int32)
    for s in range(0, n, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = (tl.load(m_ptr + o, mask=o < n, other=0) != 0).to(tl.int32)
        c = tl.cumsum(m, 0)
        tl.store(idx_ptr + base + c - 1, o, mask=m != 0)
        base += tl.sum(m, 0)
    tl.store(cnt_ptr, base)


@triton.jit
def _scatter_kernel(v_ptr, sv, idx_ptr, cnt_ptr, out_ptr, BM: tl.constexpr):
    """out[idx[r]] = v[r * sv]  (r < cnt).  값을 옮기기만 한다 (산술 없음)."""
    pm = tl.program_id(0)
    cnt = tl.load(cnt_ptr)
    if pm * BM >= cnt:
        return
    r = pm * BM + tl.arange(0, BM)
    live = r < cnt
    dst = tl.load(idx_ptr + r, mask=live, other=0)
    tl.store(out_ptr + dst, tl.load(v_ptr + r * sv, mask=live, other=0.0), mask=live)


def compact(mask):
    """bool/정수 마스크 (n,) -> (idx int32 (n,), cnt int32 (1,)).  동기화 없음."""
    n = mask.shape[0]
    idx = torch.empty(n, device=mask.device, dtype=torch.int32)
    cnt = torch.empty(1, device=mask.device, dtype=torch.int32)
    _compact_kernel[(1,)](mask, n, idx, cnt, BLOCK=4096, num_warps=8)
    return idx, cnt


def body_heads_where(obs, mask, shift, scale, keep, clip, lins, head_ws, head_bs, prep=None,
                     res: bool = False):
    """`mask` 행에서만 첫 머리의 0 번 열 -> (n,) fp32, 나머지 행은 0.

    = `body_heads(normalize(obs, ...), lins, head_ws, head_bs)[0][:, 0]` 의 mask 행 (비트까지 같다).
    """
    n = obs.shape[0]
    idx, cnt = compact(mask)
    x = normalize(obs, shift, scale, keep, clip, idx=idx, cnt=cnt)
    if prep is not None:
        wh, bh = prep["wh"], prep["bh"]
    else:
        wh, bh = _cat_heads(head_ws, head_bs)
    out = _fwd(x, [l.weight for l in lins], [l.bias for l in lins], wh, bh, res=res, cnt=cnt,
               prep=prep)[0]
    v = torch.zeros(n, device=obs.device, dtype=F32)
    _scatter_kernel[(triton.cdiv(n, 256),)](out, out.stride(0), idx, cnt, v, BM=256, num_warps=4)
    return v


# =============================================================================
# 자체 검사 -- 합성 v2 (입력 343, 은닉 [1024,1024], 머리 9+A / 1+A) / v3 (`--v3`: 1024 x 4 + 잔차)
# =============================================================================

OBS, PRIV, HID, ACT, AUX = 325, 18, 1024, 9, 36
#: 합성 몸통 (층 수, 잔차) -- `selftest(v3=True)` 가 (4, True) 로 바꾼다
_ARCH = [2, False]


def _net():
    import torch.nn as nn
    L, RES = _ARCH

    class Body(nn.Module):
        def __init__(self, d, keep_priv):
            super().__init__()
            self.register_buffer("shift", torch.zeros(d))
            self.register_buffer("scale", torch.ones(d))
            k = torch.ones(d, dtype=torch.bool)
            if not keep_priv:
                k[-PRIV:] = False
            self.register_buffer("keep", k)
            self.l1 = nn.Linear(d, HID)
            self.l2 = nn.Linear(HID, HID)
            self.more = nn.ModuleList([nn.Linear(HID, HID) for _ in range(L - 2)])
            self.lins = [self.l1, self.l2] + list(self.more)

        def norm(self, obs):
            z = ((obs.float() - self.shift) * self.scale).clamp(-10.0, 10.0)
            return torch.where(self.keep, z, torch.zeros_like(z))

        def mlp(self, x):
            h = torch.tanh(self.lins[0](x))
            for lin in self.lins[1:]:
                h = h + torch.tanh(lin(h)) if RES else torch.tanh(lin(h))
            return h

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            W = OBS + PRIV
            self.pi, self.vf = Body(W, False), Body(W, True)
            self.action_net = nn.Linear(HID, ACT)
            self.value_net = nn.Linear(HID, 1)
            self.aux_pi = nn.Linear(HID, AUX)
            self.aux_vf = nn.Linear(HID, AUX)

        # 기준 경로 (precision_v2 와 같은 구성: 몸통만 autocast, 머리 fp32)
        def ref(self, obs, amp: bool):
            outs = []
            for body, hs in ((self.pi, (self.action_net, self.aux_pi)),
                             (self.vf, (self.value_net, self.aux_vf))):
                x = body.norm(obs)
                if amp:
                    with torch.autocast("cuda", BF16, cache_enabled=False):
                        z = body.mlp(x)
                    z = z.float()
                else:
                    z = body.mlp(x)
                outs += [h(z) for h in hs]
            return outs

        def fused(self, obs):
            outs = []
            for body, hs in ((self.pi, (self.action_net, self.aux_pi)),
                             (self.vf, (self.value_net, self.aux_vf))):
                x = normalize(obs, body.shift, body.scale, body.keep)
                outs += list(body_heads(x, body.lins, [h.weight for h in hs],
                                        [h.bias for h in hs], res=_ARCH[1]))
            return outs

    torch.manual_seed(0)
    return Net().cuda()


def _batch(n, g):
    return (torch.randn(n, OBS + PRIV, device="cuda", generator=g).half(),
            torch.randint(0, ACT, (n,), device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g),
            torch.randn(n, AUX, device="cuda", generator=g),
            (torch.rand(n, AUX, device="cuda", generator=g) < 0.7).float())


def _loss(outs, b):
    import torch.nn.functional as F
    logits, apred, values, vpred = outs
    obs, act, old_lp, adv, ret, tgt, msk = b
    lp_all = torch.log_softmax(logits, -1)
    log_prob = lp_all.gather(1, act.unsqueeze(1)).squeeze(1)
    ent = -(lp_all.exp() * lp_all).sum(-1)
    a = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = torch.exp(log_prob - old_lp)
    pg = -torch.min(a * ratio, a * torch.clamp(ratio, 0.8, 1.2)).mean()
    vl = F.mse_loss(ret, values.flatten())
    aux = (((apred - tgt) ** 2 * msk).sum() + ((vpred - tgt) ** 2 * msk).sum()) / msk.sum().clamp(min=1)
    return pg + 0.5 * vl - 0.003 * ent.mean() + 0.1 * aux, logits, log_prob


def _timed(fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(n):
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]


def _graphed(step):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    return g


def selftest(pairs: int = 4, v3: bool = False, fp8: str = "off") -> int:
    import torch.nn as nn
    import precision_v2 as P
    _ARCH[:] = [4, True] if v3 else [2, False]
    set_fp8(fp8)
    print(f"합성 {'v3 (1024 x 4 + 잔차)' if v3 else 'v2 (1024 x 2)'}, FP8 {fp8_mode()}")
    torch.backends.cuda.matmul.allow_tf32 = True
    n = 65536
    gen = torch.Generator(device="cuda").manual_seed(0)
    b = _batch(n, gen)
    ok = True

    # (1) 정확도 -- fp32 eager 기준
    net = _net()
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = net.ref(b[0], amp=False)
    loss0, _, _ = _loss(ref, b)
    net.zero_grad(); loss0.backward()
    g0 = torch.cat([p.grad.flatten() for p in net.parameters()]).double()
    torch.backends.cuda.matmul.allow_tf32 = True
    print("(1) 정확도 (fp32 eager, TF32 off 기준)")
    for tag, f in (("autocast bf16 (지금)", lambda: net.ref(b[0], amp=True)),
                   ("fused triton", lambda: net.fused(b[0]))):
        outs = f()
        loss, logits, _ = _loss(outs, b)
        net.zero_grad(); loss.backward()
        gg = torch.cat([p.grad.flatten() for p in net.parameters()]).double()
        cos = float(torch.nn.functional.cosine_similarity(gg, g0, dim=0))
        le = float((logits - ref[0]).abs().max())
        print(f"    {tag:20s} logit 최대오차 {le:.3e}   경사 cosine {cos:.9f}")
        if tag.startswith("fused"):
            ok &= (cos > 0.99999 and le < 1e-2) if fp8 == "off" else (cos > 0.998 and le < 0.2)

    # (2) ratio = 1 -- 같은 행을 다른 M 으로 불러도 비트가 같은가
    with torch.no_grad():
        big = net.fused(b[0])[0]
        part = net.fused(b[0][:43648])[0]
        odd = net.fused(b[0][:1000])[0]
    d1 = float((big[:43648] - part).abs().max())
    d2 = float((big[:1000] - odd).abs().max())
    print(f"(2) 배치 크기 무관 (롤아웃 M 과 갱신 M): 최대 차 {d1:.1e} / {d2:.1e}  "
          f"-> {'통과' if d1 == 0 and d2 == 0 else '🔴 실패'}")
    ok &= d1 == 0 and d2 == 0

    # (3) 속도 -- 스텝 전체 (순전파+손실+역전파+clip+Adam), CUDA 그래프, 짝 A/B
    def make(kind):
        net = _net()
        opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True, capturable=True)
        if kind == "base":
            P.configure(bf16=True, compile=True, scope="step")

            def step():
                loss, _, _ = _loss(net.ref(b[0], amp=True), b)
                opt.zero_grad(set_to_none=False)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            step = P.compile_step(step)
        else:
            def step():
                loss, _, _ = _loss(net.fused(b[0]), b)
                opt.zero_grad(set_to_none=False)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        # 예열은 옆 스트림에서만 (기본 스트림에 경사를 만들면 캡처가 깨진다).
        # 🔴 망·옵티마이저를 **같이 돌려준다** -- 그래프는 그 텐서들의 주소를 박아 두므로
        # 여기서 놓으면 다음 그래프가 그 메모리를 다시 쓰고, 재생이 남의 메모리를 쓴다
        # (그래프 여럿을 뜬 시험에서 illegal memory access 로 드러났다).
        return _graphed(step), (net, opt, step)

    print("(3) 속도 -- 미니배치 65,536 한 경사 (순전파+손실+역전파+clip+Adam, CUDA 그래프)")
    (ga, ka), (gb, kb) = make("base"), make("fused")
    ra, rb = [], []
    for i in range(pairs):
        ta = _timed(ga.replay)
        tb = _timed(gb.replay)
        ra.append(ta); rb.append(tb)
        print(f"    쌍 {i}: bf16+compile {ta:6.2f} ms   fused {tb:6.2f} ms   "
              f"{100 * (tb - ta) / ta:+5.1f} %")
    ra.sort(); rb.sort()
    print(f"    중앙값: {ra[len(ra)//2]:.2f} -> {rb[len(rb)//2]:.2f} ms")

    # (4) 그래프 재생이 eager 와 같은가
    net = _net()
    with torch.no_grad():
        e = net.fused(b[0])[0].clone()
        obs = b[0].clone()
        out = {}

        def fwd():
            out["x"] = net.fused(obs)[0]
        g = _graphed(fwd)
        g.replay(); torch.cuda.synchronize()
        err = float((out["x"] - e).abs().max())
    print(f"(4) CUDA 그래프 재생 vs eager 최대오차 {err:.1e} -> {'통과' if err == 0 else '🔴'}")
    ok &= err == 0
    print("\n=== " + ("통과" if ok else "🔴 실패") + " ===")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--v3", action="store_true", help="합성 v3 몸통 (1024 x 4 + 잔차)")
    _ap.add_argument("--fp8", default="off", help="FP8 모드 (FP8_MODES, +acc16)")
    _ap.add_argument("--pairs", type=int, default=4)
    _a = _ap.parse_args()
    raise SystemExit(selftest(_a.pairs, v3=_a.v3, fp8=_a.fp8))

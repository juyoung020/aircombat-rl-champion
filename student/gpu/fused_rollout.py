"""롤아웃 끝의 작은 일 셋을 커널 하나씩으로 -- GAE, aux 타깃 v2, 관측 정규화 통계.

셋 다 torch 로는 파이썬 루프 · 작은 중간 텐서 수천 개였다 (이터당 GAE 커널 4,335 개, aux 타깃
3,325 개, 정규화 통계 5,045 개 -- [속도 추가 후보 조사](../../docs/속도_추가후보_조사.md) 4-B · 4-C).
시제품은 조사 에이전트가 짰고 (그 문서 부록 A), 여기서 상수를 원본에서 **생성**하고 배선했다.

    gae(buf, last_values, dones)      buf.advantages / buf._returns 를 채운다 (torch 판과 비트 동일)
    aux2(buf, scale)                  buf.aux_target (fp16) / buf.aux_mask 를 채운다 (fp16 1 ulp 이내)
    colstats(frames)                  (열 합, 열 제곱합) fp64 -- `my_network.update_obs_norm(sums=)`

정합은 `train_gpu --selftest` 의 "롤아웃 끝 커널" 이 torch 판과 댄다.  끄기:
`AIRCOMBAT_FUSED_GAE=0` · `AIRCOMBAT_FUSED_AUX=0` · `AIRCOMBAT_FAST_OBSNORM=0`.
"""
from __future__ import annotations

import os
import sys

import torch
import triton
import triton.language as tl

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GAE_ON = os.environ.get("AIRCOMBAT_FUSED_GAE", "1") != "0"
AUX_ON = os.environ.get("AIRCOMBAT_FUSED_AUX", "1") != "0"
OBSNORM_ON = os.environ.get("AIRCOMBAT_FAST_OBSNORM", "1") != "0"

_OPTS = ["-std=c++17", "--fmad=false"]
_K: dict = {}


def _load(src: str, name: str):
    import nvrtc
    key = (name, torch.cuda.current_device())
    if key not in _K:
        _K[key] = nvrtc.load(src, name, _OPTS)
    return _K[key]


# =============================================================================
# GAE -- 스레드 하나 = 환경 하나.  `_GpuBuffer.compute_returns_and_advantage` 와 비트 동일
# =============================================================================
#
# torch 판의 식과 곱·합 순서를 그대로 옮겼다 (`--fmad=false` 라 곱·합을 따로 반올림한다):
#     delta = (r + (gamma * V') * nnt) - V          gamma 는 fp32 로 내린 값 (torch 스칼라와 같다)
#     A     = delta + (gl * nnt) * A'               gl = fp32(gamma * lambda) -- 파이썬 double 곱 그대로
#     ret   = A + V
_GAE_SRC = r"""
extern "C" __global__ void __launch_bounds__(256)
gae(int T, int B, const float* __restrict__ rew, const float* __restrict__ val,
    const float* __restrict__ starts, const float* __restrict__ lastv,
    const unsigned char* __restrict__ dones, float* __restrict__ adv, float* __restrict__ ret,
    double gamma_d, double gl_d)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float gamma = (float)gamma_d, gl = (float)gl_d;
    float last = 0.0f;
    float nv = lastv[b];
    float nnt = 1.0f - (dones[b] ? 1.0f : 0.0f);
    for (int t = T - 1; t >= 0; --t) {
        size_t i = (size_t)t * B + b;
        float v = val[i];
        float delta = (rew[i] + (gamma * nv) * nnt) - v;
        last = delta + (gl * nnt) * last;
        adv[i] = last;
        ret[i] = last + v;
        nv = v;
        nnt = 1.0f - starts[i];
    }
}
"""


def gae(buf, last_values, dones) -> None:
    """`buf` (`train_gpu._GpuBuffer`) 의 advantages / _returns 를 채운다."""
    T, B = buf.T, buf.B
    lv = last_values.reshape(-1).to(torch.float32).contiguous()
    dn = dones.reshape(-1).to(torch.bool).contiguous()
    k = _load(_GAE_SRC, "gae")
    k(grid=((B + 255) // 256, 1, 1), block=(256, 1, 1),
      args=[T, B, buf.rewards, buf._values, buf.episode_starts, lv, dn, buf.advantages,
            buf._returns, float(buf.gamma), float(buf.gamma * buf.gae_lambda)])


# =============================================================================
# aux 타깃 v2 -- 스레드 하나 = (t, b) 하나, fp16 로 바로 쓴다
# =============================================================================
#
# `gpu/vec.aux_targets_v2` + `_GpuBuffer.build_aux` (마스크 0 자리 0, fp16 전 +-6e4 clamp) 와 같은 식.
# 지평·좌석·열 위치는 `AUX2_RESID` · `AUX2_ENG` · `AUX2_DMG` 에서 **소스를 생성**한다 (옮겨 적으면
# 언젠가 갈라진다).  🔴 NVRTC 에서 지역 const 배열 둘을 한 선언으로 읽으면 값이 뒤섞인 일이 있어
# (조사 문서 4-B) 표를 쓰지 않고 묶음마다 곧은 코드로 펼친다.
#
# torch 판과 다른 것은 교전 칸의 `norm` / 3 원소 `sum` 합산 순서뿐이다 -- fp16 로 1 ulp 가 드물게
# 갈린다 (조사 실측 1 억 5 천만 칸 중 803 칸).  마스크는 같다.

_AUX_HEAD = r"""
typedef unsigned short hraw;
__device__ __forceinline__ hraw f2h(float x) {
    x = fminf(fmaxf(x, -6e4f), 6e4f); hraw h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float clip1(float x) { return isfinite(x) ? fminf(fmaxf(x, -1.0f), 1.0f) : 0.0f; }
__device__ __forceinline__ float nrm3(float a, float b, float c) { return sqrtf((a * a + b * b) + c * c); }
__device__ __forceinline__ void w2b(float rd, float pd, float yd, float vx, float vy, float vz, float* o) {
    float r = rd * (float)RADF, p = pd * (float)RADF, y = yd * (float)RADF;
    float cr = cosf(r), sr = sinf(r), cp = cosf(p), sp = sinf(p), cy = cosf(y), sy = sinf(y);
    o[0] = ((cy * cp) * vx + (sy * cp) * vy) - sp * vz;
    o[1] = ((((cy * sp) * sr) - sy * cr) * vx + (((sy * sp) * sr) + cy * cr) * vy) + (cp * sr) * vz;
    o[2] = ((((cy * sp) * cr) + sy * sr) * vx + (((sy * sp) * cr) - cy * sr) * vy) + (cp * cr) * vz;
}
__device__ __forceinline__ void angle_cs(float d0, float d1, float d2, float n0, float n1, float n2,
                                         float* c, float* s) {
    float rd = nrm3(d0, d1, d2), rn = nrm3(n0, n1, n2), den = rd * rn;
    float cc = clip1(((d0 * n0 + d1 * n1) + d2 * n2) / den);
    float x0 = d1 * n2 - d2 * n1, x1 = d2 * n0 - d0 * n2, x2 = d0 * n1 - d1 * n0;
    float ss = clip1(nrm3(x0, x1, x2) / den);
    bool deg = (rd < 1e-6f) | (rn < 1e-6f);
    *c = deg ? 1.0f : cc; *s = deg ? 0.0f : ss;
}
extern "C" __global__ void __launch_bounds__(256)
aux2(int T, int B, const float* __restrict__ S, const float* __restrict__ A,
     const float* __restrict__ H, const float* __restrict__ st, const float* __restrict__ sc,
     hraw* __restrict__ tgt, float* __restrict__ msk)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)T * B) return;
    int t = (int)(gid / B), b = (int)(gid - (long long)t * B);
    int first = T;
    for (int j = t + 1; j < T && j <= t + KMAX; ++j) if (st[(size_t)j * B + b] != 0.0f) { first = j; break; }
    const float* s0 = S + ((size_t)t * B + b) * 18;
    hraw* o = tgt + gid * NDIM;
    float* m = msk + gid * NGRP;
    float me_r = s0[3] * (float)DEGF, me_p = s0[4] * (float)DEGF, me_y = s0[5] * (float)DEGF;
"""


def _aux_source() -> str:
    from gpu import combat as C
    from gpu.vec import AUX2_CORE_DIM as AUX2_DIM, AUX2_DMG, AUX2_ENG, AUX2_CORE_GROUPS as AUX2_GROUPS, AUX2_RESID
    dt = float(C.DT)
    ks = [k for k, _ in AUX2_RESID] + list(AUX2_ENG) + [AUX2_DMG]
    body = []
    col, g = 0, 0
    for k, seat in AUX2_RESID:
        tau = k * dt
        body.append(f"""    {{  // 잔차 k={k} 좌석={seat} -> 열 {col}..{col + 2}, 묶음 {g}
        if (t + {k} >= T) {{ o[{col}] = f2h(0.0f); o[{col + 1}] = f2h(0.0f); o[{col + 2}] = f2h(0.0f); m[{g}] = 0.0f; }}
        else {{
            const float* a = s0 + {seat * 9};
            const float* f = S + ((size_t)(t + {k}) * B + b) * 18 + {seat * 9};
            const float* ac = A + ((size_t)t * B + b) * 6 + {seat * 3};
            const float tau = (float){tau!r}, tau2 = (float){tau * tau!r};
            float q0 = (a[1] + a[7] * tau) + (0.5f * ac[0]) * tau2;
            float q1 = (a[0] + a[6] * tau) + (0.5f * ac[1]) * tau2;
            float q2 = (-a[2] + -a[8] * tau) + (0.5f * ac[2]) * tau2;
            float bb[3];
            w2b(me_r, me_p, me_y, f[1] - q0, f[0] - q1, -f[2] - q2, bb);
            const bool ok = first > t + {k};
            o[{col}] = f2h(ok ? bb[0] / sc[{col}] : 0.0f);
            o[{col + 1}] = f2h(ok ? bb[1] / sc[{col + 1}] : 0.0f);
            o[{col + 2}] = f2h(ok ? bb[2] / sc[{col + 2}] : 0.0f);
            m[{g}] = ok ? 1.0f : 0.0f;
        }}
    }}
""")
        col, g = col + 3, g + 1
    for k in AUX2_ENG:
        body.append(f"""    {{  // 교전 k={k} -> 열 {col}..{col + 4}, 묶음 {g}
        if (t + {k} >= T) {{ for (int c = 0; c < 5; ++c) o[{col} + c] = f2h(0.0f); m[{g}] = 0.0f; }}
        else {{
            const float* f = S + ((size_t)(t + {k}) * B + b) * 18;
            float d0 = f[10] - f[1], d1 = f[9] - f[0], d2 = -f[11] - (-f[2]);
            float r = nrm3(d0, d1, d2), ac_, as_, bc_, bs_;
            angle_cs(d0, d1, d2, cosf(f[5]), sinf(f[5]), -sinf(f[4]), &ac_, &as_);
            angle_cs(d0, d1, d2, cosf(f[14]), sinf(f[14]), -sinf(f[13]), &bc_, &bs_);
            const bool ok = first > t + {k};
            o[{col}] = f2h(ok ? as_ / sc[{col}] : 0.0f);
            o[{col + 1}] = f2h(ok ? ac_ / sc[{col + 1}] : 0.0f);
            o[{col + 2}] = f2h(ok ? bs_ / sc[{col + 2}] : 0.0f);
            o[{col + 3}] = f2h(ok ? bc_ / sc[{col + 3}] : 0.0f);
            o[{col + 4}] = f2h(ok ? r / sc[{col + 4}] : 0.0f);
            m[{g}] = ok ? 1.0f : 0.0f;
        }}
    }}
""")
        col, g = col + 5, g + 1
    k = AUX2_DMG
    body.append(f"""    {{  // 피해 k={k} -> 열 {col}..{col + 1}, 묶음 {g}
        if (t + {k} >= T) {{ o[{col}] = f2h(0.0f); o[{col + 1}] = f2h(0.0f); m[{g}] = 0.0f; }}
        else {{
            const float* h0 = H + ((size_t)t * B + b) * 2;
            const float* h1 = H + ((size_t)(t + {k}) * B + b) * 2;
            const bool ok = first > t + {k};
            o[{col}] = f2h(ok ? (h0[1] - h1[1]) / sc[{col}] : 0.0f);
            o[{col + 1}] = f2h(ok ? (h0[0] - h1[0]) / sc[{col + 1}] : 0.0f);
            m[{g}] = ok ? 1.0f : 0.0f;
        }}
    }}
""")
    col, g = col + 2, g + 1
    if col != AUX2_DIM or g != len(AUX2_GROUPS):
        raise RuntimeError(f"aux 커널 생성: 열 {col} != {AUX2_DIM} 또는 묶음 {g} != {len(AUX2_GROUPS)}")
    from gpu import obs as GO
    head = (f"#define KMAX {max(ks)}\n#define NDIM {AUX2_DIM}\n#define NGRP {len(AUX2_GROUPS)}\n"
            f"#define DEGF {float(GO.DEG)!r}\n#define RADF {float(GO.RAD)!r}\n" + _AUX_HEAD)
    return head + "".join(body) + "}\n"


def aux2(buf, scale: torch.Tensor) -> None:
    """`buf` 의 v2 aux 타깃(fp16) · 마스크를 채운다.  `scale` 은 (AUX2_DIM,) fp32 디바이스 텐서."""
    T, B = buf.T, buf.B
    k = _load(_aux_source(), "aux2")
    n = T * B
    k(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1),
      args=[T, B, buf.states, buf.acc, buf.hp, buf.episode_starts, scale,
            buf.aux_target, buf.aux_mask])


# =============================================================================
# 관측 정규화 통계 -- 열 합 · 제곱합 (Triton)
# =============================================================================
#
# torch 판(`update_obs_norm`)은 스텝마다 fp16 -> fp32 사본, `x*x`, fp64 캐스트 사본을 만들어 원본의
# 약 30 배를 읽고 쓴다.  여기서는 버퍼를 **한 번** 읽어 64 행씩 fp32 로 묶고 그 위를 fp64 로 더한다
# (조사 실측 14.8 배).  torch 판과는 합산 순서가 달라 갱신 뒤 `scale` 이 드물게 1 ulp 갈린다 (학습
# 전용 통계라 무해 -- 조정자 판단).  덩이 부분합을 torch `sum` 으로 모으므로 결정적이다.

@triton.jit
def _colstats32(x_ptr, s1_ptr, s2_ptr, NR, W, CHUNK: tl.constexpr, BR: tl.constexpr,
                BW: tl.constexpr):
    pr = tl.program_id(0)
    pw = tl.program_id(1)
    cols = pw * BW + tl.arange(0, BW)
    cm = cols < W
    a1 = tl.zeros([BW], dtype=tl.float64)
    a2 = tl.zeros([BW], dtype=tl.float64)
    r0 = pr * CHUNK
    for r in range(r0, r0 + CHUNK, BR):
        rows = r + tl.arange(0, BR)
        x = tl.load(x_ptr + rows[:, None].to(tl.int64) * W + cols[None, :],
                    mask=(rows[:, None] < NR) & cm[None, :], other=0.0).to(tl.float32)
        a1 += tl.sum(x, axis=0).to(tl.float64)
        a2 += tl.sum(x * x, axis=0).to(tl.float64)
    tl.store(s1_ptr + pr * W + cols, a1, mask=cm)
    tl.store(s2_ptr + pr * W + cols, a2, mask=cm)


def colstats(frames: torch.Tensor, chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """frames (T, B, W) 연속 -> (열 합 (W,), 열 제곱합 (W,)) fp64."""
    T, B, W = frames.shape
    x = frames.reshape(T * B, W)
    if not x.is_contiguous():
        raise ValueError("colstats: frames 가 연속이어야 한다")
    P = triton.cdiv(T * B, chunk)
    s1 = torch.empty(P, W, device=x.device, dtype=torch.float64)
    s2 = torch.empty_like(s1)
    _colstats32[(P, triton.cdiv(W, 128))](x, s1, s2, T * B, W, CHUNK=chunk, BR=64, BW=128,
                                          num_warps=8)
    return s1.sum(0), s2.sum(0)


# =============================================================================
# 버퍼 쓰기 -- 롤아웃 한 스텝의 행 쓰기를 학습자마다 커널 둘로 (복사 · 형 변환뿐이라 비트 동일)
# =============================================================================
#
# `train_gpu._StepGraph._step` 이 학습자마다 `index_copy_` 열 번 + 형 변환을 했다 (스텝당 커널 약 100 개,
# [학습 루프 속도](../../docs/학습_루프_속도.md) 13-1 절).  쓰는 자리 `pos` / `posl` 은 디바이스 텐서 그대로
# 읽는다 (그래프가 주소를 박는다).  끄기 `AIRCOMBAT_FUSED_BUFW=0`.
BUFW_ON = os.environ.get("AIRCOMBAT_FUSED_BUFW", "1") != "0"


@triton.jit
def _bufw_pre(pos_ptr, posl_ptr, fr_ptr, s_fr, frames_ptr, s_ft, s_fb,
              S_ptr, s_S, states_ptr, s_st, s_sb, acc_ptr, s_a, accd_ptr, s_at, s_ab,
              hp_ptr, s_h, hpd_ptr, s_ht, s_hb, B, DIM,
              CP: tl.constexpr, HAS_S: tl.constexpr, HAS_A: tl.constexpr, F16: tl.constexpr,
              BLOCK: tl.constexpr):
    """스텝 전: frames[posl, b] = fr[b] (버퍼 형으로), states[pos, b] = S[b], acc / hp 도."""
    b = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    ok = b < B
    pos = tl.load(pos_ptr)
    posl = tl.load(posl_ptr)
    c = tl.arange(0, CP)
    m = ok[:, None] & (c < DIM)[None, :]
    x = tl.load(fr_ptr + b[:, None] * s_fr + c[None, :], mask=m, other=0.0)
    if F16:
        x = x.to(tl.float16)
    else:
        x = x.to(tl.float32)
    tl.store(frames_ptr + posl * s_ft + b[:, None] * s_fb + c[None, :], x, mask=m)
    if HAS_S:
        c18 = tl.arange(0, 32)
        m18 = ok[:, None] & (c18 < 18)[None, :]
        s = tl.load(S_ptr + b[:, None] * s_S + c18[None, :], mask=m18, other=0.0).to(tl.float32)
        tl.store(states_ptr + pos * s_st + b[:, None] * s_sb + c18[None, :], s, mask=m18)
    if HAS_A:
        c8 = tl.arange(0, 8)
        m6 = ok[:, None] & (c8 < 6)[None, :]
        a = tl.load(acc_ptr + b[:, None] * s_a + c8[None, :], mask=m6, other=0.0).to(tl.float32)
        tl.store(accd_ptr + pos * s_at + b[:, None] * s_ab + c8[None, :], a, mask=m6)
        c2 = tl.arange(0, 2)
        h = tl.load(hp_ptr + b[:, None] * s_h + c2[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        tl.store(hpd_ptr + pos * s_ht + b[:, None] * s_hb + c2[None, :], h, mask=ok[:, None])


@triton.jit
def _bufw_post(pos_ptr, posl_ptr, st_ptr, a_ptr, s_a, r_ptr, s_r, v_ptr, s_v, lp_ptr, s_l,
               se_ptr, s_se, act_ptr, s_act, rew_ptr, s_rew, es_ptr, s_es, val_ptr, s_val,
               lpd_ptr, s_lp, B, BLOCK: tl.constexpr):
    """스텝 뒤: starts_ext[posl] = episode_starts[pos] = st, actions / rewards / values / log_probs [pos]."""
    b = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    ok = b < B
    pos = tl.load(pos_ptr)
    posl = tl.load(posl_ptr)
    st = tl.load(st_ptr + b, mask=ok, other=0.0)
    tl.store(se_ptr + posl * s_se + b, st, mask=ok)
    tl.store(es_ptr + pos * s_es + b, st, mask=ok)
    tl.store(act_ptr + pos * s_act + b, tl.load(a_ptr + b * s_a, mask=ok, other=0), mask=ok)
    tl.store(rew_ptr + pos * s_rew + b, tl.load(r_ptr + b * s_r, mask=ok, other=0.0), mask=ok)
    tl.store(val_ptr + pos * s_val + b, tl.load(v_ptr + b * s_v, mask=ok, other=0.0), mask=ok)
    tl.store(lpd_ptr + pos * s_lp + b, tl.load(lp_ptr + b * s_l, mask=ok, other=0.0), mask=ok)


def _row_ok(x, per: int) -> bool:
    """(B, ...) 이고 환경 하나의 `per` 원소가 연속인가."""
    return x[0].is_contiguous() and x[0].numel() == per


def bufw_pre(buf, pos, posl, S, acc, hp, fr) -> bool:
    """스텝 전 쓰기.  모양 · 형이 커널 가정과 다르면 False (부르는 쪽이 torch 로 쓴다)."""
    B, dim = buf.B, buf.dim
    has_s, has_a = buf.states is not None, buf.acc is not None
    fl = (torch.float32, torch.float64)
    if not (BUFW_ON and fr.is_cuda and fr.dim() == 2 and fr.shape[0] == B and fr.shape[1] == dim
            and fr.stride(1) == 1 and fr.dtype in (torch.float32, torch.float16)
            and buf.frames.is_contiguous()
            and buf.frames.dtype in (torch.float32, torch.float16) and dim <= 1024
            and (not has_s or (tuple(S.shape[1:]) == (2, 9) and _row_ok(S, 18) and S.dtype in fl
                               and buf.states.is_contiguous()))
            and (not has_a or (tuple(acc.shape[1:]) == (2, 3) and _row_ok(acc, 6)
                               and tuple(hp.shape[1:]) == (2,) and _row_ok(hp, 2)
                               and acc.dtype in fl and hp.dtype in fl
                               and buf.acc.is_contiguous() and buf.hp.is_contiguous()))):
        return False
    cp = 1 << (dim - 1).bit_length()
    sx, sd = (S, buf.states) if has_s else (fr, buf.frames)
    ax, ad = (acc, buf.acc) if has_a else (fr, buf.frames)
    hx, hd = (hp, buf.hp) if has_a else (fr, buf.frames)
    blk = 32 if cp >= 256 else 128
    _bufw_pre[(triton.cdiv(B, blk),)](
        pos, posl, fr, fr.stride(0), buf.frames, buf.frames.stride(0), buf.frames.stride(1),
        sx, sx.stride(0), sd, sd.stride(0), sd.stride(1),
        ax, ax.stride(0), ad, ad.stride(0), ad.stride(1),
        hx, hx.stride(0), hd, hd.stride(0), hd.stride(1), B, dim,
        CP=cp, HAS_S=has_s, HAS_A=has_a, F16=buf.frames.dtype == torch.float16, BLOCK=blk,
        num_warps=4)
    return True


def bufw_post(buf, pos, posl, st, a, r, v, lp) -> bool:
    """스텝 뒤 쓰기.  형이 버퍼와 다르면 False.  `v` 는 넓은 출력의 한 열(보폭 > 1)일 수 있다."""
    B = buf.B
    f32 = torch.float32
    if not (BUFW_ON and st.is_cuda
            and st.is_contiguous() and all(x.dim() == 1 and x.shape[0] == B for x in (st, a, r, v, lp))
            and st.dtype == f32 and r.dtype == f32 and v.dtype == f32 and lp.dtype == f32
            and a.dtype == torch.int64 and buf.actions.dtype == torch.int64
            and all(x.is_contiguous() and x.dtype == f32 for x in (
                buf.starts_ext, buf.rewards, buf.episode_starts, buf._values, buf.log_probs))
            and buf.actions.is_contiguous()):
        return False
    _bufw_post[(triton.cdiv(B, 1024),)](
        pos, posl, st, a, a.stride(0), r, r.stride(0), v, v.stride(0), lp, lp.stride(0),
        buf.starts_ext, buf.starts_ext.stride(0), buf.actions, buf.actions.stride(0),
        buf.rewards, buf.rewards.stride(0), buf.episode_starts, buf.episode_starts.stride(0),
        buf._values, buf._values.stride(0), buf.log_probs, buf.log_probs.stride(0), B,
        BLOCK=1024, num_warps=4)
    return True

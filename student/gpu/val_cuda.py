"""검증 갠틀릿 (`val_kernel`) 의 torch 낱 연산 묶음을 CUDA C++ 커널로 (NVRTC, `--fmad=false`).

torch 판과 **비트 같다** -- 같은 식 순서, ATen 이 하는 그대로 (스칼라 나누기 = 역수 곱 `x * (1.0f / c)`,
`remainder` = `fmod` 뒤 부호 맞추기, `x ** 2` = `x * x`, 3 칸 합 = 앞에서부터).  대조는 `python -m gpu.val_cuda`
(실제 갠틀릿 상태 몇 백 스텝에서 torch 판과 바이트 비교).

* `v9_compose` -- `obs_v9.BatchState.post` (상대 명령 추정 이력 밀기) + 94 칸 조립 (`val_cuda_v9`) 한 커널,
  판 하나를 역할 워프 `V9_ROLES` 개가 칸을 나눠 낸다.  나 · 상대 좌석 둘 다.
* `v9_snap`   -- `obs_v9.BatchState.snap` (갱신 전 값 넷 복사).
* `v9_push`   -- `GpuVec._priv_fill` 의 판 9 줄 (상대 직전 5 수 10 칸 + 상대 오토파일럿 목표 4 칸) + `_push` ·
  `_push_foe` (우리 [94 | 14] · 상대 좌석 94 칸 fp16 반올림) 한 커널.
* `share_obs` -- `share_rival.ShareObs` 17 채널 (라이벌 시점).
* `rival_ext` -- `rival_obs.RivalObs._fill_ext` 의 판 6 · 8 뒤 칸 (v5 가공 25 + v6 양력 예산 6, fp16 반올림까지).
* `v8_push`   -- 판 8 Main: `GpuVec._priv_fill` (priv · fpriv 49) + `_push` 특권 열 + `_foe_tail` (상대 스택 뒤 31) 한 커널.
* `val_pre`   -- 스텝 머리 행동 넣기 (행동 · 상대 델타 복사 + 칸 번호 + 엔진 입력 + 명령 기록 델타 열).
* `val_step`  -- 스텝 몸통 (`_install_body`, `GpuVec._body` 의 검증 판) 의 물리 (`fused_fdm.fdm_step_row` 원본 몸통) + 물리 뒤 전부
  (엔진 시계 · `fused_combat.engage` 원본 몸통 · 판 끝 고쳐 쓰기 · 판정 `val_cuda_judge` · 상대 이력 · snap · 뒤집은 S).
"""
from __future__ import annotations

import math
import os
import re

import numpy as np
import torch

from gpu import nvrtc

DEG = 180.0 / math.pi


def _f(x) -> str:
    """파이썬 실수 -> fp32 리터럴 (torch 가 스칼라를 fp32 로 내리는 값 그대로)."""
    return f"{float(np.float32(float(x))):.9e}f"


def _inv(x) -> str:
    """ATen 의 스칼라 나누기 `t / c` = `t * (1.0f / (float)c)`."""
    return _f(np.float32(1.0) / np.float32(float(x)))


def _src() -> str:
    from aircombat_gym.core import envelope as ENV
    import my_network as N
    import my_observation_v9 as M9
    from gpu import autopilot as AP
    from gpu import share_rival as SR
    spd = [float(x) for x in ENV._SPD_PTS]
    alt = [float(x) for x in ENV._ALT_PTS]
    tbl = [float(x) for a in alt for x in ENV.N_MAX_TABLE[a]]
    V3 = M9.V3
    d = dict(
        DEG=_f(DEG), INV_DT=_inv(0.05), T1=_f(V3.EST_T1_S), T2=_f(V3.EST_T2_S2),
        INV_KT=_inv(M9.KT_MS), INV_FT=_inv(M9.FT_M), NRES=_f(ENV.N_RESERVE), NSTRUCT=_f(ENV.N_STRUCT),
        PI=_f(math.pi), TWO_PI=_f(2.0 * math.pi), R2D=_f(180.0 / math.pi), INV_KT2=_inv(0.514444), INV_FT2=_inv(0.3048),
        KPSI=_f(M9.K_PSI), INV30=_inv(30.0), INV20=_inv(20.0), INV1000=_inv(1000.0),
        HK0=_f(30.0 / M9.ACT_HDG_REF_DEG), HK1=_f(20.0 / M9.ACT_SPD_REF_KT),
        INV_MUZ=_inv(SR.MUZZLE_MS), INV_WEZ=_inv(SR.WEZ_R_MAX), INV340=_inv(340.0), INV_OM=_inv(SR.OMEGA_MAX_RAD_S),
        INV_LOCK=_inv(SR.TRACK_LOCK_S), EPS9=_f(1e-9),
        INV3=_inv(3.0), INV_ARENA=_inv(N.ARENA_R_M), ARENA=_f(N.ARENA_R_M), INV_TREF=_inv(N.T_REF_S),
        INV9=_inv(9.0), G=_f(9.80665), INV_KT6=_inv(0.514444), INV_FT6=_inv(0.3048),
        FUEL0=_f(N.FUEL0_LBS), FUELR=_f(N.FUEL_RATE_LBS), FUELMAX=_f(N.FUEL_MAX_LBS), EMPTY=_f(N.EMPTY_LBS),
        INV_MDEN=_inv(N.EMPTY_LBS + N.FUEL_MAX_LBS),
        AP_SPD0=_f(AP._SPD0), AP_DSPD=_inv(AP._DSPD), AP_NSPD1=_f(AP._NSPD - 1.0),
        AP_ALT0=_f(AP._ALT0), AP_DALT=_inv(AP._DALT), AP_NALT1=_f(AP._NALT - 1.0),
    )
    head = "".join(f"#define {k} ({v})\n" for k, v in d.items())
    head += "__device__ const float SPD[10] = {" + ", ".join(_f(x) for x in spd) + "};\n"
    head += "__device__ const float ALT[6] = {" + ", ".join(_f(x) for x in alt) + "};\n"
    head += "__device__ const float TBL[60] = {" + ", ".join(_f(x) for x in tbl) + "};\n"
    ap = np.asarray(AP._N_MAX_TABLE, dtype=np.float32)
    head += f"#define AP_NA {ap.shape[0]}\n#define AP_NS {ap.shape[1]}\n"
    head += "__device__ const float APT[" + str(ap.size) + "] = {" + ", ".join(_f(x) for x in ap.reshape(-1)) + "};\n"
    return head + _BODY


_BODY = r"""
typedef long long i64;

// `GpuVec._deltas_to_index` -- 격자에서 가장 가까운 칸 (같으면 앞 칸, torch argmin)
extern "C" __global__ void val_d2i(int n, const float* d, int ld, const float* hg, int nh, const float* vg, int nv,
                                   i64* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = d[(i64)i * ld], b = d[(i64)i * ld + 1];
    int ih = 0, iv = 0;
    float bh = fabsf(a - hg[0]), bv = fabsf(b - vg[0]);
    for (int k = 1; k < nh; ++k) { float x = fabsf(a - hg[k]); if (x < bh) { bh = x; ih = k; } }
    for (int k = 1; k < nv; ++k) { float x = fabsf(b - vg[k]); if (x < bv) { bv = x; iv = k; } }
    out[i] = (i64)ih * nv + iv;
}

// 스텝 머리 행동 넣기 한 커널 (ace 좌석 없는 검증): `_act_in` <- 우리 행동, `_foe_del_in` <- 상대 델타 d, `_foe_act_in` <-
// d 의 칸 번호 (`val_d2i` 와 같은 식), 엔진 입력 acts (n,2,3) = [(hgrid[a / NV], vgrid[a % NV], 0), d]
// (`GpuVec._pre_engine` 의 `_decode` + `stack` 둘과 같은 값)
// 관측 명령 기록 (`obs_note_d`) 이 읽는 연속 (n,) 열도 낸다: odh · odv = 내 기수 · 속도 델타, fdh · fdv = 상대 것
extern "C" __global__ void val_pre(int n, const i64* act, const float* d, const float* hg, int nh, const float* vg, int nv,
                                   i64* act_in, float* fdel, i64* fact, float* acts, float* odh, float* odv, float* fdh,
                                   float* fdv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 a = act[i];
    act_in[i] = a;
    float d0 = d[(i64)i * 3], d1 = d[(i64)i * 3 + 1], d2 = d[(i64)i * 3 + 2];
    fdel[(i64)i * 3] = d0; fdel[(i64)i * 3 + 1] = d1; fdel[(i64)i * 3 + 2] = d2;
    int ih = 0, iv = 0;
    float bh = fabsf(d0 - hg[0]), bv = fabsf(d1 - vg[0]);
    for (int k = 1; k < nh; ++k) { float x = fabsf(d0 - hg[k]); if (x < bh) { bh = x; ih = k; } }
    for (int k = 1; k < nv; ++k) { float x = fabsf(d1 - vg[k]); if (x < bv) { bv = x; iv = k; } }
    fact[i] = (i64)ih * nv + iv;
    i64 q = a / nv, r = a % nv;                          // a >= 0 -- floor 나누기 · remainder 와 같다
    float* o = acts + (i64)i * 6;
    o[0] = hg[q]; o[1] = vg[r]; o[2] = 0.0f;
    o[3] = d0; o[4] = d1; o[5] = d2;
    odh[i] = hg[q]; odv[i] = vg[r]; fdh[i] = d0; fdv[i] = d1;
}

__device__ __forceinline__ float rem_(float a, float b) {      // ATen remainder (float)
    float m = fmodf(a, b);
    if ((m != 0.0f) && ((b < 0.0f) != (m < 0.0f))) m += b;
    return m;
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) {   // torch.clamp (NaN 통과)
    return fminf(fmaxf(x, lo), hi);
}
__device__ __forceinline__ float cmin(float x, float lo) { return x != x ? x : (x < lo ? lo : x); }   // clamp(min=)
__device__ __forceinline__ float cmax(float x, float hi) { return x != x ? x : (x > hi ? hi : x); }   // clamp(max=)
__device__ __forceinline__ float cl(float x, float lo, float hi) { return cmax(cmin(x, lo), hi); }

// obs_v3.n_max -- 표 밖은 가장자리, searchsorted (left)
__device__ float n_max3(float v, float h) {
    float x = cl(v, SPD[0], SPD[9]);
    int i = 0; while (i < 10 && SPD[i] < x) ++i;
    i = i < 1 ? 1 : (i > 9 ? 9 : i);
    float t = (x - SPD[i - 1]) / (SPD[i] - SPD[i - 1]);
    float hh = cl(h, ALT[0], ALT[5]);
    int j = 0; while (j < 6 && ALT[j] < hh) ++j;
    j = j < 1 ? 1 : (j > 5 ? 5 : j);
    float y0 = TBL[(j - 1) * 10 + i - 1], y1 = TBL[(j - 1) * 10 + i];
    float lo = y0 + (y1 - y0) * t;
    y0 = TBL[j * 10 + i - 1]; y1 = TBL[j * 10 + i];
    float hi = y0 + (y1 - y0) * t;
    float h0 = ALT[j - 1], h1 = ALT[j];
    return cmax(lo + (hi - lo) * (hh - h0) / (h1 - h0), NSTRUCT);
}
__device__ float mb_deg(float v_kt, float h_ft) {
    float n = n_max3(v_kt, h_ft);
    float nt = cmin(cmin(n - NRES, 1.05f), 1.02f);
    return acosf(1.0f / nt) * DEG;
}
__device__ __forceinline__ float wrap180(float x) { return rem_(x + 180.0f, 360.0f) - 180.0f; }

// ---- obs_v9 snap / post ----------------------------------------------------------------------------------------------
extern "C" __global__ void v9_snap(int n, const float* prev_phi, const float* prev_p, const float* prev_s,
                                   const i64* steps, float* s_phi, float* s_p, float* s_s, i64* s_steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    s_phi[i] = prev_phi[i]; s_p[i] = prev_p[i]; s_s[i] = prev_s[i]; s_steps[i] = steps[i];
}

// ---- GpuVec._priv_fill (판 9) ----------------------------------------------------------------------------------------
// foe_hist (n,5,3), tg 셋 (n*2) 의 좌석 1 -> q[14] (priv_buf 한 줄)
__device__ __forceinline__ void priv_q_(int i, const float* S, const float* hist, const float* psi_c, const float* v_c,
                                        const float* a_c, float kv, float ka, float* q) {
    const float* hh = hist + (i64)i * 15;
    for (int k = 0; k < 5; ++k) {
        q[2 * k] = cl(hh[3 * k] * HK0, -1.0f, 1.0f);
        q[2 * k + 1] = cl(hh[3 * k + 1] * HK1, -1.0f, 1.0f);
    }
    const float* o = S + (i64)i * 18 + 9;
    float e_psi = (rem_(psi_c[2 * i + 1] - o[5] + PI, TWO_PI) - PI) * R2D;
    float v_kt = sqrtf(o[6] * o[6] + o[7] * o[7] + o[8] * o[8]) * INV_KT2;
    float h_ft = o[2] * INV_FT2;
    float mb = mb_deg(v_kt, h_ft);
    q[10] = cl(KPSI * e_psi / mb, -1.0f, 1.0f);
    q[11] = cl(e_psi * INV30, -1.0f, 1.0f);
    q[12] = cl((v_c[2 * i + 1] * kv - v_kt) * INV20, -1.0f, 1.0f);
    q[13] = tanhf((a_c[2 * i + 1] * ka - h_ft) * INV1000);
}
__device__ __forceinline__ float r16_(float v) { return __half2float(__float2half_rn(v)); }

// `GpuVec._priv_fill` (판 9) + `_push` (스택 한 줄 = [94 칸 | 특권 14] 을 fp16 반올림) + `_push_foe` (상대 좌석 94 칸
// fp16 반올림) 를 한 커널로.  priv_buf 도 쓴다 (상태).  블록 = 판 32 개: 워프 0 의 레인마다 제 판 특권 14 칸을 계산해
// smem 에 두고, 워프 8 개가 판을 나눠 레인이 열을 나눠 행을 이어 읽고 쓴다 (스레드 하나가 행 하나를 쓰면 쓰기가 32 줄로
// 흩어진다).
extern "C" __global__ void __launch_bounds__(256) v9_push(int n, const float* S, const float* hist, const float* psi_c,
        const float* v_c, const float* a_c, double kv_, double ka_, float* pbuf, const float* o, int ldo, float* st,
        int lds, int dim, const float* of, int ldof, float* fst, int ldf) {
    __shared__ float qs[32][15];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int base = blockIdx.x * 32;
    const int m = n - base < 32 ? n - base : 32;
    if (w == 0 && lane < m) {
        float q[14];
        priv_q_(base + lane, S, hist, psi_c, v_c, a_c, (float)kv_, (float)ka_, q);
        for (int k = 0; k < 14; ++k) qs[lane][k] = q[k];
    }
    __syncthreads();
    for (int e = w; e < m; e += 8) {
        const i64 r = base + e;
        const float* x = o + r * ldo;
        float* row = st + r * lds;
        for (int c = lane; c < dim; c += 32) row[c] = r16_(x[c]);
        if (lane < 14) {
            float v = qs[e][lane];
            pbuf[r * 14 + lane] = v;
            row[dim + lane] = r16_(v);
        }
        if (of) {
            const float* y = of + r * ldof;
            float* f = fst + r * ldf;
            for (int c = lane; c < dim; c += 32) f[c] = r16_(y[c]);
        }
    }
}

// ---- share_rival.ShareObs (라이벌 = 좌석 1) ---------------------------------------------------------------------------
// torch 의 3 칸 합 (`(x).sum(-1)`, 마지막 축 3) -- 축소 커널이 (0 + 2) + 1 순서로 더한다 (실측)
__device__ __forceinline__ float sum3(float a, float b, float c) { return (a + c) + b; }
__device__ __forceinline__ float wrap_pi(float a) { return rem_(a + PI, TWO_PI) - PI; }

extern "C" __global__ void share_obs(int m, int lo, const float* S, const float* pqr, const float* health,
                                     const float* track, const float* t, double t_max_, double inv_tn_, float* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    int i = lo + k;
    float t_max = (float)t_max_, inv_tn = (float)inv_tn_;
    const float* opp = S + (i64)i * 18;
    const float* own = opp + 9;
    float dx = opp[0] - own[0], dy = opp[1] - own[1], dz = opp[2] - own[2];
    float r = sqrtf(sum3(dx * dx, dy * dy, dz * dz)) + EPS9;
    float v0 = opp[6] - own[6], v1 = opp[7] - own[7], v2 = opp[8] - own[8];
    float tof = r * INV_MUZ;
    float ax = dx + v0 * tof, ay = dy + v1 * tof;
    float lead = wrap_pi(atan2f(ax, ay) - own[5]);
    float nx = sinf(opp[5]), ny = cosf(opp[5]), nz = sinf(opp[4]);
    float aa = acosf(cl((dx * nx + dy * ny + dz * nz) / r, -1.0f, 1.0f));
    float r_dot = sum3(dx * v0, dy * v1, dz * v2) / r;
    float own_v = sqrtf(sum3(own[6] * own[6], own[7] * own[7], own[8] * own[8]));
    float opp_v = sqrtf(sum3(opp[6] * opp[6], opp[7] * opp[7], opp[8] * opp[8]));
    const float* pq = pqr + (i64)i * 6;
    float h0 = health[2 * i], h1 = health[2 * i + 1], t0 = track[2 * i], t1 = track[2 * i + 1];
    float t_rem = cmin(t_max - t[i], 0.0f);
    float* q = out + (i64)k * 17;
    q[0] = expf(-r * INV_WEZ); q[1] = sinf(lead); q[2] = cosf(lead); q[3] = sinf(aa); q[4] = cosf(aa);
    q[5] = r_dot * INV340; q[6] = own_v * INV340; q[7] = opp_v * INV340; q[8] = (own_v - opp_v) * INV340;
    q[9] = sinf(opp[3]); q[10] = pq[2] * INV_OM;
    q[11] = h1; q[12] = h0;
    q[13] = cmax(t1 * INV_LOCK, 1.0f); q[14] = cmax(t0 * INV_LOCK, 1.0f);
    q[15] = t1 > 0.0f ? 1.0f : 0.0f; q[16] = t_rem * inv_tn;
}

// ---- rival_obs._fill_ext (판 6 · 8, 상대 시점 side=1) ---------------------------------------------------------------
// ATen lerp (fmad 켠 nvcc 로 컴파일된 식 -- fma 로 줄어든다)
__device__ __forceinline__ float lerp_(float a, float b, float w) {
    float d = b - a;
    return fabsf(w) < 0.5f ? fmaf(w, d, a) : fmaf(-d, 1.0f - w, b);
}
// autopilot.NMaxTable -- 등간격 이중선형
__device__ float ap_nmax(float v_kt, float h_ft) {
    float fs = cl((v_kt - AP_SPD0) * AP_DSPD, 0.0f, AP_NSPD1);
    float fa = cl((h_ft - AP_ALT0) * AP_DALT, 0.0f, AP_NALT1);
    @@APNMAX@@
}

// `GpuVec._fill_v5` + `_fill_env` (판 6 · 8 뒤 31 칸) 의 좌석 `o` 시점 (o = 1 상대 좌석 · 라이벌, 0 학습자).
// 사거리 안: `wez` 가 있으면 그 값 (`_v5_wez`), 없으면 track > 0 (`RivalObs._fill_ext`).
__device__ __forceinline__ void ext31_(int i, int o, const float* S, const float* npl, const float* pqr,
                                       const float* health, const float* track, const float* t, float t_max,
                                       const float* wez, float* v) {
    const int f = 1 - o;
    const float* np_ = npl + (i64)i * 6;
    const float* pq = pqr + (i64)i * 6;
    for (int c = 0; c < 3; ++c) v[c] = tanhf(pq[o * 3 + c]);
    v[3] = tanhf(np_[o * 3 + 0] * INV3); v[4] = tanhf(np_[o * 3 + 1] * INV3); v[5] = tanhf(-np_[o * 3 + 2] * INV3);
    for (int c = 0; c < 3; ++c) v[6 + c] = tanhf(pq[f * 3 + c]);
    v[9] = tanhf(np_[f * 3 + 0] * INV3); v[10] = tanhf(np_[f * 3 + 1] * INV3); v[11] = tanhf(-np_[f * 3 + 2] * INV3);
    float ho = health[2 * i + o], hf = health[2 * i + f];
    v[12] = ho; v[13] = hf; v[14] = ho - hf;
    float tro = track[2 * i + o], trf = track[2 * i + f];
    v[15] = tanhf(tro); v[16] = tanhf(trf);
    if (wez) { v[17] = wez[2 * i + o]; v[18] = wez[2 * i + f]; }
    else { v[17] = tro > 0.0f ? 1.0f : 0.0f; v[18] = trf > 0.0f ? 1.0f : 0.0f; }   // _v5_wez = (track > 0)
    const float* s = S + (i64)i * 18;
    float xo = s[o * 9], yo = s[o * 9 + 1], xf = s[f * 9], yf = s[f * 9 + 1];
    v[19] = (ARENA - sqrtf(xo * xo + yo * yo)) * INV_ARENA;
    v[20] = (ARENA - sqrtf(xf * xf + yf * yf)) * INV_ARENA;
    float ang = atan2f(-xo, -yo) - s[o * 9 + 5];
    v[21] = sinf(ang); v[22] = cosf(ang);
    float tt = t[i];
    v[23] = (t_max - tt) * INV_TREF;
    float fuel = FUEL0 + FUELR * tt;
    fuel = cmax(fuel, FUELMAX);
    v[24] = (EMPTY + fuel) * INV_MDEN;
    // v6 양력 예산
    float nm[2], vv[2];
    for (int a = 0; a < 2; ++a) {
        const float* sa = s + a * 9;
        float w = cmin(sqrtf(sum3(sa[6] * sa[6], sa[7] * sa[7], sa[8] * sa[8])), 1.0f);
        vv[a] = w;
        nm[a] = ap_nmax(w * INV_KT6, sa[2] * INV_FT6);
    }
    float nz0 = -npl[(i64)i * 6 + 2], nz1 = -npl[(i64)i * 6 + 5];
    float om0 = G * sqrtf(cmin(nm[0] * nm[0] - 1.0f, 0.0f)) / vv[0];
    float om1 = G * sqrtf(cmin(nm[1] * nm[1] - 1.0f, 0.0f)) / vv[1];
    float nzs[2] = {nz0, nz1}, oms[2] = {om0, om1};
    v[25] = nm[o] * INV9; v[26] = nm[f] * INV9;
    v[27] = tanhf(nm[o] - 0.35f - nzs[o]); v[28] = tanhf(nm[f] - 0.35f - nzs[f]);
    v[29] = oms[o] * 5.0f; v[30] = oms[f] * 5.0f;
}

extern "C" __global__ void rival_ext(int m, int lo, int q8, const float* S, const float* npl, const float* pqr,
                                     const float* health, const float* track, const float* t, double t_max_,
                                     float* out, int ld, int b0) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    float v[31];
    ext31_(lo + k, 1, S, npl, pqr, health, track, t, (float)t_max_, nullptr, v);
    (void)q8;
    float* q = out + (i64)k * ld + b0;
    for (int c = 0; c < 31; ++c) q[c] = __half2float(__float2half_rn(v[c]));
}

// `GpuVec._target_err` -- 좌석 `side` 의 오토파일럿 목표 - 지금 (기수 도, 속도 kt, 고도 ft) / 눈금 -> tanh
__device__ __forceinline__ void tgt_err_(int i, int side, const float* S, const float* psi_c, const float* v_c,
                                         const float* a_c, float kv, float ka, const float* sc, float* q) {
    const float* o = S + (i64)i * 18 + 9 * side;
    float e_psi = rem_(psi_c[2 * i + side] - o[5] + PI, TWO_PI) - PI;
    float v_kt = sqrtf(o[6] * o[6] + o[7] * o[7] + o[8] * o[8]) * INV_KT2;
    float e0 = e_psi * R2D, e1 = v_c[2 * i + side] * kv - v_kt, e2 = a_c[2 * i + side] * ka - o[2] * INV_FT2;
    q[0] = tanhf(e0 / sc[0]); q[1] = tanhf(e1 / sc[1]); q[2] = tanhf(e2 / sc[2]);
}

// 판 8 넣기: `GpuVec._priv_fill` (판 8: priv_buf = [상대 이력 15 | 상대 목표 오차 3 | 뒤 31], fpriv_buf = [내 이력 15 |
// 내 목표 오차 3 | 상대 시점 뒤 31]) + `_push` 의 특권 열 (스택 [관측 b0 | priv 49] 의 뒤를 fp16) + `_foe_tail`
// (상대 좌석 [관측 b0 | fpriv[18:] 31] 의 뒤를 fp16).  관측 본체 열은 융합 관측이 바로 쓴다 (`_direct`).
extern "C" __global__ void v8_push(int n, const float* S, const float* fhist, const float* ohist, const float* psi_c,
        const float* v_c, const float* a_c, double kv_, double ka_, const float* sc, const float* npl,
        const float* pqr, const float* health, const float* track, const float* t, double t_max_, const float* wez,
        float* pbuf, float* fbuf, float* st, int lds, float* fst, int ldf, int b0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float kv = (float)kv_, ka = (float)ka_, t_max = (float)t_max_;
    float p[49], q[49];
    for (int k = 0; k < 15; ++k) { p[k] = fhist[(i64)i * 15 + k]; q[k] = ohist[(i64)i * 15 + k]; }
    tgt_err_(i, 1, S, psi_c, v_c, a_c, kv, ka, sc, p + 15);
    tgt_err_(i, 0, S, psi_c, v_c, a_c, kv, ka, sc, q + 15);
    ext31_(i, 0, S, npl, pqr, health, track, t, t_max, wez, p + 18);
    ext31_(i, 1, S, npl, pqr, health, track, t, t_max, wez, q + 18);
    float* pr = pbuf + (i64)i * 49;
    float* fr = fbuf + (i64)i * 49;
    float* sr = st + (i64)i * lds + b0;
    float* fs = fst + (i64)i * ldf + b0;
    for (int c = 0; c < 49; ++c) { pr[c] = p[c]; fr[c] = q[c]; sr[c] = __half2float(__float2half_rn(p[c])); }
    for (int c = 0; c < 31; ++c) fs[c] = __half2float(__float2half_rn(q[18 + c]));
}
"""

_K = {}
#: 보상 플러그인 모듈 (판정 커널 상수의 출처) -- `install` 이 그 `GpuVec` 의 보상에서 잡는다
_PLUGIN = []


def _load(name: str, defs: tuple = ()):
    key = (name, tuple(defs))
    k = _K.get(key)
    if k is None:
        from gpu import val_cuda_v9 as V9
        src = "#include <cuda_fp16.h>\n" + _src().replace("@@APNMAX@@", _AP_BODY) + V9.source(_f, _inv)
        k = _K[key] = nvrtc.load(src, name, ["-std=c++17", "--fmad=false", *_inc(), *defs])
    return k


def _inc() -> list[str]:
    from gpu import val_mlp as VM
    return VM._inc()


def _grid(n: int, b: int = 128):
    return dict(grid=((n + b - 1) // b, 1, 1), block=(b, 1, 1))


_AP_BODY = r"""
    int i = (int)floorf(fs); i = i < 0 ? 0 : (i > AP_NS - 2 ? AP_NS - 2 : i);
    int j = (int)floorf(fa); j = j < 0 ? 0 : (j > AP_NA - 2 ? AP_NA - 2 : j);
    float ts = fs - (float)i, ta = fa - (float)j;
    int base = j * AP_NS + i;
    float r0 = lerp_(APT[base], APT[base + 1], ts);
    float r1 = lerp_(APT[base + AP_NS], APT[base + AP_NS + 1], ts);
    return cmax(lerp_(r0, r1, ta), NSTRUCT);
"""


_MISSING = "<없음>"


def uninstall(vec) -> None:
    """`install` 되돌리기 (대조용 -- torch 판으로)."""
    for obj, name, old in reversed(vec.__dict__.pop("_val_cuda_undo", [])):
        if isinstance(obj, list):
            obj[name] = old
        elif isinstance(old, str) and old == _MISSING:
            delattr(obj, name)
        else:
            setattr(obj, name, old)


def _ptr_ok(*ts):
    for t in ts:
        if not (t.is_cuda and t.dtype in (torch.float32, torch.int64) and t.is_contiguous()):
            raise TypeError(f"커널 입력은 연속 fp32 / int64 CUDA 텐서 -- {t.dtype} {tuple(t.shape)} {t.stride()}")


#: 판 9 조립 커널의 역할 워프 수 (판 하나를 칸 j % NR 로 나눠 같이 낸다, 실측 1 · 2 · 3 · 4 중 2 가 가장 빠름)
V9_ROLES = 2


def _engine_npl_pqr(vec):
    """엔진의 하중배수 (`dyn.n_pilot`) · 각속도 (`rb.pqr`) view (n, 2, 3) -- 판 6 · 8 라이벌 뒤 칸 커널 (`rival_ext`) 이 읽는다.

    우리 쪽 관측이 판 5 ~ 9 면 `GpuVec` 가 같은 view 를 `_v5_npl` · `_v5_pqr` 로 들고 있어 그것을 쓴다.  판 2 · 3 개체 (e2 등) 는
    그 버퍼가 없다 (12-03 출발별 하이브리드 비교에서 `AttributeError`) -- `GpuVec.__init__` 과 같은 식으로 엔진에서 만든다."""
    npl, pqr = getattr(vec, "_v5_npl", None), getattr(vec, "_v5_pqr", None)
    if npl is not None and pqr is not None:
        return npl, pqr
    dyn = vec.eng.dyn
    f32 = dict(device=vec.device, dtype=torch.float32)
    n_pilot = getattr(dyn, "n_pilot", None)
    rb = getattr(dyn, "rb", None)
    pq = getattr(rb, "pqr", None) if rb is not None else None
    npl = (n_pilot.view(vec.n, 2, 3) if n_pilot is not None and n_pilot.dim() == 2 else torch.zeros(vec.n, 2, 3, **f32))
    pqr = (pq.view(vec.n, 2, 3) if pq is not None and pq.dim() == 2 else torch.zeros(vec.n, 2, 3, **f32))
    return npl, pqr                            # 엔진 버퍼의 view -- 커널 함수 (fill_ext) 가 붙잡고 있어 살아 있다


def install(vec, lg) -> list[str]:
    """갠틀릿 한 벌 (`GpuVec` + `ValLeague`) 의 해당 메서드를 커널로 갈아 끼운다.  바꾼 이름 목록을 돌려준다."""
    done = []
    undo = vec.__dict__.setdefault("_val_cuda_undo", [])
    n = vec.n

    def put(obj, name, fn):
        undo.append((obj, name, obj.__dict__.get(name, _MISSING)))
        setattr(obj, name, fn)
    if getattr(vec, "v9", False):
        snap_k = _load("v9_snap")
        for bs in (vec.obs, vec.foe_obs):
            if bs is None:
                continue
            _ptr_ok(bs.prev_phi, bs.prev_p, bs.prev_s, bs.steps, bs.opp_cmd)

            def snap(bs=bs):
                snap_k(**_grid(bs.n), args=[bs.n, bs.prev_phi, bs.prev_p, bs.prev_s, bs.steps,
                                            bs._s_phi, bs._s_p, bs._s_s, bs._s_steps])
            put(bs, "snap", snap)
        done.append("v9 snap")
        if vec.priv_dim and vec._tgt is not None:
            psi_c, v_c, a_c, kv, ka = vec._tgt
            bases = [t._base if t._base is not None else t for t in (psi_c, v_c, a_c)]
            if not all(b.numel() == 2 * n and b.is_contiguous() for b in bases) or vec._priv_buf.shape[1] != 14:
                raise TypeError("판 9 특권 칸 -- 오토파일럿 목표가 (n*2) 연속이 아니다")
            pk = _load("v9_push")
            box = {}
            st, fst = vec.stack, vec.foe_stack
            if (st.dtype != torch.float32 or st.shape[1] != vec.dim + 14 or st.stride(1) != 1
                    or (fst is not None and (fst.dtype != torch.float32 or fst.stride(1) != 1
                                             or vec.base_dim != vec.dim or vec.see_extra))):
                raise TypeError("판 9 스택 꼴 -- [94 | 특권 14] fp32, 상대 좌석 94 fp32 가 아니다")
            if fst is None:
                raise TypeError("판 9 검증은 상대 좌석 관측이 있다 (`_push_foe` 가 스택을 쓴다)")

            # 특권 칸 · 우리 스택 · 상대 좌석 스택 (모두 fp16 반올림) 을 `_push_foe` 한 커널로 -- `_priv_fill` (S 를 잡아 둔다)
            # -> `_push` (우리 94 칸을 잡아 둔다) -> `_push_foe` 가 늘 이 차례 (`vec._body` · `vec.reset`)
            def priv_fill(S):
                box["S"] = S

            def push(o, done):
                box["o"] = o
                box["d"] = done
                vec.frame = vec.stack

            def push_foe(of, done):
                S, o = box.pop("S"), box.pop("o")
                _ptr_ok(S, o, of)
                pk(grid=((n + 31) // 32, 1, 1), block=(256, 1, 1), args=[n, S, vec._foe_hist, *bases, float(kv), float(ka), vec._priv_buf,
                                     o, o.stride(0), st, st.stride(0), vec.dim, of, of.stride(0), fst, fst.stride(0)])
                if getattr(vec, "obs_stack", 1) > 1:     # 판 10 -- 겹 스택 (우리 · 상대 좌석) 은 커널 뒤 torch 로
                    vec._pstack_push(box.pop("d", None))
                    vec._pfoe_push(done)
            put(vec, "_priv_fill", priv_fill)
            put(vec, "_push", push)
            put(vec, "_push_foe", push_foe)
            done.append("v9 priv · push")
        # 상대 명령 이력 밀기 (post) 는 조립 커널 머리에서 (post 바로 뒤가 늘 조립이다 -- `vec._body`) -- post 는 빈 것
        ck = _load("v9_compose", (f"-DNR={V9_ROLES}",))
        OL = vec.obs.opp_cmd.shape[1]
        npl, pqr = vec._v5_npl, vec._v5_pqr
        _ptr_ok(npl, pqr, vec.eng.health, vec.eng.track, vec.eng.t)
        for bs in (vec.obs, vec.foe_obs):
            if bs is not None:
                put(bs, "post", lambda S: None)

        o94 = {}                               # 판 11 -- 조립 커널이 쓰는 94 칸 연속 버퍼 (상태 묶음 · 행 범위마다)

        def compose(bs, S, x, side, cmd=None, out=None, rows=None):
            """`rows` = (lo, hi) 면 판 lo:hi 만 (`bs` 는 그 행 보기 `_Rows`, S · x · out 도 그 행)."""
            if cmd is not None:
                raise TypeError("조립 커널은 post 를 같이 한다 -- 따로 준 명령 이력 (부트스트랩) 은 검증에 없다")
            o = bs._o9 if out is None else out
            S = S.reshape(bs.n, 2, 9)
            # 판 11 (11-30): 조립 커널은 한 줄 = 94 칸 연속으로 쓴다 (줄 간격 인자가 없다).  108 칸 줄에 바로 쓰면 둘째 판부터
            # 줄이 밀려 관측이 망가졌다 (s68 검증 aggro 승 1.6 % vs 공식 CPU 96.9 %) -- 94 칸 임시 버퍼에 쓰고 앞 94 칸으로 옮긴다
            wide = o.shape[1] > 94
            ko = o
            if wide:
                key = (id(getattr(bs, "_bs", bs)), rows)
                ko = o94.get(key)
                if ko is None or ko.shape[0] != bs.n:
                    ko = o94[key] = torch.empty(bs.n, 94, device=o.device, dtype=o.dtype)
            _ptr_ok(S, ko, bs.opp_cmd)
            if x.stride(1) != 1 or x.dtype != torch.float32:
                raise TypeError("판 8 관측 행은 연속 fp32")
            r = slice(*rows) if rows is not None else slice(None)
            eng = vec.eng
            ck(grid=((bs.n + 31) // 32, 1, 1), block=(32 * V9_ROLES, 1, 1),
               args=[bs.n, int(side), S, x, x.stride(0), pqr[r], npl[r], eng.health[r], eng.track[r],
                     eng.t[r], float(eng.t_max), bs.opp_cmd, bs._s_phi, bs._s_p, bs._s_s, bs._s_steps, bs.steps, ko])
            if wide:                           # 뒤 14 칸 · 시차 이력은 torch (`obs_v11`, 학습 배치판과 같은 식)
                from gpu import obs_v11 as _GO11
                o[:, :94].copy_(ko)
                _GO11.push_ring(bs._ring, bs.opp_cmd)
                o[:, 94:108].copy_(_GO11.extras(S, bs._ring, bs.steps, bs.dtype))
                if o.shape[1] > 108:          # 판 13 -- 출발 7 칸 (`obs_v13`)
                    from gpu import obs_v13 as _GO13
                    o[:, 108:].copy_(_GO13.spawn_update(bs, S))
            return o
        put(vec, "_v9_compose", compose)
        done.append("v9 compose")
    from gpu import rival_obs as RO
    from gpu import share_rival as SR
    import my_network as N
    sk = _load("share_obs")
    for si, (kind, lo, hi, a, b) in enumerate(lg.spans):
        if kind != "share" or getattr(b, "kind", "") == "mc33":      # 외부 33 칸 (ext_team) 은 torch 판 그대로
            continue
        out = torch.zeros(hi - lo, 17, device=vec.device)

        def share_call(S, foe=None, b=b, out=out):
            eng = b.vec.eng
            sk(**_grid(b.hi - b.lo), args=[b.hi - b.lo, b.lo, S, b.vec._v5_pqr, eng.health, eng.track, eng.t,
                                          float(eng.t_max), float(np.float32(1.0) / np.float32(b.t_norm)), out])
            return out
        undo.append((lg.spans, si, lg.spans[si]))
        lg.spans[si] = (kind, lo, hi, a, share_call)
        done.append(f"share_obs [{lo},{hi})")
    rk = _load("rival_ext")
    npl, pqr = _engine_npl_pqr(vec)
    _ptr_ok(npl, pqr)
    for lo, hi, b, _g in lg.qspans:
        if b is None or b.fb is None or b.q not in (6, 8):
            continue
        if N.EXTRA_DIMS[b.q] != 31 or b.side != 1:
            raise TypeError(f"판 {b.q} 뒤 칸 폭 {N.EXTRA_DIMS[b.q]}")
        b0 = RO.foe_width(b.q) - N.EXTRA_DIMS[b.q]

        def fill_ext(Sx, new, b=b, b0=b0):
            eng = b.vec.eng
            rk(**_grid(b.m), args=[b.m, b.lo, 1 if b.q == 8 else 0, eng.S, npl, pqr,
                                   eng.health, eng.track, eng.t, float(eng.t_max), b.out, b.out.shape[1], b0])
        fill_ext.no_new = True                 # 새 판 표시를 안 읽는다 (커널이 eng.t 를 읽는다)
        put(b, "_fill_ext", fill_ext)
        done.append(f"rival_ext q{b.q} [{lo},{hi})")
    # --- 판정 · 첫 판 장부 · 끝 거리 (보상 값은 안 만든다) 의 플러그인 상수 ---
    rw = vec.rw
    pc = getattr(rw, "judge", None)
    if pc is None or rw._pstate is None or rw._pstate.shape[1] != 9:
        raise TypeError("보상 플러그인 판 10 (judge · 상태 (n, 9)) 이 아니다 -- 판정 커널이 없다")
    import sys
    plug = getattr(sys.modules[type(rw).__module__], "PLUGIN", None)
    if plug is None:
        raise TypeError("보상 플러그인이 없다")
    if not _PLUGIN:
        _PLUGIN.append(plug)
    elif _PLUGIN[0] is not plug:
        raise TypeError("보상 플러그인이 둘이다")
    if vec._hgrid.dtype == torch.float32:
        dk = _load("val_d2i")
        idx_out = torch.zeros(n, dtype=torch.int64, device=vec.device)

        def d2i(d):
            if d.shape[0] != n or d.stride(1) != 1 or d.dtype != torch.float32:
                raise ValueError("델타 모양")
            dk(**_grid(n), args=[n, d, d.stride(0), vec._hgrid, vec._hgrid.numel(), vec._vgrid,
                                 vec._vgrid.numel(), idx_out])
            return idx_out
        put(vec, "_deltas_to_index", d2i)
        done.append("델타 칸")
    # 스텝 머리 행동 넣기 (ace 좌석 델타는 `val_kernel.Gauntlet._step` 이 d 에 먼저 쓴다)
    if (not vec.cont and vec._hgrid.dtype == torch.float32 and vec.dtype == torch.float32
            and vec._foe_del_in.shape == (n, 3) and vec._foe_del_in.is_contiguous()):
        prek = _load("val_pre")
        acts = torch.zeros(n, 2, 3, device=vec.device)
        cols = [torch.zeros(n, device=vec.device) for _ in range(4)]
        hg, vg = vec._hgrid, vec._vgrid

        def pre_in(act, d):
            """`val_kernel.Gauntlet._step` 의 행동 · 델타 복사 + 칸 번호 + `_pre_engine` (엔진 입력 쌓기) 를 커널 하나로.
            관측 명령 기록이 읽는 연속 델타 열 넷 (`bufs`) 도 쓴다."""
            _ptr_ok(act, d)
            prek(**_grid(n), args=[n, act, d, hg, hg.numel(), vg, vg.numel(), vec._act_in, vec._foe_del_in,
                                   vec._foe_act_in, acts, *cols])
        pre_in.bufs = (acts, *cols)
        put(vec, "_val_pre", pre_in)
        done.append("행동 넣기")
    miss = _body_missing(vec)
    if not getattr(vec, "v9", False) and (miss or os.environ.get("VAL_BODY") == "torch"):
        # 커널 판 몸통이 없는 실행 (판 2 ~ 7 Main) 이나 `VAL_BODY=torch` (판 8 대조) -- 스텝 몸통은 torch 판 `GpuVec._body`
        # 그대로 (보상 · 판정 · 리그 장부까지), 끝 거리만 `val_gpu.run` 의 줄로 붙인다
        sp = type(vec)._step_post.__get__(vec)

        def post(out, vec=vec, lg=lg, sp=sp):
            sp(out)
            S = vec.eng.S
            r = torch.sqrt((S[:, 0, 0] - S[:, 1, 0]) ** 2 + (S[:, 0, 1] - S[:, 1, 1]) ** 2)
            lg.rlast.copy_(torch.where(lg.fin, lg.rlast, r.to(lg.rlast.dtype)))
        put(vec, "_step_post", post)
        done.append(f"스텝 몸통 torch 판 (커널 판 없음 {miss})")
        return done
    put(rw, "prime", lambda *a, **k: None)
    put(vec, "_step_post", lambda *a, **k: None)
    done += _install_body(vec, lg, put, pc)
    return done


def _body_missing(vec) -> list[str]:
    """검증 스텝 몸통 커널 판 (`_install_body`) 이 받는 꼴 중 이 갠틀릿에 없는 것.  받는 꼴은 둘:
    판 9 (융합 관측 + 조립, 특권 14) 와 판 8 (융합 관측이 스택에 바로 씀 `_direct`, 특권 49 = 이력 · 목표 오차 · 뒤 31)."""
    import my_network as N
    eng, dyn = vec.eng, vec.eng.dyn
    v9, v8 = getattr(vec, "v9", False), vec.obs_version == 8
    need = dict(v9_or_v8=v9 or v8, fused_obs=vec._fo is not None and vec._ffo is not None,
                no_boot=not vec.bootstrap, quant=vec.quant and not vec.cont,
                no_ace_graph=not vec._ace_graph, fused_combat=eng._fused_combat,
                fused_fdm=getattr(dyn, "_fused", None) is not None,
                fp32=eng.S.dtype == torch.float32 and vec.dtype == torch.float32 and eng.n_step.dtype == torch.int32,
                auto_reset=eng.auto_reset, pre="_val_pre" in vec.__dict__)
    if v8:
        need.update(direct=vec._direct, priv=vec.priv_dim == 49 and vec._own_hist is not None
                    and vec._foe_hist is not None and vec._tgt is not None,
                    width=vec.stack.shape[1] == vec.dim + 49 and vec.foe_stack is not None
                    and vec.foe_stack.shape[1] == vec.dim + 31 and vec.n_stack == 1)
    else:
        need.update(no_direct=not vec._direct,
                    priv=bool(vec.priv_dim) and vec._own_hist is None and vec._foe_hist is not None,
                    no_v5=vec.obs_version not in N.EXTRA_DIMS)
    return [k for k, v in need.items() if not v]


def _engage_at() -> tuple[str, int]:
    """`fused_combat` 의 교전 커널 (`engage`, 학습과 공유) 몸통을 판 하나 장치 함수 `engage_at` 로 -- 원본 글자 그대로에서
    출력 배열 쓰기만 뺀다 (두 좌석 기하는 `Lo[2]` 로, 판 끝은 돌려주는 값).  원본 꼴이 바뀌면 여기서 멈춘다.
    돌려주는 것 = (fused_combat 소스 앞부분 + engage_at, 남은 출력 인자 수)."""
    import re
    import fused_combat as FCB
    src = FCB._source(False)
    hd = "__device__ __forceinline__ void engage_row(const int e, ENG_ARGS)\n"
    a = src.index(hd)
    b = src.index('\nextern "C" __global__ void __launch_bounds__(128)\nengage(ENG_ARGS)', a)
    m0 = src.index("#define ENG_ARGS ")
    eng_args = " ".join(src[m0 + len("#define ENG_ARGS "):src.index("#define ENG_NAMES", m0)].replace("\\", " ").split())
    if not eng_args.startswith("int n, "):
        raise RuntimeError("fused_combat.ENG_ARGS 머리가 int n 이 아니다")
    k = src[a:b]
    reps = [
        (hd, "__device__ __forceinline__ long long engage_at(int e, Look* Lo, " + eng_args.split(", ", 1)[1] + ")\n"),
        ("        o_ata[j] = L[k].ata; o_ats[j] = L[k].ata_signed; o_atl[j] = L[k].ata_lead;\n"
         "        o_lds[j] = L[k].lead_signed; o_aa[j] = L[k].aa; o_r[j] = L[k].r; o_rdot[j] = L[k].r_dot;\n"
         "        o_wez[j] = L[k].in_wez ? 1 : 0; o_dmg[j] = L[k].dmg; o_ax[j] = L[k].ax; o_ay[j] = L[k].ay;\n",
         "        Lo[k] = L[k];\n"),
        ("        o_track[j] = tr;\n", ""),
        ("        o_dealt[j] = dealt[k];\n", ""),
        ("    o_health[2 * (size_t)e] = h0; o_health[2 * (size_t)e + 1] = h1;\n", ""),
        ("    o_outcome[e] = oc;\n    o_done[e] = (oc != C_RUNNING) ? 1 : 0;\n", "    return oc;\n"),
    ]
    for old, new in reps:
        if k.count(old) != 1:
            raise RuntimeError(f"fused_combat.engage_row 꼴이 바뀌었다 -- {old[:60]!r}")
        k = k.replace(old, new)
    i = k.index("{")
    left = sorted(set(re.findall(r"\bo_\w+", k[i:])))
    if left:
        raise RuntimeError(f"engage_at 에 출력 배열이 남았다 {left}")
    return src[:a] + k + "\n", len(re.findall(r"\bo_\w+", k[:i]))


def _post_src() -> str:
    from gpu import combat as C
    from gpu import val_cuda_judge as VJ
    eng, nout = _engage_at()
    d = dict(O_RUN=int(C.RUNNING), O_KILL=int(C.KILL), O_DIED=int(C.DIED), O_MUT=int(C.MUTUAL), O_TO=int(C.TIMEOUT),
             O_IH=int(C.IH), O_INVFT=_inv(0.3048), O_AREF=_f(C.ALT_REF_FT), O_ABAND=_f(C.ALT_BAND_FT),
             O_HASBAND=int(bool(C.ALT_BAND_FT)), O_TBH=int(bool(C.TIMEOUT_BY_HEALTH)))
    head = "".join(f"#define {k} ({v})\n" for k, v in d.items())
    head += "#define ENG_NULLS " + ", ".join(["nullptr"] * nout) + "\n"
    head += "__device__ __forceinline__ float rem_(float a, float b) { return rem(a, b); }\n"
    return eng + head + VJ.source(_f, _inv, _PLUGIN[0]) + _POST


_POST = r"""
typedef long long i64;
// 검증 스텝 물리 뒤 전부 (판 하나 = 스레드 하나, `GpuVec._body` 의 검증 판 -- `_install_body`):
//   엔진 시계 (`combat.Engine.step`: S <- S2, n_step += 1, t = float(n_step) x DT) -> 보상이 읽는 갱신 전 조준 시간
//   (`_track_before`) -> 교전 (`fused_combat.engage` 몸통 그대로) -> 판 끝 고쳐 쓰기 (`combat.alt_band` ->
//   `timeout_by_health`) -> done -> 빈 마스크 리셋 (`fused_reset`: 모든 기체 n2norm 을 n2 에서) -> 판정 · 첫 판 장부 ·
//   끝 거리 (`val_cuda_judge`) -> 상대 이력 밀기 (`GpuVec._push_hist`, 내 이력 없는 판) + 끝난 판 0 (`_foe_hist.mul_(~done)`)
//   -> 판 9 snap 둘 (나 · 상대 좌석) -> 관측 · 라이벌이 읽는 뒤집은 S (`S.flip(1)`) · 새 판 (`t == 0`).
__device__ __forceinline__ void
post_at(int e, int n, const float* __restrict__ S2, float* __restrict__ S, int* __restrict__ n_step, float* __restrict__ t,
         double dt_, float* __restrict__ track, float* __restrict__ health, float* __restrict__ track_b, int timeout_steps,
         double cone_d, double lock_d, int flat, double flat_d, const float* __restrict__ n2, float* __restrict__ n2n,
         double idle_d, double inv_n2f_d, bool* __restrict__ done_o, i64* __restrict__ oc_o,
         float* __restrict__ pst, bool* small_o, bool* flee_o, signed char* res, bool* fin, bool* alive, float* rlast,
         const float* __restrict__ pacts, const float* __restrict__ scale, float* __restrict__ fhist,
         float* __restrict__ htmp,
         const float* a_phi, const float* a_p, const float* a_s, const i64* a_st,
         float* sa_phi, float* sa_p, float* sa_s, i64* sa_st,
         const float* b_phi, const float* b_p, const float* b_s, const i64* b_st,
         float* sb_phi, float* sb_p, float* sb_s, i64* sb_st,
         float* __restrict__ Sf, bool* __restrict__ newm,
         int v8, float* __restrict__ ohist, float* __restrict__ wez)
{
    (void)n;
    const float* s2 = S2 + (i64)e * 18;
    float* s = S + (i64)e * 18;
    for (int k = 0; k < 18; ++k) s[k] = s2[k];
    int c = n_step[e] + 1;
    n_step[e] = c;
    float te = (float)c * (float)dt_;
    t[e] = te;
    track_b[2 * e] = track[2 * e]; track_b[2 * e + 1] = track[2 * e + 1];
    Look L[2];
    i64 o = engage_at(e, L, S, track, health, n_step, timeout_steps, cone_d, lock_d, flat, flat_d, ENG_NULLS);
    float h0 = health[2 * e], h1 = health[2 * e + 1];
    if (O_HASBAND) {
        bool own = fabsf(s[O_IH] * O_INVFT - O_AREF) > O_ABAND;
        bool foe = fabsf(s[9 + O_IH] * O_INVFT - O_AREF) > O_ABAND;
        bool run = o == O_RUN;
        if (run && own && foe) o = O_MUT;
        else if (run && own) o = O_DIED;
        else if (run && foe) o = O_KILL;
    }
    if (O_TBH && o == O_TO) {
        if (h0 > h1) o = O_KILL;
        else if (h0 < h1) o = O_DIED;
    }
    bool dn = o != O_RUN;
    done_o[e] = dn; oc_o[e] = o;
    const float idle = (float)idle_d, inv_n2f = (float)inv_n2f_d;
    n2n[2 * e] = (n2[2 * e] - idle) * inv_n2f;
    n2n[2 * e + 1] = (n2[2 * e + 1] - idle) * inv_n2f;
    judge_at(e, s, h0, h1, o, L[0].r, L[0].ata, pst, small_o, flee_o, res, fin, alive, rlast);
    float* h = fhist + (i64)e * 15;
    float* tm = htmp + (i64)e * 12;
    for (int k = 0; k < 12; ++k) tm[k] = h[k];
    for (int k = 11; k >= 0; --k) h[k + 3] = tm[k];
    const float* fd = pacts + (i64)e * 6 + 3;
    for (int k = 0; k < 3; ++k) h[k] = fd[k] / scale[k];
    const float keep = dn ? 0.0f : 1.0f;
    for (int k = 0; k < 15; ++k) h[k] = h[k] * keep;
    if (v8) {
        // 판 8: 내 이력도 민다 (`_push_hist` 의 own 줄 -- 작업 버퍼는 torch 판처럼 마지막에 내 것) + 끝난 판 0,
        // 사거리 안 `_v5_wez` = in_wez x (~done)
        float* oh = ohist + (i64)e * 15;
        for (int k = 0; k < 12; ++k) tm[k] = oh[k];
        for (int k = 11; k >= 0; --k) oh[k + 3] = tm[k];
        const float* od = pacts + (i64)e * 6;
        for (int k = 0; k < 3; ++k) oh[k] = od[k] / scale[k];
        for (int k = 0; k < 15; ++k) oh[k] = oh[k] * keep;
        wez[2 * e] = (L[0].in_wez ? 1.0f : 0.0f) * keep;
        wez[2 * e + 1] = (L[1].in_wez ? 1.0f : 0.0f) * keep;
    } else {
        sa_phi[e] = a_phi[e]; sa_p[e] = a_p[e]; sa_s[e] = a_s[e]; sa_st[e] = a_st[e];
        sb_phi[e] = b_phi[e]; sb_p[e] = b_p[e]; sb_s[e] = b_s[e]; sb_st[e] = b_st[e];
    }
    float* f = Sf + (i64)e * 18;
    for (int k = 0; k < 9; ++k) { f[k] = s2[9 + k]; f[9 + k] = s2[k]; }
    newm[e] = te == 0.0f;
}
"""


class _Rows:
    """관측 상태 (`BatchState`) 의 판 lo:hi 보기 -- 첫 축이 판인 텐서는 그 행 조각 (같은 저장소, 연속), `n` = hi - lo,
    안의 판 1 상태 (`_v1`) 도 같은 보기.  `fused_obs.FusedObs(_Rows(bs, lo, hi))` 가 그 행만 돈다 (상태 값은 원래 텐서에 쓴다)."""

    def __init__(self, bs, lo: int, hi: int):
        self._bs, self._lo, self._hi = bs, int(lo), int(hi)

    def __getattr__(self, k):
        if k == "n":
            return self._hi - self._lo
        v = getattr(self._bs, k)
        if k == "_v1":
            return _Rows(v, self._lo, self._hi)
        if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] == self._bs.n:
            return v[self._lo:self._hi]
        return v


def _foe_rows(vec, lg):
    """상대 좌석 관측 (판 9 94 칸, `foe_stack`) 을 읽는 판의 범위 -- 판 9 정책 상대 좌석 (`qspans` 의 b = None) 만 읽는다
    (라이벌 · 봇 · 공유 정책은 제 관측 · S 를 쓴다).  그 좌석들을 덮는 (lo, hi), 없으면 None."""
    used = [(lo, hi) for lo, hi, b, _g in lg.qspans if b is None]
    for lo, hi, b, _g in lg.qspans:
        if b is not None and (b.fo is None or b.copy):
            return (0, vec.n)                   # 상대 좌석 관측 칸을 복사해 가는 라이벌 -- 모든 판
    return (min(a for a, _ in used), max(b for _, b in used)) if used else None


def _install_body(vec, lg, put, pc) -> list[str]:
    """`GpuVec._body` 의 검증 판 (판 9 · 융합 관측 · 부트스트랩 없음 · 끝난 판 다시 놓지 않음 -- `val_kernel.Gauntlet`).
    스텝 = 명령 기록 둘 (상대 것은 곁 스트림) -> 물리 + 물리 뒤 전부 커널 하나 (`val_step` = `fdm_at` 기체마다 + `post_at`
    판마다, 엔진 입력은 스텝 머리 `val_pre` 버퍼) -> 상대 좌석 관측 · 조립 (곁 스트림) | 우리 관측 -> 조립 -> 넣기 (`v9_push`).
    읽고 쓰는 값 · 차례는 torch 판 `_body` 와 같다."""
    import my_network as N
    from gpu import combat as C
    n, eng, dev = vec.n, vec.eng, vec.device
    fb, dyn = vec.foe_obs, eng.dyn
    miss = _body_missing(vec)
    if miss:
        raise TypeError(f"검증 스텝 몸통 -- 이 갠틀릿 꼴은 옮기지 않았다 {miss}")
    ps = vec.rw._pstate
    for t_ in (eng.S, eng.t, eng.track, eng.health, vec._track_before, dyn.n2, dyn.n2norm, ps,
               vec._foe_hist, vec._hist_tmp, vec._cmd_scale):
        if not t_.is_contiguous():
            raise TypeError("검증 스텝 몸통 상태는 연속")
    sk = _load_step(dyn)
    fdm = dyn._fused
    import fused_core as FC
    if bool(dyn.ap.nz_lag) != fdm._nz_lag:
        raise RuntimeError("fused_fdm: 붙인 뒤 ap.nz_lag 가 바뀌었다")
    N2 = 2 * n
    dtf = float(np.float32(C.DT))
    s2 = torch.empty(n, 2, 9, device=dev)
    done_b = torch.zeros(n, dtype=torch.bool, device=dev)
    oc_b = torch.zeros(n, dtype=torch.int64, device=dev)
    Sf = torch.zeros(n, 2, 9, device=dev)
    newm = torch.zeros(n, dtype=torch.bool, device=dev)
    flat = eng.flat_damage is not None
    idle, inv_n2f = float(dyn.turbine.idle_n2), float(np.float32(1.0) / np.float32(dyn.turbine.n2_factor))
    side, side_n = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
    acts, odh, odv, fdh, fdv = vec.__dict__["_val_pre"].bufs
    v8 = vec.obs_version == 8
    if v8:
        return _install_body8(vec, lg, put, pc, sk, s2, done_b, oc_b, Sf, newm, acts, odh, odv, fdh, fdv, side, side_n)
    a9, b9 = vec.obs, fb
    # 상대 좌석 사슬 (명령 기록 -> 관측 -> 조립) 은 그것을 읽는 판만 (`_foe_rows`) -- 나머지 행의 상대 관측 상태 · 94 칸은
    # 스텝 안에서 안 굴린다 (읽는 곳이 없다).  처음 리셋 (`vec.reset`) 은 모든 행 그대로.
    rows = _foe_rows(vec, lg)
    if rows is not None:
        import fused_obs as _FO
        flo, fhi = rows
        fbr = _Rows(fb, flo, fhi)
        ffr = _FO.FusedObs(fbr, need=vec._ffo.need)
        fdh_r, fdv_r, Sf_r, done_r, fo9_r = fdh[flo:fhi], fdv[flo:fhi], Sf[flo:fhi], done_b[flo:fhi], vec._v9_fo[flo:fhi]

    def body():
        cur = torch.cuda.current_stream()
        fo = vec._fo
        # 명령 기록 둘은 관측 상태 (명령 · 행동 이력) 만 쓰고 물리 커널은 관측 상태를 안 읽는다 -- 물리와 같이 곁 스트림에서
        side.wait_stream(cur)
        side_n.wait_stream(cur)
        with torch.cuda.stream(side):
            if rows is not None:
                ffr.note_deltas(fdh_r, fdv_r)
        with torch.cuda.stream(side_n):
            fo.note_deltas(odh, odv)
        S = eng.S
        sk(**_grid(N2), args=[
            N2, 6, 1, 1, *FC.core_state(dyn), fdm.env, dyn.ap._state, dyn.ap.n_max._nan, dyn.tg.psi_cmd,
            dyn.tg.v_cmd_kt, dyn.tg.alt_cmd_ft, dyn._engine_trim, dyn.ap_cmd, acts, s2,
            S, eng.n_step, eng.t, dtf, eng.track, eng.health, vec._track_before, int(eng._timeout_steps),
            float(eng.cone_deg), float(eng.track_lock), (2 if getattr(eng, 'aim_aspect', False) else (1 if eng.flat_damage is not None else 0)), float(eng.flat_damage) if flat else 0.0,
            dyn.n2, dyn.n2norm, idle, inv_n2f, done_b, oc_b,
            ps, pc["small"], pc["flee_win"], lg.res, lg.fin, lg.alive, lg.rlast,
            acts, vec._cmd_scale, vec._foe_hist, vec._hist_tmp,
            a9.prev_phi, a9.prev_p, a9.prev_s, a9.steps, a9._s_phi, a9._s_p, a9._s_s, a9._s_steps,
            b9.prev_phi, b9.prev_p, b9.prev_s, b9.steps, b9._s_phi, b9._s_p, b9._s_s, b9._s_steps,
            Sf, newm, 0, Sf, Sf])
        side.wait_stream(cur)
        with torch.cuda.stream(side):           # 상대 좌석 관측 -> 조립 (상대 관측 상태 · 뒤집은 S 만 닿는다)
            if rows is not None:
                xf = ffr(Sf_r, done=done_r)
                vec._v9_compose(fbr, Sf_r, xf, 1, out=fo9_r, rows=rows)
        cur.wait_stream(side_n)
        o = fo(S, done=done_b)                  # 갠틀릿 감싸개가 라이벌 · 공유 · 봇을 곁 스트림에 먼저 띄운다
        o = vec._v9_compose(vec.obs, S, o, 0)
        vec._priv_fill(S)
        vec._push(o, done_b)
        cur.wait_stream(side)
        vec._push_foe(vec._v9_fo, done_b)
    put(vec, "_body", body)
    put(vec, "_val_foe_rows", lambda: rows)
    put(vec, "_val_flip", lambda: (Sf, newm))
    return ["스텝 몸통 (물리 + 물리 뒤 val_step 하나)"]


def _install_body8(vec, lg, put, pc, sk, s2, done_b, oc_b, Sf, newm, acts, odh, odv, fdh, fdv, side, side_n):
    """`_install_body` 의 판 8 (`_direct`) 판.  스텝 = 명령 기록 둘 (곁 스트림) -> `val_step` (물리 + 물리 뒤, 판 8 줄:
    내 이력 밀기 · `_v5_wez`) -> 상대 좌석 관측이 상대 스택에 바로 (곁 스트림) | 우리 관측이 우리 스택에 바로 ->
    특권 49 · 상대 뒤 31 넣기 (`v8_push`).  torch 판 `_body` 의 `_direct` 갈래와 같은 값 · 차례."""
    from gpu import combat as C
    import fused_core as FC
    n, eng, dev = vec.n, vec.eng, vec.device
    dyn, fdm = eng.dyn, eng.dyn._fused
    ps = vec.rw._pstate
    for t_ in (vec._own_hist, vec._v5_wez, vec._priv_buf, vec._fpriv_buf, vec._v5_npl, vec._v5_pqr, vec.stack,
               vec.foe_stack):
        if not t_.is_contiguous():
            raise TypeError("검증 스텝 몸통 (판 8) 상태는 연속")
    psi_c, v_c, a_c, kv, ka = vec._tgt
    if tuple(vec._tgt_own[3:]) != (kv, ka):
        raise TypeError("판 8 목표 눈금이 좌석마다 다르다")
    bases = [t._base if t._base is not None else t for t in (psi_c, v_c, a_c)]
    if not all(b.numel() == 2 * n and b.is_contiguous() for b in bases):
        raise TypeError("판 8 특권 칸 -- 오토파일럿 목표가 (n*2) 연속이 아니다")
    pk = _load("v8_push")
    N2 = 2 * n
    dtf = float(np.float32(C.DT))
    flat = eng.flat_damage is not None
    idle, inv_n2f = float(dyn.turbine.idle_n2), float(np.float32(1.0) / np.float32(dyn.turbine.n2_factor))
    ffo = vec._ffo
    st, fst, b0 = vec.stack, vec.foe_stack, vec.dim
    dmy = torch.zeros(1, dtype=torch.int64, device=dev)          # 판 9 snap 자리 (v8 이면 안 읽는다)

    def body():
        cur = torch.cuda.current_stream()
        fo = vec._fo
        side.wait_stream(cur)
        side_n.wait_stream(cur)
        with torch.cuda.stream(side):
            ffo.note_deltas(fdh, fdv)
        with torch.cuda.stream(side_n):
            fo.note_deltas(odh, odv)
        S = eng.S
        sk(**_grid(N2), args=[
            N2, 6, 1, 1, *FC.core_state(dyn), fdm.env, dyn.ap._state, dyn.ap.n_max._nan, dyn.tg.psi_cmd,
            dyn.tg.v_cmd_kt, dyn.tg.alt_cmd_ft, dyn._engine_trim, dyn.ap_cmd, acts, s2,
            S, eng.n_step, eng.t, dtf, eng.track, eng.health, vec._track_before, int(eng._timeout_steps),
            float(eng.cone_deg), float(eng.track_lock), (2 if getattr(eng, 'aim_aspect', False) else (1 if eng.flat_damage is not None else 0)), float(eng.flat_damage) if flat else 0.0,
            dyn.n2, dyn.n2norm, idle, inv_n2f, done_b, oc_b,
            ps, pc["small"], pc["flee_win"], lg.res, lg.fin, lg.alive, lg.rlast,
            acts, vec._cmd_scale, vec._foe_hist, vec._hist_tmp,
            dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy, dmy,
            Sf, newm, 1, vec._own_hist, vec._v5_wez])
        side.wait_stream(cur)
        with torch.cuda.stream(side):           # 상대 좌석 관측 -> 상대 스택 앞 389 칸 (fp16)
            ffo(Sf, done=done_b, out=fst, round16=True)
        cur.wait_stream(side_n)
        fo(S, done=done_b, out=st, round16=True, term_done_only=True)   # 감싸개가 라이벌 · 공유 · 봇을 곁 스트림에 먼저
        cur.wait_stream(side)
        pk(**_grid(n), args=[n, S, vec._foe_hist, vec._own_hist, *bases, float(kv), float(ka), vec._cmd_scale,
                             vec._v5_npl, vec._v5_pqr, eng.health, eng.track, eng.t, float(eng.t_max), vec._v5_wez,
                             vec._priv_buf, vec._fpriv_buf, st, st.stride(0), fst, fst.stride(0), b0])
        vec.frame = st
    put(vec, "_body", body)
    put(vec, "_val_foe_rows", lambda: (0, n))
    put(vec, "_val_flip", lambda: (Sf, newm))
    return ["스텝 몸통 판 8 (물리 + 물리 뒤 val_step 하나 + v8_push)"]


def _params(src: str, name: str) -> list[tuple[str, str]]:
    """`name(...)` 매개변수 목록 [(선언, 이름)] (괄호 없는 꼴만)."""
    a = src.index(name + "(") + len(name) + 1
    b = src.index(")", a)
    out = []
    for p in src[a:b].split(","):
        p = " ".join(p.split())
        out.append((p, re.findall(r"\w+", p)[-1]))
    return out


def _step_src(dyn) -> str:
    """물리 (`fused_fdm.fdm_step`, 기체 하나 = 스레드 하나 -- 학습과 공유, 원본 글자 그대로를 장치 함수 `fdm_at` 로) 와
    물리 뒤 전부 (`post_at`, 판 하나) 를 한 커널 `val_step` 으로.  판 e 의 두 기체 (2e, 2e+1) 는 같은 워프의 이웃 레인이라
    `__syncwarp` 뒤 짝수 레인이 판 e 의 물리 뒤를 한다 (물리가 쓴 S2 를 같은 워프가 읽는다).  교전 · 판정 쪽 도움 함수는
    물리 쪽과 이름이 겹쳐 `namespace vp` 에 둔다."""
    import fused_fdm as FF
    src = FF.dev_source(dyn, False)
    hd = "__device__ __forceinline__ void fdm_step_row(const int i, FDM_ARGS)\n"
    m0 = src.index("#define FDM_ARGS ")
    fdm_args = " ".join(src[m0 + len("#define FDM_ARGS "):src.index("#define FDM_NAMES", m0)].replace("\\", " ").split())
    if src.count(hd) != 1:
        raise RuntimeError("fused_fdm.fdm_step_row 꼴이 바뀌었다")
    src = src.replace(hd, "__device__ __forceinline__ void fdm_at(int i, " + fdm_args + ")\n")
    a = src.index("#define CORE_ARGS")
    b = min(src.index("#define CORE_PTR", a), src.index("#define CORE_NAMES", a))
    core = [re.findall(r"\w+", x)[-1] for x in src[a + len("#define CORE_ARGS"):b].replace("\\", " ").split(",")]
    fparams = _params(src, "fdm_at")[1:]
    fcall = [", ".join(core) if nm == "CORE_ARGS" else ("nullptr" if nm in ("ovr", "dbg") else nm) for _d, nm in fparams]
    fsig = [d for d, nm in fparams if nm not in ("ovr", "dbg")]
    post = _post_src()
    pp = _params(post, "post_at")
    if [nm for _d, nm in pp[:3]] != ["e", "n", "S2"]:
        raise RuntimeError("post_at 머리")
    k = ('extern "C" __global__ void __launch_bounds__(128)\nval_step(' + ", ".join(fsig + [re.sub(r"\bi64\b", "long long", d) for d, _ in pp[3:]])
         + ")\n{\n    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
         + "    if (i < N) fdm_at(i, " + ", ".join(fcall) + ");\n    __syncwarp();\n"
         + "    if (!(i & 1) && i < N) vp::post_at(i >> 1, N >> 1, S_out, " + ", ".join(nm for _, nm in pp[3:])
         + ");\n}\n")
    return src + "namespace vp {\n" + post + "}  // namespace vp\n" + k


def _load_step(dyn):
    key = ("val_step", _fdm_key(dyn))
    k = _K.get(key)
    if k is None:
        k = _K[key] = nvrtc.load(_step_src(dyn), "val_step", ["-std=c++17", "--fmad=false"])
    return k


def _fdm_key(dyn):
    import fused_core as FC
    return (bool(dyn.ap.nz_lag), FC._mass_key(dyn.mass))


def _unit(g) -> None:
    """낱 대조: 지금 상태에서 share_obs 커널 vs torch (원래 `ShareObs`)."""
    for obj, si, old in g.vec.__dict__.get("_val_cuda_undo", []):
        if not isinstance(obj, list):
            continue
        b = old[4]
        S = g.vec.eng.S
        ref = b(S)
        got = obj[si][4](S)
        d = ref != got
        print("  share", old[1], "다른 칸", int(d.sum()), "열", d.any(0).nonzero().flatten().tolist(), flush=True)


def check(argv=None) -> int:
    """대조: 같은 처음 상태에서 torch 판 · 커널 판을 eager 로 `steps` 스텝 -> 갠틀릿 상태 텐서 전부 바이트 비교."""
    import argparse
    import time
    from gpu import val_kernel as VK
    ap = argparse.ArgumentParser()
    ap.add_argument("me", nargs="+")
    ap.add_argument("--opp", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=87200)
    a = ap.parse_args(argv)
    opps = [tuple(o.split("=", 1)) for o in a.opp]
    g = VK.Gauntlet(a.me, opps, a.games)
    outs = []
    for mode in ("torch", "cuda"):
        uninstall(g.vec)
        if mode == "torch":
            vec, lg = g.vec, g.lg
            sp = type(vec)._step_post.__get__(vec)

            def ref_post(out, vec=vec, lg=lg, sp=sp):     # torch 판 끝 거리 (옛 `val_kernel._step` 줄)
                sp(out)
                S = vec.eng.S
                r = torch.sqrt((S[:, 0, 0] - S[:, 1, 0]) ** 2 + (S[:, 0, 1] - S[:, 1, 1]) ** 2)
                lg.rlast.copy_(torch.where(lg.fin, lg.rlast, r.to(lg.rlast.dtype)))
            vec._step_post = ref_post
        else:
            vec.__dict__.pop("_step_post", None)
        if mode == "cuda":
            print("  커널:", ", ".join(install(g.vec, g.lg)), flush=True)
        with torch.no_grad():
            for k, t in g.state.items():
                t.copy_(g.snap[k])
            g._reset(a.seed)
            t0 = time.perf_counter()
            for _ in range(a.steps):
                g._step()
            torch.cuda.synchronize()
        print(f"  {mode}: {a.steps} 스텝 {time.perf_counter() - t0:.1f} 초", flush=True)
        outs.append({k: t.clone() for k, t in g.state.items()})
        if mode == "cuda":
            _unit(g)
    rw = g.vec.rw
    skip = {t.data_ptr() for nm, t in vars(rw).items() if isinstance(t, torch.Tensor) and nm != "_pstate"}
    fb = g.vec.foe_obs
    frows = g.vec._val_foe_rows()
    foe_ptr = {t.untyped_storage().data_ptr() for o in (fb, fb._v1) for t in vars(o).values()
               if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] == g.vec.n}
    foe_ptr |= {t.untyped_storage().data_ptr() for t in (getattr(g.vec, "_v9_fo", None), g.vec.foe_stack)
                if t is not None}
    bad = 0
    for k, t in outs[0].items():
        u = outs[1][k]
        if g.state[k].data_ptr() in skip or ".ep_" in k or k.endswith(".fb"):
            continue                    # 보상 값 · 판 장부 · 뒤 칸 작업 버퍼 -- 커널 판이 안 만든다 (검증이 안 읽는다)
        if g.state[k].data_ptr() == rw._pstate.data_ptr():
            t, u = t[:, 1:7], u[:, 1:7]     # 플러그인 상태 중 교전 점수가 읽는 칸
        if g.state[k].untyped_storage().data_ptr() in foe_ptr:
            if frows is None or t.shape[0] != g.vec.n:
                continue                # 조각 보기 (신경망 입력 `fs[r0:]` 등) 는 전체 텐서를 그 행으로 댄다
            t, u = t[frows[0]:frows[1]], u[frows[0]:frows[1]]   # 상대 좌석 사슬은 그것을 읽는 판만 굴린다 (`_foe_rows`)
        by = lambda x: x.reshape(-1).view(torch.uint8) if x.dtype != torch.bool else x  # noqa: E731
        if t.shape != u.shape or not torch.equal(by(t), by(u)):
            bad += 1
            if t.is_floating_point():
                d = (t.double() - u.double()).abs()
                print(f"  다름 {k} {tuple(t.shape)} 칸 {int((t != u).sum())} 최대 {float(d.max()):.3e}  "
                      f"torch {t.reshape(-1)[:3].tolist()} 커널 {u.reshape(-1)[:3].tolist()}")
            else:
                print(f"  다름 {k} {tuple(t.shape)} 칸 {int((t != u).sum())}")
    print(f"  상태 텐서 {len(outs[0])} 개 중 다른 것 {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    raise SystemExit(check(sys.argv[1:]))


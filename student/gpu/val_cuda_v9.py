"""`val_cuda` 의 판 9 94 칸 조립 커널 원본 (`obs_v9.BatchState.compose` 와 같은 식 · 같은 순서).

상수와 칸 순서 (`obs_v9.NAMES` · `COPY`) 는 원본 모듈에서 읽어 생성한다.  축소 (평균 · 노름) 순서는
`REDL` · `REDO` · `NRM3` · `CROSS` 매크로 -- torch 낱 연산 판과 실측으로 맞춘 순서 (inductor 로 묶은 판은 낱 연산과
4,760 칸 달랐다 -- 기준은 낱 연산).
"""
from __future__ import annotations

import numpy as np


def source(_f, _inv) -> str:
    import my_observation_v9 as M9
    from gpu import obs_v9 as GO9
    I8 = GO9._I8
    d = dict(
        C_FT=_inv(M9.FT_M), C_LOS=_inv(M9.LOS_RATE_REF), C_MUZ=_inv(M9.V2.MUZZLE_MS), C_WEZ=_f(M9.WEZ_CONE_DEG),
        C_CONE=_inv(M9.CONE_REF_DEG), C_ALTC=_f(M9.ALT_CENTER_FT), C_ALTB=_inv(M9.ALT_BAND_FT),
        C_CLIMB=_inv(M9.CLIMB_REF_MS), C_P=_inv(M9.P_REF), C_Q=_inv(M9.Q_REF), C_TURN=_inv(M9.TURN_REF),
        C_NY=_inv(M9.NY_REF), C_NZ=_inv(M9.NZ_REF), C_PS=_inv(M9.PS_REF_MS), C_KT=_inv(M9.KT_MS),
        C_KTM=_f(M9.KT_MS), C_TMAX=_inv(M9.TURN_MAX_REF_DPS), C_G=_f(M9.V3.G_MS2), C_TREF=_inv(M9.T_REF_S),
        C_HDG=_f(M9.V2.CMD_HDG_REF_DEG), C_THR=_inv(M9.OPP_THRUST_REF),
        C_AK0=_f(M9.V2.HIST_HDG_REF_DEG / M9.ACT_HDG_REF_DEG), C_AK1=_f(M9.V2.HIST_SPD_REF_KT / M9.ACT_SPD_REF_KT),
        C_INVL=_inv(M9.V2.HIST_LEN), C_INVO=_inv(M9.V3.OPP_HIST_LEN),
        I_CMD=I8["cmd_heading_err"], I_HIST=GO9._HIST0, HL=M9.V2.HIST_LEN, OL=M9.V3.OPP_HIST_LEN,
    )
    head = "".join(f"#define {k} ({v})\n" for k, v in d.items())
    lines = []
    for j, nm in enumerate(GO9.NAMES):
        e = f"x[{I8[GO9.COPY[nm]]}]" if nm in GO9.COPY else f"V_{nm}"
        lines.append(f"    if ({j} % NR == ROLE) o[{j}] = fin_({e});\n")
    if len(GO9.NAMES) != 94:
        raise ValueError("판 9 칸 수가 94 가 아니다")
    if M9.V3.OPP_HIST_LEN != 10:
        raise ValueError("상대 명령 평균 순서 (`MEAN10`) 는 10 칸만 맞췄다")
    return head + BODY.replace("@@EMIT@@", "".join(lines))


BODY = r"""
#ifndef NR
#define NR 1                                          // 조립 역할 워프 수 (`val_cuda.V9_ROLES` 가 준다)
#endif
#ifndef NRM3
#define NRM3(a, b, c) sum3((a) * (a), (b) * (b), (c) * (c))
#endif
#ifndef CROSS
#define CROSS(a, b, c, d) fmaf(a, b, -((c) * (d)))      // ATen linalg.cross (fma 켠 nvcc)
#endif
#ifndef REDL
#define REDL(v) acc4_sum(v, HL)                       // ATen mean (dim 1): 누산기 4 개 돌림, 차례로 합침 (실측)
#endif
__device__ __forceinline__ float seq_sum(const float* v, int n) { float a = v[0]; for (int k = 1; k < n; ++k) a += v[k]; return a; }
__device__ __forceinline__ float acc4_sum(const float* v, int n) {
    float a[4]; int m = n < 4 ? n : 4;
    for (int k = 0; k < m; ++k) a[k] = v[k];
    for (int k = 4; k < n; ++k) a[k & 3] = a[k & 3] + v[k];
    float s = a[0]; for (int k = 1; k < m; ++k) s = s + a[k];
    return s;
}
// 2 의 거듭제곱으로 채운 나무 합 (triton tl.sum 꼴): 반씩 접는다
__device__ __forceinline__ float tree_sum(const float* v, int n) {
    float b[16];
    int m = 1; while (m < n) m <<= 1;
    for (int k = 0; k < m; ++k) b[k] = k < n ? v[k] : 0.0f;
    for (int h = m >> 1; h >= 1; h >>= 1) for (int k = 0; k < h; ++k) b[k] = b[k] + b[k + h];
    return b[0];
}
__device__ __forceinline__ float fin_(float v) {                     // nan_to_num(0, 1, -1) 뒤 clamp(-1.5, 1.5)
    if (v != v) v = 0.0f; else if (isinf(v)) v = v > 0.0f ? 1.0f : -1.0f;
    return fminf(fmaxf(v, -1.5f), 1.5f);
}
__device__ float lead_(float a0, float a1, float a2, float n0, float n1, float n2) {
    float na = sqrtf(NRM3(a0, a1, a2)), nn = sqrtf(NRM3(n0, n1, n2));
    float c = cl(sum3(a0 * n0, a1 * n1, a2 * n2) / cmin(na * nn, 1e-12f), -1.0f, 1.0f);
    if ((na < 1e-6f) || (nn < 1e-6f)) c = 1.0f;
    return acosf(c) * DEG;
}
__device__ float turn_rate_(float v_kt, float h_ft) {
    float n = cmin(n_max3(v_kt, h_ft) - NRES, 1.05f);
    return DEG * (C_G * sqrtf(n * n - 1.0f) / (cmin(v_kt, 1.0f) * C_KTM));
}

// 평균 10 칸 -- ATen `mean(dim 1)` (n, 10) 의 축소 순서 (실측: 세 칸 큰 값 상쇄 시험으로 칸마다 합 순서를 캐냄)
// 뒤 x 0.1f (MeanOps factor = 출력 수 / 원소 수)
#define MEAN10(v) (((((v[0] + v[8]) + v[4]) + (v[2] + v[6])) + (((v[1] + v[9]) + v[5]) + (v[3] + v[7]))) * (1.0f / 10.0f))

// 판 9 상대 명령 이력 밀기 (`obs_v9.BatchState.post`, 커널 `v9_post` 와 같은 식) 를 레지스터로 -- c = 민 뒤 OL x 2 칸.
// o = 상대 좌석 (S 의 좌석 1).  steps == 0 이면 0.
__device__ __forceinline__ void post_regs_(const float* o, float s_phi, float s_p, float s_s, long long s_steps,
                                           long long steps, const float* old, float* c) {
    float phi = o[3] * DEG;
    float p = wrap180(phi - s_phi) * INV_DT;
    float spd = sqrtf(o[6] * o[6] + o[7] * o[7] + o[8] * o[8]);
    float mb = mb_deg(spd * INV_KT, o[2] * INV_FT);
    float b = (phi + T1 * p + T2 * (p - s_p) * INV_DT) / mb;
    float e0 = b, e1 = s_s;
    if (!(s_steps >= 1)) { e0 = 0.0f; e1 = 0.0f; }
    if (steps == 0) {
        for (int k = 0; k < 2 * OL; ++k) c[k] = 0.0f;
        return;
    }
    for (int k = OL - 1; k >= 1; --k) { c[2 * k] = old[2 * k - 2]; c[2 * k + 1] = old[2 * k - 1]; }
    c[0] = e0; c[1] = e1;
}

// S (n,2,9) 는 그 좌석 시점 (상대 좌석은 미리 뒤집어 준다).  엔진 값 (각속도 · 하중배수 · 체력 · 조준) 은 eside 로 따로.
// x = 판 8 389 칸 (행 폭 ldx).  cmd (n, OL, 2) = 상대 명령 이력 -- 여기서 밀고 (post, 역할 0 이 쓴다) 그 값으로 조립.
// 역할 ROLE (워프 하나) 은 칸 j % NR == ROLE 만 낸다 (나머지 계산은 컴파일러가 지운다).
template <int ROLE>
__device__ __forceinline__ void v9_body(int i, int eside, const float* S, const float* x_, int ldx, const float* pqr_,
                                        const float* npl_, const float* hp_, const float* tr_, const float* t_,
                                        double t_max_, const float* c, float* out) {
    const int side = 0;
    const float* x = x_ + (long long)i * ldx;
    int A = side, B = 1 - side;
    const float* sa[2] = {S + (long long)i * 18 + A * 9, S + (long long)i * 18 + B * 9};
    const float* s0 = sa[0];
    const float* s1 = sa[1];
    float pq[2][3], nv[2][3], hp[2], tr[2];
    for (int k = 0; k < 2; ++k) {
        int e = k == 0 ? eside : 1 - eside;
        for (int c = 0; c < 3; ++c) pq[k][c] = pqr_[(long long)i * 6 + e * 3 + c];
        nv[k][0] = npl_[(long long)i * 6 + e * 3]; nv[k][1] = npl_[(long long)i * 6 + e * 3 + 1];
        nv[k][2] = -npl_[(long long)i * 6 + e * 3 + 2];
        hp[k] = hp_[2 * i + e]; tr[k] = tr_[2 * i + e];
    }
    float t_rem = (float)t_max_ - t_[i];
    float phi[2], th[2], psi[2], vn[2], ve[2], vd[2], h_ft[2];
    for (int k = 0; k < 2; ++k) {
        phi[k] = sa[k][3]; th[k] = sa[k][4]; psi[k] = sa[k][5];
        vn[k] = sa[k][7]; ve[k] = sa[k][6]; vd[k] = -sa[k][8];
        h_ft[k] = sa[k][2] * C_FT;
    }
    float dp0 = s1[1] - s0[1], dp1 = s1[0] - s0[0], dp2 = -(s1[2] - s0[2]);
    float dv0 = vn[1] - vn[0], dv1 = ve[1] - ve[0], dv2 = vd[1] - vd[0];
    float r = sqrtf(sum3(dp0 * dp0, dp1 * dp1, dp2 * dp2));
    bool good = r > 1e-6f;
    if (!good) r = 1e-6f;
    float u0 = good ? dp0 / r : 1.0f, u1 = good ? dp1 / r : 0.0f;
    float rr = cmin(r * r, 1e-6f);
    float om0 = CROSS(dp1, dv2, dp2, dv1) / rr, om1 = CROSS(dp2, dv0, dp0, dv2) / rr, om2 = CROSS(dp0, dv1, dp1, dv0) / rr;
    float ch = cmin(sqrtf(u0 * u0 + u1 * u1), 1e-3f);
    float V_los_rate_az = tanhf(om2 * C_LOS);
    float V_los_rate_el = tanhf(-(om0 * u1 - om1 * u0) / ch * C_LOS);
    float dpsi = psi[1] - psi[0];
    float V_opp_hdg_cos = cosf(dpsi), V_opp_hdg_sin = sinf(dpsi);
    float cps[2], sps[2], sth[2], cth[2], sph[2], cph[2];
    for (int k = 0; k < 2; ++k) {
        cps[k] = cosf(psi[k]); sps[k] = sinf(psi[k]); sth[k] = sinf(th[k]); cth[k] = cosf(th[k]);
        sph[k] = sinf(phi[k]); cph[k] = cosf(phi[k]);
    }
    float V_me_from_opp_x = -(cps[1] * u0 + sps[1] * u1);
    float V_me_from_opp_y = -(-sps[1] * u0 + cps[1] * u1);
    float tf = r * C_MUZ;
    float a0 = dp0 + dv0 * tf, a1 = dp1 + dv1 * tf, a2 = dp2 + dv2 * tf;
    float V_cone_own = cl((C_WEZ - lead_(a0, a1, a2, cps[0], sps[0], -sth[0])) * C_CONE, -1.0f, 1.0f);
    float V_cone_opp = cl((C_WEZ - lead_(-a0, -a1, -a2, cps[1], sps[1], -sth[1])) * C_CONE, -1.0f, 1.0f);
    float K_alt[2], K_climb[2], K_p[2], K_q[2], K_turn[2], K_ny[2], K_nz[2], K_ps[2], K_tmax[2];
    for (int k = 0; k < 2; ++k) {
        float spd = cmin(sqrtf(vn[k] * vn[k] + ve[k] * ve[k] + vd[k] * vd[k]), 1.0f);
        float sg = cth[k] >= 0.0f ? 1.0f : -1.0f;
        float psidot = (pq[k][1] * sph[k] + pq[k][2] * cph[k]) / cmin(fabsf(cth[k]), 0.05f) * sg;
        float ub = cth[k] * cps[k] * vn[k] + cth[k] * sps[k] * ve[k] - sth[k] * vd[k];
        float vb = (sph[k] * sth[k] * cps[k] - cph[k] * sps[k]) * vn[k] + (sph[k] * sth[k] * sps[k] + cph[k] * cps[k]) * ve[k]
                   + sph[k] * cth[k] * vd[k];
        float wb = (cph[k] * sth[k] * cps[k] + sph[k] * sps[k]) * vn[k] + (cph[k] * sth[k] * sps[k] - sph[k] * cps[k]) * ve[k]
                   + cph[k] * cth[k] * vd[k];
        float fv = (nv[k][0] * ub + nv[k][1] * vb - nv[k][2] * wb) / spd;
        K_alt[k] = (h_ft[k] - C_ALTC) * C_ALTB;
        K_climb[k] = sa[k][8] * C_CLIMB;
        K_p[k] = tanhf(pq[k][0] * C_P); K_q[k] = pq[k][1] * C_Q;
        K_turn[k] = tanhf(psidot * C_TURN);
        K_ny[k] = nv[k][1] * C_NY; K_nz[k] = nv[k][2] * C_NZ;
        K_ps[k] = tanhf(spd * fv * C_PS);
        K_tmax[k] = turn_rate_(spd * C_KT, h_ft[k]) * C_TMAX;
    }
#define KIN(nm, a) float V_own_##nm = a[0], V_opp_##nm = a[1];
    KIN(alt, K_alt) KIN(climb, K_climb) KIN(roll_sin, sph) KIN(roll_cos, cph) KIN(pitch, sth) KIN(p, K_p) KIN(q, K_q)
    KIN(turn_rate, K_turn) KIN(ny, K_ny) KIN(nz, K_nz) KIN(ps, K_ps) KIN(turn_max, K_tmax)
    float V_hp_own = hp[0], V_hp_opp = hp[1], V_track_own = tanhf(tr[0]), V_track_opp = tanhf(tr[1]);
    float V_t_remaining = t_rem * C_TREF;
    float e_hdg = x[I_CMD] * C_HDG;
    float mb = mb_deg(sqrtf(vn[0] * vn[0] + ve[0] * ve[0] + vd[0] * vd[0]) * C_KT, h_ft[0]);
    float V_cmd_bank = cl(KPSI * e_hdg / mb, -1.0f, 1.0f);
    float ah[HL], as[HL];
    for (int h = 0; h < HL; ++h) {
        ah[h] = cl(x[I_HIST + 2 * h] * C_AK0, -1.0f, 1.0f);
        as[h] = cl(x[I_HIST + 2 * h + 1] * C_AK1, -1.0f, 1.0f);
    }
    float V_act1_hdg = ah[0], V_act1_spd = as[0], V_act2_hdg = ah[1], V_act2_spd = as[1];
    float V_act_mean_hdg = REDL(ah) * C_INVL, V_act_mean_spd = REDL(as) * C_INVL;
    float ob[OL], ot[OL];
    for (int h = 0; h < OL; ++h) { ob[h] = cl(c[2 * h], -1.0f, 1.0f); ot[h] = tanhf(c[2 * h + 1] * C_THR); }
    float V_opp_cmd_bank = ob[0], V_opp_cmd_thrust = ot[0];
    float V_opp_cmd_bank_mean = MEAN10(ob), V_opp_cmd_thrust_mean = MEAN10(ot);
    float* o = out + (long long)i * 94;
@@EMIT@@
}

// 블록 = 판 32 개 x 역할 워프 NR 개
extern "C" __global__ void v9_compose(int n, int eside, const float* S, const float* x_, int ldx, const float* pqr_,
                                      const float* npl_, const float* hp_, const float* tr_, const float* t_,
                                      double t_max_, float* cmd, const float* sphi, const float* sp, const float* ss,
                                      const long long* ssteps, const long long* steps, float* out) {
    int i = blockIdx.x * 32 + (threadIdx.x & 31);
    // post: 역할마다 옛 이력을 레지스터로 민다 -> 모두 읽은 뒤 (__syncthreads) 역할 0 이 쓴다
    float* cg = cmd + (long long)(i < n ? i : 0) * OL * 2;
    float c[2 * OL];
    if (i < n) post_regs_(S + (long long)i * 18 + 9, sphi[i], sp[i], ss[i], ssteps[i], steps[i], cg, c);
    __syncthreads();
    if (i >= n) return;
    if (threadIdx.x < 32)
        for (int k = 0; k < 2 * OL; ++k) cg[k] = c[k];
    switch (threadIdx.x >> 5) {
#define V9_ROLE(r) case r: v9_body<r>(i, eside, S, x_, ldx, pqr_, npl_, hp_, tr_, t_, t_max_, c, out); break;
    V9_ROLE(0)
#if NR > 1
    V9_ROLE(1)
#endif
#if NR > 2
    V9_ROLE(2)
#endif
#if NR > 3
    V9_ROLE(3)
#endif
    }
}
"""

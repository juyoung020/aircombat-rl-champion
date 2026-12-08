"""관측 v2 (343 채널) 를 **CUDA 커널 하나**로 -- `gpu/obs_v2.BatchState` 와 같은 식.

torch 판은 한 번 부를 때 커널 2,000 개 남짓이고 (안의 v1 49 채널 fp64 포함) 환경
65,472 에서 7.4 ms 다.  v2 배선은 한 스텝에 셋을 부른다 (나, 상대, 잘린 판 부트스트랩
거울) -- 롤아웃 한 벌 2 초 남짓.  여기서는 판 하나 = 스레드 하나로 `reset(mask)` +
`__call__` 을 한 번에 돌고, 부트스트랩 관측은 **같은 스레드가 같은 상태로** 먼저 계산한다
(상태를 쓰지 않는다 -- 거울 인스턴스와 `_mirror` 복사가 필요 없다).

    bs = obs_v2.BatchState(B, device="cuda")
    fo = fused_obs.FusedObs(bs)
    out = fo(S)                               # bs(S) 와 같다  (B, 343) -- bs._out
    out, term = fo(S, done=done, S_term=S_final)
          # = (_mirror 후 term_obs(S_final), 그 뒤 bs.reset(done); bs(S)) 를 한 커널로
    fo.note_action(a)                          # bs.note_action(a) 와 같다

**상태는 옮기지 않는다** -- `BatchState` 의 텐서(v2 지속 상태 + 안의 v1 지속 상태)를
제자리에서 읽고 쓴다.  정밀도도 torch 판 그대로: 안의 v1 은 늘 float64, v2 부분은
`BatchState.dtype` (학습 float32, 검증 float64).

**관측 v3** (389 칸, `gpu/obs_v3.BatchState`) 도 같은 커널 원본이다 -- `#if V3` 로 v3 누적
상태 10 개 · 누적 · 뒤 46 칸이 켜진다 (`make_source(..., v3=True)`, `FusedObs` 가 `bs.version`
을 보고 고른다).  `V3 = 0` 이면 전처리 뒤 v2 커널 그대로다.  대조는 `gpu/obs_v3_verify.py`.

채널 배치(`LAYOUT`/`LAYOUT2`/`V1_IDX`)·눈금·상수는 `my_observation_v2` 에서 **읽어
생성한다** (v3 부분은 `my_observation_v3` · `envelope` 에서).  torch 판과의 차이는 연산
순서에서 오는 반올림뿐이다 (torch 는 `einsum` 이 bmm 이라 학습 중 TF32 가 켜져 있으면
벡터 블록이 10 비트 가수로 돈다 -- 여기는 fp32 그대로).
"""
from __future__ import annotations

import math
import re
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if os.path.dirname(_HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(_HERE))

import my_observation_v2 as M                                     # noqa: E402
from gpu import obs as G1                                         # noqa: E402

KT = 0.514444
DEG = 180.0 / math.pi


def _lit(x, dbl: bool) -> str:
    import numpy as np
    x = float(x)
    if dbl:
        s = repr(x)
        return s if ("e" in s or "." in s or "inf" in s) else s + ".0"
    return f"{float(np.float32(x)):.9e}f"


def _consts(dbl: bool) -> str:
    """v2 부분 상수 (F 정밀도) 와 v1 부분 상수 (double)."""
    span = M.V_HI_MS - M.V_LO_MS
    c2 = dict(
        V_LO=M.V_LO_MS, VSPAN=span, R_REF=M.R_REF_M, CLOSURE_REF=M.CLOSURE_REF_MS,
        ALPHA_REF=M.ALPHA_REF_DEG, BETA_REF=M.BETA_REF_DEG, ENERGY_REF=M.ENERGY_REF_M,
        TRACK_LOCK=M.TRACK_LOCK_S, CONE=M.WEZ_CONE_DEG, RMIN=M.WEZ_R_MIN_M, RMAX=M.WEZ_R_MAX_M,
        MUZZLE=M.MUZZLE_MS, DMG_STEP=M.FLAT_DAMAGE * 0.05, TIME_TAU=M.TIME_TAU_S,
        CMD_HDG_REF=M.CMD_HDG_REF_DEG, CMD_SPD_REF=M.CMD_SPD_REF_KT, LIFT_EPS=M.LIFT_EPS,
        G=M.G_MS2, TWO_G=2.0 * M.G_MS2, KT2=KT, DEG2=DEG, JUMP=5.0 * M.V_REF_MS * 0.05,
        VMIN_KT=M.V_MIN_KT, VMAX_KT=M.V_MAX_KT,
        AIM_W=M.AIM_WIDTH_DEG, PURSUIT_ATA=M.PURSUIT_ATA_DEG, PURSUIT_R=M.PURSUIT_RANGE_M,
        ALT_FLOOR=M.ALT_FLOOR_M, ALT_MARGIN=M.ALT_MARGIN_REF_M, WSPAN=M.WEZ_R_MAX_M - M.WEZ_R_MIN_M,
        GREF_X=M.G_REF_X, GREF_Y=M.G_REF_Y, GREF_Z=M.G_REF_Z, TURN_R_REF=M.TURN_R_REF_M,
        PS_REF=M.PS_REF_MS, TTC_REF=M.TTC_REF_S, TCPA_REF=M.TCPA_REF_S, ALT_ERR_REF=M.ALT_ERR_REF_M,
        HIST_HDG=M.HIST_HDG_REF_DEG, HIST_SPD=M.HIST_SPD_REF_KT,
        MEM_A0=1.0 - math.exp(-0.05 / M.MEM_TAUS_S[0]), MEM_A1=1.0 - math.exp(-0.05 / M.MEM_TAUS_S[1]),
    )
    out = "".join(f"#define C2_{k} ((F){_lit(v, dbl)})\n" for k, v in c2.items())
    for i, (_s, r) in enumerate(M.MEM_SIGNALS):
        out += f"#define C2_MEMREF{i} ((F){_lit(r, dbl)})\n"
    for i, (h) in enumerate(M.PRED_HORIZONS_S):
        out += f"#define C2_TAU{i} ((F){_lit(h, dbl)})\n"
    # v1 (double) -- gpu/obs.py 의 상수
    c1 = dict(WEZ_CONE=G1.WEZ_CONE_DEG, RMIN=G1.WEZ_R_MIN_M, RMAX=G1.WEZ_R_MAX_M,
              MUZZLE=G1.MUZZLE_MS, TRACK_LOCK=G1.TRACK_LOCK_S, DMG_STEP=G1.FLAT_DAMAGE * 0.05,
              R_REF=G1.R_REF_M, V_LO=G1.V_LO_MS, V_HI=G1.V_HI_MS, JUMP=5.0 * G1.V_REF_MS * 0.05,
              CLOSURE_REF=G1.CLOSURE_REF_MS, OMEGA_REF=G1.OMEGA_REF_DEG_S, AIM_POWER=G1.AIM_POWER,
              TIME_TAU=G1.TIME_TAU_S, CMD_HDG_REF=G1.CMD_HDG_REF_DEG, CMD_SPD_REF=G1.CMD_SPD_REF_KT,
              LOS_RATE_REF=G1.LOS_RATE_REF, ENERGY_REF=G1.ENERGY_REF_M, ACCEL_REF=G1.ACCEL_REF_MS2,
              G=G1.G_MS2, TWO_G=2.0 * G1.G_MS2, CORNER_KT=G1.CORNER_KT, TURN_MAX=G1.TURN_MAX_DPS,
              CORNER_REF=G1.CORNER_REF_KT, ALPHA_REF=G1.ALPHA_REF_DEG, N_REF=G1.N_REF,
              BETA_REF=G1.BETA_REF_DEG, CLIMB_REF=G1.CLIMB_REF_MS, LIFT_EPS=G1.LIFT_EPS,
              CIRCLE_MAX=G1.CIRCLE_MAX_M, CIRCLE_MIN=G1.CIRCLE_MIN_DPS, KT=G1.KT,
              DEG=G1.DEG, RAD=G1.RAD, VMIN_KT=G1.V_MIN_KT, VMAX_KT=G1.V_MAX_KT)
    out += "".join(f"#define C1_{k} ({repr(float(v))})\n" for k, v in c1.items())
    out += "__device__ const double C1_TXS[7] = {" + ", ".join(repr(float(x)) for x in G1.TURN_CURVE_KT) + "};\n"
    out += "__device__ const double C1_TYS[7] = {" + ", ".join(repr(float(x)) for x in G1.TURN_CURVE_DPS) + "};\n"
    out += f"#define DT_OBS ({_lit(0.05, dbl)})\n#define DT1 (0.05)\n"
    return out


def _vec_code() -> str:
    """벡터 블록 (LAYOUT) 과 자세 블록 (LAYOUT2) 을 곧은 코드로.

    torch: comp[v, f, i] = sum_j frames[f][i][j] * vecs[v][j], `index_select(_idx)`,
    눈금 나누기, squash 면 tanh.
    """
    kinds = [M.KIND_SCALE[M.VECTORS[v][1]] for v, _f, _c in M.LAYOUT]
    lines = []
    for (v, f, c), (sc, sq) in zip(M.LAYOUT, kinds):
        e = f"(FR[{f}][{c}][0] * VV[{v}][0] + FR[{f}][{c}][1] * VV[{v}][1] + FR[{f}][{c}][2] * VV[{v}][2])"
        e = f"({e} / (F){_lit(sc, False) if False else repr(float(sc))})"
        if sq:
            e = f"tanh({e})"
        lines.append(f"    EMIT({e});\n")
    lines.append("    // --- 기록 (행동 이력) ---\n")
    lines.append("    for (int h = 0; h < HLEN; ++h) { EMIT(st_hist[2 * h] / C2_HIST_HDG); EMIT(st_hist[2 * h + 1] / C2_HIST_SPD); }\n")
    lines.append("    // --- v1 에서 고른 칸 ---\n")
    for j in M.V1_IDX:
        lines.append(f"    EMIT((F)v1o[{j}]);\n")
    lines.append("@@TACT_PHYS@@")
    for v, f, c in M.LAYOUT2:
        lines.append(f"    EMIT(FR[{f}][{c}][0] * AT[{v}][0] + FR[{f}][{c}][1] * AT[{v}][1] + FR[{f}][{c}][2] * AT[{v}][2]);\n")
    return "".join(lines)


_SRC = r"""
// ============================================================================ 공통
template <typename T> __device__ __forceinline__ T fin(T x) { return isfinite(x) ? x : (T)0; }
template <typename T> __device__ __forceinline__ T clip(T x, T lo = (T)-1, T hi = (T)1) {
    return isfinite(x) ? (x < lo ? lo : (x > hi ? hi : x)) : (T)0;
}
template <typename T> __device__ __forceinline__ T cla(T x, T lo, T hi) {   // torch.clamp (NaN 통과)
    return (x != x) ? x : (x < lo ? lo : (x > hi ? hi : x));
}
template <typename T> __device__ __forceinline__ T cmn(T x, T lo) { return (x != x) ? x : (x < lo ? lo : x); }
template <typename T> __device__ __forceinline__ T cmx(T x, T hi) { return (x != x) ? x : (x > hi ? hi : x); }
template <typename T> __device__ __forceinline__ T rem(T a, T b) {
    T m = fmod(a, b);
    if ((m != 0) && ((b < 0) != (m < 0))) m += b;
    return m;
}
template <typename T> __device__ __forceinline__ T wrap180(T x) { return rem(x + (T)180, (T)360) - (T)180; }
template <typename T> __device__ __forceinline__ T nrm3(T a, T b, T c) { return sqrt(a * a + b * b + c * c); }
template <typename T> __device__ __forceinline__ T dot3(const T* a, const T* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// ============================================================================ v1 (double)
typedef double D;
struct V1 {
    D dmg0, dmg1, trk0, trk1, opp_turn, own_turn, opp_accel, atar0, atar1, pata0, pata1, pspd;
    D yo[4], yp[4];
    long long yaw_n, steps;
    bool first, has_pos, has_cmd, new_ep;
    D ppos[3], now0, now1, cmd0, cmd1;
};

__device__ __forceinline__ void v1_reset(V1& s) {
    s.dmg0 = s.dmg1 = s.trk0 = s.trk1 = 0; s.opp_turn = s.own_turn = s.opp_accel = 0;
    s.atar0 = s.atar1 = s.pata0 = s.pata1 = s.pspd = 0;
    for (int k = 0; k < 4; ++k) { s.yo[k] = 0; s.yp[k] = 0; }
    s.yaw_n = 0; s.steps = 0; s.first = true;
    s.ppos[0] = s.ppos[1] = s.ppos[2] = 0; s.has_pos = false;
    s.now0 = s.now1 = 0; s.cmd0 = s.cmd1 = 0; s.has_cmd = false;
}

// body_from_world^T (gpu/obs.py _w2b) -- 곱셈 순서까지 같게
__device__ __forceinline__ void w2b(D roll, D pitch, D yaw, const D* v, D* b) {
    D r = roll * C1_RAD, p = pitch * C1_RAD, y = yaw * C1_RAD;
    D cr = cos(r), sr = sin(r), cp = cos(p), sp = sin(p), cy = cos(y), sy = sin(y);
    b[0] = cy * cp * v[0] + sy * cp * v[1] - sp * v[2];
    b[1] = (cy * sp * sr - sy * cr) * v[0] + (sy * sp * sr + cy * cr) * v[1] + cp * sr * v[2];
    b[2] = (cy * sp * cr + sy * sr) * v[0] + (sy * sp * cr - cy * sr) * v[1] + cp * cr * v[2];
}
__device__ __forceinline__ D angle_to(const D* a, const D* n) {
    D ra = nrm3(a[0], a[1], a[2]), rn = nrm3(n[0], n[1], n[2]);
    D c = dot3(a, n) / (ra * rn);
    D ang = acos(clip(c));
    return (ra < 1e-6 || rn < 1e-6) ? 0.0 : ang;
}
__device__ __forceinline__ D interp_turn(D x) {
    // np.interp -- 끝 밖은 끝값
    int i = 0;
    while (i < 7 && C1_TXS[i] <= x) ++i;         // searchsorted(right=True)
    i -= 1;
    if (i < 0) i = 0;
    if (i > 5) i = 5;
    D x0 = C1_TXS[i], x1 = C1_TXS[i + 1], y0 = C1_TYS[i], y1 = C1_TYS[i + 1];
    D out = y0 + (x - x0) * (y1 - y0) / (x1 - x0);
    if (x <= C1_TXS[0]) out = C1_TYS[0];
    if (x >= C1_TXS[6]) out = C1_TYS[6];
    return out;
}
__device__ __forceinline__ D turn_rate(D* buf, D yaw, long long yaw_n) {
    D last = buf[3];
    D nw = last + wrap180(yaw - last);
    buf[0] = buf[1]; buf[1] = buf[2]; buf[2] = buf[3]; buf[3] = nw;
    D r4 = (((11.0 * buf[3] - 18.0 * buf[2]) + 9.0 * buf[1]) - 2.0 * buf[0]) / (6.0 * DT1);
    D r3 = ((3.0 * buf[3] - 4.0 * buf[2]) + buf[1]) / (2.0 * DT1);
    D r2 = (buf[3] - buf[2]) / DT1;
    long long n = yaw_n + 1; if (n > 4) n = 4;
    D rate = n >= 4 ? r4 : (n == 3 ? r3 : r2);
    return cla(rate, -C1_OMEGA_REF, C1_OMEGA_REF);
}
__device__ __forceinline__ D compress(D x) { return copysign(pow(fabs(x), C1_AIM_POWER), x); }

// 선회 원 (gpu/obs.py turn_circle)
__device__ __forceinline__ void turn_circle(const D* pos, const D* vel, D rate, D* c, D& radius, D& w, bool& ok) {
    D speed = sqrt(vel[0] * vel[0] + vel[1] * vel[1]);
    ok = speed >= 1e-6;
    w = cmx(fabs(rate) / C1_CIRCLE_MIN, 1.0);
    radius = cmx(speed / (cmn(fabs(rate), 1e-3) * C1_RAD), C1_CIRCLE_MAX);
    D sgn = 1.0 - 2.0 * (rate < 0.0 ? 1.0 : 0.0);
    D safe = cmn(speed, 1e-6);
    D side0 = -vel[1] / safe, side1 = vel[0] / safe, side2 = 0.0 / safe;
    D k = sgn * radius;
    c[0] = pos[0] - side0 * k; c[1] = pos[1] - side1 * k; c[2] = pos[2] - side2 * k;
}

// v1 한 번 (reset(jumped) 는 v2 가 이미 v1 에도 걸었다 -- 그 뒤 v1 자기 점프 판정)
// out49 는 float32 로 반올림 -> nan_to_num -> clamp 한 값 (torch: _out 이 float32)
__device__ __forceinline__ void v1_call(V1& s, const F* S, float* out49) {
    // _plane (double)
    D op[3] = {fin((D)S[1]), fin((D)S[0]), fin(-(D)S[2])};
    D pp[3] = {fin((D)S[10]), fin((D)S[9]), fin(-(D)S[11])};
    D orot[3] = {fin((D)S[3] * C1_DEG), fin((D)S[4] * C1_DEG), fin((D)S[5] * C1_DEG)};
    D prot[3] = {fin((D)S[12] * C1_DEG), fin((D)S[13] * C1_DEG), fin((D)S[14] * C1_DEG)};
    D ov[3] = {fin((D)S[7]), fin((D)S[6]), fin(-(D)S[8])};
    D pv[3] = {fin((D)S[16]), fin((D)S[15]), fin(-(D)S[17])};
    D yaw_own_h = orot[2], yaw_opp_h = prot[2];

    bool jumped = s.has_pos && (nrm3(op[0] - s.ppos[0], op[1] - s.ppos[1], op[2] - s.ppos[2]) > C1_JUMP);
    if (jumped) v1_reset(s);
    s.new_ep = jumped;
    s.ppos[0] = op[0]; s.ppos[1] = op[1]; s.ppos[2] = op[2];
    s.has_pos = true;
    s.now0 = orot[2]; s.now1 = nrm3(ov[0], ov[1], ov[2]) / C1_KT;
    if (!s.has_cmd) { s.cmd0 = s.now0; s.cmd1 = s.now1; }
    s.has_cmd = true;

    // _geometry
    D dp[3] = {pp[0] - op[0], pp[1] - op[1], pp[2] - op[2]};
    D dv[3] = {pv[0] - ov[0], pv[1] - ov[1], pv[2] - ov[2]};
    D r0 = nrm3(dp[0], dp[1], dp[2]);
    bool bad = !(r0 > 1e-6) || !isfinite(r0);
    D r = bad ? 1e-6 : r0;
    D u[3];
    D r0c = cmn(r0, 1e-30);
    for (int k = 0; k < 3; ++k) {
        D ux = k == 0 ? 1.0 : 0.0;
        D uk = bad ? ux : dp[k] / r0c;
        u[k] = isfinite(uk) ? uk : ux;
    }
    D oth = atan(sin(orot[1] * C1_RAD)) * C1_DEG;
    D pth = atan(sin(prot[1] * C1_RAD)) * C1_DEG;
    D los_own[3], los_opp[3], nu[3] = {-u[0], -u[1], -u[2]};
    w2b(orot[0], oth, orot[2], u, los_own);
    w2b(prot[0], pth, prot[2], nu, los_opp);
    for (int k = 0; k < 3; ++k) { los_own[k] = cla(los_own[k], -1.0, 1.0); los_opp[k] = cla(los_opp[k], -1.0, 1.0); }
    D tof = r / C1_MUZZLE;
    D aim[3] = {dp[0] + dv[0] * tof, dp[1] + dv[1] * tof, dp[2] + dv[2] * tof};
    D naim[3] = {-aim[0], -aim[1], -aim[2]};
    bool in_band = (r >= C1_RMIN) && (r <= C1_RMAX);
    D nose_own[3] = {cos(orot[2] * C1_RAD), sin(orot[2] * C1_RAD), -sin(orot[1] * C1_RAD)};
    D nose_opp[3] = {cos(prot[2] * C1_RAD), sin(prot[2] * C1_RAD), -sin(prot[1] * C1_RAD)};
    D lead_own = angle_to(aim, nose_own) * C1_DEG;
    D lead_opp = angle_to(naim, nose_opp) * C1_DEG;
    D closure = dot3(dp, dv) / r;
    D cr[3] = {dp[1] * dv[2] - dp[2] * dv[1], dp[2] * dv[0] - dp[0] * dv[2], dp[0] * dv[1] - dp[1] * dv[0]};
    D v_perp = cr[2] / sqrt(cmn(dp[0] * dp[0] + dp[1] * dp[1], 1e-6));
    D lead_offset = atan2(v_perp, C1_MUZZLE + closure) * C1_DEG;
    D rr = cmn(r * r, 1e-6);
    D omega[3] = {fin(cr[0] / rr), fin(cr[1] / rr), fin(cr[2] / rr)};
    D los_rate[3];
    w2b(orot[0], oth, orot[2], omega, los_rate);
    D e_own = -op[2] + dot3(ov, ov) / C1_TWO_G;
    D e_opp = -pp[2] + dot3(pv, pv) / C1_TWO_G;
    D vb[3];
    w2b(orot[0], orot[1], orot[2], ov, vb);
    D alpha_own = atan2(vb[2], vb[0]) * C1_DEG, beta_own = atan2(vb[1], hypot(vb[0], vb[2])) * C1_DEG;
    w2b(prot[0], prot[1], prot[2], pv, vb);
    D alpha_opp = atan2(vb[2], vb[0]) * C1_DEG, beta_opp = atan2(vb[1], hypot(vb[0], vb[2])) * C1_DEG;
    D c_own = fabs(cos(orot[0] * C1_RAD)), c_opp = fabs(cos(prot[0] * C1_RAD));
    D load_own = c_own > 1e-3 ? cmx(1.0 / cmn(c_own, 1e-30), 9.0) : 9.0;
    D load_opp = c_opp > 1e-3 ? cmx(1.0 / cmn(c_opp, 1e-30), 9.0) : 9.0;
    D speed_own = nrm3(ov[0], ov[1], ov[2]), speed_opp = nrm3(pv[0], pv[1], pv[2]);
    D ata_own_deg = acos(clip(los_own[0])) * C1_DEG;
    D ata_opp_deg = acos(clip(los_opp[0])) * C1_DEG;
    D los_rate_mag = nrm3(omega[0], omega[1], omega[2]);
    D turn_max_own = interp_turn(speed_own / C1_KT), turn_max_opp = interp_turn(speed_opp / C1_KT);
    bool in_wez_own = in_band && (lead_own <= C1_WEZ_CONE);
    bool in_wez_opp = in_band && (lead_opp <= C1_WEZ_CONE);

    // _accumulate
    bool first = s.first, run = !first;
    {
        bool i0 = in_wez_own && run, i1 = in_wez_opp && run;
        D nt0 = i0 ? s.trk0 + DT1 : 0.0, nt1 = i1 ? s.trk1 + DT1 : 0.0;
        bool h0 = i0 && (nt0 >= C1_TRACK_LOCK), h1 = i1 && (nt1 >= C1_TRACK_LOCK);
        D nd0 = cmx(s.dmg0 + (h0 ? C1_DMG_STEP : 0.0), 1.0), nd1 = cmx(s.dmg1 + (h1 ? C1_DMG_STEP : 0.0), 1.0);
        if (run) { s.dmg0 = nd0; s.dmg1 = nd1; s.trk0 = nt0; s.trk1 = nt1; }
    }
    {
        D bo[4] = {s.yp[0], s.yp[1], s.yp[2], s.yp[3]}, bw[4] = {s.yo[0], s.yo[1], s.yo[2], s.yo[3]};
        D ro = turn_rate(bo, yaw_opp_h, s.yaw_n);
        D rw = turn_rate(bw, yaw_own_h, s.yaw_n);
        if (first) {
            s.yp[3] = yaw_opp_h; s.yo[3] = yaw_own_h;          // seed = (buf[:3], yaw)
        } else {
            for (int k = 0; k < 4; ++k) { s.yp[k] = bo[k]; s.yo[k] = bw[k]; }
            s.opp_turn = ro; s.own_turn = rw;
        }
    }
    {
        D ra0 = (ata_own_deg - s.pata0) / DT1, ra1 = (ata_opp_deg - s.pata1) / DT1;
        if (run) { s.atar0 = ra0; s.atar1 = ra1; }
        s.pata0 = ata_own_deg; s.pata1 = ata_opp_deg;
        D acc = (speed_opp - s.pspd) / DT1;
        if (run) s.opp_accel = acc;
        s.pspd = speed_opp;
    }
    s.steps += run ? 1 : 0;
    { long long nn = s.yaw_n + 1; if (nn > 4) nn = 4; s.yaw_n = first ? 1 : nn; }
    s.first = false;

    // _vector (49) -- double 로 계산해 float 칸에 넣는다
    D o[49];
    o[0] = 2.0 / (1.0 + r / C1_R_REF) - 1.0;
    o[1] = los_own[0]; o[2] = los_own[1]; o[3] = los_own[2];
    o[4] = 1.0 - 2.0 * ata_opp_deg / 180.0;
    o[5] = los_opp[1]; o[6] = los_opp[2];
    o[7] = tanh(closure / C1_CLOSURE_REF);
    o[8] = clip(lead_offset / C1_WEZ_CONE);
    o[9] = compress(clip(s.opp_turn / C1_OMEGA_REF));
    o[10] = clip(2.0 * (speed_own - C1_V_LO) / (C1_V_HI - C1_V_LO) - 1.0);
    o[11] = clip(1.0 - s.dmg1, 0.0, 1.0);
    o[12] = clip(1.0 - s.dmg0, 0.0, 1.0);
    D left = cmn(T_MAX1 - (D)s.steps * DT1, 0.0);
    o[13] = clip(1.0 - exp(-left / C1_TIME_TAU), 0.0, 1.0);
    o[14] = in_band ? clip((C1_WEZ_CONE - lead_own) / C1_WEZ_CONE) : -1.0;
    o[15] = in_band ? clip((C1_WEZ_CONE - lead_opp) / C1_WEZ_CONE) : -1.0;
    o[16] = clip(s.trk0 / C1_TRACK_LOCK, 0.0, 1.0);
    o[17] = clip(s.trk1 / C1_TRACK_LOCK, 0.0, 1.0);
    D c18 = clip(wrap180(s.cmd0 - orot[2]) / C1_CMD_HDG_REF);
    D c19 = clip((s.cmd1 - speed_own / C1_KT) / C1_CMD_SPD_REF);
    o[18] = s.has_cmd ? c18 : 0.0;
    o[19] = s.has_cmd ? c19 : 0.0;
    D roll = orot[0] * C1_RAD;
    o[20] = sin(roll); o[21] = cos(roll);
    o[22] = clip(los_rate[1] / C1_LOS_RATE_REF);
    o[23] = clip(los_rate[2] / C1_LOS_RATE_REF);
    o[24] = compress(clip(s.own_turn / C1_OMEGA_REF));
    o[25] = clip(2.0 * (speed_opp - C1_V_LO) / (C1_V_HI - C1_V_LO) - 1.0);
    o[26] = tanh((e_own - e_opp) / C1_ENERGY_REF);
    o[27] = tanh(s.opp_accel / C1_ACCEL_REF);
    o[28] = clip(-s.atar0 / C1_OMEGA_REF);
    o[29] = clip(-s.atar1 / C1_OMEGA_REF);
    D los_dps = los_rate_mag * C1_DEG;
    o[30] = clip((turn_max_own - los_dps) / C1_TURN_MAX);
    o[31] = clip((turn_max_opp - los_dps) / C1_TURN_MAX);
    o[32] = clip((turn_max_own - turn_max_opp) / C1_TURN_MAX);
    o[33] = clip((speed_own / C1_KT - C1_CORNER_KT) / C1_CORNER_REF);
    o[34] = clip((speed_opp / C1_KT - C1_CORNER_KT) / C1_CORNER_REF);
    o[35] = clip(alpha_own / C1_ALPHA_REF);
    o[36] = clip(alpha_opp / C1_ALPHA_REF);
    o[37] = clip((load_own - 1.0) / (C1_N_REF - 1.0), 0.0, 1.0);
    o[38] = clip((load_opp - 1.0) / (C1_N_REF - 1.0), 0.0, 1.0);
    {
        D c_o[3], r_o, w_o; bool ok_o;
        D c_w[3], r_w, w_w; bool ok_w;
        turn_circle(pp, pv, s.opp_turn, c_o, r_o, w_o, ok_o);
        turn_circle(op, ov, s.own_turn, c_w, r_w, w_w, ok_w);
        D d_o = sqrt((op[0] - c_o[0]) * (op[0] - c_o[0]) + (op[1] - c_o[1]) * (op[1] - c_o[1]));
        D v39 = w_o * ((d_o - r_o) / cmn(d_o + r_o, 1e-6)) + (1.0 - w_o);
        o[39] = ok_o ? v39 : 1.0;
        D d_w = sqrt((pp[0] - c_w[0]) * (pp[0] - c_w[0]) + (pp[1] - c_w[1]) * (pp[1] - c_w[1]));
        D v40 = w_w * ((d_w - r_w) / cmn(d_w + r_w, 1e-6)) + (1.0 - w_w);
        o[40] = ok_w ? v40 : 1.0;
        D to_c[3] = {c_o[0] - op[0], c_o[1] - op[1], c_o[2] - op[2]};
        D nr = nrm3(to_c[0], to_c[1], to_c[2]);
        D nc = cmn(nr, 1e-30);
        D tu[3] = {to_c[0] / nc, to_c[1] / nc, to_c[2] / nc}, b[3];
        w2b(orot[0], orot[1], orot[2], tu, b);
        bool live = ok_o && (nr > 1e-6);
        o[41] = live ? w_o * b[1] : 0.0;
        o[42] = live ? w_o * b[0] : 0.0;
    }
    o[43] = clip(beta_own / C1_BETA_REF);
    o[44] = clip(beta_opp / C1_BETA_REF);
    o[45] = tanh(-ov[2] / C1_CLIMB_REF);
    o[46] = tanh(-pv[2] / C1_CLIMB_REF);
    {
        D yb = los_own[1], zb = los_own[2];
        D hb = hypot(yb, zb) + C1_LIFT_EPS;
        o[47] = -zb / hb; o[48] = yb / hb;
    }
    for (int k = 0; k < 49; ++k) {
        float x = (float)o[k];
        x = (x != x) ? 0.f : (isinf(x) ? (x > 0 ? 1.f : -1.f) : x);
        out49[k] = x < -1.f ? -1.f : (x > 1.f ? 1.f : x);
    }
}

// fp32 -> fp16 (가까운 짝수) -> fp32.  torch `x.to(float16).float()` 와 같은 반올림이다.
__device__ __forceinline__ float round16(float x) {
    unsigned short h; float y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h));
    return y;
}

// 칸 하나를 바로 쓴다 -- `write_out` 과 같은 변환 (float 로 내린 뒤 비유한 처리, [-1,1], 선택 fp16).
__device__ __forceinline__ float out_val(float x, int r16) {
    x = (x != x) ? 0.f : (isinf(x) ? (x > 0 ? 1.f : -1.f) : x);
    x = x < -1.f ? -1.f : (x > 1.f ? 1.f : x);
    return r16 ? round16(x) : x;
}
#define EMIT(x) do { if (NEED(k)) dst[k] = out_val((float)(x), r16); ++k; } while (0)   // 안 읽는 칸은 계산째 빠진다 (`need`)

// ============================================================================ v2 (F)
struct V2 {
    F dmg0, dmg1, trk0, trk1, hit0, hit1, alt_cmd;
    long long steps;
    bool first, has_pos, has_cmd, new_ep;
    F ppos[3], now0, now1, cmd0, cmd1;
    F prot[2][3][3], pvel[2][3], rate[2][3], acc[2][3];
    F hist[2 * HLEN];
    F mem[18];
#if V3
    F clock[4], lmem[8], lmem_w[2], los_turn[2], prev_az, opp_hist[2 * OHLEN];
    F prev_phi, prev_p, prev_s, v0[2];
#endif
};

__device__ __forceinline__ void v2_reset(V2& s) {
    s.dmg0 = s.dmg1 = s.trk0 = s.trk1 = s.hit0 = s.hit1 = s.alt_cmd = 0;
    s.steps = 0; s.first = true;
    s.ppos[0] = s.ppos[1] = s.ppos[2] = 0; s.has_pos = false;
    s.now0 = s.now1 = s.cmd0 = s.cmd1 = 0; s.has_cmd = false;
    for (int a = 0; a < 2; ++a) for (int i = 0; i < 3; ++i) {
        s.pvel[a][i] = 0; s.rate[a][i] = 0; s.acc[a][i] = 0;
        for (int j = 0; j < 3; ++j) s.prot[a][i][j] = 0;
    }
    for (int k = 0; k < 2 * HLEN; ++k) s.hist[k] = 0;
    for (int k = 0; k < 18; ++k) s.mem[k] = 0;
#if V3
    for (int k = 0; k < 4; ++k) s.clock[k] = 0;
    for (int k = 0; k < 8; ++k) s.lmem[k] = 0;
    s.lmem_w[0] = s.lmem_w[1] = 0; s.los_turn[0] = s.los_turn[1] = 0; s.prev_az = 0;
    for (int k = 0; k < 2 * OHLEN; ++k) s.opp_hist[k] = 0;
    s.prev_phi = s.prev_p = s.prev_s = 0; s.v0[0] = s.v0[1] = 0;
#endif
}

__device__ __forceinline__ void rot_n2b(F phi, F theta, F psi, F m[3][3]) {
    F cr = cos(phi), sr = sin(phi), cp = cos(theta), sp = sin(theta), cy = cos(psi), sy = sin(psi);
    m[0][0] = cy * cp; m[0][1] = sy * cp; m[0][2] = -sp;
    m[1][0] = cy * sp * sr - sy * cr; m[1][1] = sy * sp * sr + cy * cr; m[1][2] = cp * sr;
    m[2][0] = cy * sp * cr + sy * sr; m[2][1] = sy * sp * cr - cy * sr; m[2][2] = cp * cr;
}
__device__ __forceinline__ void mv(const F m[3][3], const F* v, F* o) {
    for (int i = 0; i < 3; ++i) o[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
}
__device__ __forceinline__ void angle_cs(const F* d, const F* n, F& c, F& s) {
    F rd = nrm3(d[0], d[1], d[2]), rn = nrm3(n[0], n[1], n[2]);
    F cx = d[1] * n[2] - d[2] * n[1], cy = d[2] * n[0] - d[0] * n[2], cz = d[0] * n[1] - d[1] * n[0];
    c = clip(dot3(d, n) / (rd * rn));
    s = clip(nrm3(cx, cy, cz) / (rd * rn));
    bool deg = (rd < (F)1e-6) || (rn < (F)1e-6);
    if (deg) { c = 1; s = 0; }
}
__device__ __forceinline__ void dir_frame(const F* x, F f[3][3]) {
    F n = nrm3(x[0], x[1], x[2]);
    bool ok = n >= (F)1e-8;
    F nc = cmn(n, (F)1e-30);
    F xn[3] = {x[0] / nc, x[1] / nc, x[2] / nc};
    const F refs[3][3] = {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};     // down, north, east
    F z[3][3];
    for (int r = 0; r < 3; ++r) {
        F d = xn[0] * refs[r][0] + xn[1] * refs[r][1] + xn[2] * refs[r][2];
        for (int k = 0; k < 3; ++k) z[r][k] = refs[r][k] - d * xn[k];
    }
    bool use_d = nrm3(z[0][0], z[0][1], z[0][2]) >= (F)1e-6;
    bool use_n = nrm3(z[1][0], z[1][1], z[1][2]) >= (F)1e-6;
    int ch = use_d ? 0 : (use_n ? 1 : 2);
    F zz[3] = {z[ch][0], z[ch][1], z[ch][2]};
    F zn = cmn(nrm3(zz[0], zz[1], zz[2]), (F)1e-30);
    zz[0] /= zn; zz[1] /= zn; zz[2] /= zn;
    F y[3] = {zz[1] * xn[2] - zz[2] * xn[1], zz[2] * xn[0] - zz[0] * xn[2], zz[0] * xn[1] - zz[1] * xn[0]};
    F yn = cmn(nrm3(y[0], y[1], y[2]), (F)1e-30);
    y[0] /= yn; y[1] /= yn; y[2] /= yn;
    F z2[3] = {xn[1] * y[2] - xn[2] * y[1], xn[2] * y[0] - xn[0] * y[2], xn[0] * y[1] - xn[1] * y[0]};
    if (ok) {
        for (int k = 0; k < 3; ++k) { f[0][k] = xn[k]; f[1][k] = y[k]; f[2][k] = z2[k]; }
    } else {
        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) f[i][k] = (i == k) ? (F)1 : (F)0;
    }
}
__device__ __forceinline__ void unit_pair(F a, F b, F& x, F& y) {
    F h = hypot(a, b);
    bool tiny = h < (F)1e-12;
    F hc = cmn(h, (F)1e-30);
    x = tiny ? (F)0 : a / hc;
    y = tiny ? (F)1 : b / hc;
}
__device__ __forceinline__ F range_code(F r) { return (F)2 / ((F)1 + r / C2_R_REF) - (F)1; }
__device__ __forceinline__ void log_so3(const F rd[3][3], F* w) {
    F a[3] = {(F)0.5 * (rd[2][1] - rd[1][2]), (F)0.5 * (rd[0][2] - rd[2][0]), (F)0.5 * (rd[1][0] - rd[0][1])};
    F s = nrm3(a[0], a[1], a[2]);
    F c = (F)0.5 * ((rd[0][0] + rd[1][1] + rd[2][2]) - (F)1);
    F th = atan2(s, c);
    F k = s > (F)1e-6 ? th / cmn(s, (F)1e-30) : (F)1 + th * th / (F)6;
    w[0] = a[0] * k; w[1] = a[1] * k; w[2] = a[2] * k;
}

#if V3
// ============================================================================ v3 도우미 (F)
// envelope.n_max -- 표 밖은 가장자리, bisect_left, 식 순서 (gpu/obs_v3.n_max)
__device__ F nmax3(F v_kt, F h_ft) {
    F x = cla(v_kt, C3_SPD[0], C3_SPD[NSPD - 1]);
    int i = 0; while (i < NSPD && C3_SPD[i] < x) ++i;
    if (i < 1) i = 1; if (i > NSPD - 1) i = NSPD - 1;
    F t = (x - C3_SPD[i - 1]) / (C3_SPD[i] - C3_SPD[i - 1]);
    F h = cla(h_ft, C3_ALT[0], C3_ALT[NALT - 1]);
    int j = 0; while (j < NALT && C3_ALT[j] < h) ++j;
    if (j < 1) j = 1; if (j > NALT - 1) j = NALT - 1;
    const F* r0 = C3_TBL + (j - 1) * NSPD; const F* r1 = C3_TBL + j * NSPD;
    F lo = r0[i - 1] + (r0[i] - r0[i - 1]) * t;
    F hi = r1[i - 1] + (r1[i] - r1[i - 1]) * t;
    return cmx(lo + (hi - lo) * (h - C3_ALT[j - 1]) / (C3_ALT[j] - C3_ALT[j - 1]), C3_NSTRUCT);
}
__device__ __forceinline__ F mbank3(F v_kt, F h_ft) {
    F n = cmn(cmn(nmax3(v_kt, h_ft) - C3_NRES, (F)1.05), (F)1.02);
    return acos((F)1 / n) * C2_DEG2;
}
__device__ __forceinline__ F trate3(F v_kt, F h_ft) {
    F n = cmn(nmax3(v_kt, h_ft) - C3_NRES, (F)1.05);
    return C2_DEG2 * (C2_G * sqrt(n * n - (F)1) / (cmn(v_kt, (F)1) * C3_KT));
}
__device__ __forceinline__ F snap3(F v, F thr) { return v > thr ? (F)1 : (v < -thr ? (F)-1 : (F)0); }
#endif

// 한 판의 관측 (v2 + 안의 v1).  `commit` 이면 상태를 갱신한 채로 둔다 (호출자가 쓴다).
// ROLE -- 이 워프가 쓰는 칸 묶음 (`NEED`).  상태 갱신은 모든 역할이 같게 하고 (쓰기는 역할 0 만), 칸 계산은 제 칸만 남는다.
template <int ROLE>
__device__ __forceinline__ void v2_call(V2& s, V1& s1, const F* S, float* __restrict__ dst, int r16) {
    // _plane (F)
    F pos[2][3], rot[2][3], vel[2][3];
    for (int a = 0; a < 2; ++a) {
        const F* q = S + 9 * a;
        pos[a][0] = fin((F)q[1]); pos[a][1] = fin((F)q[0]); pos[a][2] = fin(-(F)q[2]);
        rot[a][0] = fin((F)q[3]); rot[a][1] = fin((F)q[4]); rot[a][2] = fin((F)q[5]);
        vel[a][0] = fin((F)q[7]); vel[a][1] = fin((F)q[6]); vel[a][2] = fin(-(F)q[8]);
    }
    bool jumped = s.has_pos && (nrm3(pos[0][0] - s.ppos[0], pos[0][1] - s.ppos[1], pos[0][2] - s.ppos[2]) > C2_JUMP);
    if (jumped) { v2_reset(s); v1_reset(s1); }
    s.new_ep = jumped;
    s.ppos[0] = pos[0][0]; s.ppos[1] = pos[0][1]; s.ppos[2] = pos[0][2];
    s.has_pos = true;
    s.now0 = rot[0][2] * C2_DEG2; s.now1 = nrm3(vel[0][0], vel[0][1], vel[0][2]) / C2_KT2;
    if (!s.has_cmd) { s.cmd0 = s.now0; s.cmd1 = s.now1; }
    s.has_cmd = true;
    float v1o[49];
    v1_call(s1, S, v1o);

    // _geometry
    const F *op = pos[0], *pp = pos[1], *ov = vel[0], *pv = vel[1], *orot = rot[0], *prot = rot[1];
    F dp[3] = {pp[0] - op[0], pp[1] - op[1], pp[2] - op[2]};
    F dv[3] = {pv[0] - ov[0], pv[1] - ov[1], pv[2] - ov[2]};
    F r0 = nrm3(dp[0], dp[1], dp[2]);
    bool bad = !(r0 > (F)1e-6) || !isfinite(r0);
    F r = bad ? (F)1e-6 : r0;
    F u[3];
    F r0c = cmn(r0, (F)1e-30);
    for (int k = 0; k < 3; ++k) {
        F ux = k == 0 ? (F)1 : (F)0;
        F uk = bad ? ux : dp[k] / r0c;
        u[k] = isfinite(uk) ? uk : ux;
    }
    F nrm[2][3][3];
    rot_n2b(orot[0], orot[1], orot[2], nrm[0]);
    rot_n2b(prot[0], prot[1], prot[2], nrm[1]);
    F nose[2][3];
    for (int a = 0; a < 2; ++a) { nose[a][0] = cos(rot[a][2]); nose[a][1] = sin(rot[a][2]); nose[a][2] = -sin(rot[a][1]); }
    F tof = r / C2_MUZZLE;
    F aim[3] = {dp[0] + dv[0] * tof, dp[1] + dv[1] * tof, dp[2] + dv[2] * tof};
    F naim[3] = {-aim[0], -aim[1], -aim[2]};
    bool in_band = (r >= C2_RMIN) && (r <= C2_RMAX);
    F cc, ss;
    angle_cs(aim, nose[0], cc, ss);  F lead_own = acos(cc) * C2_DEG2;
    angle_cs(naim, nose[1], cc, ss); F lead_opp = acos(cc) * C2_DEG2;
    F n_lift[3][3];
    rot_n2b(orot[0], atan(sin(orot[1])), orot[2], n_lift);
    F f_own[3][3], f_opp[3][3], f_los[3][3];
    dir_frame(ov, f_own); dir_frame(pv, f_opp); dir_frame(u, f_los);
    F e_own = -op[2] + dot3(ov, ov) / C2_TWO_G;
    F e_opp = -pp[2] + dot3(pv, pv) / C2_TWO_G;
    F ata_c, ata_s, aa_c, aa_s;
    angle_cs(u, nose[0], ata_c, ata_s);
    angle_cs(u, nose[1], aa_c, aa_s);
    F lift_b[3];
    mv(n_lift, u, lift_b);
    for (int k = 0; k < 3; ++k) lift_b[k] = cla(lift_b[k], (F)-1, (F)1);
    F range_rate = dot3(dp, dv) / r;
    F crs[3] = {dp[1] * dv[2] - dp[2] * dv[1], dp[2] * dv[0] - dp[0] * dv[2], dp[0] * dv[1] - dp[1] * dv[0]};
    F rr2 = cmn(r * r, (F)1e-6);
    F om[3] = {crs[0] / rr2, crs[1] / rr2, crs[2] / rr2};
    F los_rate_b[3], los_b[3];
    mv(nrm[0], om, los_rate_b);
    mv(nrm[0], u, los_b);
    F fl[4];
    {
        F vb[3];
        mv(nrm[0], ov, vb); fl[0] = atan2(vb[2], vb[0]) * C2_DEG2; fl[1] = atan2(vb[1], hypot(vb[0], vb[2])) * C2_DEG2;
        mv(nrm[1], pv, vb); fl[2] = atan2(vb[2], vb[0]) * C2_DEG2; fl[3] = atan2(vb[1], hypot(vb[0], vb[2])) * C2_DEG2;
    }
    F vbk[4];
    {
        F yv[3], row[3];
        row[0] = nrm[0][1][0]; row[1] = nrm[0][1][1]; row[2] = nrm[0][1][2];
        mv(f_own, row, yv); unit_pair(yv[2], yv[1], vbk[0], vbk[1]);
        row[0] = nrm[1][1][0]; row[1] = nrm[1][1][1]; row[2] = nrm[1][1][2];
        mv(f_opp, row, yv); unit_pair(yv[2], yv[1], vbk[2], vbk[3]);
    }
    F speed_own = nrm3(ov[0], ov[1], ov[2]), speed_opp = nrm3(pv[0], pv[1], pv[2]);
    bool in_wez_own = in_band && (lead_own <= C2_CONE);
    bool in_wez_opp = in_band && (lead_opp <= C2_CONE);

    // _accumulate
    bool first = s.first, run = !first;
    {
        bool i0 = in_wez_own && run, i1 = in_wez_opp && run;
        F nt0 = i0 ? s.trk0 + DT_OBS : (F)0, nt1 = i1 ? s.trk1 + DT_OBS : (F)0;
        bool h0 = i0 && (nt0 >= C2_TRACK_LOCK), h1 = i1 && (nt1 >= C2_TRACK_LOCK);
        F nd0 = cmx(s.dmg0 + (h0 ? C2_DMG_STEP : (F)0), (F)1), nd1 = cmx(s.dmg1 + (h1 ? C2_DMG_STEP : (F)0), (F)1);
        if (run) { s.dmg0 = nd0; s.dmg1 = nd1; s.trk0 = nt0; s.trk1 = nt1; s.hit0 = h0 ? 1 : 0; s.hit1 = h1 ? 1 : 0; }
        if (first) s.alt_cmd = -op[2];
    }
    for (int a = 0; a < 2; ++a) {
        F rd[3][3], w[3];
        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k)
            rd[i][k] = s.prot[a][i][0] * nrm[a][k][0] + s.prot[a][i][1] * nrm[a][k][1] + s.prot[a][i][2] * nrm[a][k][2];
        log_so3(rd, w);
        for (int k = 0; k < 3; ++k) {
            F wk = w[k] / DT_OBS;
            F ak = (vel[a][k] - s.pvel[a][k]) / DT_OBS;
            s.rate[a][k] = run ? wk : (F)0;
            s.acc[a][k] = run ? ak : (F)0;
            s.pvel[a][k] = vel[a][k];
            for (int j = 0; j < 3; ++j) s.prot[a][k][j] = nrm[a][k][j];
        }
    }
    // 기억 블록
    F fsp[2][3];                       // (n @ (acc - g)) / G
    F ps[2];
    for (int a = 0; a < 2; ++a) {
        F ag[3] = {s.acc[a][0], s.acc[a][1], s.acc[a][2] - C2_G};
        mv(nrm[a], ag, fsp[a]);
        for (int k = 0; k < 3; ++k) fsp[a][k] = fsp[a][k] / C2_G;
        ps[a] = -vel[a][2] + dot3(vel[a], s.acc[a]) / C2_G;
    }
    {
        F x[9] = {(F)s1.opp_turn, -fsp[1][2], (F)s1.atar0, (F)s1.atar1, los_rate_b[1], los_rate_b[2],
                  range_rate, ps[0], ps[1]};
        if (run) for (int i = 0; i < 9; ++i) {
            s.mem[2 * i] = s.mem[2 * i] + C2_MEM_A0 * (x[i] - s.mem[2 * i]);
            s.mem[2 * i + 1] = s.mem[2 * i + 1] + C2_MEM_A1 * (x[i] - s.mem[2 * i + 1]);
        }
    }
    s.steps += run ? 1 : 0;
    s.first = false;
#if V3
    // --- 관측 v3 누적 (gpu/obs_v3.BatchState._accumulate) ---
    {
        F az = atan2(dp[1], dp[0]) * C2_DEG2;
        F phi = rot[1][0] * C2_DEG2;
        if (first) { s.v0[0] = speed_own; s.v0[1] = speed_opp; }
        const bool ev[4] = {in_wez_own, in_wez_opp, s.hit0 > (F)0, s.hit1 > (F)0};
        for (int q = 0; q < 4; ++q) { F nc = ev[q] ? (F)0 : s.clock[q] + DT_OBS; if (run) s.clock[q] = nc; }
        F ata3 = atan2(ata_s, ata_c) * C2_DEG2;
        F ata3_opp = (F)180 - atan2(aa_s, aa_c) * C2_DEG2;
        const F x4[4] = {r, ata3, ata3_opp, range_rate};
        const F la[2] = {C3_LMEM_A0, C3_LMEM_A1};
        if (run) {
            for (int q = 0; q < 4; ++q) for (int j = 0; j < 2; ++j)
                s.lmem[2 * q + j] = s.lmem[2 * q + j] + la[j] * (x4[q] - s.lmem[2 * q + j]);
            for (int j = 0; j < 2; ++j) s.lmem_w[j] = s.lmem_w[j] + la[j] * ((F)1 - s.lmem_w[j]);
        }
        F d = wrap180(az - s.prev_az);
        if (run) {
            F n0 = s.los_turn[0] * C3_LOS_E + d, n1 = s.los_turn[1] * C3_LOS_E + fabs(d);
            s.los_turn[0] = n0; s.los_turn[1] = n1;
        }
        F p = wrap180(phi - s.prev_phi) / DT_OBS;
        F sc = cmn(speed_opp, (F)1);
        F acc_t = dot3(vel[1], s.acc[1]) / sc + C2_G * (-vel[1][2]) / sc;
        F xk = cmn(speed_opp / C3_KT / (F)100, (F)1);
        F nz1 = -fsp[1][2];
        F sthr = acc_t + C3_K_IND * nz1 * nz1 / (xk * xk) + C3_A0;
        F mb = mbank3(speed_opp / C3_KT, -pos[1][2] / C3_FT);
        F b = (phi + C3_T1 * p + C3_T2 * (p - s.prev_p) / DT_OBS) / mb;
        bool ok = s.steps >= 2;
        F e0 = ok ? snap3(b, C3_BTHR) : (F)0, e1 = ok ? snap3(s.prev_s, C3_STHR) : (F)0;
        if (run) {
            for (int k = OHLEN - 1; k >= 1; --k) { s.opp_hist[2 * k] = s.opp_hist[2 * k - 2]; s.opp_hist[2 * k + 1] = s.opp_hist[2 * k - 1]; }
            s.opp_hist[0] = e0; s.opp_hist[1] = e1;
            s.prev_p = p; s.prev_s = sthr;
        }
        s.prev_phi = phi; s.prev_az = az;
    }
#endif

    // _vector (343)
    int k = 0;
    EMIT(clip((F)2 * (speed_own - C2_V_LO) / C2_VSPAN - (F)1));
    EMIT(clip((F)2 * (speed_opp - C2_V_LO) / C2_VSPAN - (F)1));
    EMIT(range_code(r));
    EMIT(tanh(range_rate / C2_CLOSURE_REF));
    EMIT(ata_s); EMIT(ata_c); EMIT(aa_s); EMIT(aa_c);
    { F x, y; unit_pair(los_b[1], los_b[0], x, y); EMIT(x); EMIT(y); }
    EMIT(clip(-los_b[2]));
    EMIT(hypot(los_b[0], los_b[1]));
    EMIT(tanh(fl[0] / C2_ALPHA_REF)); EMIT(tanh(fl[1] / C2_BETA_REF));
    EMIT(tanh(fl[2] / C2_ALPHA_REF)); EMIT(tanh(fl[3] / C2_BETA_REF));
    for (int a = 0; a < 2; ++a) { EMIT(sin(rot[a][0])); EMIT(cos(rot[a][0])); EMIT(sin(rot[a][1])); EMIT(cos(rot[a][1])); }
    EMIT(vbk[0]); EMIT(vbk[1]); EMIT(vbk[2]); EMIT(vbk[3]);
    EMIT(tanh((e_own - e_opp) / C2_ENERGY_REF));
    F hp_own = clip((F)1 - s.dmg1, (F)0, (F)1), hp_opp = clip((F)1 - s.dmg0, (F)0, (F)1);
    EMIT(hp_own); EMIT(hp_opp); EMIT(hp_own - hp_opp);
    EMIT(clip(s.trk0 / C2_TRACK_LOCK, (F)0, (F)1));
    EMIT(clip(s.trk1 / C2_TRACK_LOCK, (F)0, (F)1));
    EMIT(in_band ? clip((C2_CONE - lead_own) / C2_CONE) : (F)-1);
    EMIT(in_band ? clip((C2_CONE - lead_opp) / C2_CONE) : (F)-1);
    {
        F left = cmn(T_MAX2 - (F)s.steps * DT_OBS, (F)0);
        EMIT(clip((F)1 - exp(-left / C2_TIME_TAU), (F)0, (F)1));
    }
    {
        F yaw = orot[2] * C2_DEG2;
        F c0 = clip(wrap180(s.cmd0 - yaw) / C2_CMD_HDG_REF);
        F c1 = clip((s.cmd1 - speed_own / C2_KT2) / C2_CMD_SPD_REF);
        EMIT(s.has_cmd ? c0 : (F)0);
        EMIT(s.has_cmd ? c1 : (F)0);
    }
    {
        F yb = lift_b[1], zb = lift_b[2];
        F hb = hypot(yb, zb) + C2_LIFT_EPS;
        EMIT(-zb / hb); EMIT(yb / hb);
    }
    // --- 벡터 블록 ---
    F FR[6][3][3];
    {
        F c = cos(orot[2]), sn = sin(orot[2]);
        FR[0][0][0] = c; FR[0][0][1] = sn; FR[0][0][2] = 0;
        FR[0][1][0] = -sn; FR[0][1][1] = c; FR[0][1][2] = 0;
        FR[0][2][0] = 0; FR[0][2][1] = 0; FR[0][2][2] = 1;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
            FR[1][i][j] = nrm[0][i][j]; FR[2][i][j] = nrm[1][i][j];
            FR[3][i][j] = f_own[i][j]; FR[4][i][j] = f_opp[i][j]; FR[5][i][j] = f_los[i][j];
        }
    }
    F VV[9][3];
    {
        VV[0][0] = 0; VV[0][1] = 0; VV[0][2] = 1;
        for (int j = 0; j < 3; ++j) {
            VV[1][j] = u[j]; VV[2][j] = ov[j]; VV[3][j] = pv[j]; VV[4][j] = pv[j] - ov[j];
            VV[7][j] = s.acc[0][j]; VV[8][j] = s.acc[1][j];
        }
        for (int a = 0; a < 2; ++a) for (int i = 0; i < 3; ++i)     // rate_ned = n^T @ rate
            VV[5 + a][i] = nrm[a][0][i] * s.rate[a][0] + nrm[a][1][i] * s.rate[a][1] + nrm[a][2][i] * s.rate[a][2];
    }
    F AT[4][3];
    for (int j = 0; j < 3; ++j) {
        AT[0][j] = nrm[0][0][j]; AT[1][j] = -nrm[0][2][j]; AT[2][j] = nrm[1][0][j]; AT[3][j] = -nrm[1][2][j];
    }
    F* st_hist = s.hist;
@@VEC@@
    // --- 기억 ---
    for (int i = 0; i < 9; ++i) {
        F ref = i == 0 ? C2_MEMREF0 : i == 1 ? C2_MEMREF1 : i == 2 ? C2_MEMREF2 : i == 3 ? C2_MEMREF3 :
                i == 4 ? C2_MEMREF4 : i == 5 ? C2_MEMREF5 : i == 6 ? C2_MEMREF6 : i == 7 ? C2_MEMREF7 : C2_MEMREF8;
        EMIT(tanh(s.mem[2 * i] / ref));
        EMIT(tanh(s.mem[2 * i + 1] / ref));
    }
#if V3
    // --- 관측 v3 새 46 칸 (gpu/obs_v3.BatchState._more) ---
    {
        F left = cmn(T_MAX2 - (F)s.steps * DT_OBS, (F)0);
        F hp_own = clip((F)1 - s.dmg1, (F)0, (F)1), hp_opp = clip((F)1 - s.dmg0, (F)0, (F)1);
        F need0 = cmn(C3_LOCK - s.trk0, (F)0) + hp_opp / C3_FLAT;
        F need1 = cmn(C3_LOCK - s.trk1, (F)0) + hp_own / C3_FLAT;
        EMIT(tanh((left - need0) / C3_KILL_REF));
        EMIT(tanh((left - need1) / C3_KILL_REF));
        for (int q = 0; q < 4; ++q) EMIT(cmx(log1p(s.clock[q] / C3_CLK_T0) / C3_CLK_DEN, (F)1));
        for (int q = 0; q < 4; ++q) for (int j = 0; j < 2; ++j) {
            F w = s.lmem_w[j];
            bool live = w > (F)0;
            F m = s.lmem[2 * q + j] / (live ? w : (F)1);
            F c = q == 0 ? range_code(m) : (q == 3 ? tanh(m / C2_CLOSURE_REF) : (F)1 - m / (F)90);
            EMIT(live ? c : (F)0);
        }
        EMIT(tanh(s.los_turn[0] / C3_LOS_REF));
        EMIT(tanh(s.los_turn[1] / C3_LOS_REF));
        F rh2 = cmn(dp[0] * dp[0] + dp[1] * dp[1], (F)1);
        F wl = (dp[0] * dv[1] - dp[1] * dv[0]) / rh2 * C2_DEG2;
        const F sga[2] = {(F)1, (F)-1};
        const F leads[2] = {lead_own, lead_opp};
        const F spds[2] = {speed_own, speed_opp};
        for (int k2 = 0; k2 < 2; ++k2) {
            F c = cos(rot[k2][2]), sn = sin(rot[k2][2]);
            F side = sga[k2] * (-sn * aim[0] + c * aim[1]);
            F sgn = side >= (F)0 ? (F)1 : (F)-1;
            F closure = trate3(spds[k2] / C3_KT, -pos[k2][2] / C3_FT) - sgn * wl;
            F a = leads[k2] - C2_CONE;
            F tp = tanh(a / (closure * C3_POINT_REF));
            F code = closure > (F)0 ? tp : (F)1;
            EMIT(a > (F)0 ? code : (F)0);
        }
        F vk[2] = {speed_own / C3_KT, speed_opp / C3_KT};
        F hk[2] = {-pos[0][2] / C3_FT, -pos[1][2] / C3_FT};
#if ALT_LIN
        EMIT(fmin(fmax((hk[0] - C3_ALT_LIN_LO) / C3_ALT_LIN_SPAN, (F)0), (F)1));
        EMIT(fmin(fmax((hk[1] - C3_ALT_LIN_LO) / C3_ALT_LIN_SPAN, (F)0), (F)1));
#else
        EMIT(tanh((hk[0] - C3_ALT_PEN) / C3_ALT_REF)); EMIT(tanh((hk[1] - C3_ALT_PEN) / C3_ALT_REF));
#endif
        EMIT(tanh((nmax3(vk[0], hk[0]) - (-fsp[0][2])) / C3_LIFT_REF));
        EMIT(tanh((nmax3(vk[1], hk[1]) - (-fsp[1][2])) / C3_LIFT_REF));
        EMIT(tanh((vk[0] - C3_VMIN) / C3_SPD_REF)); EMIT(tanh((vk[1] - C3_VMIN) / C3_SPD_REF));
        for (int q = 0; q < 2 * OHLEN; ++q) EMIT(s.opp_hist[q]);
        EMIT(clip((F)2 * (s.v0[0] - C2_V_LO) / C2_VSPAN - (F)1));
        EMIT(clip((F)2 * (s.v0[1] - C2_V_LO) / C2_VSPAN - (F)1));
    }
#endif
}
"""

_TACT_PHYS = r"""
    // --- B 블록 (전술) ---
    {
        F ata = atan2(ata_s, ata_c) * C2_DEG2;
        F ata_opp = (F)180 - atan2(aa_s, aa_c) * C2_DEG2;
        F pursuit = cmn((F)1 - ata / C2_PURSUIT_ATA, (F)0) * cmn((F)1 - r / C2_PURSUIT_R, (F)0);
        F x0 = ata / C2_AIM_W, x1 = ata_opp / C2_AIM_W;
        EMIT((F)2 * exp(-(x0 * x0)) - (F)1);
        EMIT((F)2 * exp(-(x1 * x1)) - (F)1);
        EMIT(tanh((r - C2_RMIN) / C2_WSPAN));
        EMIT(tanh((C2_RMAX - r) / C2_WSPAN));
        EMIT((F)2 * s.hit0 - (F)1);
        EMIT((F)2 * s.hit1 - (F)1);
        EMIT((F)2 * pursuit - (F)1);
        EMIT(tanh((-op[2] - C2_ALT_FLOOR) / C2_ALT_MARGIN));
        EMIT(tanh((-pp[2] - C2_ALT_FLOOR) / C2_ALT_MARGIN));
    }
    // --- C 블록 (물리) ---
    {
        const F gsg[3] = {1, 1, -1};
        const F grf[3] = {C2_GREF_X, C2_GREF_Y, C2_GREF_Z};
        for (int a = 0; a < 2; ++a) for (int j = 0; j < 3; ++j) EMIT(tanh(fsp[a][j] * gsg[j] / grf[j]));
        F trr[2], pss[2];
        for (int a = 0; a < 2; ++a) {
            F v2 = dot3(vel[a], vel[a]);
            bool ok = v2 > (F)1e-6;
            F v2c = cmn(v2, (F)1e-30);
            F av = dot3(s.acc[a], vel[a]) / v2c;
            F ap[3] = {s.acc[a][0] - av * vel[a][0], s.acc[a][1] - av * vel[a][1], s.acc[a][2] - av * vel[a][2]};
            F kap = ok ? nrm3(ap[0], ap[1], ap[2]) / v2c : (F)0;
            F x = kap * C2_TURN_R_REF;
            trr[a] = (x - (F)1) / (x + (F)1);
            pss[a] = tanh((-vel[a][2] + dot3(vel[a], s.acc[a]) / C2_G) / C2_PS_REF);
        }
        EMIT(trr[0]); EMIT(trr[1]); EMIT(pss[0]); EMIT(pss[1]);
        EMIT(tanh(C2_TTC_REF * (-range_rate) / r));
        F dv2 = dot3(dv, dv);
        F tcpa = dv2 > (F)1e-6 ? -dot3(dp, dv) / cmn(dv2, (F)1e-30) : (F)0;
        EMIT(tanh(tcpa / C2_TCPA_REF));
        F tc = cmn(tcpa, (F)0);
        EMIT(range_code(nrm3(dp[0] + dv[0] * tc, dp[1] + dv[1] * tc, dp[2] + dv[2] * tc)));
        F da[3] = {s.acc[1][0] - s.acc[0][0], s.acc[1][1] - s.acc[0][1], s.acc[1][2] - s.acc[0][2]};
        const F taus[2] = {C2_TAU0, C2_TAU1};
        for (int h = 0; h < 2; ++h) {
            F tau = taus[h];
            F p[3];
            for (int j = 0; j < 3; ++j) p[j] = (dp[j] + dv[j] * tau) + (F)0.5 * da[j] * (tau * tau);
            F pn = nrm3(p[0], p[1], p[2]);
            F e[3], ne[3];
            F pnc = cmn(pn, (F)1e-30);
            for (int j = 0; j < 3; ++j) { e[j] = pn > (F)1e-9 ? p[j] / pnc : (j == 0 ? (F)1 : (F)0); ne[j] = -e[j]; }
            F eo[3], eh[3], et[3];
            mv(nrm[0], e, eo); mv(FR[0], e, eh); mv(nrm[1], ne, et);
            EMIT(eo[0]); EMIT(eo[1]); EMIT(eo[2]); EMIT(eh[0]); EMIT(eh[1]); EMIT(eh[2]);
            EMIT(range_code(pn)); EMIT(et[0]); EMIT(et[1]); EMIT(et[2]);
        }
        EMIT(tanh((s.alt_cmd + op[2]) / C2_ALT_ERR_REF));     // first 는 이미 false
    }
"""

_KERNEL = r"""
// 부트스트랩 관측 -- 따로 함수 (본 관측은 커널 안에 편다)
template <int ROLE>
__device__ __noinline__ void v2_term(V2 t, V1 t1, const F* S, float* __restrict__ dst, int r16) {
    v2_call<ROLE>(t, t1, S, dst, r16);
}

// ============================================================================ 상태 입출력
struct Ptr2 {
    F *dmg, *track, *hit, *alt_cmd; long long* steps; unsigned char *first, *has_pos, *has_cmd, *new_ep;
    F *ppos, *now, *cmd, *prot, *pvel, *rate, *acc, *hist, *mem;
#if V3
    F *clock, *lmem, *lmem_w, *los_turn, *prev_az, *opp_hist, *prev_phi, *prev_p, *prev_s, *v0;
#endif
};
struct Ptr1 {
    D *dmg, *track, *opp_turn, *own_turn, *opp_accel, *atar, *pata, *pspd, *yo, *yp;
    long long *yaw_n, *steps; unsigned char *first, *has_pos, *has_cmd, *new_ep;
    D *ppos, *now, *cmd;
};
__device__ void load2(V2& s, const Ptr2& P, int i) {
    s.dmg0 = P.dmg[2 * i]; s.dmg1 = P.dmg[2 * i + 1]; s.trk0 = P.track[2 * i]; s.trk1 = P.track[2 * i + 1];
    s.hit0 = P.hit[2 * i]; s.hit1 = P.hit[2 * i + 1]; s.alt_cmd = P.alt_cmd[i]; s.steps = P.steps[i];
    s.first = P.first[i]; s.has_pos = P.has_pos[i]; s.has_cmd = P.has_cmd[i]; s.new_ep = P.new_ep[i];
    for (int k = 0; k < 3; ++k) s.ppos[k] = P.ppos[3 * i + k];
    s.now0 = P.now[2 * i]; s.now1 = P.now[2 * i + 1]; s.cmd0 = P.cmd[2 * i]; s.cmd1 = P.cmd[2 * i + 1];
    for (int a = 0; a < 2; ++a) for (int j = 0; j < 3; ++j) {
        for (int q = 0; q < 3; ++q) s.prot[a][j][q] = P.prot[18 * i + 9 * a + 3 * j + q];
        s.pvel[a][j] = P.pvel[6 * i + 3 * a + j]; s.rate[a][j] = P.rate[6 * i + 3 * a + j];
        s.acc[a][j] = P.acc[6 * i + 3 * a + j];
    }
    for (int k = 0; k < 2 * HLEN; ++k) s.hist[k] = P.hist[2 * HLEN * i + k];
    for (int k = 0; k < 18; ++k) s.mem[k] = P.mem[18 * i + k];
#if V3
    for (int k = 0; k < 4; ++k) s.clock[k] = P.clock[4 * i + k];
    for (int k = 0; k < 8; ++k) s.lmem[k] = P.lmem[8 * i + k];
    for (int k = 0; k < 2; ++k) { s.lmem_w[k] = P.lmem_w[2 * i + k]; s.los_turn[k] = P.los_turn[2 * i + k]; s.v0[k] = P.v0[2 * i + k]; }
    for (int k = 0; k < 2 * OHLEN; ++k) s.opp_hist[k] = P.opp_hist[2 * OHLEN * i + k];
    s.prev_az = P.prev_az[i]; s.prev_phi = P.prev_phi[i]; s.prev_p = P.prev_p[i]; s.prev_s = P.prev_s[i];
#endif
}
__device__ void store2(const V2& s, const Ptr2& P, int i) {
    P.dmg[2 * i] = s.dmg0; P.dmg[2 * i + 1] = s.dmg1; P.track[2 * i] = s.trk0; P.track[2 * i + 1] = s.trk1;
    P.hit[2 * i] = s.hit0; P.hit[2 * i + 1] = s.hit1; P.alt_cmd[i] = s.alt_cmd; P.steps[i] = s.steps;
    P.first[i] = s.first; P.has_pos[i] = s.has_pos; P.has_cmd[i] = s.has_cmd; P.new_ep[i] = s.new_ep;
    for (int k = 0; k < 3; ++k) P.ppos[3 * i + k] = s.ppos[k];
    P.now[2 * i] = s.now0; P.now[2 * i + 1] = s.now1; P.cmd[2 * i] = s.cmd0; P.cmd[2 * i + 1] = s.cmd1;
    for (int a = 0; a < 2; ++a) for (int j = 0; j < 3; ++j) {
        for (int q = 0; q < 3; ++q) P.prot[18 * i + 9 * a + 3 * j + q] = s.prot[a][j][q];
        P.pvel[6 * i + 3 * a + j] = s.pvel[a][j]; P.rate[6 * i + 3 * a + j] = s.rate[a][j];
        P.acc[6 * i + 3 * a + j] = s.acc[a][j];
    }
    for (int k = 0; k < 2 * HLEN; ++k) P.hist[2 * HLEN * i + k] = s.hist[k];
    for (int k = 0; k < 18; ++k) P.mem[18 * i + k] = s.mem[k];
#if V3
    for (int k = 0; k < 4; ++k) P.clock[4 * i + k] = s.clock[k];
    for (int k = 0; k < 8; ++k) P.lmem[8 * i + k] = s.lmem[k];
    for (int k = 0; k < 2; ++k) { P.lmem_w[2 * i + k] = s.lmem_w[k]; P.los_turn[2 * i + k] = s.los_turn[k]; P.v0[2 * i + k] = s.v0[k]; }
    for (int k = 0; k < 2 * OHLEN; ++k) P.opp_hist[2 * OHLEN * i + k] = s.opp_hist[k];
    P.prev_az[i] = s.prev_az; P.prev_phi[i] = s.prev_phi; P.prev_p[i] = s.prev_p; P.prev_s[i] = s.prev_s;
#endif
}
__device__ void load1(V1& s, const Ptr1& P, int i) {
    s.dmg0 = P.dmg[2 * i]; s.dmg1 = P.dmg[2 * i + 1]; s.trk0 = P.track[2 * i]; s.trk1 = P.track[2 * i + 1];
    s.opp_turn = P.opp_turn[i]; s.own_turn = P.own_turn[i]; s.opp_accel = P.opp_accel[i];
    s.atar0 = P.atar[2 * i]; s.atar1 = P.atar[2 * i + 1]; s.pata0 = P.pata[2 * i]; s.pata1 = P.pata[2 * i + 1];
    s.pspd = P.pspd[i];
    for (int k = 0; k < 4; ++k) { s.yo[k] = P.yo[4 * i + k]; s.yp[k] = P.yp[4 * i + k]; }
    s.yaw_n = P.yaw_n[i]; s.steps = P.steps[i];
    s.first = P.first[i]; s.has_pos = P.has_pos[i]; s.has_cmd = P.has_cmd[i]; s.new_ep = P.new_ep[i];
    for (int k = 0; k < 3; ++k) s.ppos[k] = P.ppos[3 * i + k];
    s.now0 = P.now[2 * i]; s.now1 = P.now[2 * i + 1]; s.cmd0 = P.cmd[2 * i]; s.cmd1 = P.cmd[2 * i + 1];
}
__device__ void store1(const V1& s, const Ptr1& P, int i) {
    P.dmg[2 * i] = s.dmg0; P.dmg[2 * i + 1] = s.dmg1; P.track[2 * i] = s.trk0; P.track[2 * i + 1] = s.trk1;
    P.opp_turn[i] = s.opp_turn; P.own_turn[i] = s.own_turn; P.opp_accel[i] = s.opp_accel;
    P.atar[2 * i] = s.atar0; P.atar[2 * i + 1] = s.atar1; P.pata[2 * i] = s.pata0; P.pata[2 * i + 1] = s.pata1;
    P.pspd[i] = s.pspd;
    for (int k = 0; k < 4; ++k) { P.yo[4 * i + k] = s.yo[k]; P.yp[4 * i + k] = s.yp[k]; }
    P.yaw_n[i] = s.yaw_n; P.steps[i] = s.steps;
    P.first[i] = s.first; P.has_pos[i] = s.has_pos; P.has_cmd[i] = s.has_cmd; P.new_ep[i] = s.new_ep;
    for (int k = 0; k < 3; ++k) P.ppos[3 * i + k] = s.ppos[k];
    P.now[2 * i] = s.now0; P.now[2 * i + 1] = s.now1; P.cmd[2 * i] = s.cmd0; P.cmd[2 * i + 1] = s.cmd1;
}

__device__ __forceinline__ void write_out(float* dst, const F* o, int r16) {
    for (int k = 0; k < ODIM; ++k) {
        float x = (float)o[k];
        x = (x != x) ? 0.f : (isinf(x) ? (x > 0 ? 1.f : -1.f) : x);
        x = x < -1.f ? -1.f : (x > 1.f ? 1.f : x);
        dst[k] = r16 ? round16(x) : x;
    }
}

#define OBS_ARGS \
    F* dmg, F* track, F* hit, F* alt_cmd, long long* steps, unsigned char* first, unsigned char* has_pos, \
    unsigned char* has_cmd, unsigned char* new_ep, F* ppos, F* now, F* cmd, F* prot, F* pvel, F* rate, \
    F* acc, F* hist, F* mem, \
    D* d1dmg, D* d1track, D* d1ot, D* d1wt, D* d1oa, D* d1atar, D* d1pata, D* d1pspd, D* d1yo, D* d1yp, \
    long long* d1yn, long long* d1steps, unsigned char* d1first, unsigned char* d1hp, unsigned char* d1hc, \
    unsigned char* d1ne, D* d1ppos, D* d1now, D* d1cmd V3_ARGS
#if V3
#define V3_ARGS , F* clock3, F* lmem3, F* lmemw3, F* losturn3, F* prevaz3, F* opph3, F* prevphi3, F* prevp3, F* prevs3, F* v03
#define V3_PTR , clock3, lmem3, lmemw3, losturn3, prevaz3, opph3, prevphi3, prevp3, prevs3, v03
#else
#define V3_ARGS
#define V3_PTR
#endif
#define OBS_PTR \
    Ptr2 P2 = {dmg, track, hit, alt_cmd, steps, first, has_pos, has_cmd, new_ep, ppos, now, cmd, prot, pvel, rate, acc, hist, mem V3_PTR}; \
    Ptr1 P1 = {d1dmg, d1track, d1ot, d1wt, d1oa, d1atar, d1pata, d1pspd, d1yo, d1yp, d1yn, d1steps, d1first, d1hp, d1hc, d1ne, d1ppos, d1now, d1cmd};

// 한 판: (선택) 부트스트랩 관측 -> reset(done) -> 관측.  `S_term` 이 널이면 첫 단계 생략.
// `ld`/`ld_term` 은 출력의 행 간격 (보통 ODIM -- 스택에 바로 쓸 때는 그 폭), `r16` 이면 fp16 반올림.
// 블록 = 판 32 개 x 역할 ROLES 워프.  판 하나의 일이 스레드 하나의 긴 직렬 사슬이고 (판 1 만 개여도 SM 스케줄러마다
// 워프 하나꼴이라 지연을 못 가린다) 칸 계산을 역할 워프들이 나눠 같이 돈다.  값은 같은 식 그대로 (비트 같음).
extern "C" __global__ void __launch_bounds__(32 * ROLES)
obs_step(int n, const F* __restrict__ S, const F* __restrict__ S_term,
         const unsigned char* __restrict__ done, float* __restrict__ out, float* __restrict__ out_term,
         int ld, int ld_term, int r16, int term_done_only,
         OBS_ARGS)
{
    const int i = blockIdx.x * 32 + (threadIdx.x & 31), role = threadIdx.x >> 5;
    if (i >= n) return;
    OBS_PTR
    V2 s; V1 s1;
    load2(s, P2, i); load1(s1, P1, i);
    // term_done_only 면 끝난 판만 부트스트랩 관측을 낸다 (나머지 행은 안 쓴다 -- 쓰는 쪽이
    // 시간초과 행만 읽는다: `train_gpu._boot_values`).
    if (S_term && (!term_done_only || (done && done[i]))) {
        ROLE_CALL(v2_term, s, s1, S_term + 18 * (size_t)i, out_term + (size_t)ld_term * i)   // 거울 (값 복사) -- 상태를 쓰지 않는다
    }
    if (done && done[i]) { v2_reset(s); v1_reset(s1); }
    ROLE_CALL(v2_call, s, s1, S + 18 * (size_t)i, out + (size_t)ld * i)
    if (role == 0) { store2(s, P2, i); store1(s1, P1, i); }
}

// note_action (v2 + 안의 v1).  mask 가 널이면 전부.
extern "C" __global__ void __launch_bounds__(128)
obs_note(int n, const long long* __restrict__ act, const unsigned char* __restrict__ mask, OBS_ARGS)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    OBS_PTR
    if (mask && !mask[i]) return;
    long long a = act[i]; if (a < 0) a = 0;
    long long ih = a / 3; ih = ((ih % 3) + 3) % 3;
    long long iv = ((a % 3) + 3) % 3;
    const F hg[3] = {-30, 0, 30}, sg[3] = {-20, 0, 20};
    F dh = hg[ih], dv = sg[iv];
    {   // v2
        F psi = now[2 * i], v = now[2 * i + 1];
        bool hc = has_cmd[i];
        F b0 = hc ? cmd[2 * i] : psi, b1 = hc ? cmd[2 * i + 1] : v;
        F cpsi = dh != (F)0 ? wrap180(psi + dh) : b0;
        F cv = dv != (F)0 ? cla(v + dv, C2_VMIN_KT, C2_VMAX_KT) : b1;
        cmd[2 * i] = cpsi; cmd[2 * i + 1] = cv; has_cmd[i] = 1;
        F* h = hist + 2 * HLEN * (size_t)i;
        for (int k = HLEN - 1; k >= 1; --k) { h[2 * k] = h[2 * k - 2]; h[2 * k + 1] = h[2 * k - 1]; }
        h[0] = dh; h[1] = dv;
    }
    {   // v1 (double)
        D dh1 = (D)hg[ih], dv1 = (D)sg[iv];
        D psi = d1now[2 * i], v = d1now[2 * i + 1];
        bool hc = d1hc[i];
        D b0 = hc ? d1cmd[2 * i] : psi, b1 = hc ? d1cmd[2 * i + 1] : v;
        D cpsi = dh1 != 0.0 ? wrap180(psi + dh1) : b0;
        D cv = dv1 != 0.0 ? cla(v + dv1, C1_VMIN_KT, C1_VMAX_KT) : b1;
        d1cmd[2 * i] = cpsi; d1cmd[2 * i + 1] = cv; d1hc[i] = 1;
    }
}
"""


def _consts3(dbl: bool) -> str:
    """관측 v3 부분 상수 (F 정밀도).  `my_observation_v3` · `envelope` 에서 읽어 생성한다."""
    import my_observation_v3 as M3
    from aircombat_gym.core import envelope as ENV
    from gpu import obs_v3 as G3
    c3 = dict(
        LMEM_A0=1.0 - math.exp(-0.05 / M3.LMEM_TAUS_S[0]),
        LMEM_A1=1.0 - math.exp(-0.05 / M3.LMEM_TAUS_S[1]),
        LOS_E=math.exp(-0.05 / M3.LOS_TURN_TAU_S), LOS_REF=M3.LOS_TURN_REF_DEG,
        KT=M3.KT_MS, FT=M3.FT_M, K_IND=M3.EST_K_IND, A0=M3.EST_A0, T1=M3.EST_T1_S,
        T2=M3.EST_T2_S2, BTHR=M3.EST_BANK_THR, STHR=M3.EST_ACC_THR,
        LOCK=M3.TRACK_LOCK_S, FLAT=M3.FLAT_DAMAGE, KILL_REF=M3.KILL_REF_S,
        CLK_T0=M3.CLOCK_T0_S, CLK_DEN=math.log1p(M3.CLOCK_MAX_S / M3.CLOCK_T0_S),
        POINT_REF=M3.POINT_REF_S, ALT_PEN=M3.ALT_PENALTY_FT, ALT_REF=M3.ALT_PEN_REF_FT,
        ALT_LIN_LO=M3.ALT_LIN_LO_FT, ALT_LIN_SPAN=M3.ALT_LIN_SPAN_FT,
        LIFT_REF=M3.LIFT_REF_G, VMIN=M3.V_MIN_KT, SPD_REF=M3.SPD_MARGIN_REF_KT,
        NRES=ENV.N_RESERVE, NSTRUCT=ENV.N_STRUCT,
    )
    out = "".join(f"#define C3_{k} ((F){_lit(v, dbl)})\n" for k, v in c3.items())
    out += f"#define OHLEN {M3.OPP_HIST_LEN}\n#define NSPD {len(G3.SPD_PTS)}\n#define NALT {len(G3.ALT_PTS)}\n"
    arr = lambda xs: ", ".join(f"(F){_lit(x, dbl)}" for x in xs)       # noqa: E731
    out += f"__device__ const F C3_SPD[{len(G3.SPD_PTS)}] = {{{arr(G3.SPD_PTS)}}};\n"
    out += f"__device__ const F C3_ALT[{len(G3.ALT_PTS)}] = {{{arr(G3.ALT_PTS)}}};\n"
    flat = [x for row in G3.NMAX_ROWS for x in row]
    out += f"__device__ const F C3_TBL[{len(flat)}] = {{{arr(flat)}}};\n"
    return out


def _quant_note(k: str) -> str:
    """잘게 자른 격자 (`my_actions`) 면 `obs_note` 의 칸 풀이를 그 격자로 (`note_action` 이 torch 로 풀어 델타 커널로
    보내던 것과 같은 값 -- 격자는 fp32 표, `.to(F)`)."""
    if not _QUANT:
        return k
    import numpy as np
    old = """    long long ih = a / 3; ih = ((ih % 3) + 3) % 3;
    long long iv = ((a % 3) + 3) % 3;
    const F hg[3] = {-30, 0, 30}, sg[3] = {-20, 0, 20};"""
    assert k.count(old) == 1, "obs_note 꼴이 바뀌었다"
    hg = ", ".join(f"(F){float(np.float32(x))!r}f" for x in G1.DELTA_HEADING_DEG)
    sg = ", ".join(f"(F){float(np.float32(x))!r}f" for x in G1.DELTA_SPEED_KT)
    return k.replace(old, f"""    long long ih = (a / {G1.N_SPEED}) % {G1.N_HEADING};
    long long iv = a % {G1.N_SPEED};
    const F hg[{G1.N_HEADING}] = {{{hg}}}, sg[{G1.N_SPEED}] = {{{sg}}};""")


def _note_d_kernel() -> str:
    """`obs_note` 의 연속 판 (2026-11-20) -- 기수 · 속도 델타를 정수 행동 대신 배열 (F) 로 받는다.
    몸통은 글자 그대로 (`obs_v2.BatchState.note_deltas` 와 같은 식)."""
    i0 = _KERNEL.index("// note_action (v2 + 안의 v1)")
    k = _KERNEL[i0:]
    old_sig = "obs_note(int n, const long long* __restrict__ act, const unsigned char* __restrict__ mask, OBS_ARGS)"
    old_dec = """    long long a = act[i]; if (a < 0) a = 0;
    long long ih = a / 3; ih = ((ih % 3) + 3) % 3;
    long long iv = ((a % 3) + 3) % 3;
    const F hg[3] = {-30, 0, 30}, sg[3] = {-20, 0, 20};
    F dh = hg[ih], dv = sg[iv];"""
    old_v1 = "        D dh1 = (D)hg[ih], dv1 = (D)sg[iv];"
    assert old_sig in k and old_dec in k and old_v1 in k, "obs_note 꼴이 바뀌었다"
    k = k.replace(old_sig, "obs_note_d(int n, const F* __restrict__ adh, const F* __restrict__ adv, "
                           "const unsigned char* __restrict__ mask, OBS_ARGS)")
    k = k.replace(old_dec, "    F dh = adh[i], dv = adv[i];")
    k = k.replace(old_v1, "        D dh1 = (D)dh, dv1 = (D)dv;")
    return chr(10) + k


#: 관측 커널 한 블록의 역할 워프 수 (판 하나의 칸 계산을 나눠 같이 도는 워프) -- 판 수가 적을 때만 늘린다:
#: 역할마다 상태 갱신을 다시 하므로 판 x 역할이 커지면 일이 늘어 오히려 느리다 (실측: 판 9,984 는 1 이 빠르고 1,024 ~ 2,304 는 4).
ROLE_ENVS = 9216


def roles_for(n: int) -> int:
    return max(1, min(4, ROLE_ENVS // max(int(n), 1)))


def _need_code(need, odim: int, roles: int) -> str:
    """`NEED(k)` -- 역할 `ROLE` 워프가 출력 칸 k 를 쓰나.  쓰는 칸 (need, None 이면 전부) 을 차례대로 `roles` 묶음으로
    고루 나눈다 (이웃 칸끼리 중간값을 나눠 쓰니 이어진 묶음).  상수라 안 쓰는 칸의 계산은 컴파일러가 지운다
    (쓰는 칸 · 상태 값은 비트 그대로)."""
    ks = sorted(set(range(odim) if need is None else (int(k) for k in need)))
    nw = (odim + 31) // 32
    rows = []
    for r in range(roles):
        w = [0] * nw
        for k in ks[len(ks) * r // roles:len(ks) * (r + 1) // roles]:
            w[k >> 5] |= 1 << (k & 31)
        rows.append("{" + ", ".join(f"{x}u" for x in w) + "}")
    call = "".join(f"    case {r}: FN_<{r}>(T_, T1_, S_, D_, r16); break; \\\n" for r in range(roles))
    return (f"#define ROLES {roles}\n"
            f"__device__ constexpr unsigned NEEDM[{roles}][{nw}] = {{{', '.join(rows)}}};\n"
            "#define NEED(k) ((NEEDM[ROLE][(k) >> 5] >> ((k) & 31)) & 1u)\n"
            "#define ROLE_CALL(FN_, T_, T1_, S_, D_) switch (role) { \\\n" + call + "    }\n")


def make_source(dbl: bool, t_max: float, v3: bool = False, alt_lin: bool = False, need=None, roles: int = 1) -> str:
    """커널 원본.  `v3` 면 관측 v3 (389 칸) -- v2 부분은 글자 그대로이고 `#if V3` 만 켜진다.
    `need` (칸 번호 모음) 를 주면 그 칸만 쓴다 (나머지 열은 건드리지 않는다)."""
    import my_observation_v3 as M3
    odim = M3.DIM if v3 else M.DIM
    head = f"typedef {'double' if dbl else 'float'} F;\n#define HLEN {M.HIST_LEN}\n#define ODIM {odim}\n"
    head += _need_code(need, odim, roles)
    head += f"#define V3 {1 if v3 else 0}\n#define ALT_LIN {1 if alt_lin else 0}\n"   # 판 8 고도 칸 직선 0 ~ 1
    head += f"#define T_MAX1 ({repr(float(t_max))})\n#define T_MAX2 ((F){_lit(t_max, dbl)})\n"
    head += _consts(dbl)
    if v3:
        head += _consts3(dbl)
    vec = _vec_code().replace("@@TACT_PHYS@@", _TACT_PHYS)
    src = head + _SRC.replace("@@VEC@@", vec) + _quant_note(_KERNEL) + _note_d_kernel()
    src = _unroll(src)
    return _v1_float(src) if V1_F32 else src


def _unroll(src: str) -> str:
    """고리를 모두 편다 (`for` 앞에 `#pragma unroll`).  고리 수는 모두 상수라 펴면 배열 칸 번호가 상수가 되고, 상태
    구조체 · 칸 배열이 로컬 메모리 (동적 번호) 에서 레지스터로 간다 -- 스택 576 -> 256 B (넘침 포함), 관측 커널
    한 번 7 ~ 15 % 빠름.  계산 순서는 그대로라 비트 같다 (fmad 끔)."""
    return re.sub(r"(?<![\w#])for \(", "_Pragma(\"unroll\") for (", src)


#: 판 1 부분 (안의 v1) 을 fp32 로 계산하나.  상태는 그대로 float64 로 두고 읽고 쓸 때만 바꾼다.
#: 검증 갠틀릿 (`val_kernel`) 프로세스가 켠다 (2026-11-26 사용자 승인 -- 64 판 개체 점수 0.4 점 안 · 순위 같음).
#: 학습 롤아웃은 CPU 대회 관측과 같은 fp64 그대로.
V1_F32 = True        # 관측 판 1 부분 fp32 -- 학습 · 검증 공통 기본 (26-11-26 사용자, 검증 64 판 점수 0.4 점 안 · 순위 같음)
_NUM = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")


def _v1_float(src: str) -> str:
    """v1 구간 계산을 float 로: `D` = float, 실수 글자에 f, C1 상수 · 표 float, 상태 포인터는 double (`DS`)."""
    a = src.index("// ============================================================================ v1 (double)")
    b = src.index("// ============================================================================ v2 (F)")
    body = src[a:b].replace("typedef double D;", "typedef float D;\ntypedef double DS;")
    body = _NUM.sub(lambda m: m.group(1) + "f", body)
    src = src[:a] + body + src[b:]
    src = re.sub(r"#define C1_(\w+) \((.*)\)\n", lambda m: f"#define C1_{m.group(1)} ((float)({m.group(2)}))\n", src)
    src = src.replace("__device__ const double C1_T", "__device__ const float C1_T")
    src = src.replace("#define DT1 (0.05)", "#define DT1 (0.05f)")
    src = re.sub(r"#define T_MAX1 \((.*)\)\n", lambda m: f"#define T_MAX1 ((float)({m.group(1)}))\n", src)
    k = src.index("struct Ptr1 {")
    e = src.index("};", k)
    src = src[:k] + src[k:e].replace("D *", "DS *") + src[e:]
    src = re.sub(r"\bD\* d1", "DS* d1", src)
    return src


_K: dict = {}

#: 잘게 자른 행동 격자 (`my_actions`) 를 켠 프로세스인가 -- `obs_note` 가 그 격자로 칸을 푼다 (`_quant_note`)
_QUANT = bool(G1._ACT.QUANT)


def _kernels(dbl: bool, t_max: float, v3: bool = False, alt_lin: bool = False, need=None, roles: int = 1):
    import nvrtc
    need = None if need is None else tuple(sorted(int(k) for k in need))
    key = (dbl, float(t_max), bool(v3), bool(alt_lin), need, V1_F32, int(roles), torch.cuda.current_device())
    if key not in _K:
        src = make_source(dbl, t_max, v3, alt_lin, need, roles)
        opts = ["-std=c++17", "--fmad=false"]
        _K[key] = (nvrtc.load(src, "obs_step", opts), nvrtc.load(src, "obs_note", opts),
                   nvrtc.load(src, "obs_note_d", opts))
    return _K[key]


class FusedObs:
    """`obs_v2.BatchState` 하나에 붙는다.  상태 텐서는 **그쪽 것을 그대로** 쓴다.

    `obs_v3.BatchState` (`bs.version == 3`) 면 v3 커널 (389 칸, v3 누적 상태 10 개를 더 받는다).
    """

    BLOCK = 128

    def __init__(self, bs, need=None) -> None:
        """`need` -- 읽는 출력 칸 번호 (None = 전부).  주면 다른 칸은 계산도 쓰기도 안 한다 (판 9 는 389 칸 중 일부만 모은다)."""
        if bs.device.type != "cuda":
            raise RuntimeError("fused_obs 는 cuda 전용이다")
        if abs(bs.dt - 0.05) > 1e-12 or abs(bs._v1.dt - 0.05) > 1e-12:
            raise ValueError("fused_obs 는 dt 0.05 만 옮겼다")
        if bs._v1.dtype != torch.float64 or bs._v1.hist_dtype != torch.float64:
            raise ValueError("fused_obs: 안의 v1 은 float64 여야 한다 (obs_v2 규약)")
        if bs.dtype not in (torch.float32, torch.float64):
            raise ValueError(bs.dtype)
        self.bs = bs
        self.need, self.roles = need, roles_for(bs.n)
        self.dbl = bs.dtype == torch.float64
        self.v3 = int(getattr(bs, "version", 2)) == 3
        self.dim = int(bs.dim)
        self.k_step, self.k_note, self.k_note_d = _kernels(self.dbl, bs.t_max, self.v3,
                                                           bool(getattr(bs, "alt_linear", False)), need, self.roles)
        self._null = torch.zeros(0, device=bs.device)
        self._term = torch.zeros(bs.n, self.dim, device=bs.device, dtype=torch.float32)
        for t in self._state():
            if not t.is_contiguous():
                raise ValueError("fused_obs: 상태 텐서가 연속이 아니다")

    def _state(self) -> list:
        b, v = self.bs, self.bs._v1
        return [b.dmg, b.track, b.hit, b.alt_cmd, b.steps, b.first, b.has_pos, b.has_cmd,
                b.new_episode, b.prev_pos, b.now, b.cmd, b.prev_rot, b.prev_vel, b.rate,
                b.acc, b.hist, b.mem,
                v.dmg, v.track, v.opp_turn, v.own_turn, v.opp_accel, v.ata_rate, v.prev_ata,
                v.prev_speed_opp, v.yaw_own, v.yaw_opp, v.yaw_n, v.steps, v.first, v.has_pos,
                v.has_cmd, v.new_episode, v.prev_pos, v.now, v.cmd] + (
                    [b.clock, b.lmem, b.lmem_w, b.los_turn, b.prev_az, b.opp_hist, b.prev_phi,
                     b.prev_p, b.prev_s, b.v0] if self.v3 else [])

    def _grid(self):
        return ((self.bs.n + self.BLOCK - 1) // self.BLOCK, 1, 1)

    def _f32(self, S):
        """서버 9 값 x 2.  torch 판과 같이 **BatchState dtype 으로** 읽는다 (`_prep`)."""
        return S.reshape(-1, 18).to(self.bs.dtype).contiguous()

    def __call__(self, S, done=None, S_term=None, out=None, term=None, round16=False,
                 term_done_only=False):
        """`bs(S)` (그리고 선택으로 부트스트랩 관측) 을 한 커널로.

        `done` 이 있으면 관측 전에 `bs.reset(done)`.  `S_term` 이 있으면 **reset 전 상태로**
        `S_term` 의 관측을 따로 낸다 (상태는 안 바뀐다) -- 돌려주는 것은 `(out, term)`.

        `out`/`term` 을 주면 `bs._out`/내부 버퍼 대신 **그 텐서의 앞 ODIM 열**에 바로 쓴다
        (fp32, 행 연속 -- 폭이 더 넓은 스택이어도 된다).  `round16` 이면 fp16 으로 반올림해
        쓴다 (`x.to(float16)` 과 같은 값) -- `GpuVec` 이 스택 복사 + 반올림 왕복을 건너뛴다.
        `term_done_only` 면 부트스트랩 관측을 **끝난 판(done) 행에만** 쓴다 (다른 행은 그대로 둔다).
        """
        bs = self.bs
        S = self._f32(S)
        St = self._f32(S_term) if S_term is not None else self._null
        dn = done.reshape(bs.n).to(torch.bool).contiguous() if done is not None else self._null
        o = bs._out if out is None else out
        t = (self._term if term is None else term) if S_term is not None else self._null
        for x in (o, t):
            if x.numel() and (x.dtype != torch.float32 or x.stride(1) != 1 or x.shape[0] != bs.n
                              or x.shape[1] < self.dim):
                raise ValueError(f"fused_obs 출력은 (n, >={self.dim}) fp32 행 연속이어야 한다")
        self.k_step(grid=((bs.n + 31) // 32, 1, 1), block=(32 * self.roles, 1, 1),
                    args=[bs.n, S, St, dn, o, t, o.stride(0), t.stride(0) if t.numel() else 0,
                          int(bool(round16)), int(bool(term_done_only)), *self._state()])
        return (o, t) if S_term is not None else o

    def note_deltas(self, dh, dv, mask=None) -> None:
        """연속 행동 -- 기수 [deg] · 속도 [kt] 델타 (`obs_v2.BatchState.note_deltas` 와 같다)."""
        bs = self.bs
        dt = torch.float64 if self.dbl else torch.float32
        a = dh.to(dt).reshape(bs.n).contiguous()
        b = dv.to(dt).reshape(bs.n).contiguous()
        m = mask.reshape(bs.n).to(torch.bool).contiguous() if mask is not None else self._null
        self.k_note_d(grid=self._grid(), block=(self.BLOCK, 1, 1), args=[bs.n, a, b, m, *self._state()])

    def note_action(self, action, mask=None) -> None:
        bs = self.bs
        a = torch.as_tensor(action, device=bs.device, dtype=torch.int64).reshape(bs.n).contiguous()
        m = mask.reshape(bs.n).to(torch.bool).contiguous() if mask is not None else self._null
        self.k_note(grid=self._grid(), block=(self.BLOCK, 1, 1), args=[bs.n, a, m, *self._state()])

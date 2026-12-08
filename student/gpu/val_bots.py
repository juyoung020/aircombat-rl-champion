"""룰베이스 봇 bt2 · bt3 · bt4 (`script_bots.BatchBT2`) 한 스텝을 CUDA 커널 하나로 (NVRTC, `--fmad=false`).

판 하나 = 스레드 하나, 계산은 fp64 (원본과 같다).  상수 · 강하 값 표 · 지문 표는 CPU 원본 모듈 (`my_bt2` · `my_bt3` ·
`my_bt4`) 에서 읽어 소스를 만든다 -- 원본을 고치면 커널이 따라온다.  상태는 `BatchBT2` 의 텐서를 그대로 쓴다
(갠틀릿의 되돌리기 · 리셋이 그대로 닿는다).

torch 판 (inductor) 과 같게 맞춘 것: 스칼라 나누기 = 역수 곱, `x ** 2` = `x * x`, 파이썬 수 두 개의 `where` 는
fp32 로 내렸다가 넓힘 (기본 dtype), `minimum` · `clamp` 는 NaN 을 퍼뜨린다.
지문 k-NN 은 그 스텝에 부류를 가르는 판만 그 스레드에서 표 전체를 훑는다 (스텝 8 초 · 20 초에 한 번씩).
거리 합 순서가 Triton (나무 합) 과 달라 같은 거리 끝자리에서만 이웃이 바뀔 수 있다 -- 판 단위 대조 (`--ref`) 로 확인.
"""
from __future__ import annotations

import torch

from gpu import nvrtc
from gpu import script_bots as SB

_K: dict = {}


def _d(x) -> str:
    return repr(float(x))


def _src(b: "SB.BatchBT2") -> str:
    M, B2 = b.M, SB.B2
    D = M.Dive
    fz = lambda x: f"((double)(float){_d(x)})"          # noqa: E731 -- 파이썬 수 둘의 where (fp32 로 내림)
    c = dict(
        FT=_d(M.FT), IFT=_d(1.0 / M.FT), IKTB2=_d(1.0 / B2.KT_TO_MS), IMUZB2=_d(1.0 / B2.MUZZLE_MS),
        IMUZ=_d(1.0 / M.MUZZLE_MS), LATE_GAIN=_d(B2.LATE_GAIN), LATE_FROM=_d(B2.LATE_FROM_S),
        TCLS=_d(M.T_CLASSIFY_S), TREC=_d(M.T_RECHECK_S), NCLS8=str(int(M.T_CLASSIFY_S)), NROWS=str(b.n_rows),
        FAMILY_MAX=_d(M.FAMILY_MAX_M), WIN_SHARE=_d(M.WIN_SHARE), PASS_R=_d(M.PASS_RANGE_M),
        OUT_NEAR=_d(M.OUT_NEAR_M), OUT_FREE=_d(M.OUT_FREE_DEG), OUT_LIM_F=fz(M.OUT_LIMIT_DEG),
        DHM_F=fz(M.D_HEADING_MAX), DHM=_d(M.D_HEADING_MAX), OUT_DEAD=_d(M.OUT_DEAD_DEG), HOLD=_d(M.HOLD),
        V_OUT=_d(M.V_OUT_KT), DSM=_d(M.D_SPEED_MAX), DSP_F=fz(M.D_SPEED_MAX), DSN_F=fz(-M.D_SPEED_MAX),
        SIDE_LOCK=_d(M.SIDE_LOCK_M), OPEN_BETA=_d(M.OPEN_BETA_DEG), OPEN_GAIN=_d(M.OPEN_GAIN),
        OPEN_V=_d(M.OPEN_V_KT), LEVEL_GAIN=_d(M.LEVEL_GAIN), LEVEL_V=_d(M.LEVEL_V_KT), BANK_MAX=_d(M.BANK_MAX_DEG),
        ROLL=_d(M.ROLLOVER_DEG), G_ALT=_d(M.GUARD_ALT_FT), G_FLOOR=_d(M.GUARD_FLOOR_FT),
        IG_SPAN=_d(1.0 / (M.GUARD_ALT_FT - M.GUARD_FLOOR_FT)),
        HOLD20=_d(D.HOLD_S * 20), PHI_WIND=_d(D.PHI_WIND), PHI_PUSH=_d(D.PHI_PUSH), PHI_OVER=_d(D.PHI_OVER),
        PHI_DONE=_d(D.PHI_DONE), NCLS=str(b.n_cls), NPK=str(len(SB.PKEYS)),
        AUTO="1" if b.forced == "auto" else "0",
        FORCED=str(int(M.FORCED[b.forced])) if b.forced != "auto" else "0",
        LVL1=str(int(M.FORCED["level"])), SURE=str(int(M.FORCED.get("level_sure", -1))),
        HAS_KV="1" if b.has_kv else "0", K1=str(b.knn1.k), K2=str(b.knn2.k),
        N1=str(b.knn1.X.shape[0]), D1=str(b.knn1.X.shape[1]), N2=str(b.knn2.X.shape[0]), D2=str(b.knn2.X.shape[1]),
        I20=_d(1.0 / 20.0), I200=_d(1.0 / 200.0), I250=_d(1.0 / 250.0),
        PI=_d(3.141592653589793), TWOPI=_d(2.0 * 3.141592653589793), DEG=_d(SB.DEG),
    )
    xs, ys = list(M.LEVEL_RANGE_M), list(M.LEVEL_BETA_DEG)
    lv = [f"if (x <= {_d(xs[0])}) return {_d(ys[0])};", f"if (x >= {_d(xs[-1])}) return {_d(ys[-1])};"]
    for i in range(1, len(xs)):                          # 앞 구간이 이긴다
        lv.append(f"if (x <= {_d(xs[i])}) return {_d(ys[i - 1])} + {_d(ys[i] - ys[i - 1])} * "
                  f"((x - {_d(xs[i - 1])}) * {_d(1.0 / (xs[i] - xs[i - 1]))});")
    lv.append(f"return {_d(ys[-1])};")
    pk = "".join(f"#define P_{k} (pt[{i}])\n" for i, k in enumerate(SB.PKEYS))
    head = "".join(f"#define {k} ({v})\n" for k, v in c.items()) + pk
    return head + r"""
typedef long long ll;
__device__ __forceinline__ double nanmin(double a, double b) { return (a != a || b != b) ? (a + b) : (a < b ? a : b); }
__device__ __forceinline__ double nanmax(double a, double b) { return (a != a || b != b) ? (a + b) : (a > b ? a : b); }
__device__ __forceinline__ double cmax(double x, double hi) { return nanmin(x, hi); }      // clamp(max=)
__device__ __forceinline__ double cmin(double x, double lo) { return nanmax(x, lo); }      // clamp(min=)
__device__ __forceinline__ double clip(double v, double lo, double hi) { v = v < lo ? lo : v; return v > hi ? hi : v; }
__device__ __forceinline__ double wrapa(double a) {
    double m = fmod(a + PI, TWOPI);
    if (m != 0.0 && m < 0.0) m = m + TWOPI;
    return m - PI;
}
__device__ __forceinline__ double sgn(bool c) { return c ? 1.0 : -1.0; }
__device__ __forceinline__ double or_hold(double v) { return v == 0.0 ? HOLD : v; }
__device__ double level_beta(double x) { """ + " ".join(lv) + r""" }
__device__ __forceinline__ double interp2(double x0, double x1, double y0, double y1, double x) {
    double t = (x - x0) / (x1 - x0);
    double seg = y0 + (y1 - y0) * t;
    double o = x >= x1 ? y1 : seg;
    return x <= x0 ? y0 : o;
}
__device__ __forceinline__ double pred_bottom(double h_ft, double hdot, double bank, double t) {
    double late = 1.0 + LATE_GAIN * cmin(t - LATE_FROM, 0.0);
    double loss = hdot >= 0.0 ? 0.0 : cmin(0.0096 * hdot * hdot - 0.16 * fabs(hdot), 0.0);
    return h_ft - loss * late - fabs(cmax(hdot, 0.0)) * fabs(bank) * I200;
}
// 가까운 K 개 (같은 거리면 앞 번호) 의 번호
template <int N, int DIM, int K>
__device__ void knn(const double* q, const double* __restrict__ X, ll* idx) {
    double bd[K];
    int bi[K];
#pragma unroll
    for (int j = 0; j < K; ++j) { bd[j] = __longlong_as_double(0x7ff0000000000000LL); bi[j] = 0; }
    for (int r = 0; r < N; ++r) {
        const double* x = X + (ll)r * DIM;
        double d = 0.0;
        for (int c = 0; c < DIM; ++c) { double df = x[c] - q[c]; d = d + df * df; }
        if (!(d < bd[K - 1])) continue;
#pragma unroll
        for (int j = K - 1; j > 0; --j) {          // 오름차순 끼워 넣기 (같으면 앞 번호가 남는다)
            if (d < bd[j - 1]) { bd[j] = bd[j - 1]; bi[j] = bi[j - 1]; }
            else if (d < bd[j]) { bd[j] = d; bi[j] = r; }
        }
        if (d < bd[0]) { bd[0] = d; bi[0] = r; }
    }
#pragma unroll
    for (int j = 0; j < K; ++j) idx[j] = bi[j];
}

struct St {
    ll *tactic, *pidx; double* side; bool* passed; ll* mode; bool *dived, *rechecked, *fresh;
    double *s0, *v0, *lpsi, *turned, *rows; ll* nrows; bool* aim_set; double *aim, *wside, *d_s;
    ll *d_phase, *d_k, *d_kh; bool* d_over; ll *idx1, *idx2;
};

extern "C" __global__ void bot_step(int n, const float* __restrict__ S, int sstride, const int* __restrict__ nstep,
                                    float* __restrict__ out, int ostride, const double* __restrict__ ptab,
                                    const double* __restrict__ W1, const double* __restrict__ X1,
                                    const ll* __restrict__ y1, const double* __restrict__ sd2,
                                    const double* __restrict__ X2, const double* __restrict__ y2,
                                    ll* tactic, ll* pidx, double* side, bool* passed, ll* mode, bool* dived,
                                    bool* rechecked, bool* fresh, double* s0, double* v0, double* lpsi, double* turned,
                                    double* rows_, ll* nrows, bool* aim_set, double* aim_, double* wside, double* d_s,
                                    ll* d_phase, ll* d_k, ll* d_kh, bool* d_over, ll* idx1, ll* idx2) {
    St s = {tactic, pidx, side, passed, mode, dived, rechecked, fresh, s0, v0, lpsi, turned, rows_, nrows, aim_set,
            aim_, wside, d_s, d_phase, d_k, d_kh, d_over, idx1, idx2};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* fs = S + (ll)i * sstride;            // 좌석 0 = 상대 (foe), 좌석 1 = 봇 (me)
    double fo[9], me[9];
    for (int c = 0; c < 9; ++c) { fo[c] = (double)fs[c]; me[c] = (double)fs[9 + c]; }
    ll k = (ll)nstep[i] + 1;
    double* rows = s.rows + (ll)i * NROWS * 4;
    double* aim = s.aim + (ll)i * 4;
    if (k == 1) {                                      // reset
        s.tactic[i] = 0; s.pidx[i] = 0; s.side[i] = 0.0; s.passed[i] = false; s.mode[i] = 0; s.dived[i] = false;
        s.rechecked[i] = false; s.fresh[i] = true; s.s0[i] = 0.0; s.v0[i] = 0.0; s.lpsi[i] = 0.0; s.turned[i] = 0.0;
        for (int j = 0; j < NROWS * 4; ++j) rows[j] = 0.0;
        s.nrows[i] = 0; s.aim_set[i] = false; for (int j = 0; j < 4; ++j) aim[j] = 0.0;
        s.d_s[i] = 0.0; s.d_phase[i] = 0; s.d_k[i] = 0; s.d_kh[i] = 0; s.d_over[i] = false; s.wside[i] = 1.0;
    }
    const int X_ = 0, Y_ = 1, H_ = 2, PHI_ = 3, TH_ = 4, PSI_ = 5, VX_ = 6, VY_ = 7, VZ_ = 8;
    double t = (double)k * I20;
    // --- 서두 기록 ---
    double v_foe = sqrt(fo[VX_] * fo[VX_] + fo[VY_] * fo[VY_] + fo[VZ_] * fo[VZ_]) * IKTB2;
    if (s.fresh[i]) {
        s.s0[i] = sgn(wrapa(atan2(me[X_] - fo[X_], me[Y_] - fo[Y_]) - fo[PSI_]) >= 0.0);
        s.v0[i] = v_foe; s.lpsi[i] = fo[PSI_];
    }
    s.fresh[i] = false;
    s.turned[i] = s.turned[i] + wrapa(fo[PSI_] - s.lpsi[i]);
    s.lpsi[i] = fo[PSI_];
    {
        ll idx = k / 20 - 1;                           // k >= 1 -- floor 와 같다
        bool rec = (k % 20 == 0) && (idx == s.nrows[i]) && (idx < NROWS);
        if (rec) {
            double s0 = s.s0[i];
            rows[idx * 4 + 0] = s0 * (s.turned[i] * DEG);
            rows[idx * 4 + 1] = v_foe - s.v0[i];
            rows[idx * 4 + 2] = s0 * (fo[PHI_] * DEG);
            rows[idx * 4 + 3] = fo[H_] * IFT - 20000.0;
            s.nrows[i] += 1;
        }
    }
    // geometry(me, fo)
    double dx = fo[X_] - me[X_], dy = fo[Y_] - me[Y_], dz = fo[H_] - me[H_];
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double rvx = fo[VX_] - me[VX_], rvy = fo[VY_] - me[VY_], rvz = fo[VZ_] - me[VZ_];
    double tof = r * IMUZB2;
    double bearing = wrapa(atan2(dx, dy) - me[PSI_]);
    double lead = wrapa(atan2(dx + rvx * tof, dy + rvy * tof) - me[PSI_]);
    double r_dot = (dx * rvx + dy * rvy + dz * rvz) / cmin(r, 1e-6);
    double v_kt = sqrt(me[VX_] * me[VX_] + me[VY_] * me[VY_] + me[VZ_] * me[VZ_]) * IKTB2;
    double h_ft = me[H_] * IFT, hdot = me[VZ_] * IFT;
    double lead_d = lead * DEG;
    // --- 3. 부류 가르기 ---
    bool cls_now = (s.tactic[i] == 0) && (t >= TCLS);
    ll c1 = FORCED;
#if AUTO
    c1 = 0;
    if (cls_now && s.nrows[i] >= NCLS8) {
        double x[NCLS8 * 4], q[D1];
        for (int j = 0; j < NCLS8 * 4; ++j) x[j] = rows[j];
        for (int c = 0; c < D1; ++c) { double a = 0.0; for (int j = 0; j < NCLS8 * 4; ++j) a = a + x[j] * W1[j * D1 + c]; q[c] = a; }
        ll* id = s.idx1 + (ll)i * K1;
        knn<N1, D1, K1>(q, X1, id);
        ll best = -1, bs = 0;
        for (int cc = 0; cc < NCLS; ++cc) {
            ll v = 0; for (int j = 0; j < K1; ++j) v += (y1[id[j]] == cc);
            ll sc = v * (NCLS + 1) - cc;
            if (best < 0 || sc > bs) { best = cc; bs = sc; }
        }
        c1 = best;
    }
#endif
    bool lvl = (c1 == LVL1) || (c1 == SURE);
    if (cls_now) { s.tactic[i] = lvl ? 2 : 1; if (!lvl) s.pidx[i] = c1; if (c1 == SURE) s.rechecked[i] = true; }
    bool rc = (s.tactic[i] == 2) && !s.rechecked[i] && (t >= TREC) && AUTO;
    if (rc) s.rechecked[i] = true;
    bool far_ = rc && (r > FAMILY_MAX);
    if (far_) { s.tactic[i] = 1; s.side[i] = 0.0; }
#if AUTO
    if (rc && !far_ && s.nrows[i] >= NROWS) {
        double q[D2];
        for (int j = 0; j < D2; ++j) q[j] = rows[j] / sd2[j];
        ll* id = s.idx2 + (ll)i * K2;
        knn<N2, D2, K2>(q, X2, id);
        double a = 0.0; for (int j = 0; j < K2; ++j) a = a + y2[id[j]];
        if (!(a / (double)K2 > WIN_SHARE)) s.tactic[i] = 3;
    }
#endif
    if ((r < PASS_R) && (r_dot > 0.0)) s.passed[i] = true;
    ll tac = s.tactic[i]; bool pas = s.passed[i];
    const double* pt = ptab + s.pidx[i] * NPK;
    // --- 1. 이탈 ---
    bool b_out = pas || tac == 3;
    double err = wrapa(bearing + PI) * DEG;
    double lim = ((r > OUT_NEAR) || (fabs(err) < OUT_FREE)) ? OUT_LIM_F : DHM_F;
    if (tac == 3 && !pas && fabs(err) > OUT_FREE) lim = DHM;
    if (fabs(err) < OUT_DEAD) err = 0.0;
    double h = or_hold(clip(err, -lim, lim));
    double v = v_kt < V_OUT ? DSP_F : DSN_F;
    bool need = !b_out && ((s.side[i] == 0.0) || ((r > SIDE_LOCK) && tac == 2));
    if (need) s.side[i] = sgn(wrapa(atan2(me[X_] - fo[X_], me[Y_] - fo[Y_]) - fo[PSI_]) >= 0.0);
    double sd = s.side[i];
    // --- 2. 서두 ---
    if (!b_out && tac == 0) {
        h = clip((lead_d - sd * OPEN_BETA) * OPEN_GAIN, -DHM, DHM);
        v = v_kt < OPEN_V ? DSP_F : DSN_F;
    }
    // --- 5. 수평 접근 ---
    if (!b_out && tac == 2) {
        double e_l = lead_d - sd * level_beta(r);
        h = clip(e_l * LEVEL_GAIN, -DHM, DHM);
        v = v_kt < LEVEL_V ? DSP_F : DSN_F;
    }
    // --- 4. 강하 접근 ---
    bool b_dv = !b_out && tac == 1;
    bool m_in = b_dv && (s.mode[i] == 0);
    double t_go = (r - P_r_bottom) / cmin(-r_dot, 150.0);
    double sg = sgn(lead >= 0.0);
    bool v_ok = (P_v_lo <= v_kt) && (v_kt <= P_v_hi + clip((t - 14.0) * 2.5, 0.0, 12.0));
    bool bank_ok = me[PHI_] * DEG * sg > -15.0;
    bool enter = m_in && !s.dived[i] && (r_dot < 0.0) && (t >= P_t_min) && v_ok && bank_ok
                 && (P_t_dive - P_t_late <= t_go) && (t_go <= P_t_dive);
    double beta = interp2(P_r_dive, P_r_far, P_b_dive, P_b_far, r);
    double cmd = clip((lead_d - sd * beta) * P_gain, -DHM, DHM);
    if (!s.dived[i] && (t_go < P_t_dive + 2.0) && (cmd * sg < -1.0)) cmd = -1.0 * sg;
    if (m_in && !enter) { h = cmd; v = v_kt < P_v_in ? DSP_F : DSN_F; }
    if (enter) { s.mode[i] = 1; s.d_s[i] = sg; s.d_phase[i] = 0; s.d_k[i] = 0; s.d_kh[i] = 0; s.d_over[i] = false; }
    bool m_dv = b_dv && (s.mode[i] == 1);
    // _dive_step
    double cmd_d; bool run;
    {
        double ds = s.d_s[i];
        double phi = me[PHI_] * DEG * ds;
        ll dk = s.d_k[i] + 1;
        double turn = DHM * ds, back = -DHM * ds;
        ll ph = s.d_phase[i], kh = s.d_kh[i]; bool over = s.d_over[i];
        ll new_ph = ph, new_k = dk, new_kh = kh; bool new_over = over;
        double o = turn; run = true;
        if (ph == 0) {
            ll kh_p = phi >= 76.0 ? kh + 1 : kh;
            new_kh = kh_p;
            if (((double)kh_p >= HOLD20) || (dk > 80)) { new_ph = 1; new_k = 0; }
        }
        if (ph == 1) {
            bool wgo = phi <= PHI_WIND;
            if (wgo) { new_ph = 2; new_k = 0; }
            bool wfail = !wgo && (dk > 50);
            if (!wgo && !wfail) o = back;
            if (wfail) run = false;
        }
        if (ph == 2) {
            bool fgo = phi > PHI_PUSH;
            if (fgo) { new_ph = 3; new_k = 0; o = back; }
            if (!fgo && dk > 40) run = false;
        }
        if (ph == 3) {
            bool ov = over || (phi > PHI_OVER);
            new_over = ov;
            bool ufail = !ov && (dk > 14);
            if (ufail) run = false;
            double hd = hdot;
            double bot = hd >= 0.0 ? h_ft : h_ft + hd * (0.35 + fabs(phi) * I200) - hd * hd * I250;
            bool ret = !ufail && ((ov && (phi >= P_phi_ret)) || (bot < P_floor));
            if (ret) { new_ph = 4; new_k = 0; }
            if (!ufail && !ret) o = back;
        }
        bool keep = (ph == 4) && (phi > PHI_DONE);
        bool done = ((ph == 4) && !keep) || (ph == 5);
        if (done) { new_ph = 5; run = false; }
        if (m_dv) { s.d_phase[i] = new_ph; s.d_k[i] = new_k; s.d_kh[i] = new_kh; s.d_over[i] = new_over; }
        cmd_d = o;
    }
    if (m_dv && run) { h = cmd_d; v = DSM; }
    if (m_dv && !run) { s.dived[i] = true; s.mode[i] = 2; }
    bool m_tr = b_dv && (s.mode[i] == 2);
    double bottom = pred_bottom(h_ft, hdot, me[PHI_] * DEG, t);
    double cap = BANK_MAX * clip((bottom - P_floor_tgt) / P_m_span, 0.0, 1.0);
    if ((h_ft > 19700.0) && (hdot > -50.0)) cap = BANK_MAX;
    // _aim_bank
    double bank_cmd;
    {
        double tf = sqrt(dx * dx + dy * dy + dz * dz) * IMUZ;
        double ax = dx + rvx * tf, ay = dy + rvy * tf, az = dz + rvz * tf;
        double e_h = wrapa(atan2(ax, ay) - me[PSI_]) * DEG;
        double e_v = (atan2(az, hypot(ax, ay)) - atan(sin(me[TH_]))) * DEG;
        bool init = !s.aim_set[i];
        double a0 = init ? e_h : aim[0], a1 = init ? e_v : aim[1];
        double a2 = init ? 0.0 : aim[2], a3 = init ? 0.0 : aim[3];
        a2 = 0.6 * a2 + 0.4 * clip((e_h - a0) * 20.0, -60.0, 60.0);
        a3 = 0.6 * a3 + 0.4 * clip((e_v - a1) * 20.0, -60.0, 60.0);
        double ahead_h = e_h + P_tau * a2, ahead_v = e_v + P_tau * a3;
        double bank = cmax(P_k_h * fabs(ahead_h), BANK_MAX);
        double up = ahead_v - P_v0;
        if (up > 0.0) bank = nanmin(bank, atan2(fabs(ahead_h) * P_w_h, up) * DEG);
        double res = sgn(ahead_h >= 0.0) * nanmin(bank, cap);
#if HAS_KV
        bool kvb = (P_kv > 0.3) && (me[H_] * IFT < 19900.0);
        double q = clip(P_kv * (ahead_v - P_v_lead), 0.0, P_q_max);
        double bank_v = acos(q / P_q_max) * DEG;
        bool flip = (fabs(ahead_h) > P_band) || (s.wside[i] == 0.0);
        double ws = flip ? sgn(ahead_h >= 0.0) : s.wside[i];
        bool same = (ahead_h >= 0.0) == (ws > 0.0);
        double bm = BANK_MAX;
        double bk = same ? nanmax(cmax(bank_v, bm), cmax(P_k_h * fabs(ahead_h), bm)) : cmax(bank_v, bm);
        if (kvb) res = ws * nanmin(bk, cmin(cap, 0.0));
        if (m_tr && kvb) s.wside[i] = ws;
#endif
        if (m_tr) { aim[0] = e_h; aim[1] = e_v; aim[2] = a2; aim[3] = a3; s.aim_set[i] = true; }
        bank_cmd = res;
    }
    if (m_tr) { h = or_hold(bank_cmd * I20); v = DSM; }
    // --- 0. 안전 ---
    double bank = me[PHI_] * DEG;
    bool roll = fabs(bank) > ROLL;
    bool not_dv = s.mode[i] != 1;
    if (not_dv && roll) h = sgn(bank > 0.0) * DHM;
    double b2 = pred_bottom(h_ft, hdot, bank, t);
    bool g = not_dv && !roll && (s.mode[i] != 2) && (b2 < G_ALT) && (hdot < 0.0);
    double capg = 3.9 * clip((b2 - G_FLOOR) * IG_SPAN, 0.0, 1.0);
    if (g) h = or_hold(clip(h, -capg, capg));
    out[(ll)i * ostride + 0] = (float)h;
    out[(ll)i * ostride + 1] = (float)v;
}
"""


class BotKernel:
    """`BatchBT2` 하나를 커널로 -- `step(S_span, nstep_span, out_span)`."""

    def __init__(self, b: "SB.BatchBT2") -> None:
        if not isinstance(b, SB.BatchBT2):
            raise TypeError(type(b))
        self.b = b
        src = _src(b)
        key = (src, torch.cuda.current_device())
        if key not in _K:
            _K[key] = nvrtc.load(src, "bot_step", ["-std=c++17", "--fmad=false"])
        self.k = _K[key]
        dev = b.device
        self.y1 = b.knn1.y.to(torch.int64).contiguous()
        self.y2 = b.knn2.y.to(torch.float64).contiguous()
        for t in (b.rows, b.aim, b.knn1.idx, b.knn2.idx):
            if not t.is_contiguous():
                raise ValueError("봇 상태가 연속이 아니다")
        self.st = [b.tactic, b.pidx, b.side, b.passed, b.mode, b.dived, b.rechecked, b.fresh, b.s0, b.v0, b.lpsi,
                   b.turned, b.rows, b.nrows, b.aim_set, b.aim, b.wside, b.d_s, b.d_phase, b.d_k, b.d_kh, b.d_over,
                   b.knn1.idx, b.knn2.idx]
        self._dev = dev

    def step(self, S, nstep, out) -> None:
        n = self.b.n
        if (S.shape[0] != n or S.dtype != torch.float32 or S.stride(2) != 1 or S.stride(1) != 9
                or nstep.dtype != torch.int32 or out.dtype != torch.float32 or out.stride(1) != 1):
            raise ValueError("봇 커널 입력 꼴")
        b = self.b
        self.k(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1),
               args=[n, S, S.stride(0), nstep, out, out.stride(0), b.ptab, b.W1, b.knn1.X, self.y1, b.sd2,
                     b.knn2.X, self.y2, *self.st])


class TorchBot:
    """커널이 없는 봇 (bt5 `script_bots.BatchBT5`) 을 `BotKernel.step` 꼴로 -- torch 연산 그대로 (그래프 녹화 가능, 동기화 없음).
    좌석 1 이 봇, 판 스텝 k = 엔진 n_step + 1 (`league._script_step` 과 같다)."""

    def __init__(self, b) -> None:
        self.b = b

    def step(self, S, nstep, out) -> None:
        o = self.b.act(S[:, 1], S[:, 0], nstep.to(torch.int64) + 1)
        out[:, 0:2].copy_(o)
        out[:, 2].zero_()

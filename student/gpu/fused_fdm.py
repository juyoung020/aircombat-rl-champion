"""`FullDynamics.step` 을 **CUDA 커널 하나**로 -- 결정 한 스텝(목표 갱신 + 물리 6 서브스텝).

torch 경로(`combat_plant.FullDynamics`)는 서브스텝 하나가 커널 1,049 개, 결정 한
스텝이 6,496 개다.  커널 하나하나가 13 만 원소짜리 elementwise 라 계산이 아니라
**메모리 왕복과 커널 사이 틈**이 시간을 먹는다.  여기서는 기체 하나를 스레드
하나가 맡아 상태를 레지스터에 올린 채 6 서브스텝을 돌고 끝에 한 번 쓴다.

    dyn = FullDynamics(n, device="cuda")          # 상태 텐서의 주인은 그대로 dyn 이다
    fused_fdm.attach(dyn)                         # dyn.step 이 커널을 부른다

## 두 층

    fused_core.py   플랜트 코어 (보조량·FLCS·터빈·공력·6-DOF·질량).  JSBSim f16 파생.
                    `F16Stick`(조종간 직접 입력) 드라이버도 거기 있다.
    이 파일         그 위에 **오토파일럿 + 목표 갱신**(`gpu/autopilot.py` 를 옮긴 것)과
                    FullDynamics 드라이버 커널.  공개판에 들어가지 않는다.

**상태는 옮기지 않는다.**  커널은 `FullDynamics` 가 이미 들고 있는 텐서(`rb.pos_ned`,
`flcs._state`, `ap._state`, `tg.*`, 플랜트 캐리 ...)를 제자리에서 읽고 쓴다.  그래서
`reset()`·`watched_tensors()`·`fdm_verify` 의 `seed()` 가 손대지 않고 그대로 돈다.
`attach` 는 인스턴스의 `step` 만 바꿔 끼운다 -- `combat_plant.py` 는 한 글자도 안 고친다.

## 식은 torch 판을 **줄 단위로** 옮겼다

비트까지 같지는 않다: torch 의 커널 경계마다 생기는 fp32 반올림, `matmul` 의 합산
순서(학습 중엔 TF32 가 켜져 있어 공력 축 합산 `vals @ axis_mat` 이 10 비트 가수로
돈다), `rtruediv` 의 역수 곱 등이 다르다.  fp64 로 한 결정 스텝 대조하면 1e-15 (상대),
`guards` 의 융합 커널 검사와 `fdm_verify --check --fused` 가 그것을 지킨다.
"""
from __future__ import annotations

import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fused_core as FC                                             # noqa: E402
from student.gpu import autopilot as AP                            # noqa: E402

DBG_KEYS = FC.DBG_KEYS
NDBG = FC.NDBG


def _ap_consts(dbl: bool) -> str:
    g = AP.AutopilotGainsT()
    c = dict(
        AP_INV_FT=1.0 / AP.FT, AP_INV_KT=1.0 / AP.KT_TO_MS,
        ALT_MIN=AP.ALT_MIN_FT, ALT_MAX=AP.ALT_MAX_FT,
        V_MIN=AP.V_MIN_KT, V_MAX=AP.V_MAX_KT, THR_CAP=AP.THROTTLE_CAP,
        K_PSI=g.k_psi, K_PSI_R=g.k_psi_r, K_PHI=g.k_phi, K_P=g.k_p, K_H=g.k_h,
        K_HD=g.k_hd, HDOT_LIM=g.hdot_limit, K_NZ=g.k_nz, K_NZI=g.k_nzi,
        I_NZ_LIM=g.i_nz_limit, THR_BIAS=g.thr_bias, K_V=g.k_v, K_VI=g.k_vi,
        I_V_LIM=g.i_v_limit, PHI_FF_LIM=math.radians(g.phi_ff_limit_deg),
        N_RESERVE=g.n_reserve, N_CLIMB_MAX=g.n_climb_max, N_STRUCT=AP.N_STRUCT,
        NM_SPD0=AP._SPD0, NM_DSPD=AP._DSPD, NM_ALT0=AP._ALT0, NM_DALT=AP._DALT,
        NM_SMAX=AP._NSPD - 1.0, NM_AMAX=AP._NALT - 1.0,
    )
    return (FC.defines(c, dbl) + FC.arr("NMAX_T", AP._N_MAX_TABLE, dbl)
            + f"#define NM_NS {AP._NSPD}\n#define NM_NA {AP._NALT}\n")


_AP = r"""
// ---------------------------------------------------------------- n_max (envelope.py)
__device__ __forceinline__ REAL n_max(REAL v_kt, REAL h_ft, int& nan_cnt) {
    REAL fs = cl((v_kt - NM_SPD0) / NM_DSPD, (REAL)0, NM_SMAX);
    REAL fa = cl((h_ft - NM_ALT0) / NM_DALT, (REAL)0, NM_AMAX);
    if (!(ISFINITE(fs) && ISFINITE(fa))) nan_cnt += 1;
    REAL ffs = FLOOR(fs), ffa = FLOOR(fa);
    long long ii = (ffs != ffs) ? 0 : (long long)ffs;
    long long jj = (ffa != ffa) ? 0 : (long long)ffa;
    if (ii < 0) ii = 0; if (ii > NM_NS - 2) ii = NM_NS - 2;
    if (jj < 0) jj = 0; if (jj > NM_NA - 2) jj = NM_NA - 2;
    REAL ts = fs - (REAL)ii, ta = fa - (REAL)jj;
    int base = (int)(jj * NM_NS + ii);
    REAL r0 = tlerp(NMAX_T[base], NMAX_T[base + 1], ts);
    REAL r1 = tlerp(NMAX_T[base + NM_NS], NMAX_T[base + NM_NS + 1], ts);
    return cmax(tlerp(r0, r1, ta), N_STRUCT);
}

// ---------------------------------------------------------------- BatchAutopilot.update
// 상태 (i_nz, i_v, nz_prev) 를 제자리 갱신하고 스틱 (aileron, elevator, rudder, throttle).
__device__ __forceinline__ void ap_update(const Core& c, const Pre& s, REAL psi_cmd, REAL v_cmd_kt,
                                          REAL alt_cmd_ft, REAL& i_nz_s, REAL& i_v_s, REAL& nz_prev,
                                          int& nan_cnt, REAL* out) {
    const REAL one = (REAL)1;
    REAL nz = -c.npz_;
    REAL ah_ft = s.h_m * AP_INV_FT;
    REAL av_kt = s.vt_ms * AP_INV_KT;
    REAL hdot_ft = s.h_dot_ms * AP_INV_FT;
    REAL alt_cmd = cl(alt_cmd_ft, ALT_MIN, ALT_MAX);
    REAL h_err = alt_cmd - ah_ft;
    REAL hdot_cmd = cl(K_H * h_err, -HDOT_LIM, HDOT_LIM);
    REAL hdot_gap = hdot_cmd - hdot_ft;
    REAL n_climb = cl(K_HD * hdot_gap, (REAL)0, N_CLIMB_MAX);
    REAL n_avail = cmin(n_max(av_kt, ah_ft, nan_cnt) - N_RESERVE, (REAL)1.05);
    REAL n_turn = cmin(n_avail - n_climb, (REAL)1.02);
    REAL mb = ACOS(one / n_turn);
    REAL psi_err = wrap_pi(psi_cmd - s.psi);
    REAL phi_cmd = cl(K_PSI * psi_err - K_PSI_R * c.r, -mb, mb);
    REAL aileron = cl(K_PHI * wrap_pi(phi_cmd - s.phi) - K_P * c.p, -one, one);
    REAL phi_ff = cmax(ABS(s.phi), PHI_FF_LIM);
    REAL nz_turn = one / cmin(COS(phi_ff), (REAL)0.1);
    REAL nz_cmd = tmin(cmin(nz_turn + K_HD * hdot_gap, -one), n_avail);
#if NZ_LAG
    REAL err = nz_cmd - nz_prev;       // 09-24 전 거동 (한 프레임 더 미룸)
#else
    REAL err = nz_cmd - nz;            // 이 서브스텝의 nz (autopilot.py 머리말)
#endif
    REAL e_dt = err * DT;
    REAL i_nz = cl(i_nz_s + e_dt, -I_NZ_LIM, I_NZ_LIM);
    REAL uu = K_NZ * err + K_NZI * i_nz;
    bool sat = ABS(uu) > one;
    i_nz_s = sat ? i_nz - e_dt : i_nz;
    REAL elevator = sat ? cl(uu, -one, one) : uu;
    REAL v_cmd = cl(v_cmd_kt, V_MIN, V_MAX);
    REAL v_err = v_cmd - av_kt;
    REAL ve_dt = v_err * DT;
    REAL i_v = cl(i_v_s + ve_dt, -I_V_LIM, I_V_LIM);
    REAL thr_raw = THR_BIAS + K_V * v_err + K_VI * i_v;
    REAL throttle = cl(thr_raw, (REAL)0, THR_CAP);
    i_v_s = (thr_raw != throttle) ? i_v - ve_dt : i_v;
#if NZ_LAG
    nz_prev = nz;                      // torch 판도 nz_lag 일 때만 갱신한다
#endif
    out[0] = aileron; out[1] = elevator; out[2] = (REAL)0; out[3] = throttle;
}

#define FDM_ARGS int N, int n_sub, int first_idx, int do_targets, CORE_ARGS, \
         REAL* __restrict__ aps, long long* __restrict__ nan_count, \
         REAL* __restrict__ psi_cmd_b, REAL* __restrict__ v_cmd_b, REAL* __restrict__ alt_cmd_b, \
         unsigned char* __restrict__ etrim_b, REAL* __restrict__ apc_b, \
         const REAL* __restrict__ acts, REAL* __restrict__ S_out, \
         const REAL* __restrict__ ovr, REAL* __restrict__ dbg
#define FDM_NAMES N, n_sub, first_idx, do_targets, CORE_NAMES, aps, nan_count, psi_cmd_b, v_cmd_b, alt_cmd_b, \
         etrim_b, apc_b, acts, S_out, ovr, dbg

// 기체 하나 (`i`) 의 결정 한 스텝 -- 장치 함수 (묶음 커널이 기체마다 부른다, `gpu/fused_phys.py`)
__device__ __forceinline__ void fdm_step_row(const int i, FDM_ARGS)
{
    CORE_PTR
    Core c;
    core_load(c, P, i, N);
    REAL i_nz_s = aps[i], i_v_s = aps[N + i], nz_prev = aps[2 * N + i];
    REAL psi_cmd = psi_cmd_b[i], v_cmd_kt = v_cmd_b[i], alt_cmd_ft = alt_cmd_b[i];
    bool etrim = etrim_b[i] != 0;
    REAL cmd[4] = {apc_b[4 * i], apc_b[4 * i + 1], apc_b[4 * i + 2], apc_b[4 * i + 3]};
    int nan_cnt = 0;

    // ---------------------------------------------------- 목표 갱신 (결정당 한 번)
    if (do_targets) {
        REAL phi_, th_, psi_;
        euler(c.qw, c.qx, c.qy, c.qz, phi_, th_, psi_);
        REAL h_ft = -c.pd / FT;
        REAL v_kt = SQRT(c.u * c.u + c.v * c.v + c.w * c.w) / KT_TO_MS;
        REAL dpsi = acts[3 * i], dv = acts[3 * i + 1], dalt = acts[3 * i + 2];
        if (dpsi != (REAL)0) psi_cmd = wrap_pi(psi_ + dpsi * DEG2RAD);
        if (dv != (REAL)0) v_cmd_kt = cl(v_kt + dv, V_MIN, V_MAX);
        if (dalt != (REAL)0) alt_cmd_ft = cl(h_ft + dalt, ALT_MIN, ALT_MAX);
    }

    #pragma unroll 1
    for (int k = 0; k < n_sub; ++k) {
        Pre s;
        core_pre(c, s, E);
        // 이번 프레임의 힘에는 **한 프레임 전** 스틱을 쓴다 (combat_plant._substep)
        REAL held[4] = {cmd[0], cmd[1], cmd[2], cmd[3]};
        if (ovr) {
            const REAL* o = ovr + ((size_t)i * n_sub + k) * 4;
            cmd[0] = o[0]; cmd[1] = o[1]; cmd[2] = o[2]; cmd[3] = o[3];
        } else {
            ap_update(c, s, psi_cmd, v_cmd_kt, alt_cmd_ft, i_nz_s, i_v_s, nz_prev, nan_cnt, cmd);
        }
        bool snap = (k == first_idx) && etrim;
        if (k == first_idx) etrim = false;
        core_post(c, s, E, held[0], held[1], held[2], held[3], snap,
                  dbg ? dbg + ((size_t)i * n_sub + k) * NDBG : 0);
    }

    core_store(c, P, i, N);
    aps[i] = i_nz_s; aps[N + i] = i_v_s; aps[2 * N + i] = nz_prev;
    psi_cmd_b[i] = psi_cmd; v_cmd_b[i] = v_cmd_kt; alt_cmd_b[i] = alt_cmd_ft;
    etrim_b[i] = etrim ? 1 : 0;
    apc_b[4 * i] = cmd[0]; apc_b[4 * i + 1] = cmd[1]; apc_b[4 * i + 2] = cmd[2]; apc_b[4 * i + 3] = cmd[3];
    if (nan_cnt) atomicAdd((unsigned long long*)nan_count, (unsigned long long)nan_cnt);
    if (S_out) core_contract(c, S_out + 9 * i);
}
"""

_AP_KERNEL = r"""
extern "C" __global__ void __launch_bounds__(128)
fdm_step(FDM_ARGS)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    fdm_step_row(i, FDM_NAMES);
}
"""


def make_source(dyn, dbl: bool) -> str:
    return dev_source(dyn, dbl) + _AP_KERNEL


def dev_source(dyn, dbl: bool) -> str:
    """코어 + 오토파일럿 + `fdm_step_row` 장치 함수 (커널 없음)."""
    lag = "#define NZ_LAG %d\n" % (1 if dyn.ap.nz_lag else 0)
    return (FC.core_source(dyn.aero, dyn.turbine, dyn.mass, dbl) + _ap_consts(dbl)
            + lag + _AP)


class FusedFDM:
    """`FullDynamics` 인스턴스 하나에 붙는다.  상태 텐서는 **그쪽 것을 그대로** 쓴다."""

    BLOCK = 128

    def __init__(self, dyn) -> None:
        FC.check_plant(dyn)
        self.dyn = dyn
        dbl = dyn.dtype == torch.float64
        # `nz_lag` 는 커널에 구워진다 (`NZ_LAG`).  나중에 모듈 플래그를 바꾸면
        # 커널과 torch 판이 갈리므로 붙일 때 값을 적어 두고 `launch` 가 확인한다.
        self._nz_lag = bool(dyn.ap.nz_lag)
        key = ("fdm", dbl, self._nz_lag, FC._mass_key(dyn.mass),
               torch.cuda.current_device())
        self.k = FC._load(key, lambda: make_source(dyn, dbl), "fdm_step")
        self.env = FC.env_tensor(dyn.rb, dyn.device, dyn.dtype)
        for t in self._state_tensors():
            if t.numel() and not t.is_contiguous():
                raise ValueError("fused_fdm: 상태 텐서가 연속이 아니다")
        self._null = torch.zeros(0, device=dyn.device, dtype=dyn.dtype)
        assert self._null.data_ptr() == 0

    def _state_tensors(self):
        d = self.dyn
        return FC.core_state(d) + (d.ap._state, d.ap.n_max._nan, d.tg.psi_cmd,
                                   d.tg.v_cmd_kt, d.tg.alt_cmd_ft, d._engine_trim,
                                   d.ap_cmd)

    def launch(self, acts, S_out, n_sub: int = 6, first_idx: int = 1,
               do_targets: bool = True, ovr=None, dbg=None) -> None:
        d = self.dyn
        if bool(d.ap.nz_lag) != self._nz_lag:
            raise RuntimeError("fused_fdm: 붙인 뒤 ap.nz_lag 가 바뀌었다 -- 다시 attach 하라")
        N = d.N
        null = self._null
        args = [N, int(n_sub), int(first_idx), 1 if do_targets else 0,
                *FC.core_state(d), self.env,
                d.ap._state, d.ap.n_max._nan, d.tg.psi_cmd, d.tg.v_cmd_kt, d.tg.alt_cmd_ft,
                d._engine_trim, d.ap_cmd,
                acts if acts is not None else null,
                S_out if S_out is not None else null,
                ovr if ovr is not None else null,
                dbg if dbg is not None else null]
        self.k(grid=((N + self.BLOCK - 1) // self.BLOCK, 1, 1),
               block=(self.BLOCK, 1, 1), args=args)

    def step(self, S, dpsi_deg, dv_kt, dalt_ft):
        """`FullDynamics.step` 과 같은 계약.  `(n, 2, 9)` 새 텐서를 돌려준다."""
        d = self.dyn
        acts = torch.stack((dpsi_deg.reshape(d.N).to(d.dtype),
                            dv_kt.reshape(d.N).to(d.dtype),
                            (dalt_ft.reshape(d.N).to(d.dtype)
                             if torch.is_tensor(dalt_ft)
                             else torch.full((d.N,), float(dalt_ft),
                                             device=d.device, dtype=d.dtype))), -1)
        out = torch.empty((d.n, 2, 9), device=d.device, dtype=d.dtype)
        self.launch(acts, out)
        return out


def attach(dyn) -> FusedFDM:
    """`dyn.step` 을 커널로 바꿔 끼운다 (인스턴스 속성).  `detach(dyn)` 로 되돌린다."""
    f = FusedFDM(dyn)
    dyn.step = f.step                  # 인스턴스 속성이 클래스 메서드를 가린다
    dyn._fused = f
    return f


def detach(dyn) -> None:
    if "step" in vars(dyn):
        del dyn.step
    dyn._fused = None

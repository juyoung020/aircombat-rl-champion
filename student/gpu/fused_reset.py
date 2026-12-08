"""`FullDynamics.reset` (판 auto-reset) 을 **CUDA 커널 하나**로 -- 끝난 기체만 일한다.

엔진은 CUDA 그래프 안에서 호스트 동기화 없이 리셋하려고 **branchless** 로 돈다: 스텝마다
**전 기체**(65,472 판 x 2)의 트림 · 계약 변환 · FCS 씨앗을 계산하고 `where(mask, 새 값, 옛 값)`
으로 고른다.  끝나는 판은 스텝당 한 줌인데 커널 수백 개가 전 기체를 훑는다 -- 시뮬 그래프 안
torch 연산의 GPU 시간 절반(스텝당 1.26 ms, 롤아웃 [학습 루프 속도] 11-8)이 이것이었다.

여기서는 기체 하나 = 스레드 하나이고 **마스크가 꺼진 스레드는 곧장 끝난다** (단 `n2norm` 은
torch 판이 전 기체를 다시 쓰므로 여기도 전 기체에 쓴다).

    dyn = FullDynamics(n, device="cuda")      # combat.load_dynamics 가 fused_fdm 과 같이 붙인다
    fused_reset.attach(dyn)                   # dyn.reset(S, mask) 가 커널을 부른다

## 식은 torch 판(`combat_plant.FullDynamics.reset`, `gym_trim.GymTrim.reset_values`,
## `rbdyn._contract_to_internal`) 을 줄 단위로 옮겼다

대기 · 교정속도는 물리 커널(`fused_core`) 의 것을 그대로 쓴다 (같은 소스에 붙인다).  `--fmad=false`.
`텐서 / 파이썬 상수` 는 torch 처럼 역수 곱으로 옮겼다.  torch 판과 다른 것은 (1) `einsum` 3 원소
합의 순서와 대기 · 교정속도 식의 끝자리 (`fused_core` 판), (2) **학습 중 torch 판은
`einsum` 이 TF32 로 돈다** (`allow_tf32=True` -- 10-2 의 "숨어 있던 정밀도 손실" 과 같은 자리) --
커널은 fp32 그대로다.  그래서 비트 동일이 아니라 fp32 허용치로 댄다: `python gpu/fused_reset.py`
(torch 판 TF32 끔 대비), `env_verify reset --check` · `step --device cuda --check`,
`combat_verify [7]`.  끄기 `AIRCOMBAT_FUSED_RESET=0`.
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fused_core as FC                                             # noqa: E402

ENABLED = os.environ.get("AIRCOMBAT_FUSED_RESET", "1") != "0"


def _consts(dyn, dbl: bool) -> str:
    from student.gpu import flcs as FL
    from student.gpu import gym_trim as GT
    from student.gpu.f16_core import MassModel
    c = dict(
        RS_G_STD=GT.G_STD_FPS2, RS_FUEL0=MassModel.FUEL0_LBS,
        RS_ELE_RANGE=FL.ELEVATOR_RANGE_RAD,
        # torch 판은 파이썬 double 로 곱한 뒤 텐서로 내린다 (`tef_control_seed`)
        RS_TEF_LO=0.349 * FL.TEF_NORM_GAIN, RS_TEF_HI=FL.TEF_HI_MACH_RAD * FL.TEF_NORM_GAIN,
        RS_TEF_VC=FL.TEF_VC_KT, RS_MACH_HI=FL.MACH_HI,
        RS_IDLE_N2=dyn.turbine.idle_n2, RS_N2_FACTOR=dyn.turbine.n2_factor,
        RS_VT0=dyn._gym_trim.vt0, RS_VT1=dyn._gym_trim.vt1,
    )
    # torch 는 `텐서 / 파이썬 상수` 를 역수 곱으로 한다 (`div_true_kernel_cuda`) -- 같은 역수
    import numpy as np
    from student.gpu.f16_core import FT, KT_TO_MS
    ft = np.float64 if dbl else np.float32
    inv = dict(RS_INV_FT=FT, RS_INV_KT=KT_TO_MS, RS_INV_ELE=FL.ELEVATOR_RANGE_RAD,
               RS_INV_G=GT.G_STD_FPS2, RS_INV_N2F=dyn.turbine.n2_factor)
    c.update({k: float(ft(1.0) / ft(v)) for k, v in inv.items()})
    return FC.defines(c, dbl) + f"#define RS_NT {dyn._gym_trim.n}\n#define RS_NC {len(GT.COLS)}\n"


_KERNEL = r"""
// 3-2-1 오일러 -> Tl2b 쿼터니언 (`rbdyn.quat_from_euler`)
__device__ __forceinline__ void quat_e(REAL phi, REAL th, REAL psi, REAL* q) {
    REAL cp = COS(phi * (REAL)0.5), sp = SIN(phi * (REAL)0.5);
    REAL ct = COS(th * (REAL)0.5), st = SIN(th * (REAL)0.5);
    REAL cy = COS(psi * (REAL)0.5), sy = SIN(psi * (REAL)0.5);
    q[0] = cp * ct * cy + sp * st * sy;
    q[1] = sp * ct * cy - cp * st * sy;
    q[2] = cp * st * cy + sp * ct * sy;
    q[3] = cp * ct * sy - sp * st * cy;
}

#define RST_ARGS int N, CORE_ARGS, \
          REAL* __restrict__ ptrim_w, REAL* __restrict__ aps, \
          REAL* __restrict__ psi_cmd_b, REAL* __restrict__ v_cmd_b, REAL* __restrict__ alt_cmd_b, \
          unsigned char* __restrict__ etrim_b, REAL* __restrict__ apc_b, \
          REAL* __restrict__ S, const unsigned char* __restrict__ mask, \
          const REAL* __restrict__ vt, const REAL* __restrict__ rows, double i_pitch0_d
#define RST_NAMES N, CORE_NAMES, ptrim_w, aps, psi_cmd_b, v_cmd_b, alt_cmd_b, etrim_b, apc_b, S, mask, vt, rows, \
          i_pitch0_d

// 기체 하나 (`i`) 의 판 리셋 -- 장치 함수 (`gpu/fused_phys.py`)
__device__ __forceinline__ void fdm_reset_row(const int i, RST_ARGS)
{
    CORE_PTR
    (void)E;
    if (mask && !mask[i >> 1]) {
        // torch 판은 전 기체의 n2norm 을 n2 에서 다시 쓴다 (`FullDynamics.reset`)
        P.n2n[i] = (P.n2[i] - RS_IDLE_N2) * RS_INV_N2F;
        return;
    }
    REAL* s = S + 9 * (size_t)i;
    const REAL x = s[0], y = s[1], h = s[2], psi = s[5];
    const REAL vx0 = s[6], vy0 = s[7], vz0 = s[8];
    // speed = |(vy, vx, -vz)|.  torch `vector_norm` 의 3 원소 합은 (0, 2) 를 먼저 더한다 --
    // 실측으로 맞춘 순서다 (20 만 개 중 불일치 0, 다른 순서는 12 % 가 1 ulp 갈린다)
    const REAL speed = SQRT((vy0 * vy0 + (-vz0) * (-vz0)) + vx0 * vx0);

    // --- 트림 표 (`GymTrim.at`): clamp -> bucketize(right=False) -> clamp(1, n-1) -> 선형
    REAL v = speed * RS_INV_FT;
    v = cl(v, RS_VT0, RS_VT1);
    int lo = 0, hi = RS_NT;                       // 첫 vt[j] >= v
    while (lo < hi) { int mid = (lo + hi) >> 1; if (vt[mid] < v) lo = mid + 1; else hi = mid; }
    int j = lo < 1 ? 1 : (lo > RS_NT - 1 ? RS_NT - 1 : lo);
    const REAL v0 = vt[j - 1], v1 = vt[j];
    const REAL w = cl((v - v0) / (v1 - v0), (REAL)0, (REAL)1);
    REAL tr[RS_NC];
    #pragma unroll
    for (int k = 0; k < RS_NC; ++k) tr[k] = rows[(j - 1) * RS_NC + k] * ((REAL)1 - w) + rows[j * RS_NC + k] * w;
    const REAL theta0 = tr[0], k_e = tr[1], alpha_n = tr[2], phi_n = tr[3], ptrim = tr[4];
    const REAL ele = tr[5], n2_0 = tr[6], thr0 = tr[7], abx = tr[8], aby = tr[9], abz = tr[10];
    const REAL npz0 = tr[11], k_phi = tr[12];

    // --- `reset_values`
    const REAL spsi = SIN(psi);
    const REAL theta = theta0 + k_e * spsi;
    const REAL alpha = alpha_n + k_e * spsi;
    const REAL phi = phi_n + k_phi * spsi;
    REAL q[4];
    quat_e(phi, theta, psi, q);
    Dcm T = dcm_l2b(q[0], q[1], q[2], q[3]);
    const REAL u0 = speed * COS(alpha), u2 = speed * SIN(alpha);
    // einsum("...ji,...j->...i", Tl2b, uvw): v_ned[i] = sum_j T[j][i] uvw[j]   (uvw[1] = 0)
    const REAL vn = (T.t[0] * u0 + T.t[3] * (REAL)0) + T.t[6] * u2;
    const REAL ve = (T.t[1] * u0 + T.t[4] * (REAL)0) + T.t[7] * u2;
    const REAL vd = (T.t[2] * u0 + T.t[5] * (REAL)0) + T.t[8] * u2;
    const REAL vx = ve, vy = vn, vz = -vd;
    const REAL v_kt = speed * RS_INV_KT;
    const REAL h_ft = h * RS_INV_FT;

    // --- FCS 씨앗
    REAL Ta, Pa, rho, a_fps;
    atmos(h_ft, Ta, Pa, rho, a_fps);
    const REAL mach0 = (speed * RS_INV_FT) / a_fps;
    const REAL vc0 = vcal_kts(mach0, Pa);
    const REAL vg0 = HYPOT(vn, ve) * RS_INV_FT;
    REAL tef = (vc0 < RS_TEF_VC) ? RS_TEF_LO : ((mach0 > RS_MACH_HI) ? RS_TEF_HI : (REAL)0);
    tef = cl(tef, (REAL)-1, (REAL)1);

    // --- 강체 (`reset_masked` <- `_contract_to_internal`): pos NED, 쿼터니언, 동체 속도
    P.pos[3 * i] = y; P.pos[3 * i + 1] = x; P.pos[3 * i + 2] = -h;
    P.quat[4 * i] = q[0]; P.quat[4 * i + 1] = q[1]; P.quat[4 * i + 2] = q[2]; P.quat[4 * i + 3] = q[3];
    // einsum("...ij,...j->...i", Tl2b, v_ned)  (v_ned 는 (vy, vx, -vz) = (vn, ve, vd))
    P.uvw[3 * i] = (T.t[0] * vn + T.t[1] * ve) + T.t[2] * vd;
    P.uvw[3 * i + 1] = (T.t[3] * vn + T.t[4] * ve) + T.t[5] * vd;
    P.uvw[3 * i + 2] = (T.t[6] * vn + T.t[7] * ve) + T.t[8] * vd;
    P.pqr[3 * i] = (REAL)0; P.pqr[3 * i + 1] = (REAL)0; P.pqr[3 * i + 2] = (REAL)0;
    P.fresh[i] = 1;

    // --- FLCS (`BatchFLCS.N_STATE_KEYS` 순서, 씨앗 있는 리셋)
    REAL* f = P.fst;
    f[0 * N + i] = (REAL)0;                         // ail_pos_norm
    f[1 * N + i] = ele * RS_INV_ELE;               // ele_pos_norm
    f[2 * N + i] = tef;                            // tef_control
    f[3 * N + i] = (REAL)0; f[4 * N + i] = (REAL)0;             // i_roll, e_roll_prev
    f[5 * N + i] = (REAL)i_pitch0_d; f[6 * N + i] = (REAL)0;   // i_pitch, e_pitch_prev
    f[7 * N + i] = (REAL)0; f[8 * N + i] = (REAL)0;             // i_yaw, e_yaw_prev
    f[9 * N + i] = alpha;                          // d_alpha
    f[10 * N + i] = (REAL)0; f[11 * N + i] = (REAL)0; f[12 * N + i] = (REAL)0;   // d_p d_q d_r
    f[13 * N + i] = npz0; f[14 * N + i] = (REAL)0;             // d_nz, d_ny
    f[15 * N + i] = mach0; f[16 * N + i] = vc0; f[17 * N + i] = vg0;

    // --- 오토파일럿 적분기 · 목표
    aps[i] = (REAL)0; aps[N + i] = (REAL)0; aps[2 * N + i] = (REAL)1;
    psi_cmd_b[i] = psi; v_cmd_b[i] = v_kt; alt_cmd_b[i] = h_ft;

    // --- 이 계층이 직접 드는 상태
    ptrim_w[i] = ptrim;
    P.n2[i] = n2_0;
    etrim_b[i] = 1;
    P.n2n[i] = (n2_0 - RS_IDLE_N2) * RS_INV_N2F;
    P.fuel[i] = RS_FUEL0;
    P.ff[i] = (REAL)0;
    P.ab[3 * i] = abx; P.ab[3 * i + 1] = aby; P.ab[3 * i + 2] = abz;
    P.wd[3 * i] = (REAL)0; P.wd[3 * i + 1] = (REAL)0; P.wd[3 * i + 2] = (REAL)0;
    P.np[3 * i] = abx * RS_INV_G; P.np[3 * i + 1] = aby * RS_INV_G; P.np[3 * i + 2] = abz * RS_INV_G;
    apc_b[4 * i] = (REAL)0; apc_b[4 * i + 1] = (REAL)0; apc_b[4 * i + 2] = (REAL)0; apc_b[4 * i + 3] = thr0;

    // --- 트림 자세 · 트림 속도를 계약에 되쓴다
    s[3] = phi; s[4] = theta; s[6] = vx; s[7] = vy; s[8] = vz;
}
"""

_RST_KERNEL = r"""
extern "C" __global__ void __launch_bounds__(128)
fdm_reset(RST_ARGS)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    fdm_reset_row(i, RST_NAMES);
}
"""


def make_source(dyn, dbl: bool) -> str:
    return dev_source(dyn, dbl) + _RST_KERNEL


def dev_source(dyn, dbl: bool, core: bool = True) -> str:
    """(코어 +) 리셋 상수 + `fdm_reset_row` 장치 함수 (커널 없음).  `core=False` = 코어를 이미 넣은 소스 뒤에."""
    return (FC.core_source(dyn.aero, dyn.turbine, dyn.mass, dbl) if core else "") + _consts(dyn, dbl) + _KERNEL


def supported(dyn) -> bool:
    """커널로 옮긴 모양인가 -- cuda, 탱크 없는 질량 모델(연료 (N,)), 우리가 아는 FLCS 키 순서."""
    from student.gpu.flcs import BatchFLCS
    return (dyn.device.type == "cuda" and dyn.fuel.ndim == 1
            and hasattr(dyn.mass, "_TAB")
            and tuple(BatchFLCS.N_STATE_KEYS) == _FLCS_KEYS)


_FLCS_KEYS = ("ail_pos_norm", "ele_pos_norm", "tef_control", "i_roll", "e_roll_prev", "i_pitch",
              "e_pitch_prev", "i_yaw", "e_yaw_prev", "d_alpha", "d_p", "d_q", "d_r", "d_nz",
              "d_ny", "d_mach", "d_vc", "d_vg")


class FusedReset:
    """`FullDynamics` 하나에 붙는다.  상태 텐서는 그쪽 것을 제자리에서 쓴다."""

    BLOCK = 128

    def __init__(self, dyn) -> None:
        if not supported(dyn):
            raise ValueError("fused_reset: 이 동역학은 옮기지 않았다")
        FC.check_plant(dyn)
        self.dyn = dyn
        dbl = dyn.dtype == torch.float64
        key = ("reset", dbl, FC._mass_key(dyn.mass), torch.cuda.current_device())
        self.k = FC._load(key, lambda: make_source(dyn, dbl), "fdm_reset")
        self.env = FC.env_tensor(dyn.rb, dyn.device, dyn.dtype)
        gt = dyn._gym_trim
        self.vt = gt.vt.contiguous()
        self.rows = gt.rows.contiguous()
        self._null = torch.zeros(0, device=dyn.device, dtype=torch.uint8)

    def reset(self, S: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """`FullDynamics.reset(S, mask)` 와 같은 계약 (`S` (n, 2, 9) 를 제자리로 고쳐 쓴다)."""
        d = self.dyn
        if S.dtype != d.dtype or not S.is_contiguous() or not S.is_cuda:
            raise ValueError("fused_reset: S 는 동역학과 같은 dtype · 디바이스의 연속 텐서여야 한다")
        m = (mask.reshape(d.n).to(torch.bool).contiguous() if mask is not None else self._null)
        N = d.N
        args = [N, *FC.core_state(d), self.env,
                d.pitch_trim, d.ap._state, d.tg.psi_cmd, d.tg.v_cmd_kt, d.tg.alt_cmd_ft,
                d._engine_trim, d.ap_cmd, S, m, self.vt, self.rows, float(d.flcs.i_pitch0)]
        self.k(grid=((N + self.BLOCK - 1) // self.BLOCK, 1, 1), block=(self.BLOCK, 1, 1),
               args=args)


def attach(dyn) -> FusedReset:
    f = FusedReset(dyn)
    dyn._torch_reset = dyn.reset
    dyn.reset = f.reset
    dyn._fused_reset = f
    return f


def detach(dyn) -> None:
    for k in ("reset", "_fused_reset", "_torch_reset"):
        if k in vars(dyn):
            delattr(dyn, k)


# =============================================================================
# 자체 검사 -- torch 판(TF32 끔) 대비, 무작위 계약 · 무작위 마스크, fp32 / fp64
# =============================================================================

def selftest(n: int = 4096, rounds: int = 3) -> int:
    import copy
    from combat_plant import FullDynamics
    fails = 0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    for dt in (torch.float64, torch.float32):
        g = torch.Generator(device="cuda").manual_seed(3)
        a = FullDynamics(n, device="cuda", dtype=dt)
        worst = {}
        for r in range(rounds):
            # 두 벌: 같은 출발 상태 (앞 라운드에서 커널이 만든 상태를 복사)
            b = copy.deepcopy(a)
            f = FusedReset(b)
            S = torch.zeros(n, 2, 9, device="cuda", dtype=dt)
            S[..., 0] = (torch.rand(n, 2, device="cuda", generator=g, dtype=dt) - 0.5) * 2000
            S[..., 1] = (torch.rand(n, 2, device="cuda", generator=g, dtype=dt) - 0.5) * 2000
            S[..., 2] = 6096.0 + (torch.rand(n, 2, device="cuda", generator=g, dtype=dt) - 0.5) * 200
            S[..., 5] = (torch.rand(n, 2, device="cuda", generator=g, dtype=dt) - 0.5) * 6.28
            spd = (300 + torch.rand(n, 2, device="cuda", generator=g, dtype=dt) * 320) * 0.514444
            S[..., 6] = spd * torch.sin(S[..., 5])
            S[..., 7] = spd * torch.cos(S[..., 5])
            mask = (torch.rand(n, device="cuda", generator=g) < (1.0 if r == 0 else 0.3))
            Sa, Sb = S.clone(), S.clone()
            a.reset(Sa, mask if r else None)
            f.reset(Sb, mask if r else None)
            pairs = [("S", Sa, Sb)]
            for k, x in zip(("pos", "uvw", "quat", "pqr", "fresh", "hu", "hp", "flcs", "n2", "n2norm",
                             "fuel", "ff", "ptrim", "ab", "wd", "np", "cgt"),
                            zip(FC.core_state(a), FC.core_state(b))):
                pairs.append((k, x[0], x[1]))
            pairs += [("ap", a.ap._state, b.ap._state), ("psi_cmd", a.tg.psi_cmd, b.tg.psi_cmd),
                      ("v_cmd", a.tg.v_cmd_kt, b.tg.v_cmd_kt), ("alt_cmd", a.tg.alt_cmd_ft, b.tg.alt_cmd_ft),
                      ("etrim", a._engine_trim, b._engine_trim), ("ap_cmd", a.ap_cmd, b.ap_cmd)]
            for k, x, y in pairs:
                if x.numel() == 0:
                    continue
                if x.dtype == torch.bool or x.dtype == torch.uint8:
                    e = float((x != y).sum())
                elif k in ("uvw", "ab", "np", "wd", "pos"):
                    # 벡터는 그 행의 크기로 잰다 -- 옆 성분 v 는 0 근처라 성분 상대오차가 뜻이 없다
                    # (u ~ 250 m/s 에서 T @ v_ned 의 소거로 남는 fp32 반올림이다)
                    nr = x.reshape(-1, x.shape[-1]).norm(dim=-1, keepdim=True) + 1.0
                    e = float(((x - y).reshape(nr.shape[0], -1).abs() / nr).max())
                else:
                    e = float(((x - y).abs() / (x.abs() + 1.0)).max())
                worst[k] = max(worst.get(k, 0.0), e)
            a = b                                                # 다음 라운드는 커널 상태에서
        tol = 1e-12 if dt == torch.float64 else 2e-5
        bad = {k: v for k, v in worst.items() if v > tol}
        top = sorted(worst.items(), key=lambda kv: -kv[1])[:4]
        print(f"융합 리셋 대 torch 판 ({'fp64' if dt == torch.float64 else 'fp32'}, TF32 끔, "
              f"{rounds} 라운드 x {n} 판, 전체 + 마스크 30 %): 최대 상대차 "
              + ", ".join(f"{k} {v:.1e}" for k, v in top)
              + f"   {'통과' if not bad else '실패 ' + str(bad)}")
        fails += int(bool(bad))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return fails


if __name__ == "__main__":
    raise SystemExit(selftest())

"""교전 판정(`combat.look_batch` + 무기 장부 + 판정)과 ace 봇을 **CUDA 커널 하나씩**으로.

시뮬 그래프에 남은 torch 연산의 큰 몫이었다 (스텝당 look_batch 2 벌 · ace_deltas · 장부 · 판정 --
커널 150 개 남짓, 65,472 판에서 약 0.6 ms).  판 하나 = 스레드 하나로 두 좌석을 한 번에 본다.

    engage(eng)                       `BatchEngine.step` 의 3)~5) 를 대신한다 (combat.py 가 부른다)
    ace_foe(S, ace_m, foe_del, foe_act, hgrid, vgrid)
                                      `GpuVec._body` 의 ace 좌석 덮기를 대신한다 (ace 판만 일한다)

**식은 torch 판을 연산 하나하나 같은 순서로 옮겼다** (`--fmad=false`, 곱·합을 따로 반올림).
삼각·역삼각·제곱근은 torch CUDA 커널과 같은 CUDA 수학 함수라, 판정에 들어가는 값이 **비트까지
같다** -- 판정 경계(원뿔각 · 사거리 · 체력 0 · 동시격추 허용치)에서 반올림이 갈려 결과가 뒤집히는 일이
없게.  `python gpu/fused_combat.py` 가 fp32 · fp64 로 torch 판과 **비트**로 댄다.
상수 · 판정 코드는 `combat.py` 에서 읽어 생성한다 (`guards` [9]).  끄기 `AIRCOMBAT_FUSED_COMBAT=0`.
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

ENABLED = os.environ.get("AIRCOMBAT_FUSED_COMBAT", "1") != "0"
_OPTS = ["-std=c++17", "--fmad=false"]
_K: dict = {}


def _lit(x: float, dbl: bool) -> str:
    import numpy as np
    if dbl:
        s = repr(float(x))
        return s if ("e" in s or "." in s or "inf" in s) else s + ".0"
    return f"{float(np.float32(x)):.9e}f"


def _source(dbl: bool) -> str:
    import combat as C
    m = dict(REAL="double" if dbl else "float",
             SQRT="sqrt" if dbl else "sqrtf", SIN="sin" if dbl else "sinf",
             COS="cos" if dbl else "cosf", ACOS="acos" if dbl else "acosf",
             ATAN2="atan2" if dbl else "atan2f", FMOD="fmod" if dbl else "fmodf")
    head = "".join(f"#define {k} {v}\n" for k, v in m.items())
    # 파이썬 상수를 텐서 연산에 쓰면 torch 는 dtype 으로 내린 값으로 계산한다 -- 같은 리터럴
    c = dict(
        PI_=math.pi, TWO_PI_=2.0 * math.pi, R2D=180.0 / math.pi,
        MUZZLE=C.MUZZLE_MS, RMIN=C.WEZ_R_MIN, RMAX=C.WEZ_R_MAX, RSPAN=C.WEZ_R_MAX - C.WEZ_R_MIN,
        AFLOOR=C.ASPECT_FLOOR, ASLOPE=1.0 - C.ASPECT_FLOOR, DT_=C.DT, TOL=C.MUTUAL_HEALTH_TOL,
        TURN=C.TURN_DEG, HALF_TURN=0.5 * C.TURN_DEG, DV=C.DV_KT, CLOSE=C.ACE_CLOSE_M,
        DALT=C.DALT_FT, HALF_DALT=0.5 * C.DALT_FT, FT_=C.FT, EPS6=1e-6,
        ACE_HOLD=1.0 if C.ACE_ALT_HOLD else 0.0,          # 12-01 ace 고도 고정 (`combat.ACE_ALT_HOLD`)
    )
    head += "".join(f"#define {k} (({m['REAL']}){_lit(v, dbl)})\n" for k, v in c.items())
    # 🔴 torch 는 `텐서 / 파이썬 상수` 를 **역수 곱**으로 한다 (`div_true_kernel_cuda`: 상수를 dtype
    # 으로 내린 뒤 1/b 를 dtype 으로 계산해 곱한다).  나눗셈으로 옮기면 끝자리가 갈린다.
    import numpy as np
    ft = np.float64 if dbl else np.float32
    inv = dict(INV_MUZZLE=C.MUZZLE_MS, INV_RSPAN=C.WEZ_R_MAX - C.WEZ_R_MIN, INV_FT=C.FT)
    head += "".join(f"#define {k} (({m['REAL']}){_lit(float(ft(1.0) / ft(v)), dbl)})\n"
                    for k, v in inv.items())
    head += (f"#define C_RUNNING {C.RUNNING}\n#define C_KILL {C.KILL}\n#define C_DIED {C.DIED}\n"
             f"#define C_MUTUAL {C.MUTUAL}\n#define C_TIMEOUT {C.TIMEOUT}\n")
    return head + _SRC


_SRC = r"""
typedef REAL R;
__device__ __forceinline__ R cl(R x, R lo, R hi) { return (x != x) ? x : (x < lo ? lo : (x > hi ? hi : x)); }
__device__ __forceinline__ R cmin(R x, R lo) { return (x != x) ? x : (x < lo ? lo : x); }
__device__ __forceinline__ R rem(R a, R b) {            // torch.remainder (부동소수)
    R m = FMOD(a, b);
    if ((m != 0) && ((b < 0) != (m < 0))) m += b;
    return m;
}
__device__ __forceinline__ R wrap_pi(R a) { return rem(a + PI_, TWO_PI_) - PI_; }

// `look_batch` 한 좌석 (me = 이 좌석, foe = 상대).  torch 판의 식 순서 그대로.
struct Look { R ata, ata_signed, ata_lead, lead_signed, aa, r, r_dot, dmg, dmg_aa, ax, ay; bool in_wez; };
__device__ __forceinline__ Look look1(const R* me, const R* foe, R cone, R drate) {
    Look L;
    R dx = foe[0] - me[0], dy = foe[1] - me[1], dz = foe[2] - me[2];
    R r = SQRT((dx * dx + dy * dy) + dz * dz);
    bool degen = r < EPS6;
    R r_safe = cmin(r, EPS6);
    R psi = me[5], theta = me[4];
    R nx = SIN(psi), ny = COS(psi), nz = SIN(theta);
    R n_norm = cmin(SQRT((nx * nx + ny * ny) + nz * nz), EPS6);
    R fpsi = foe[5], ftheta = foe[4];
    R fx = SIN(fpsi), fy = COS(fpsi), fz = SIN(ftheta);
    R f_norm = cmin(SQRT((fx * fx + fy * fy) + fz * fz), EPS6);
    R cos_ata = cl(((dx * nx + dy * ny) + dz * nz) / (r_safe * n_norm), (R)-1, (R)1);
    R ata = ACOS(cos_ata);
    R cos_aa = cl(((dx * fx + dy * fy) + dz * fz) / (r_safe * f_norm), (R)-1, (R)1);
    R aa = ACOS(cos_aa);
    R ata_signed = wrap_pi(ATAN2(dx, dy) - psi);
    R dvx = foe[6] - me[6], dvy = foe[7] - me[7], dvz = foe[8] - me[8];
    R r_dot = ((dx * dvx + dy * dvy) + dz * dvz) / r_safe;
    R tof = r_safe * INV_MUZZLE;                     // torch: r_safe / MUZZLE_MS (역수 곱)
    R ax = dx + dvx * tof, ay = dy + dvy * tof, az = dz + dvz * tof;
    R a_norm = cmin(SQRT((ax * ax + ay * ay) + az * az), EPS6);
    R cos_lead = cl(((ax * nx + ay * ny) + az * nz) / (a_norm * n_norm), (R)-1, (R)1);
    R ata_lead = ACOS(cos_lead);
    ata_lead = (a_norm <= EPS6) ? (R)0 : ata_lead;
    R lead_deg = ata_lead * R2D;
    bool in_wez = (lead_deg <= cone) & (r >= RMIN) & (r <= RMAX);
    R f_aspect = AFLOOR + ASLOPE * cmin(cos_aa, (R)0);
    const R inv_cone = (R)1 / cone;                  // torch: lead_deg / cone_deg (역수 곱)
    R dmg = ((drate * ((R)1 - lead_deg * inv_cone)) * ((R)1 - (r - RMIN) * INV_RSPAN)) * f_aspect;
    dmg = in_wez ? dmg : (R)0;
    // 대회 피해 (12-01 밤 교수님 `arena.aim_aspect_rate`): 조준 x 후방, 거리 요소 없음
    R dmg_aa = (drate * ((R)1 - lead_deg * inv_cone)) * f_aspect;
    dmg_aa = in_wez ? dmg_aa : (R)0;
    R lead_signed = wrap_pi(ATAN2(ax, ay) - psi);
    L.ata = degen ? (R)0 : ata;
    L.aa = degen ? (R)0 : aa;
    L.ata_signed = degen ? (R)0 : ata_signed;
    L.ata_lead = degen ? (R)0 : ata_lead;
    L.r_dot = degen ? (R)0 : r_dot;
    L.dmg = degen ? (R)0 : dmg;
    L.dmg_aa = degen ? (R)0 : dmg_aa;
    L.ax = degen ? (R)0 : ax;
    L.ay = degen ? (R)0 : ay;
    L.in_wez = in_wez && !degen;
    L.lead_signed = degen ? wrap_pi(-psi) : lead_signed;
    L.r = r;
    return L;
}

// `BatchEngine.step` 3)~5): 기하 -> 무기 장부 -> 판정.  판 하나 = 스레드 하나.
#define ENG_ARGS int n, const R* __restrict__ S, R* __restrict__ track, R* __restrict__ health, \
       const int* __restrict__ n_step, int timeout_steps, double cone_d, double lock_d, \
       int flat, double flat_d, \
       R* __restrict__ o_ata, R* __restrict__ o_ats, R* __restrict__ o_atl, R* __restrict__ o_lds, \
       R* __restrict__ o_aa, R* __restrict__ o_r, R* __restrict__ o_rdot, \
       unsigned char* __restrict__ o_wez, R* __restrict__ o_dmg, R* __restrict__ o_ax, \
       R* __restrict__ o_ay, R* __restrict__ o_dealt, long long* __restrict__ o_outcome, \
       unsigned char* __restrict__ o_done, R* __restrict__ o_health, R* __restrict__ o_track
#define ENG_NAMES n, S, track, health, n_step, timeout_steps, cone_d, lock_d, flat, flat_d, o_ata, o_ats, o_atl, \
       o_lds, o_aa, o_r, o_rdot, o_wez, o_dmg, o_ax, o_ay, o_dealt, o_outcome, o_done, o_health, o_track

// 판 하나 (`e`) 의 기하 · 장부 · 판정 -- 장치 함수 (`gpu/fused_phys.py`)
__device__ __forceinline__ void engage_row(const int e, ENG_ARGS)
{
    const R cone = (R)cone_d, lock = (R)lock_d;
    const R* s0 = S + 18 * (size_t)e;
    const R* s1 = s0 + 9;
    Look L[2];
    L[0] = look1(s0, s1, cone, (R)1);                      // damage_rate 기준값 DAMAGE_RATE = 1
    L[1] = look1(s1, s0, cone, (R)1);
    R dealt[2];
    for (int k = 0; k < 2; ++k) {
        size_t j = 2 * (size_t)e + k;
        o_ata[j] = L[k].ata; o_ats[j] = L[k].ata_signed; o_atl[j] = L[k].ata_lead;
        o_lds[j] = L[k].lead_signed; o_aa[j] = L[k].aa; o_r[j] = L[k].r; o_rdot[j] = L[k].r_dot;
        o_wez[j] = L[k].in_wez ? 1 : 0; o_dmg[j] = L[k].dmg; o_ax[j] = L[k].ax; o_ay[j] = L[k].ay;
        // 4) 무기 장부
        R tr = L[k].in_wez ? (track[j] + DT_) : (R)0;
        track[j] = tr;
        o_track[j] = tr;
        // flat: 0 = 3 요소 (원본 엔진) · 1 = 고정 flat_d (학습 0.33) · 2 = 대회 조준 x 후방
        R rate = (flat == 1) ? (R)flat_d : ((flat == 2) ? L[k].dmg_aa : L[k].dmg);
        bool firing = L[k].in_wez & (tr >= lock);
        dealt[k] = firing ? (rate * DT_) : (R)0;
        o_dealt[j] = dealt[k];
    }
    // 내가 입힌 피해는 **상대** 체력에서 깎인다
    R h0 = cmin(health[2 * (size_t)e] - dealt[1], (R)0);
    R h1 = cmin(health[2 * (size_t)e + 1] - dealt[0], (R)0);
    health[2 * (size_t)e] = h0; health[2 * (size_t)e + 1] = h1;
    o_health[2 * (size_t)e] = h0; o_health[2 * (size_t)e + 1] = h1;
    // 5) 판정 (combat.py 의 where 사슬과 같은 순서 -- 나중 것이 앞을 덮는다)
    bool dead_own = h0 <= (R)0, dead_foe = h1 <= (R)0;
    long long oc = C_RUNNING;
    if (n_step[e] >= timeout_steps) oc = C_TIMEOUT;
    if (dead_own & !dead_foe) oc = (h1 <= TOL) ? C_MUTUAL : C_DIED;
    if (dead_foe & !dead_own) oc = (h0 <= TOL) ? C_MUTUAL : C_KILL;
    if (dead_foe & dead_own) oc = C_MUTUAL;
    o_outcome[e] = oc;
    o_done[e] = (oc != C_RUNNING) ? 1 : 0;
}

extern "C" __global__ void __launch_bounds__(128)
engage(ENG_ARGS)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    engage_row(e, ENG_NAMES);
}

// ace 좌석 덮기 (`GpuVec._body` 의 `_ace_graph`): ace 판만 좌석 1 의 ace 델타를 새로 내고,
// 전 판의 상대 행동 인덱스를 델타에서 되찾는다 (`_deltas_to_index`, 가장 가까운 칸 · 첫 칸 우선).
extern "C" __global__ void __launch_bounds__(128)
ace_foe(int n, const R* __restrict__ S, const unsigned char* __restrict__ ace_m,
        R* __restrict__ foe_del, long long* __restrict__ foe_act,
        const R* __restrict__ hg, const R* __restrict__ vg)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    R* d = foe_del + 3 * (size_t)e;
    if (ace_m[e]) {
        const R* s0 = S + 18 * (size_t)e;
        const R* s1 = s0 + 9;
        Look L = look1(s1, s0, (R)30, (R)1);           // 좌석 1 이 좌석 0 을 본다 (원뿔각은 안 쓴다)
        R want = (L.lead_signed * R2D) * (R)4;
        R turn = (want > HALF_TURN) ? ((R)0 + TURN) : ((want < -HALF_TURN) ? ((R)0 - TURN) : (R)0);
        R dv = (L.r > CLOSE) ? DV : (((L.r_dot > (R)-20) & (L.r > (R)400)) ? (R)0 : -DV);
        R h_me = s1[2] * INV_FT, h_foe = s0[2] * INV_FT;     // torch: S[..., IH] / FT
        R wa = (h_foe - h_me) * (R)2;
        R dalt = (wa > HALF_DALT) ? ((R)0 + DALT) : ((wa < -HALF_DALT) ? ((R)0 - DALT) : (R)0);
        if (ACE_HOLD != (R)0) dalt = (R)0;
        d[0] = turn; d[1] = dv; d[2] = dalt;
    }
    R d0 = d[0], d1 = d[1];
    int ih = 0, iv = 0;
    R bh = fabs(d0 - hg[0]), bv = fabs(d1 - vg[0]);
    for (int k = 1; k < 3; ++k) {
        R x = fabs(d0 - hg[k]); if (x < bh) { bh = x; ih = k; }
        R y = fabs(d1 - vg[k]); if (y < bv) { bv = y; iv = k; }
    }
    foe_act[e] = (long long)(ih * 3 + iv);
}
"""


def _kern(dbl: bool, name: str):
    import nvrtc
    key = (dbl, name, torch.cuda.current_device())
    if key not in _K:
        _K[key] = nvrtc.load(_source(dbl), name, _OPTS)
    return _K[key]


def supported(eng) -> bool:
    return (eng.device.type == "cuda" and eng.dtype in (torch.float32, torch.float64)
            and eng.S.is_contiguous() and eng.n_step.dtype == torch.int32)


def engage(eng):
    """`BatchEngine.step` 의 기하 · 장부 · 판정.  `(eng dict, done, outcome, health 사본,
    track 사본, dealt)` 를 돌려준다 (torch 판과 같은 모양 · dtype, 새 텐서)."""
    n, dt, dev = eng.n, eng.dtype, eng.device
    f = dict(device=dev, dtype=dt)
    keys = ("ata", "ata_signed", "ata_lead", "lead_signed", "aa", "r", "r_dot")
    out = {k: torch.empty(n, 2, **f) for k in keys}
    in_wez = torch.empty(n, 2, device=dev, dtype=torch.bool)
    dmg, ax, ay, dealt = (torch.empty(n, 2, **f) for _ in range(4))
    outcome = torch.empty(n, device=dev, dtype=torch.int64)
    done = torch.empty(n, device=dev, dtype=torch.bool)
    hc, tc = torch.empty(n, 2, **f), torch.empty(n, 2, **f)
    flat = eng.flat_damage is not None
    k = _kern(dt == torch.float64, "engage")
    k(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1),
      args=[n, eng.S, eng.track, eng.health, eng.n_step, int(eng._timeout_steps),
            float(eng.cone_deg), float(eng.track_lock), (2 if getattr(eng, 'aim_aspect', False) else (1 if eng.flat_damage is not None else 0)),
            float(eng.flat_damage) if flat else 0.0,
            *[out[k_] for k_ in keys], in_wez, dmg, ax, ay, dealt, outcome, done, hc, tc])
    eng_d = dict(ata=out["ata"], ata_signed=out["ata_signed"], ata_lead=out["ata_lead"],
                 lead_signed=out["lead_signed"], aa=out["aa"], r=out["r"], r_dot=out["r_dot"],
                 in_wez=in_wez, damage_rate=dmg, aim_dx=ax, aim_dy=ay)
    return eng_d, done, outcome, hc, tc, dealt


def ace_foe(S, ace_m, foe_del, foe_act, hgrid, vgrid) -> None:
    """ace 판(`ace_m`)의 좌석 1 델타를 `foe_del` 에 쓰고, 전 판의 `foe_act` 를 델타에서 낸다."""
    n = S.shape[0]
    k = _kern(S.dtype == torch.float64, "ace_foe")
    k(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1),
      args=[n, S, ace_m, foe_del, foe_act, hgrid, vgrid])


# =============================================================================
# 자체 검사 -- torch 판과 비트로
# =============================================================================

def selftest(n: int = 4096, steps: int = 1600) -> int:
    import combat as C
    fails = 0
    for dt in (torch.float32, torch.float64):
        # 같은 씨앗의 엔진 둘 -- 하나는 torch 판 (`_fc` 끔), 하나는 커널
        engs = []
        for fused in (False, True):
            e = C.BatchEngine(n, device="cuda", dtype=dt, seed=9, t_max=60.0)
            e._fused_combat = fused
            e.reset(seed=9)
            engs.append(e)
        g = torch.Generator(device="cuda").manual_seed(2)
        bad = 0
        n_out = {c: 0 for c in range(5)}
        worst = 0.0
        for st in range(steps):
            # 거의 ace 대 ace (격추 · 피격 · 동시격추를 밟는다), 10 스텝에 한 번 무작위 행동
            if st % 10 == 9:
                a = torch.randint(0, 9, (n, 2), device="cuda", generator=g)
            else:
                a = C.ace_deltas(engs[0].S)
            infos = []
            for e in engs:
                _S, info = e.step(None, a)
                infos.append(info)
            i0, i1 = infos
            for k in i0["eng"]:
                x, y = i0["eng"][k], i1["eng"][k]
                if not torch.equal(x, y):
                    bad += 1
                    if x.dtype != torch.bool:
                        worst = max(worst, float((x - y).abs().nan_to_num(1e30).max()))
            for k in ("done", "outcome", "health", "track", "t", "damage_dealt", "S_final"):
                if not torch.equal(i0[k], i1[k]):
                    bad += 1
            if not (torch.equal(engs[0].S, engs[1].S) and torch.equal(engs[0].health, engs[1].health)
                    and torch.equal(engs[0].track, engs[1].track)):
                bad += 1
            for c in range(5):
                n_out[c] += int((i0["outcome"] == c).sum())
        # ace 덮기
        e = engs[0]
        S = e.S
        ace_m = torch.rand(n, device="cuda", generator=g) < 0.3
        hg = torch.tensor(C.DELTA_HEADING_DEG, device="cuda", dtype=dt)
        vg = torch.tensor(C.DELTA_SPEED_KT, device="cuda", dtype=dt)
        fd0 = torch.randn(n, 3, device="cuda", dtype=dt, generator=g) * 20
        want = torch.where(ace_m[:, None], C.ace_deltas(S)[:, 1].to(dt), fd0)
        ih = (want[:, 0:1] - hg).abs().argmin(dim=1)
        iv = (want[:, 1:2] - vg).abs().argmin(dim=1)
        want_i = ih * 3 + iv
        fd = fd0.clone()
        fa = torch.empty(n, device="cuda", dtype=torch.int64)
        ace_foe(S, ace_m, fd, fa, hg, vg)
        ace_bad = int(not torch.equal(fd, want)) + int(not torch.equal(fa, want_i))
        ok = bad == 0 and ace_bad == 0 and n_out[C.KILL] + n_out[C.DIED] + n_out[C.MUTUAL] > 0
        print(f"교전 판정 커널 대 torch 판 ({'fp64' if dt == torch.float64 else 'fp32'}, {steps} 스텝 x "
              f"{n} 판, 판정 kill {n_out[C.KILL]} / died {n_out[C.DIED]} / mutual {n_out[C.MUTUAL]} / "
              f"timeout {n_out[C.TIMEOUT]}): 비트 불일치 {bad} (최대차 {worst:.1e}), ace 덮기 불일치 "
              f"{ace_bad}   {'통과' if ok else '실패'}")
        fails += int(not ok)
    return fails


if __name__ == "__main__":
    raise SystemExit(selftest())

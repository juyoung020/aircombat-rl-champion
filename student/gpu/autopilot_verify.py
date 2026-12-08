"""오토파일럿 단독 검증 -- 원본 파이썬 구현과 배치 텐서 구현을 대조한다.

**상태를 JSBSim 에서 읽어 주입한다.**  원본 `Autopilot` 을 실제 `JSBSimF16`
위에서 `aircombat_gym/core/aircraft.py` 의 `hold()` 와 **똑같은 순서로**
(결정 20 Hz, substep 6, 매 substep 마다 상태 읽기 -> update -> set_controls ->
물리 한 스텝) 돌리면서, 매 substep 의 (상태, 목표, 출력) 을 전부 기록한다.
그 다음 같은 상태·목표를 `gpu/autopilot.BatchAutopilot` 에 넣어 출력을 비교한다.

이러면 공력도 FLCS 도 안 섞이고 **오토파일럿만** 검증된다.  적분기 두 개는
씨앗을 주지 않고 0 에서 출발시켜 60 초 내내 우리가 직접 굴린다 -- 안티와인드업을
잘못 옮겼으면 여기서 갈라진다.

    python autopilot_verify.py              # 무작위 + 계단 + 극단
    python autopilot_verify.py --bench
    python autopilot_verify.py --alpha      # 받음각 제한기 실측
    python autopilot_verify.py --closed --check [--fused] [--float32]
                                            # 폐루프: 원본 Aircraft 대 학습 배선
    python autopilot_verify.py --closed --negative [lag|proj]   # 음성 대조
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from autopilot import BatchAutopilot, BatchTargets, NMaxTable  # noqa: E402
from flcs import BatchFLCS  # noqa: E402

PHYS_HZ = 120.0
DT = 1.0 / PHYS_HZ
SUBSTEPS = 6
RAD2DEG = 180.0 / math.pi

# 원본 substep 당 기록하는 것.  상태는 SI (AircraftState 그대로).
STATE_KEYS = ["h_m", "v_ms", "h_dot_ms", "psi", "phi", "p", "r", "nz"]
CMD_KEYS = ["psi_cmd", "v_cmd_kt", "alt_cmd_ft"]
OUT_KEYS = ["aileron", "elevator", "rudder", "throttle",
            "phi_cmd", "nz_cmd", "max_bank"]


# =============================================================================
# 원본을 실제로 돌린다
# =============================================================================
def run_reference(tag: str, seed: int, v0_kt: float, h0_ft: float,
                  seconds: float, mode: str):
    """`Aircraft.step` 과 같은 순서로 돌리며 substep 마다 전부 기록."""
    from aircombat_gym.core.aircraft import SUBSTEPS as GYM_SUBSTEPS
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    from aircombat_gym.core.control.autopilot import Autopilot, wrap_pi
    from aircombat_gym.core.envelope import (ALT_MAX_FT, ALT_MIN_FT,
                                             V_MAX_KT, V_MIN_KT)
    assert GYM_SUBSTEPS == SUBSTEPS, GYM_SUBSTEPS

    backend = JSBSimF16(dt_physics=DT, h0_ft=h0_ft)
    ap = Autopilot(h0_ft=h0_ft)
    backend.reset(0.0, 0.0, 0.0, v0_kt, h0_ft)
    ap.reset()
    s = backend.state
    psi_cmd, v_cmd_kt, alt_cmd_ft = s.psi, v0_kt, h0_ft

    rng = np.random.default_rng(seed)
    n_dec = int(seconds * 20.0)
    rec = {k: [] for k in STATE_KEYS + CMD_KEYS + OUT_KEYS}
    rec["alpha_deg"] = []
    d = (0.0, 0.0, 0.0)
    t_next = 0.0
    for k in range(n_dec):
        t = k * 0.05
        if t >= t_next:
            if mode == "random":       # 1~3 초마다 세 축 전부 새로
                d = (float(rng.choice([-30.0, -15.0, 0.0, 15.0, 30.0])),
                     float(rng.choice([-20.0, -10.0, 0.0, 10.0, 20.0])),
                     float(rng.choice([-2000.0, -500.0, 0.0, 500.0, 2000.0])))
            elif mode == "random_cont":   # 연속값 -- 클립 경계를 더 자주 밟는다
                d = (float(rng.uniform(-30, 30)), float(rng.uniform(-20, 20)),
                     float(rng.uniform(-3000, 3000)))
            elif mode == "extreme":       # 매번 최대 -- 포화·안티와인드업 노림
                d = (float(rng.choice([-30.0, 30.0])),
                     float(rng.choice([-20.0, 20.0])),
                     float(rng.choice([-3000.0, 3000.0])))
            elif mode == "step":          # 한 번만 큰 계단, 이후 유지
                d = (30.0, 20.0, 3000.0) if k == 0 else (0.0, 0.0, 0.0)
            t_next = t + float(rng.uniform(1.0, 3.0))
        # --- Aircraft.step 앞부분 ---
        s = backend.state
        if d[0] != 0.0:
            psi_cmd = wrap_pi(s.psi + math.radians(d[0]))
        if d[1] != 0.0:
            v_cmd_kt = min(max(s.v_kt + d[1], V_MIN_KT), V_MAX_KT)
        if d[2] != 0.0:
            alt_cmd_ft = min(max(s.h_ft + d[2], ALT_MIN_FT), ALT_MAX_FT)
        # --- Aircraft.hold ---
        dead = False
        for _ in range(SUBSTEPS):
            s = backend.state
            if not s.flyable:
                dead = True
                break
            out = ap.update(s, psi_cmd, v_cmd_kt, DT, alt_cmd_ft)
            rec["h_m"].append(s.h)
            rec["v_ms"].append(s.v)
            rec["h_dot_ms"].append(s.h_dot)
            rec["psi"].append(s.psi)
            rec["phi"].append(s.phi)
            rec["p"].append(s.p)
            rec["r"].append(s.r)
            rec["nz"].append(s.nz)
            rec["alpha_deg"].append(math.degrees(s.alpha))
            rec["psi_cmd"].append(psi_cmd)
            rec["v_cmd_kt"].append(v_cmd_kt)
            rec["alt_cmd_ft"].append(alt_cmd_ft)
            for kk in OUT_KEYS:
                rec[kk].append(getattr(out, kk))
            backend.set_controls(out.aileron, out.elevator, out.rudder,
                                 out.throttle)
            backend.run_one()
        if dead:
            break
    R = {k: np.asarray(v, dtype=np.float64) for k, v in rec.items()}
    print(f"  {tag}: {len(R['psi'])} substep, "
          f"v [{R['v_ms'].min()/0.514444:.0f},{R['v_ms'].max()/0.514444:.0f}] kt, "
          f"h [{R['h_m'].min()/0.3048:.0f},{R['h_m'].max()/0.3048:.0f}] ft, "
          f"|phi| max {np.abs(R['phi']).max()*RAD2DEG:.0f} deg, "
          f"nz [{R['nz'].min():.1f},{R['nz'].max():.1f}] g, "
          f"|a| max {np.abs(R['alpha_deg']).max():.1f} deg")
    return tag, R


CASES = [
    # tag,                    seed, v0,   h0,      sec, mode
    ("rand_v400_h20k", 9001, 400.0, 20000.0, 60.0, "random"),
    ("rand_v300_h20k", 9002, 300.0, 20000.0, 60.0, "random"),
    ("rand_v600_h20k", 9003, 600.0, 20000.0, 60.0, "random"),
    ("randc_v450_h10k", 9004, 450.0, 10000.0, 60.0, "random_cont"),
    ("randc_v350_h28k", 9005, 350.0, 28000.0, 60.0, "random_cont"),
    ("extreme_v320_h20k", 9006, 320.0, 20000.0, 60.0, "extreme"),
    ("extreme_v650_h7k", 9007, 650.0, 7000.0, 60.0, "extreme"),
    ("step_v450_h20k", 9008, 450.0, 20000.0, 60.0, "step"),
]


# =============================================================================
# 배치 대조
# =============================================================================
def compare(records, device: str, dtype):
    B = len(records)
    T = max(len(R["psi"]) for _, R in records)
    keys = STATE_KEYS + CMD_KEYS + OUT_KEYS + ["alpha_deg"]
    A = {k: np.zeros((B, T)) for k in keys}
    mask = np.zeros((B, T), dtype=bool)
    for b, (_, R) in enumerate(records):
        n = len(R["psi"])
        mask[b, :n] = True
        for k in keys:
            A[k][b, :n] = R[k]
            A[k][b, n:] = R[k][n - 1]
    dev = torch.device(device)
    t = {k: torch.as_tensor(v, device=dev, dtype=dtype) for k, v in A.items()}
    M = torch.as_tensor(mask, device=dev)

    # `nz_lag=False`.  여기 먹이는 `t["nz"]` 는 **원본 오토파일럿이 실제로 본**
    # 값을 그대로 재생한 것이다 (`run_reference` 가 `backend.run_one()` 앞에서
    # 읽어 기록한다).  JSBSim 의 한 프레임 지연이 이미 그 안에 들어 있으므로,
    # 배선용 기본값 `nz_lag=True` 로 두면 **두 번** 미뤄져 이 대조가 무의미해진다.
    ap = BatchAutopilot(B, device=device, dtype=dtype, h0_ft=20000.0,
                        nz_lag=False)
    ap.reset()
    err = {k: [] for k in OUT_KEYS}
    for k in range(T):
        out = ap.update(h_m=t["h_m"][:, k], v_ms=t["v_ms"][:, k],
                        h_dot_ms=t["h_dot_ms"][:, k], psi=t["psi"][:, k],
                        phi=t["phi"][:, k], p=t["p"][:, k], r=t["r"][:, k],
                        nz=t["nz"][:, k], psi_cmd=t["psi_cmd"][:, k],
                        v_cmd_kt=t["v_cmd_kt"][:, k], dt=DT,
                        alt_cmd_ft=t["alt_cmd_ft"][:, k])
        m = M[:, k]
        for kk in OUT_KEYS:
            err[kk].append(torch.where(
                m, (getattr(out, kk) - t[kk][:, k]).abs(),
                torch.zeros_like(m, dtype=dtype)))
    stacked = {k: torch.stack(v, 1) for k, v in err.items()}
    return t, M, stacked


def report(records, t, M, stacked):
    nv = int(M.sum())
    print(f"\n=== 오토파일럿 단독 (케이스 {len(records)}, substep {nv}) ===")
    print(f"{'출력':12s} {'최대':>12s} {'중앙값':>12s} {'p99':>12s}  최악 케이스")
    for k in OUT_KEYS:
        e = stacked[k][M]
        per = stacked[k].where(M, torch.zeros_like(stacked[k])).max(1).values
        print(f"{k:12s} {e.max().item():12.3e} {e.median().item():12.3e} "
              f"{e.quantile(0.99).item():12.3e}  {records[int(per.argmax())][0]}")

    # 분기가 실제로 밟혔는지 -- 안 밟힌 분기는 검증된 것이 아니다
    nv_f = float(nv)
    ele_sat = ((t["elevator"].abs() >= 1.0 - 1e-12) & M).sum().item()
    thr_hi = ((t["throttle"] >= 1.0 - 1e-12) & M).sum().item()
    thr_lo = ((t["throttle"] <= 1e-12) & M).sum().item()
    bank_sat = ((t["phi_cmd"].abs() >= t["max_bank"] - 1e-12) & M).sum().item()
    ail_sat = ((t["aileron"].abs() >= 1.0 - 1e-12) & M).sum().item()
    nz_lo = ((t["nz_cmd"] <= -1.0 + 1e-12) & M).sum().item()
    print(f"\n분기 적중률: 엘리베이터 포화 {ele_sat/nv_f:6.1%}  "
          f"에일러론 포화 {ail_sat/nv_f:6.1%}  뱅크 한계 물림 {bank_sat/nv_f:6.1%}  "
          f"스로틀 상한 {thr_hi/nv_f:5.1%} 하한 {thr_lo/nv_f:5.1%}  "
          f"nz_cmd 하한 {nz_lo/nv_f:5.1%}")

    # 구간별
    al = t["alpha_deg"].abs()
    nz = t["nz"]
    vk = t["v_ms"] / 0.514444
    ph = t["phi"].abs()
    regimes = [
        ("전체", M),
        ("고받음각 |a|>15deg", M & (al > 15.0)),
        ("고하중 nz>4g", M & (nz > 4.0)),
        ("저속 v<330kt", M & (vk < 330.0)),
        ("고속 v>600kt", M & (vk > 600.0)),
        ("대뱅크 |phi|>60deg", M & (ph > math.radians(60.0))),
        ("음의 하중 nz<0", M & (nz < 0.0)),
    ]
    print("\n--- 구간별 최대오차 ---")
    print(f"{'구간':22s}" + "".join(f"{k:>12s}" for k in
                                    ["aileron", "elevator", "throttle",
                                     "nz_cmd", "max_bank"]) + f"{'substep':>10s}")
    for label, sel in regimes:
        if sel.sum() == 0:
            print(f"{label:22s}" + " " * 60 + f"{0:10d}")
            continue
        line = f"{label:22s}"
        for k in ["aileron", "elevator", "throttle", "nz_cmd", "max_bank"]:
            line += f"{stacked[k][sel].max().item():12.3e}"
        print(line + f"{int(sel.sum()):10d}")


# =============================================================================
# n_max 표 단독 대조
# =============================================================================
def check_nmax(device, dtype):
    from aircombat_gym.core.envelope import max_bank_rad, n_max
    dev = torch.device(device)
    tab = NMaxTable(dev, dtype)
    rng = np.random.default_rng(5)
    v = rng.uniform(150.0, 800.0, 20000)
    h = rng.uniform(1000.0, 35000.0, 20000)
    # 표 위 격자점도 반드시 포함 (bisect 경계 동작 확인)
    gv, gh = np.meshgrid(np.arange(200.0, 760.0, 50.0),
                         np.arange(0.0, 35001.0, 5000.0))
    v = np.concatenate([v, gv.ravel()])
    h = np.concatenate([h, gh.ravel()])
    ref = np.array([n_max(a, b) for a, b in zip(v, h)])
    got = tab(torch.as_tensor(v, device=dev, dtype=dtype),
              torch.as_tensor(h, device=dev, dtype=dtype)).cpu().numpy()
    e = np.abs(got - ref)
    print(f"\nn_max 표 {len(v)} 점: 최대 {e.max():.3e}  중앙값 {np.median(e):.3e}")
    # max_bank 도
    mb_ref = np.array([max_bank_rad(a, b) for a, b in zip(v, h)])
    n_us = np.maximum(1.05, ref - 0.35)
    mb_got = np.where(n_us <= 1.02, 0.0, np.arccos(1.0 / np.maximum(n_us, 1.0)))
    print(f"max_bank  {len(v)} 점: 최대 {np.abs(mb_got-mb_ref).max():.3e} rad")


# =============================================================================
# 받음각 제한기 실측 -- 코브라가 되는가
# =============================================================================
def alpha_limit(device, dtype):
    """엘리베이터를 끝까지 당긴 채 유지하면 받음각이 어디서 멈추는가.

    FLCS 만으로는 못 잰다 (알파는 공력이 만든다).  그래서 JSBSim 을 돌리되
    **오토파일럿을 거치지 않고** 스틱을 직접 때린다 = 대회 환경에서 정책이
    쓸 수 있는 최대 권한이다.  같은 궤적에서 우리 FLCS 가 재현하는
    pitch-scheduler 3 항을 나란히 찍어 어느 항이 막는지 보인다.
    """
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    print("\n=== 받음각 제한기: 최대 후퇴 스틱 유지 ===")
    print(f"{'조건':22s} {'a_peak':>8s} {'a_end':>8s} {'nz_pk':>7s} "
          f"{'sched':>7s} {'lim':>7s} {'pid':>7s} {'net':>7s} {'ele_deg':>8s}"
          f" {'v_end':>7s}")
    backend = JSBSimF16(dt_physics=DT)
    rows = []
    for v0, h0, thr in [(200.0, 20000.0, 1.0), (250.0, 20000.0, 1.0),
                        (300.0, 20000.0, 1.0), (350.0, 20000.0, 1.0),
                        (450.0, 20000.0, 1.0), (600.0, 20000.0, 1.0),
                        (300.0, 5000.0, 1.0), (300.0, 30000.0, 1.0),
                        (250.0, 20000.0, 0.0), (200.0, 30000.0, 0.0)]:
        backend._h0_ft = h0
        backend.reset(0.0, 0.0, 0.0, v0, h0)
        fdm = backend._fdm
        a_pk, nz_pk = -99.0, -99.0
        last = None
        n = int(15.0 * PHYS_HZ)
        for k in range(n):
            t = k * DT
            backend.set_controls(0.0, 1.0 if t >= 1.0 else 0.0, 0.0, thr)
            fdm.run()
            a = fdm["aero/alpha-deg"]
            a_pk = max(a_pk, a)
            nz_pk = max(nz_pk, -fdm["accelerations/n-pilot-z-norm"])
            h = fdm["position/h-sl-ft"]
            if not math.isfinite(h) or h <= 200.0:
                break
            last = (a, fdm["fcs/elevator-scheduler"],
                    fdm["fcs/alpha-limiter-norm"], fdm["fcs/g-load-pid"],
                    fcs_net := fdm["fcs/pitch-scheduler"],
                    math.degrees(fdm["fcs/elevator-pos-rad"]),
                    fdm["velocities/vtrue-fps"] / 1.68781)
            del fcs_net
        tag = f"v{v0:.0f} h{h0/1000:.0f}k thr{thr:g}"
        if last is None:
            print(f"{tag:22s}  (발산)")
            continue
        a, sch, lim, pid, net, ed, vend = last
        print(f"{tag:22s} {a_pk:8.2f} {a:8.2f} {nz_pk:7.2f} {sch:7.3f} "
              f"{lim:7.3f} {pid:7.3f} {net:7.3f} {ed:8.2f} {vend:7.0f}")
        rows.append((tag, a_pk, a))

    # 제한기가 붙잡는 평형점: pitch-scheduler 의 세 항이 상쇄되는 알파
    print("\n--- pitch-scheduler 세 항 (스틱 -1.0 고정, g-load-pid 는 무시) ---")
    print("  alpha[deg]  authority  elev_sched(=-1*auth)  alpha_limiter  "
          "sched+limiter")
    for adeg in (0, 5, 10, 12, 14, 15, 16, 18, 20, 22, 25, 28, 30):
        a = math.radians(adeg)
        auth = np.interp(a, [-0.5236, -0.5, 0.0, 0.5, 0.5236],
                         [0.0, 0.11, 1.0, 0.11, 0.0])
        sch = -1.0 * auth
        lim = 1.0472 * a
        print(f"  {adeg:9d}  {auth:9.4f}  {sch:20.4f}  {lim:13.4f}  "
              f"{sch+lim:13.4f}")


# =============================================================================
# 속도
# =============================================================================
def bench(device: str, dtype, batches=(1024, 4096), frames=600, graph=False):
    dev = torch.device(device)
    tag = " + CUDA 그래프" if graph else ""
    print(f"\n=== 속도 ({device}, {str(dtype).split('.')[-1]}{tag}) ===")
    for B in batches:
        z = torch.zeros(B, device=dev, dtype=dtype)
        ap = BatchAutopilot(B, device=device, dtype=dtype)
        flcs = BatchFLCS(B, device=device, dtype=dtype, dt=DT)
        st = dict(h_m=z + 6096.0, v_ms=z + 231.5, h_dot_ms=z.clone(),
                  psi=z.clone(), phi=z + 0.5, p=z.clone(), r=z.clone(),
                  nz=z + 1.1)
        cmd = dict(psi_cmd=z + 0.5, v_cmd_kt=z + 450.0, dt=DT,
                   alt_cmd_ft=z + 20000.0)
        sens = dict(alpha_rad=z + 0.1, p_aero=z, q_aero=z, r_aero=z,
                    n_pilot_z_norm=z - 1.0, n_pilot_y_norm=z, mach=z + 0.7,
                    vc_kts=z + 400.0, vg_fps=z + 700.0, theta_rad=z, phi_rad=z)

        def one():
            o = ap.update(**st, **cmd, into_buffer=True)
            a, e, r, th = BatchFLCS.from_stick(o.aileron, o.elevator,
                                               o.rudder, o.throttle)
            return flcs.step(a, e, r, th, **sens)

        def only_ap():
            ap.update(**st, **cmd, into_buffer=True)

        def timeit(fn):
            for _ in range(30):
                fn()
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(frames):
                fn()
            if device == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) / frames

        if graph:
            # 커널 실행 오버헤드를 빼고 재는 방법.  제어 계층은 커널 하나하나가
            # 작아서 실제 계산보다 **띄우는 비용이 크다** -- 그래프로 묶으면
            # 프레임 전체가 한 번의 실행이 된다.  combat.py 가 쓰는 방식이다.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    one()
                    only_ap()
            torch.cuda.current_stream().wait_stream(s)
            g_ap, g_both = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ap):
                only_ap()
            with torch.cuda.graph(g_both):
                one()
            e_ap = timeit(g_ap.replay)
            e_both = timeit(g_both.replay)
        else:
            e_ap = timeit(only_ap)
            e_both = timeit(one)
        print(f"  B={B:5d}  오토파일럿 {e_ap*1e6:8.1f} us  "
              f"오토파일럿+FLCS {e_both*1e6:8.1f} us  "
              f"({B/e_both/1e6:7.2f} M 기체·프레임/s, "
              f"결정 20 Hz 환산 {B*20/(e_both*120)/1e6:6.2f} M env-step/s)")



# =============================================================================
# 폐루프 대조 -- 목표 갱신 + 오토파일럿 + 플랜트를 원본 `Aircraft` 와 (--closed)
# =============================================================================
#
# 위의 개방 대조는 원본이 본 상태를 재생해 오토파일럿 **식**만 맞춘다.  여기서는
# 원본 `aircombat_gym.core.aircraft.Aircraft` 를 **그대로** 돌리며(갈고리로 기록만
# 한다) 서브스텝마다 JSBSim 상태·오토파일럿 적분기·목표·출력을 적어 두고, 결정
# 경계의 상태를 학습 배선(`combat_plant.FullDynamics`, `--fused` 면 CUDA 융합
# 커널)에 **통째로 심은 뒤 결정 한 번(서브스텝 6 개)을 자유로** 돌린다.  서브스텝마다
#
#     오토파일럿 출력 u_m  <->  원본 u_m          (스틱 셋)
#     적분기 (i_nz, i_v)   <->  원본 갱신 후 값
#     목표 (psi, v, alt)   <->  원본 `Aircraft.step` 이 만든 목표 (경계에서)
#     적분 뒤 상태         <->  JSBSim 행 m
#
# 첫 서브스텝의 `nz` 만 원본에서 심는다 -- 둘째부터는 배선이 스스로 만든 값이라
# 하중배수 지연이 틀리면 여기서 드러난다 (2026-09-23, `autopilot.py` 머리말).
# 짝짓기는 `fdm_verify.py` 와 같다: 행 W 의 상태를 심은 서브스텝이 원본 서브스텝
# W+1 의 출력을 만들고 행 W+1 로 적분한다.

CL_SCEN = {
    #            (v0, h0, 결정 수, 명령 종류)
    "무작위+고도": (450.0, 20000.0, 600, "rand_alt"),
    "지속선회600": (600.0, 20000.0, 400, "turn"),
    "좌우반전": (600.0, 20000.0, 400, "reversal"),
    "추력한계": (420.0, 20000.0, 400, "speed"),
    "저속저고도": (320.0, 5000.0, 400, "rand_alt"),
    "급유끝까지": (450.0, 20000.0, 2400, "rand_alt"),      # 120 s -- 탱크 만땅까지
}


def _cl_decider(kind: str, seed: int):
    rng = np.random.default_rng(seed)
    st = {"left": 0, "d": (0.0, 0.0, 0.0)}

    def f(k, s):
        if kind == "turn":
            return (30.0, 0.0, 0.0)
        if kind == "reversal":                 # 뱅크가 넘어가는 급반전 + 고도 채널
            side = 30.0 if (k // 12) % 2 == 0 else -30.0
            return (side, 20.0, 1000.0 if (k // 30) % 2 else -1000.0)
        if kind == "speed":                    # 650 kt 캡 / 300 kt 바닥 -> 스로틀 포화
            return (0.0, 20.0 if (k // 80) % 2 == 0 else -20.0, 0.0)
        if st["left"] <= 0:
            st["d"] = (float(rng.choice([-30.0, 0.0, 30.0])),
                       float(rng.choice([-20.0, 0.0, 20.0])),
                       float(rng.choice([-1000.0, 0.0, 1000.0])))
            st["left"] = int(rng.integers(1, 40))
        st["left"] -= 1
        return st["d"]
    return f


def cl_run_original(v0, h0, n_dec, decide):
    """원본 `Aircraft.step` 을 그대로 부르고 서브스텝마다 적는다."""
    from aircombat_gym.core.aircraft import Aircraft
    import fdm_verify as FV
    ac = Aircraft(h0_ft=h0)
    ac.reset(x=0.0, y=0.0, psi=0.0, v_kt=v0)
    fdm = ac.backend._fdm
    pre, outs, rows, post = [], [], [], []
    f_up, f_run = ac.autopilot.update, ac.backend.run_one

    def up(s, psi_cmd, v_cmd_kt, dt, alt_cmd_ft=None):
        pre.append(dict(i_nz=ac.autopilot._i_nz, i_v=ac.autopilot._i_v, nz=s.nz,
                        psi_cmd=psi_cmd, v_cmd=v_cmd_kt, alt_cmd=alt_cmd_ft))
        o = f_up(s, psi_cmd, v_cmd_kt, dt, alt_cmd_ft)
        outs.append((o.aileron, o.elevator, o.rudder, o.throttle))
        post.append((ac.autopilot._i_nz, ac.autopilot._i_v))
        return o

    def run():
        f_run()
        rows.append(FV._snap(fdm))

    ac.autopilot.update, ac.backend.run_one = up, run
    acts = []
    for k in range(n_dec):
        d = decide(k, ac.state)
        acts.append(d)
        ac.step(*d)
    return dict(pre=pre, outs=outs, rows=rows, post=post, acts=acts,
                lat0=ac.backend._lat0, lon0=ac.backend._lon0)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def cl_decision(rec, d_idx, dtype, fused, negative=""):
    """결정 d_idx 의 경계 상태(행 6*d_idx - 1)를 심고 결정 한 번을 자유로.

    서브스텝별 (배선 값, 원본 값) 딕셔너리 쌍의 목록을 돌려준다.
    """
    import combat_plant as CP
    import fdm_verify as FV
    from rbdyn import euler_from_quat
    rows, pre, outs, post = rec["rows"], rec["pre"], rec["outs"], rec["post"]
    W = 6 * d_idx - 1
    dev = "cuda" if fused else "cpu"
    dyn = CP.FullDynamics(n=1, device=dev, dtype=dtype, h0_ft=rows[W]["h"])
    # 음성 대조: 실제로 있었던 버그를 되살린다 (2026-09-23 에 고친 것들)
    if negative in ("lag", "all"):
        dyn.ap.nz_lag = True            # 하중배수 한 프레임 더 미룸
    if negative in ("proj", "all"):
        dyn.rb._gym_proj = False        # 수평 위치를 참 미터로 (원본 환경 좌표 아님)
    dyn.reset(torch.zeros((1, 2, 9), dtype=dtype, device=dev), None)
    held = outs[W]
    FV.seed(dyn, rows, W, lambda k: held, rec["lat0"], rec["lon0"])
    t = lambda x: torch.full((dyn.N,), float(x), device=dev, dtype=dtype)
    p1 = pre[W + 1]
    dyn.ap._i_nz.copy_(t(p1["i_nz"]))
    dyn.ap._i_v.copy_(t(p1["i_v"]))
    dyn.ap._nz_prev.copy_(t(p1["nz"]))
    for k, key in (("psi_cmd", "psi_cmd"), ("v_cmd_kt", "v_cmd"), ("alt_cmd_ft", "alt_cmd")):
        getattr(dyn.tg, k).copy_(t(pre[W][key]))
    dps, dv, da = rec["acts"][d_idx]
    names = ("n_pilot", "n2", "n2norm", "fuel", "a_body", "wdot_i", "ap_cmd", "ff_pps")
    if fused:
        import fused_fdm as FF
        fz = FF.FusedFDM(dyn)
        acts = torch.tensor([[dps, dv, da]] * dyn.N, dtype=dtype, device=dev)
    out = []
    for j in range(6):
        m = W + 1 + j
        if fused:
            fz.launch(acts, None, n_sub=1, first_idx=-1, do_targets=(j == 0))
        else:
            if j == 0:
                _, _, psi = euler_from_quat(dyn.rb.quat)
                h_ft = -dyn.rb.pos_ned[..., 2] / CP.FT
                v_kt = torch.linalg.vector_norm(dyn.rb.uvw, dim=-1) / CP.KT_TO_MS
                dyn.tg.apply(t(dps), t(dv), t(da), psi, v_kt, h_ft)
            carry = dyn._substep(*(getattr(dyn, n) for n in names), first=False)
            for n, v in zip(names, carry):
                getattr(dyn, n).copy_(v)
        c = dyn.ap_cmd[0].double().cpu()
        phi, th, psi = (float(x[0]) for x in euler_from_quat(dyn.rb.quat))
        uvw = (dyn.rb.uvw[0].double().cpu() / CP.FT).tolist()
        pqr = dyn.rb.pqr[0].double().cpu().tolist()
        r = rows[m]
        g = dict(ail=float(c[0]), ele=float(c[1]), thr=float(c[3]),
                 i_nz=float(dyn.ap._i_nz[0]), i_v=float(dyn.ap._i_v[0]),
                 u=uvw[0], v=uvw[1], w=uvw[2], p=pqr[0], q=pqr[1], r=pqr[2],
                 phi=phi, theta=th, psi=psi, h=-float(dyn.rb.pos_ned[0, 2]) / CP.FT,
                 x=float(dyn.rb.pos_ned[0, 1]), y=float(dyn.rb.pos_ned[0, 0]))
        o = dict(ail=outs[m][0], ele=outs[m][1], thr=outs[m][3],
                 i_nz=post[m][0], i_v=post[m][1],
                 **{k: r[k] for k in ("u", "v", "w", "p", "q", "r", "phi", "theta",
                                      "psi", "h")},
                 # 원본 환경 좌표 (`jsbsim_f16.py::state` 와 같은 식)
                 x=(r["lon"] - rec["lon0"]) * 6371000.0 * math.cos(rec["lat0"]),
                 y=(math.radians(r["lat"]) - rec["lat0"]) * 6371000.0)
        if j == 0:
            g.update(psi_cmd=float(dyn.tg.psi_cmd[0]), v_cmd=float(dyn.tg.v_cmd_kt[0]),
                     alt_cmd=float(dyn.tg.alt_cmd_ft[0]))
            o.update(psi_cmd=p1["psi_cmd"], v_cmd=p1["v_cmd"], alt_cmd=p1["alt_cmd"])
        out.append((g, o))
    return out


#: `--closed --check` 임계 (결정 한 번 안의 최대 |차|).  2026-09-23 실측 최대의
#: 대략 5~10 배 -- 회귀만 잡고 잡음은 안 잡는다.  단위: 스틱 [-1,1], 적분기 원본
#: 단위, 속도 ft/s, 각속도 rad/s, 각 rad, 고도 ft, 목표 rad/kt/ft.
CL_LIMITS = dict(ail=1e-3, ele=1e-3, thr=1e-3, i_nz=1e-4, i_v=1e-3,
                 u=1e-3, v=1e-3, w=1e-3, p=1e-4, q=1e-4, r=1e-4,
                 phi=1e-4, theta=1e-4, psi=1e-4, h=1e-3, x=1e-3, y=1e-3,
                 psi_cmd=1e-9, v_cmd=1e-9, alt_cmd=1e-9)
#: float32 (학습 경로).  큰 값의 반올림이 지배한다: 고도 6,000 m 의 fp32 한 칸이
#: 4.9e-4 m (1.6e-3 ft), 목표 고도 20,000 ft 는 2e-3 ft, 450 kt 는 3e-5 kt.  그래서
#: 목표·고도·속도만 넓히고 스틱·적분기·각속도·자세는 fp64 와 같은 임계를 쓴다.
CL_LIMITS_F32 = dict(CL_LIMITS, u=5e-3, v=5e-3, w=5e-3, h=1e-2, x=2e-2, y=2e-2,
                     psi_cmd=2e-6, v_cmd=3e-4, alt_cmd=8e-3)
_CL_ANG = ("phi", "psi", "psi_cmd")


def closed_loop(fused: bool, dtype, samples: int, check: bool, negative: str,
                scen: str = "") -> int:
    names = [scen] if scen else list(CL_SCEN)
    limits = CL_LIMITS_F32 if dtype == torch.float32 else CL_LIMITS
    worst = {k: (0.0, "") for k in limits}
    print("=" * 78)
    print(f"폐루프 대조 (원본 Aircraft 대 {'CUDA 융합 커널' if fused else 'torch 배선'}, "
          f"{str(dtype).split('.')[-1]}, 결정 경계에서 심고 결정 한 번 자유"
          + (f", 음성 대조: {negative}" if negative else "") + ")")
    print("=" * 78)
    print(f"  {'장면':<12}{'결정':>6}{'표본':>6}{'|d스틱|':>11}{'|d적분기|':>11}"
          f"{'|du,v,w|':>11}{'|dpqr|':>11}{'|d자세|':>11}{'|dh|':>10}{'|dxy| m':>10}")
    for si, name in enumerate(names):
        v0, h0, n_dec, kind = CL_SCEN[name]
        rec = cl_run_original(v0, h0, n_dec, _cl_decider(kind, si))
        rng = np.random.default_rng(si)
        ds = sorted(set(rng.integers(2, n_dec - 1, samples).tolist()) | {2, n_dec - 2})
        e = {k: 0.0 for k in limits}
        for d_idx in ds:
            for g, o in cl_decision(rec, d_idx, dtype, fused, negative=negative):
                for k in g:
                    dd = g[k] - o[k]
                    if k in _CL_ANG:
                        dd = _wrap(dd)
                    dd = abs(dd)
                    if dd > e[k]:
                        e[k] = dd
                    if dd > worst[k][0]:
                        worst[k] = (dd, f"{name} 결정 {d_idx}")
        grp = lambda ks: max(e[k] for k in ks)
        print(f"  {name:<12}{n_dec:>6}{len(ds):>6}{grp(('ail', 'ele', 'thr')):>11.2e}"
              f"{grp(('i_nz', 'i_v')):>11.2e}{grp(('u', 'v', 'w')):>11.2e}"
              f"{grp(('p', 'q', 'r')):>11.2e}{grp(('phi', 'theta', 'psi')):>11.2e}"
              f"{e['h']:>10.2e}{max(e['x'], e['y']):>10.2e}")
    print("\n" + "=" * 78)
    print(f"  {'양':<9}{'최대 |차|':>12}{'임계':>10}   어디서")
    bad = 0
    for k, lim in limits.items():
        v, where = worst[k]
        flag = "" if v <= lim else "   <-- 임계 초과"
        bad += v > lim
        print(f"  {k:<9}{v:>12.3e}{lim:>10.0e}   {where}{flag}")
    if negative:
        print("\n음성 대조: " + (f"잡았다 -- {bad} 개 항목이 임계를 넘었다 (정상)" if bad
                              else "못 잡았다 (대조가 무디다)"))
        return 0 if bad else 1
    if check:
        print(f"\n{'통과' if not bad else f'실패 -- {bad} 개 항목이 임계를 넘었다'}")
        return 1 if bad else 0
    return 0


def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--device", default="cpu")
    ap_.add_argument("--float32", action="store_true")
    ap_.add_argument("--bench", action="store_true")
    ap_.add_argument("--alpha", action="store_true")
    ap_.add_argument("--nmax", action="store_true")
    ap_.add_argument("--closed", action="store_true",
                     help="폐루프 대조: 원본 Aircraft 의 상태를 심고 결정 한 번 자유")
    ap_.add_argument("--fused", action="store_true", help="--closed 를 CUDA 융합 커널로")
    ap_.add_argument("--check", action="store_true", help="--closed 임계 넘으면 exit 1")
    ap_.add_argument("--negative", nargs="?", const="all", default="",
                     choices=("lag", "proj", "all"),
                     help="--closed 음성 대조: 고친 버그를 되살려 잡는지 본다 "
                          "(lag = nz 한 프레임 지연, proj = 원본 좌표 아님, all = 둘 다)")
    ap_.add_argument("--samples", type=int, default=25, help="--closed 장면당 결정 표본 수")
    ap_.add_argument("--scen", default="", help="--closed 장면 하나만")
    a = ap_.parse_args()
    dtype = torch.float32 if a.float32 else torch.float64

    if a.closed:
        return closed_loop(a.fused, dtype, a.samples, a.check, a.negative, a.scen)

    if a.bench:
        for devn in ("cpu", "cuda"):
            if devn == "cuda" and not torch.cuda.is_available():
                continue
            for dt_ in (torch.float32, torch.float64):
                bench(devn, dt_)
        if torch.cuda.is_available():
            bench("cuda", torch.float32, graph=True)
        return 0
    if a.alpha:
        alpha_limit(a.device, dtype)
        return 0
    if a.nmax:
        check_nmax(a.device, dtype)
        return 0

    check_nmax(a.device, dtype)
    print("\n원본 Autopilot + JSBSim 실행 (기록 중)")
    records = [run_reference(*c) for c in CASES]
    t, M, stacked = compare(records, a.device, dtype)
    report(records, t, M, stacked)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

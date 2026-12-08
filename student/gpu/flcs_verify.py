"""FLCS 단독 검증 -- JSBSim 의 `fcs/*` 궤적과 조종면 변위를 직접 대조한다.

**오토파일럿을 안 거친다.**  `fcs/*-cmd-norm` 을 JSBSim 에 직접 넣고 돌린
기준 궤적(`reference/*.npz`, 200 채널)에서 명령과 기체 상태를 꺼내
`gpu/flcs.BatchFLCS` 에 그대로 주입한 뒤, JSBSim 이 낸 조종면과 비교한다.

상태 주입이므로 **FLCS 만** 검증된다 -- 공력·적분기 오차가 안 섞인다.  다만
FLCS 내부 상태(키네매틱 위치·PID 직전오차·센서 지연)는 **0 행에서 한 번만
씨앗을 주고 그 뒤로는 우리가 직접 굴린다**.  60 초(7,200 프레임) 동안 자유
전파시키는 것이라 내부 상태가 어긋나면 반드시 드러난다.

    python flcs_verify.py                 # 기준 npz 전부
    python flcs_verify.py -d random edge
    python flcs_verify.py --live          # JSBSim 을 새로 띄워 독립 시퀀스로
    python flcs_verify.py --bench         # 속도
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

from flcs import BatchFLCS  # noqa: E402

REF = HERE / "reference"
DT = 1.0 / 120.0
RAD2DEG = 180.0 / math.pi

# 공력이 실제로 먹는 여섯 개 + 추진 하나.  이게 계약면이다.
TARGETS = [
    ("aileron_pos_rad", "aileron_control", "rad"),
    ("elevator_pos_rad", "elevator_pos_rad", "rad"),
    ("rudder_pos_rad", "rudder_pos_rad", "rad"),
    ("lef_pos_rad", "lef_pos_rad", "rad"),
    ("flaperon_mix_rad", "flaperon_mix_rad", "rad"),
    ("speedbrake_pos_rad", "speedbrake_pos_rad", "rad"),
    ("throttle_pos_norm", "throttle_pos_norm", "norm"),
]
# 내부 신호 -- 어디서 어긋났는지 짚을 때
INTERNALS = [
    ("roll_rate_pid", "roll_rate_pid"),
    ("roll_rate_command", "roll_rate_command"),
    ("aileron_position", "aileron_position"),
    ("aileron_speed_compensated", "aileron_speed_comp"),
    ("elevator_scheduler", "elevator_scheduler"),
    ("alpha_limiter_norm", "alpha_limiter_norm"),
    ("g_load_pid", "g_load_pid"),
    ("pitch_scheduler", "pitch_scheduler"),
    ("yaw_load_pid", "yaw_load_pid"),
    ("yaw_scheduler", "yaw_scheduler"),
    ("tef_control", "tef_control"),
    ("dht_left_pos_rad", "dht_left_pos_rad"),
    ("dht_right_pos_rad", "dht_right_pos_rad"),
]


# =============================================================================
# 기준 데이터 -> 배치 텐서
# =============================================================================
def load_cases(name: str):
    d = np.load(REF / f"{name}.npz", allow_pickle=True)
    ch = list(d["channels"])
    data = d["data"].T.astype(np.float64)
    cid = d["case_id"]
    import json
    meta = json.loads(str(d["meta"]))
    cases = []
    for m in meta["cases"]:
        sel = cid == m["case_id"]
        if sel.sum() < 10:
            continue
        S = {c: data[sel, i] for i, c in enumerate(ch)}
        S["vg_fps"] = np.sqrt(S["vn_fps"] ** 2 + S["ve_fps"] ** 2)
        cases.append((m["tag"], S))
    return cases


def pad_batch(cases, keys):
    """(B, T) float64 배열 묶음 + 유효 마스크."""
    B = len(cases)
    T = max(len(S["t"]) for _, S in cases)
    out = {k: np.zeros((B, T)) for k in keys}
    mask = np.zeros((B, T), dtype=bool)
    for b, (_, S) in enumerate(cases):
        n = len(S["t"])
        mask[b, :n] = True
        for k in keys:
            out[k][b, :n] = S[k]
            out[k][b, n:] = S[k][n - 1]      # 뒤는 마지막 값으로 채워 NaN 방지
    return out, mask, T


SENS = ["alpha_rad", "p_aero_rad_s", "q_aero_rad_s", "r_aero_rad_s",
        "n_pilot_z", "n_pilot_y", "mach", "vc_kts", "vg_fps",
        "theta_rad", "phi_rad"]
CMDS = ["ail_cmd", "ele_cmd", "rud_cmd", "thr_cmd",
        "pitch_trim_cmd", "yaw_trim_cmd"]
SEEDS = ["aileron_position", "elevator_pos_rad", "tef_control",
         "roll_trim_error", "pitch_trim_error", "yaw_trim_error"]


def run_dataset(name: str, device: str, dtype, verbose: bool):
    cases = load_cases(name)
    if not cases:
        return None
    need = SENS + CMDS + SEEDS + [r for _, r, _ in TARGETS] + \
        [r for _, r in INTERNALS]
    need = sorted(set(need))
    A, mask, T = pad_batch(cases, need)
    B = len(cases)
    dev = torch.device(device)
    t = {k: torch.as_tensor(v, device=dev, dtype=dtype) for k, v in A.items()}
    M = torch.as_tensor(mask, device=dev)

    flcs = BatchFLCS(B, device=device, dtype=dtype, dt=DT)
    # 0 행에서 한 번만 씨앗 -- 그 뒤로는 우리 상태로 자유 전파
    flcs.reset(alpha_rad=t["alpha_rad"][:, 0], p_aero=t["p_aero_rad_s"][:, 0],
               q_aero=t["q_aero_rad_s"][:, 0], r_aero=t["r_aero_rad_s"][:, 0],
               n_pilot_z_norm=t["n_pilot_z"][:, 0],
               n_pilot_y_norm=t["n_pilot_y"][:, 0],
               mach=t["mach"][:, 0], vc_kts=t["vc_kts"][:, 0],
               vg_fps=t["vg_fps"][:, 0],
               ail_pos_norm=t["aileron_position"][:, 0],
               ele_pos_norm=t["elevator_pos_rad"][:, 0] / 0.436,
               tef_control=t["tef_control"][:, 0])
    flcs.e_roll_prev.copy_(t["roll_trim_error"][:, 0])
    flcs.e_pitch_prev.copy_(t["pitch_trim_error"][:, 0])
    flcs.e_yaw_prev.copy_(t["yaw_trim_error"][:, 0])

    names = [n for n, _, _ in TARGETS] + [n for n, _ in INTERNALS]
    err = {n: [] for n in names}
    for k in range(1, T):
        out = flcs.step(t["ail_cmd"][:, k], t["ele_cmd"][:, k],
                        t["rud_cmd"][:, k], t["thr_cmd"][:, k],
                        alpha_rad=t["alpha_rad"][:, k],
                        p_aero=t["p_aero_rad_s"][:, k],
                        q_aero=t["q_aero_rad_s"][:, k],
                        r_aero=t["r_aero_rad_s"][:, k],
                        n_pilot_z_norm=t["n_pilot_z"][:, k],
                        n_pilot_y_norm=t["n_pilot_y"][:, k],
                        mach=t["mach"][:, k], vc_kts=t["vc_kts"][:, k],
                        vg_fps=t["vg_fps"][:, k],
                        theta_rad=t["theta_rad"][:, k],
                        phi_rad=t["phi_rad"][:, k],
                        pitch_trim_cmd=t["pitch_trim_cmd"][:, k],
                        yaw_trim_cmd=t["yaw_trim_cmd"][:, k],
                        diagnostics=True)
        m = M[:, k]
        for mine, ref, _ in TARGETS:
            err[mine].append(torch.where(
                m, (getattr(out, mine) - t[ref][:, k]).abs(),
                torch.zeros_like(m, dtype=dtype)))
        for mine, ref in INTERNALS:
            err[mine].append(torch.where(
                m, (getattr(out, mine) - t[ref][:, k]).abs(),
                torch.zeros_like(m, dtype=dtype)))
    stacked = {n: torch.stack(v, 1) for n, v in err.items()}   # (B, T-1)
    valid = M[:, 1:]
    return cases, stacked, valid


def report(name, cases, stacked, valid, show_internals):
    nvalid = int(valid.sum())
    print(f"\n=== {name}  (케이스 {len(cases)}, 유효 프레임 {nvalid}) ===")
    print(f"{'채널':28s} {'최대':>11s} {'중앙값':>11s} {'p99':>11s}"
          f" {'최대(deg)':>11s}  최악 케이스")
    rows = list(TARGETS) + ([(m, r, "?") for m, r in INTERNALS]
                            if show_internals else [])
    for mine, _, unit in rows:
        e = stacked[mine][valid]
        if e.numel() == 0:
            continue
        mx = e.max().item()
        med = e.median().item()
        p99 = e.quantile(0.99).item()
        per_case = stacked[mine].where(valid, torch.zeros_like(
            stacked[mine])).max(1).values
        worst = cases[int(per_case.argmax())][0]
        deg = f"{mx*RAD2DEG:11.3e}" if unit == "rad" else " " * 11
        print(f"{mine:28s} {mx:11.3e} {med:11.3e} {p99:11.3e} {deg}  {worst}")


def per_regime(name, cases, stacked, valid):
    """어느 구간에서 나빠지는지 -- 고받음각·고하중·저속으로 갈라 본다."""
    A, mask, T = pad_batch(cases, ["alpha_rad", "n_pilot_z", "vc_kts", "mach"])
    dev = stacked["elevator_pos_rad"].device
    al = torch.as_tensor(A["alpha_rad"][:, 1:], device=dev).abs()
    nz = torch.as_tensor(A["n_pilot_z"][:, 1:], device=dev).abs()
    vc = torch.as_tensor(A["vc_kts"][:, 1:], device=dev)
    mch = torch.as_tensor(A["mach"][:, 1:], device=dev)
    regimes = [
        ("전체", valid),
        ("고받음각 |a|>15deg", valid & (al > math.radians(15.0))),
        ("고하중 |nz|>5g", valid & (nz > 5.0)),
        ("저속 vc<250kt", valid & (vc < 250.0)),
        ("초음속 mach>0.9", valid & (mch > 0.9)),
    ]
    print(f"\n--- {name}: 구간별 최대오차 (rad) ---")
    hdr = f"{'구간':22s}" + "".join(f"{n:>12s}" for n, _, _ in TARGETS[:5])
    print(hdr + f"{'프레임':>10s}")
    for label, sel in regimes:
        if sel.sum() == 0:
            print(f"{label:22s}" + " " * (12 * 5) + f"{0:>10d}")
            continue
        line = f"{label:22s}"
        for mine, _, _ in TARGETS[:5]:
            line += f"{stacked[mine][sel].max().item():12.3e}"
        print(line + f"{int(sel.sum()):10d}")


# =============================================================================
# JSBSim 을 새로 띄워 독립 시퀀스로 (mach > 0.9 분기 포함)
# =============================================================================
def live(device: str, dtype, seconds: float = 60.0):
    sys.path.insert(0, str(HERE.parents[2]))
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    import jsb_channels as C

    props = {n: p for n, p in C.ALL}
    backend = JSBSimF16(dt_physics=DT)
    n = int(seconds * 120)

    # 무작위 시퀀스 + 고마하 케이스.  1~3 초마다 네 축을 다시 뽑는다.
    plans = []
    for seed, v0, h0, tag in [(7001, 400.0, 20000.0, "live_rand_v400"),
                              (7002, 300.0, 20000.0, "live_rand_v300"),
                              (7003, 650.0, 20000.0, "live_rand_v650_hiM"),
                              (7004, 250.0, 20000.0, "live_slow_v250"),
                              # mach 0.9 와 vc 250 kt 경계를 **양방향으로** 지나게
                              # 한다 -- tef 스위치의 세 값(0.349 / 0 / -0.0349)과
                              # kinematic 의 음수 detent(시간 0 = 즉시)를 다 밟는다
                              (7005, 700.0, 20000.0, "live_decel_v700"),
                              (7006, 300.0, 20000.0, "live_accel_v300")]:
        plans.append((tag, seed, v0, h0))

    results = []
    for tag, seed, v0, h0 in plans:
        rng = np.random.default_rng(seed)
        backend._h0_ft = h0
        backend.reset(0.0, 0.0, 0.0, v0, h0)
        fdm = backend._fdm
        rows, cmds = [], []
        u = (0.0, 0.0, 0.0, 1.0 if v0 >= 600 else 0.5)
        t_next = 0.0
        for k in range(n):
            t = k * DT
            if t >= t_next:
                if tag == "live_decel_v700":        # 감속: 아이들 + 순한 스틱
                    u = (float(rng.uniform(-0.3, 0.3)),
                         float(rng.uniform(-0.2, 0.2)), 0.0, 0.0)
                elif tag == "live_accel_v300":      # 가속: 풀 AB
                    u = (float(rng.uniform(-0.3, 0.3)),
                         float(rng.uniform(-0.2, 0.2)), 0.0, 1.0)
                else:
                    u = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)),
                         float(rng.uniform(-0.5, 0.5)),
                         1.0 if v0 >= 600 else float(rng.uniform(0.0, 1.0)))
                t_next = t + float(rng.uniform(1.0, 3.0))
            backend.set_controls(*u)
            fdm.run()
            cmds.append([fdm["fcs/aileron-cmd-norm"], fdm["fcs/elevator-cmd-norm"],
                         fdm["fcs/rudder-cmd-norm"], fdm["fcs/throttle-cmd-norm"]])
            rows.append([fdm[props[c]] for c in NEEDED_LIVE])
            h = fdm["position/h-sl-ft"]
            if not math.isfinite(h) or h <= 100.0 or h > 120000.0:
                break
        R = np.asarray(rows, dtype=np.float64)
        U = np.asarray(cmds, dtype=np.float64)
        S = {c: R[:, i] for i, c in enumerate(NEEDED_LIVE)}
        S["vg_fps"] = np.sqrt(S["vn_fps"] ** 2 + S["ve_fps"] ** 2)
        results.append((tag, S, U))
        print(f"  {tag}: {len(R)} 프레임, "
              f"alpha [{np.degrees(S['alpha_rad']).min():.1f},"
              f"{np.degrees(S['alpha_rad']).max():.1f}] deg, "
              f"mach [{S['mach'].min():.2f},{S['mach'].max():.2f}], "
              f"vc [{S['vc_kts'].min():.0f},{S['vc_kts'].max():.0f}] kt")

    # 배치로 대조
    dev = torch.device(device)
    T = max(len(S["t"]) for _, S, _ in results)
    B = len(results)
    keys = sorted(set(SENS + [r for _, r, _ in TARGETS] + SEEDS
                      + ["pitch_trim_cmd", "yaw_trim_cmd"]))
    A = {k: np.zeros((B, T)) for k in keys}
    U = np.zeros((B, T, 4))
    mask = np.zeros((B, T), dtype=bool)
    for b, (_, S, u) in enumerate(results):
        m = len(S["t"])
        mask[b, :m] = True
        U[b, :m] = u
        U[b, m:] = u[m - 1]
        for k in keys:
            A[k][b, :m] = S[k]
            A[k][b, m:] = S[k][m - 1]
    t = {k: torch.as_tensor(v, device=dev, dtype=dtype) for k, v in A.items()}
    ut = torch.as_tensor(U, device=dev, dtype=dtype)
    M = torch.as_tensor(mask, device=dev)

    flcs = BatchFLCS(B, device=device, dtype=dtype, dt=DT)
    flcs.reset(alpha_rad=t["alpha_rad"][:, 0], p_aero=t["p_aero_rad_s"][:, 0],
               q_aero=t["q_aero_rad_s"][:, 0], r_aero=t["r_aero_rad_s"][:, 0],
               n_pilot_z_norm=t["n_pilot_z"][:, 0],
               n_pilot_y_norm=t["n_pilot_y"][:, 0], mach=t["mach"][:, 0],
               vc_kts=t["vc_kts"][:, 0], vg_fps=t["vg_fps"][:, 0],
               ail_pos_norm=t["aileron_position"][:, 0],
               ele_pos_norm=t["elevator_pos_rad"][:, 0] / 0.436,
               tef_control=t["tef_control"][:, 0])
    flcs.e_roll_prev.copy_(t["roll_trim_error"][:, 0])
    flcs.e_pitch_prev.copy_(t["pitch_trim_error"][:, 0])
    flcs.e_yaw_prev.copy_(t["yaw_trim_error"][:, 0])

    err = {n: [] for n, _, _ in TARGETS}
    for k in range(1, T):
        out = flcs.step(ut[:, k, 0], ut[:, k, 1], ut[:, k, 2], ut[:, k, 3],
                        alpha_rad=t["alpha_rad"][:, k],
                        p_aero=t["p_aero_rad_s"][:, k],
                        q_aero=t["q_aero_rad_s"][:, k],
                        r_aero=t["r_aero_rad_s"][:, k],
                        n_pilot_z_norm=t["n_pilot_z"][:, k],
                        n_pilot_y_norm=t["n_pilot_y"][:, k],
                        mach=t["mach"][:, k], vc_kts=t["vc_kts"][:, k],
                        vg_fps=t["vg_fps"][:, k],
                        theta_rad=t["theta_rad"][:, k],
                        phi_rad=t["phi_rad"][:, k],
                        pitch_trim_cmd=t["pitch_trim_cmd"][:, k],
                        yaw_trim_cmd=t["yaw_trim_cmd"][:, k])
        m = M[:, k]
        for mine, ref, _ in TARGETS:
            err[mine].append(torch.where(
                m, (getattr(out, mine) - t[ref][:, k]).abs(),
                torch.zeros_like(m, dtype=dtype)))
    stacked = {n: torch.stack(v, 1) for n, v in err.items()}
    cases = [(tag, S) for tag, S, _ in results]
    report("live (JSBSim 새 인스턴스, 독립 시드)", cases, stacked, M[:, 1:], False)
    return cases, stacked, M[:, 1:]


NEEDED_LIVE = ["t", "alpha_rad", "p_aero_rad_s", "q_aero_rad_s", "r_aero_rad_s",
               "n_pilot_z", "n_pilot_y", "mach", "vc_kts", "vn_fps", "ve_fps",
               "theta_rad", "phi_rad", "pitch_trim_cmd", "yaw_trim_cmd",
               "aileron_control", "elevator_pos_rad", "rudder_pos_rad",
               "lef_pos_rad", "flaperon_mix_rad", "speedbrake_pos_rad",
               "throttle_pos_norm", "aileron_position", "tef_control",
               "roll_trim_error", "pitch_trim_error", "yaw_trim_error"]


# =============================================================================
# 속도
# =============================================================================
def bench(device: str, dtype, batches=(1024, 4096), frames=600):
    print(f"\n=== FLCS 속도 ({device}, {dtype}) ===")
    for B in batches:
        dev = torch.device(device)
        flcs = BatchFLCS(B, device=device, dtype=dtype, dt=DT)
        z = torch.zeros(B, device=dev, dtype=dtype)
        kw = dict(alpha_rad=z + 0.1, p_aero=z, q_aero=z, r_aero=z,
                  n_pilot_z_norm=z - 1.0, n_pilot_y_norm=z,
                  mach=z + 0.7, vc_kts=z + 400.0, vg_fps=z + 700.0,
                  theta_rad=z, phi_rad=z)
        a, e, r, th = z.clone(), z.clone(), z.clone(), z + 0.8
        for _ in range(50):
            flcs.step(a, e, r, th, **kw)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(frames):
            flcs.step(a, e, r, th, **kw)
        if device == "cuda":
            torch.cuda.synchronize()
        el = (time.perf_counter() - t0) / frames
        print(f"  B={B:5d}  {el*1e6:8.1f} us/frame   "
              f"{1.0/el:9.0f} frame/s   {B/el/1e6:7.2f} M(기체·프레임)/s")


# =============================================================================
# 마스크 리셋 / CUDA 그래프 안전성
# =============================================================================
BUFKEYS = ["h_m", "v_ms", "h_dot_ms", "psi", "phi", "p", "q", "r", "nz",
           "alpha", "npz", "npy", "mach", "vc", "vg", "theta", "v_kt"]
OUTKEYS = ["aileron_pos_rad", "elevator_pos_rad", "rudder_pos_rad",
           "lef_pos_rad", "flaperon_mix_rad", "throttle_pos_norm"]


def _make_stack(B, device, dtype, h0=20000.0):
    from autopilot import BatchAutopilot, BatchTargets
    return (BatchAutopilot(B, device=device, dtype=dtype, h0_ft=h0),
            BatchFLCS(B, device=device, dtype=dtype, dt=DT),
            BatchTargets(B, device=device, dtype=dtype, h0_ft=h0))


def _zero_stack(ap, fl, tg):
    ap.reset()
    fl.reset()
    tg.psi_cmd.zero_()
    tg.v_cmd_kt.fill_(400.0)
    tg.alt_cmd_ft.fill_(tg.h0_ft)


def _frame(ap, fl, tg, buf, rmask, dt=DT):
    """한 프레임: 리셋(마스크) -> 오토파일럿 -> 부호변환 -> FLCS.

    리셋이 **그래프 안**에 있다.  호스트 동기화가 하나라도 끼면 캡처가 깨진다.
    """
    ap.reset(mask=rmask)
    fl.reset(mask=rmask)
    tg.reset(buf["psi"], buf["v_kt"], mask=rmask)
    o = ap.update(h_m=buf["h_m"], v_ms=buf["v_ms"], h_dot_ms=buf["h_dot_ms"],
                  psi=buf["psi"], phi=buf["phi"], p=buf["p"], r=buf["r"],
                  nz=buf["nz"], psi_cmd=tg.psi_cmd, v_cmd_kt=tg.v_cmd_kt,
                  dt=dt, alt_cmd_ft=tg.alt_cmd_ft, into_buffer=True)
    a, e, rr, th = BatchFLCS.from_stick(o.aileron, o.elevator, o.rudder,
                                        o.throttle)
    return fl.step(a, e, rr, th, alpha_rad=buf["alpha"], p_aero=buf["p"],
                   q_aero=buf["q"], r_aero=buf["r"],
                   n_pilot_z_norm=buf["npz"], n_pilot_y_norm=buf["npy"],
                   mach=buf["mach"], vc_kts=buf["vc"], vg_fps=buf["vg"],
                   theta_rad=buf["theta"], phi_rad=buf["phi"])


def _fill(buf, R, k):
    """프레임 k 의 입력을 **고정 버퍼에 덮어쓴다** -- 배선이 하는 그대로.

    참조만 잡는 구현이었다면 여기서 지연 버퍼가 망가진다.
    """
    u = R[k]
    for i, (key, lo, hi) in enumerate([
            ("h_m", 1524.0, 9144.0), ("v_ms", 154.0, 334.0),
            ("h_dot_ms", -60.0, 60.0), ("psi", -3.14, 3.14),
            ("phi", -1.4, 1.4), ("p", -2.0, 2.0), ("q", -1.0, 1.0),
            ("r", -0.75, 0.75), ("nz", -2.0, 9.0), ("alpha", -0.35, 0.35),
            ("npz", -9.0, 2.0), ("npy", -0.5, 0.5), ("mach", 0.4, 1.25),
            ("vc", 150.0, 800.0), ("vg", 300.0, 1200.0)]):
        buf[key].copy_(lo + u[i] * (hi - lo))
    buf["theta"].copy_(-0.8 + u[0] * 1.6)
    buf["v_kt"].copy_(300.0 + u[1] * 350.0)


def _run(B, device, dtype, R, frames, mask_plan, graph=False):
    ap, fl, tg = _make_stack(B, device, dtype)
    buf = {k: torch.zeros(B, device=device, dtype=dtype) for k in BUFKEYS}
    rmask = torch.zeros(B, device=device, dtype=torch.bool)
    rec = []
    g = out = None
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _fill(buf, R, 0)
            for _ in range(3):
                _frame(ap, fl, tg, buf, rmask)
        torch.cuda.current_stream().wait_stream(s)
        _zero_stack(ap, fl, tg)          # 준비 실행이 더럽힌 상태를 다시 민다
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _frame(ap, fl, tg, buf, rmask)
        _zero_stack(ap, fl, tg)
    for k in range(frames):
        _fill(buf, R, k)
        m = mask_plan(k)
        if m is None:
            rmask.zero_()
        else:
            rmask.copy_(m)
        if graph:
            g.replay()
        else:
            out = _frame(ap, fl, tg, buf, rmask)
        rec.append(torch.stack([getattr(out, n) for n in OUTKEYS]).clone())
    return torch.stack(rec), (ap, fl, tg)


def graph_tests(device: str, dtype, B: int = 64, frames: int = 400):
    print(f"\n=== 마스크 리셋 / CUDA 그래프 검증 (B={B}, {frames} 프레임, "
          f"{device}, {str(dtype).split('.')[-1]}) ===")
    dev = torch.device(device)
    gen = torch.Generator().manual_seed(4242)
    R = torch.rand(frames, 15, B, generator=gen).to(device=dev, dtype=dtype)

    half = B // 2
    plans = torch.zeros(frames, B, device=dev, dtype=torch.bool)
    for i in range(half):                    # 판 0..31 만, 서로 다른 프레임에
        plans[50 + i * 5, i] = True
    none_plan = lambda k: None                                  # noqa: E731
    some_plan = lambda k: plans[k]                              # noqa: E731

    A, _ = _run(B, device, dtype, R, frames, none_plan)
    Bm, _ = _run(B, device, dtype, R, frames, some_plan)

    ok = True
    print("\n[1] 마스크 밖 판 보존 -- 판 32~63 은 리셋을 한 번도 안 받는다")
    d = (A[:, :, half:] - Bm[:, :, half:]).abs().max().item()
    ok &= d == 0.0
    print(f"    리셋 없는 실행과의 비트 차이 {d:.3e}   "
          f"{'OK' if d == 0.0 else '** 틀림 **'}")

    print("[2] 마스크 안 판은 실제로 바뀌는가 -- 안 바뀌면 리셋이 안 먹은 것")
    ch = (A[:, :, :half] - Bm[:, :, :half]).abs().amax(dim=(0, 1))
    n = int((ch > 0).sum())
    ok &= n == half
    print(f"    {half} 판 중 {n} 판이 달라짐 (최대 {ch.max().item():.3e})   "
          f"{'OK' if n == half else '** 틀림 **'}")

    print("[3] 마스크 리셋 == 새 객체로 다시 시작")
    # 새 객체 쪽도 첫 프레임에 같은 리셋을 받아야 한다.  `BatchTargets` 는 갓
    # 만들면 psi_cmd=0 / v_cmd=400 이고 리셋이 있어야 스폰 상태를 물어 오므로,
    # 리셋 없이 비교하면 목표만 다른 것을 잡아내게 된다 (실제로 처음엔 그렇게
    # 짰다가 3.54 가 나왔다).
    f0 = 137
    allm = torch.ones(B, device=dev, dtype=torch.bool)
    C, _ = _run(B, device, dtype, R, frames,
                lambda k: allm if k == f0 else None)
    D, _ = _run(B, device, dtype, R[f0:], frames - f0,
                lambda k: allm if k == 0 else None)
    d = (C[f0:] - D).abs().max().item()
    ok &= d == 0.0
    print(f"    프레임 {f0} 에서 전판 리셋 후 비트 차이 {d:.3e}   "
          f"{'OK' if d == 0.0 else '** 틀림 **'}")

    if device == "cuda":
        print("[4] eager vs CUDA 그래프 -- 리셋을 그래프 **안**에 넣고")
        E, _ = _run(B, device, dtype, R, frames, some_plan, graph=True)
        d = (Bm - E).abs().max().item()
        ok &= d == 0.0
        print(f"    비트 차이 {d:.3e}   {'OK' if d == 0.0 else '** 틀림 **'}")

        print("[5] 상태 텐서 주소 고정 -- 재대입하면 그래프에서만 조용히 틀린다")
        ap, fl, tg = _make_stack(B, device, dtype)
        buf = {k: torch.zeros(B, device=device, dtype=dtype) for k in BUFKEYS}
        rm = torch.zeros(B, device=device, dtype=torch.bool)
        watch = ([(f"flcs.{k}", fl, k) for k in fl.N_STATE_KEYS]
                 + [("ap._i_nz", ap, "_i_nz"), ("ap._i_v", ap, "_i_v"),
                    ("tg.psi_cmd", tg, "psi_cmd"),
                    ("tg.v_cmd_kt", tg, "v_cmd_kt"),
                    ("tg.alt_cmd_ft", tg, "alt_cmd_ft")])
        before = {n: getattr(o, a).data_ptr() for n, o, a in watch}
        for k in range(12):
            _fill(buf, R, k)
            rm.copy_(plans[50 + k])
            _frame(ap, fl, tg, buf, rm)
        moved = [n for n, o, a in watch
                 if getattr(o, a).data_ptr() != before[n]]
        ok &= not moved
        print(f"    감시 {len(watch)} 개 중 주소가 바뀐 것 {len(moved)}   "
              f"{'OK' if not moved else '** ' + ','.join(moved) + ' **'}")

    print(f"\n  => {'전부 통과' if ok else '**실패한 검사가 있다**'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="*",
                    default=["trim", "step", "doublet", "random", "edge"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--internals", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--graph", action="store_true",
                    help="마스크 리셋 + CUDA 그래프 비트 동일성")
    a = ap.parse_args()
    dtype = torch.float32 if a.float32 else torch.float64

    if a.graph:
        good = graph_tests("cpu", dtype)
        if torch.cuda.is_available():
            for dt_ in (torch.float32, torch.float64):
                good &= graph_tests("cuda", dt_)
        return 0 if good else 1
    if a.bench:
        for devn in ("cpu", "cuda"):
            if devn == "cuda" and not torch.cuda.is_available():
                continue
            for dt_ in (torch.float32, torch.float64):
                bench(devn, dt_)
        return 0
    if a.live:
        live(a.device, dtype)
        return 0
    for name in a.datasets:
        if not (REF / f"{name}.npz").exists():
            print(f"(없음) {name}")
            continue
        got = run_dataset(name, a.device, dtype, a.internals)
        if got is None:
            continue
        cases, stacked, valid = got
        report(name, cases, stacked, valid, a.internals)
        per_regime(name, cases, stacked, valid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""학습 환경 전체를 원본(`aircombat_gym`, 채점 환경)과 대조한다.  기록: `docs/학습환경_원본대조.md`.

계층별 대조(`fdm_verify` 한 프레임, `autopilot_verify --closed` 결정 하나, `combat_verify`
규칙, `obs_v2_verify` 관측)가 다 통과해도 **엮은 전체**가 같다는 보장은 없다.  여기는
엮은 것을 본다.

    python gpu/env_verify.py reset                      리셋 직후 상태 (원본 do_trim 대 트림 표)
    python gpu/env_verify.py step [--device cuda]       같은 스폰·같은 행동열로 판 한 스텝씩 (10 초)
    python gpu/env_verify.py stress --out a.json        극단 씨앗 72 기 x 120 초, 비유한·발산 검사
    python gpu/env_verify.py stress --orig --out o.json   같은 씨앗을 원본 JSBSim 으로
    python gpu/env_verify.py obs                        극단 궤적에서 학습 경로 관측 대 채점 경로 관측
    python gpu/env_verify.py dist --side orig --mode ace --out o.json    결과 분포 (원본, 여러 프로세스)
    python gpu/env_verify.py dist --side gpu  --mode ace --out g.json    결과 분포 (학습 환경 코드)
    python gpu/env_verify.py cmp o.json g.json          두 분포를 신뢰구간·z 검정으로

`--device cpu` 면 torch 경로, `cuda` 면 융합 커널 경로다 (`combat.load_dynamics`).  출력은
`--out` 으로 준 곳에만 쓴다 -- `runs/` 는 읽기만 한다 (v1·v2 체크포인트).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT, ROOT / "student", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import combat as C  # noqa: E402

FT, KT, DT = 0.3048, 0.514444, 0.05
NINE = ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")
W_V1 = ROOT / "student" / "runs" / "g0probe" / "last.zip"
W_V2 = ROOT / "student" / "runs" / "v2obs" / "last.zip"
H_GRID, V_GRID, A_GRID = (-30.0, 0.0, 30.0), (-20.0, 0.0, 20.0), (-1000.0, 0.0, 1000.0)


class _Seat:
    seat, foe_seat = "red", "blue"


def _abeam(rng, swap_p=0.7):
    """학습 배치 (`combat.BatchEngine` 기본값과 같은 분포, 원본 `Initial` 로)."""
    from aircombat_gym.wvr.envs.base import Initial
    psi = (rng.uniform(-10.0, 10.0), 180.0 + rng.uniform(-10.0, 10.0))
    v = (rng.uniform(300.0, 600.0), 325.0)
    xy = ((-304.8, 0.0), (304.8, 0.0))
    if rng.random() < swap_p:
        psi, v, xy = psi[::-1], v[::-1], xy[::-1]
    return Initial("abeam", xy, psi, v, (20000.0, 20000.0))


def _kin9(st):
    vh = st.v * math.cos(st.gamma)
    return [st.x, st.y, st.h, st.phi, st.theta, st.psi,
            math.sin(st.track) * vh, math.cos(st.track) * vh, st.h_dot]


def _combat():
    from aircombat_gym.wvr.envs.base import Combat
    return Combat(t_max=200.0, track_lock=1.0, flat_damage=0.33, wez_cone_deg=30.0)


# =============================================================================
# reset -- 리셋 직후 상태
# =============================================================================

def cmd_reset(a) -> int:
    import combat_plant as CP
    from rbdyn import euler_from_quat
    from aircombat_gym.core.aircraft import Aircraft
    keys = ("phi", "theta", "alpha", "u", "v", "w", "n2", "ptrim", "ele", "thr")
    print(f"{'kt':>5} " + " ".join(f"{k:>9}" for k in keys) + "   (GPU - 원본, rad / ft/s / 정규화)")
    worst = 0.0
    for v in (300.0, 325.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0):
        for psi_deg in (7.0, 97.0):
            ac = Aircraft(h0_ft=20000.0)
            ac.reset(x=0.0, y=0.0, psi=math.radians(psi_deg), v_kt=v)
            f = ac.backend._fdm
            j = dict(phi=f["attitude/phi-rad"], theta=f["attitude/theta-rad"],
                     alpha=f["aero/alpha-rad"], u=f["velocities/u-fps"], v=f["velocities/v-fps"],
                     w=f["velocities/w-fps"], n2=f["propulsion/engine[0]/n2"],
                     ptrim=f["fcs/pitch-trim-cmd-norm"], ele=f["fcs/elevator-pos-rad"],
                     thr=0.5 * f["fcs/throttle-pos-norm"])
            dyn = CP.FullDynamics(n=1, device="cpu", dtype=torch.float64)
            S = torch.zeros((1, 2, 9), dtype=torch.float64)
            S[0, :, 2] = 20000.0 * FT
            S[0, :, 5] = math.radians(psi_deg)
            S[0, :, 6] = math.sin(math.radians(psi_deg)) * v * KT
            S[0, :, 7] = math.cos(math.radians(psi_deg)) * v * KT
            dyn.reset(S, None)
            ph, th, _ = (float(x[0]) for x in euler_from_quat(dyn.rb.quat))
            uvw = (dyn.rb.uvw[0] / FT).tolist()
            g = dict(phi=ph, theta=th, alpha=math.atan2(uvw[2], uvw[0]), u=uvw[0], v=uvw[1],
                     w=uvw[2], n2=float(dyn.n2[0]), ptrim=float(dyn.pitch_trim[0]),
                     ele=float(dyn.flcs.ele_pos_norm[0]) * CP.ELEVATOR_RANGE_RAD,
                     thr=float(dyn.ap_cmd[0, 3]))
            d = {k: g[k] - j[k] for k in keys}
            worst = max(worst, abs(d["phi"]), abs(d["theta"]))
            print(f"{v:>5.0f} " + " ".join(f"{d[k]:>+9.1e}" for k in keys) + f"   psi {psi_deg:.0f}")
    print(f"\n자세 최대 |차| {worst:.2e} rad  (트림 뱅크를 모르던 옛 리셋은 1.4e-3 ~ 2.8e-3)")
    return int(a.check and worst > 1e-5)


# =============================================================================
# step -- 판 전체 한 스텝씩
# =============================================================================

def _run_original(ic, steps, mode, seed):
    from aircombat_gym.wvr.baselines import Ace
    from aircombat_gym.wvr.envs.base import DuelEnv
    c = _combat()
    snap = c.reset(ic)
    ace = {s: Ace() for s in ("red", "blue")}
    rng = np.random.default_rng(seed)
    rec = dict(S0=[_kin9(c.ac[s].state) for s in ("red", "blue")], steps=[])
    for _ in range(steps):
        if mode == "ace":
            act = {s: ace[s].act(snap[s]) for s in ("red", "blue")}
        elif mode == "cont":
            # 연속 행동 (2026-11-20) -- 교수님 continuous 모드와 같이 기수 x30 도 · 속도 x20 kt 안의 실수
            act = {"red": (float(rng.uniform(-30.0, 30.0)), float(rng.uniform(-20.0, 20.0)), 0.0),
                   "blue": ace["blue"].act(snap["blue"])}
        else:
            act = {"red": (float(rng.choice(H_GRID)), float(rng.choice(V_GRID)), 0.0),
                   "blue": ace["blue"].act(snap["blue"])}
        info = c.step(act)
        ended, _won, reason = DuelEnv.verdict(_Seat(), c)
        rec["steps"].append(dict(
            act=(act["red"], act["blue"]), S=[_kin9(c.ac[s].state) for s in ("red", "blue")],
            health=(c.health["red"], c.health["blue"]), track=(c.track["red"], c.track["blue"]),
            in_wez=(info["red"]["in_wez"], info["blue"]["in_wez"]),
            outcome=reason if ended else "running"))
        snap = info
        if ended:
            break
    return rec


def _run_engine(recs, dtype, device):
    B = len(recs)
    eng = C.BatchEngine(n=B, device=device, dtype=dtype, seed=0, auto_reset=False, t_max=200.0)
    eng.reset()
    S0 = torch.zeros((B, 2, 9), dtype=dtype, device=device)
    for i, r in enumerate(recs):
        for s in range(2):
            x, y, h, _ph, _th, psi, vx, vy, vz = r["S0"][s]
            S0[i, s] = torch.tensor([x, y, h, 0.0, 0.0, psi, vx, vy, vz], dtype=dtype)
    eng.S.copy_(S0)
    eng.dyn.reset(eng.S, None)
    eng.health.fill_(1.0); eng.track.zero_(); eng.t.zero_(); eng.n_step.zero_()
    out = [dict(S0=eng.S[i].double().cpu().numpy().copy(), steps=[]) for i in range(B)]
    for k in range(max(len(r["steps"]) for r in recs)):
        act = torch.zeros((B, 2, 3), dtype=dtype, device=device)
        for i, r in enumerate(recs):
            st = r["steps"][min(k, len(r["steps"]) - 1)]
            act[i, 0] = torch.tensor(st["act"][0], dtype=dtype)
            act[i, 1] = torch.tensor(st["act"][1], dtype=dtype)
        S, info = eng.step(None, act)
        Sn, H = S.double().cpu().numpy(), info["health"].double().cpu().numpy()
        Tr, W = info["track"].double().cpu().numpy(), info["eng"]["in_wez"].cpu().numpy()
        oc = info["outcome"].cpu().numpy()
        for i in range(B):
            out[i]["steps"].append(dict(S=Sn[i].copy(), health=H[i].copy(), track=Tr[i].copy(),
                                        in_wez=W[i].copy(), outcome=C.OUTCOME_NAMES[int(oc[i])]))
    return out


def cmd_step(a) -> int:
    dtype = getattr(torch, a.dtype)
    rng = np.random.default_rng(1)
    recs = [_run_original(_abeam(rng), a.steps, a.mode, 100 + i) for i in range(a.n)]
    gs = _run_engine(recs, dtype, a.device)
    print(f"원본 대 학습 환경 ({a.device}, {a.dtype}), ABEAM, {a.mode}, {a.n} 판 -- 같은 행동열 재생")
    d0 = np.array([np.abs(np.array(r["S0"][s]) - g["S0"][s]) for r, g in zip(recs, gs)
                   for s in range(2)])
    print("  리셋 직후 |차| 최대: " + "  ".join(f"{n} {d0[:, j].max():.1e}" for j, n in enumerate(NINE)))
    print(f"  {'스텝':>5}{'t[s]':>6}{'판':>4}{'|dpos| 중앙/최대 [m]':>24}{'|dpsi|[deg]':>13}"
          f"{'|dV|[m/s]':>11}{'|dhealth|':>11}{'|dtrack|':>10}{'wez 다름':>9}{'판정 다름':>9}")
    bad = 0
    for mk in (0, 1, 5, 10, 20, 40, 100, 199, 399):
        rows = []
        for r, g in zip(recs, gs):
            if mk >= len(r["steps"]):
                continue
            ro, go = r["steps"][mk], g["steps"][mk]
            rows.append((
                max(math.dist(ro["S"][s][:3], go["S"][s][:3]) for s in range(2)),
                max(abs(math.degrees((ro["S"][s][5] - go["S"][s][5] + math.pi) % (2 * math.pi)
                                     - math.pi)) for s in range(2)),
                max(math.dist(ro["S"][s][6:9], go["S"][s][6:9]) for s in range(2)),
                max(abs(ro["health"][s] - go["health"][s]) for s in range(2)),
                max(abs(ro["track"][s] - go["track"][s]) for s in range(2)),
                int(any(bool(ro["in_wez"][s]) != bool(go["in_wez"][s]) for s in range(2))),
                int(ro["outcome"] != go["outcome"])))
        if not rows:
            continue
        R = np.array(rows)
        if mk <= 199:
            bad += int(R[:, 5].sum() + R[:, 6].sum())
        print(f"  {mk:>5}{(mk + 1) * DT:>6.2f}{len(rows):>4}{np.median(R[:, 0]):>12.3f}/{R[:, 0].max():<11.3f}"
              f"{R[:, 1].max():>13.4f}{R[:, 2].max():>11.4f}{R[:, 3].max():>11.1e}{R[:, 4].max():>10.1e}"
              f"{int(R[:, 5].sum()):>9}{int(R[:, 6].sum()):>9}")
    print(f"  10 초 안 WEZ·판정 불일치 {bad} 건")
    return int(a.check and bad > 0)


# =============================================================================
# stress -- 극단 상태
# =============================================================================

#: name, vt_kt, alpha, phi, theta [deg], p, q, r [rad/s], h_ft, 급유 만땅
SCEN = [
    ("trim", None, 0, 0, 0, 0, 0, 0, 20000, False),
    ("inverted", 325, 3, 180, 0, 0, 0, 0, 20000, False),
    ("knife", 325, 3, 90, 0, 0, 0, 0, 20000, False),
    ("stall", 150, 35, 0, 35, 0, 0, 0, 20000, False),
    ("deepstall", 100, 60, 0, 60, 0, 0, 0, 20000, False),
    ("spin", 150, 45, 20, 0, 2.0, 0.3, 1.5, 20000, False),
    ("tailslide", 40, 0, 0, 85, 0, 0, 0, 20000, False),
    ("nearzero", 2, 0, 0, 0, 0, 0, 0, 20000, False),
    ("alt50k", 350, 5, 0, 5, 0, 0, 0, 50000, False),
    ("alt70k", 250, 10, 0, 10, 0, 0, 0, 70000, False),
    ("lowdive", 500, 0, 0, -30, 0, 0, 0, 1000, False),
    ("underground", 325, 3, 0, 3, 0, 0, 0, -2000, False),
    ("supersonic", 1000, 0, 0, -10, 0, 0, 0, 20000, False),
    ("heavy", 325, 3, 0, 3, 0, 0, 0, 20000, True),
    ("yawrate", 325, 3, 0, 3, 0, 0, 3.0, 20000, False),
    ("pitchrate", 500, 2, 0, 2, 0, 2.0, 0, 20000, False),
    ("heavyslow", 200, 15, 0, 15, 0, 0, 0, 20000, True),
    ("invdive", 400, 0, 180, -60, 0, 0, 0, 20000, False),
]
FUEL_CAP = 12953.611538065037


def _stress_cases():
    out = []
    for si, s in enumerate(SCEN):
        for m in ("hold", "rand"):
            for pi_, psi in enumerate((0.0, 100.0)):
                out.append(dict(scen=s[0], mode=m, psi=psi, seed=1000 * si + 10 * pi_ + (m == "rand")))
    return out


def _stress_actions(seed, n):
    r = np.random.default_rng(seed)
    return [(H_GRID[r.integers(3)], V_GRID[r.integers(3)], A_GRID[r.integers(3)]) for _ in range(n)]


def _stress_gpu(a):
    import rbdyn as RB
    from combat_plant import FullDynamics
    dt = getattr(torch, a.dtype)
    dev = torch.device(a.device)
    cs = _stress_cases()
    N = len(cs)
    n = N // 2
    dyn = FullDynamics(n, device=dev, dtype=dt)
    if dev.type == "cuda":
        import fused_fdm
        fused_fdm.attach(dyn)
    S = torch.zeros(n, 2, 9, dtype=dt, device=dev)
    psi = torch.tensor([math.radians(c["psi"]) for c in cs], dtype=dt, device=dev).reshape(n, 2)
    S[..., 2] = 20000.0 * FT
    S[..., 5] = psi
    S[..., 6], S[..., 7] = 325.0 * KT * torch.sin(psi), 325.0 * KT * torch.cos(psi)
    dyn.reset(S)
    rb = dyn.rb
    spec = {s[0]: s for s in SCEN}
    f = dict(dtype=dt, device=dev)
    with torch.no_grad():
        for i, c in enumerate(cs):
            s = spec[c["scen"]]
            if s[1] is None:
                continue
            _, vt, al, ph, th, p, q, r, h, heavy = s
            V, al = vt * KT, math.radians(al)
            rb.uvw[i] = torch.tensor([V * math.cos(al), 0.0, V * math.sin(al)], **f)
            rb.quat[i] = RB.quat_from_euler(*(torch.tensor(math.radians(x), **f)
                                              for x in (ph, th, c["psi"])))
            rb.pqr[i] = torch.tensor([p, q, r], **f)
            rb.pos_ned[i, 2] = -h * FT
            if heavy:
                dyn.fuel[i] = FUEL_CAP
        rb._fresh.fill_(True)
    steps = int(round(a.sec * 20))
    acts = torch.zeros(steps, N, 3, dtype=dt)
    for i, c in enumerate(cs):
        if c["mode"] == "rand":
            acts[:, i] = torch.tensor(_stress_actions(c["seed"], steps), dtype=dt)
    acts = acts.to(dev)
    first_bad = torch.full((N,), -1, dtype=torch.int64, device=dev)
    big = torch.tensor(1e30, dtype=torch.float64, device=dev)
    tr = dict(vmax=-big.expand(N).clone(), vmin=big.expand(N).clone(), hmin=big.expand(N).clone(),
              hmax=-big.expand(N).clone(), pqrmax=torch.zeros(N, dtype=torch.float64, device=dev),
              amax=torch.zeros(N, dtype=torch.float64, device=dev),
              nzmax=torch.zeros(N, dtype=torch.float64, device=dev))
    t0 = time.time()
    with torch.no_grad():
        for k in range(steps):
            d = acts[k].reshape(n, 2, 3)
            Sc = dyn.step(None, d[..., 0], d[..., 1], d[..., 2]).reshape(N, 9)
            fin = (torch.isfinite(Sc).all(-1) & torch.isfinite(rb.uvw).all(-1)
                   & torch.isfinite(rb.pqr).all(-1) & torch.isfinite(rb.quat).all(-1)
                   & torch.isfinite(dyn.n_pilot).all(-1) & torch.isfinite(dyn.a_body).all(-1)
                   & torch.isfinite(dyn.ap._state).all(0) & torch.isfinite(dyn.n2))
            first_bad = torch.where((~fin) & (first_bad < 0), torch.full_like(first_bad, k), first_bad)
            ok = first_bad < 0
            V = torch.linalg.vector_norm(rb.uvw, dim=-1).double()
            h = (-rb.pos_ned[:, 2] / FT).double()
            upd = dict(vmax=torch.maximum(tr["vmax"], V), vmin=torch.minimum(tr["vmin"], V),
                       hmin=torch.minimum(tr["hmin"], h), hmax=torch.maximum(tr["hmax"], h),
                       pqrmax=torch.maximum(tr["pqrmax"], rb.pqr.abs().amax(-1).double()),
                       amax=torch.maximum(tr["amax"], torch.atan2(rb.uvw[:, 2], rb.uvw[:, 0]).abs().double()),
                       nzmax=torch.maximum(tr["nzmax"], dyn.n_pilot[:, 2].abs().double()))
            for key, v in upd.items():
                tr[key] = torch.where(ok, v, tr[key])
            if (k + 1) % 400 == 0:
                print(f"  {k + 1}/{steps}  비유한 {int((~ok).sum())}  {time.time() - t0:.0f} s", flush=True)
    Sf = rb.to_contract().double().cpu()
    fb = first_bad.cpu()
    T = {k: v.cpu() for k, v in tr.items()}
    return [dict(c, first_bad=int(fb[i]), vmax_kt=float(T["vmax"][i]) / KT, vmin_kt=float(T["vmin"][i]) / KT,
                 hmin=float(T["hmin"][i]), hmax=float(T["hmax"][i]), pqrmax=float(T["pqrmax"][i]),
                 amax_deg=math.degrees(float(T["amax"][i])), nzmax=float(T["nzmax"][i]),
                 final_h=float(Sf[i, 2]) / FT, final_v_kt=float(torch.linalg.vector_norm(Sf[i, 6:9])) / KT)
            for i, c in enumerate(cs)]


def _stress_orig_one(job):
    c, sec = job
    from aircombat_gym.core.aircraft import Aircraft
    s = {x[0]: x for x in SCEN}[c["scen"]]
    ac = Aircraft()
    ac.reset(x=0.0, y=0.0, psi=math.radians(c["psi"]), v_kt=325.0)
    f = ac.backend._fdm
    if s[1] is not None:
        _, vt, al, ph, th, p, q, r, h, heavy = s
        for k, v in (("h-sl-ft", h), ("vt-kts", vt), ("alpha-deg", al), ("beta-deg", 0.0),
                     ("phi-deg", ph), ("theta-deg", th), ("psi-true-deg", c["psi"] % 360.0),
                     ("p-rad_sec", p), ("q-rad_sec", q), ("r-rad_sec", r)):
            f[f"ic/{k}"] = v
        f.run_ic()
        if heavy:
            for t in range(8):
                try:
                    f[f"propulsion/tank[{t}]/contents-lbs"] = 1e5
                except Exception:  # noqa: BLE001
                    break
    steps = int(round(sec * 20))
    acts = _stress_actions(c["seed"], steps) if c["mode"] == "rand" else None
    first_bad, err = -1, ""
    st = dict(vmax=-1e30, vmin=1e30, hmin=1e30, hmax=-1e30, pqrmax=0.0, amax=0.0, nzmax=0.0)
    for k in range(steps):
        try:
            ac.hold() if acts is None else ac.step(*acts[k])
        except Exception as e:  # noqa: BLE001
            first_bad, err = k, f"{type(e).__name__}: {e}"[:160]
            break
        vals = [f[x] for x in ("velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
                               "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
                               "position/h-sl-ft", "accelerations/n-pilot-z-norm")]
        if not all(math.isfinite(x) for x in vals):
            first_bad = k
            break
        u, v, w, p, q, r, h, nz = vals
        V = math.sqrt(u * u + v * v + w * w) * FT
        st.update(vmax=max(st["vmax"], V), vmin=min(st["vmin"], V), hmin=min(st["hmin"], h),
                  hmax=max(st["hmax"], h), pqrmax=max(st["pqrmax"], abs(p), abs(q), abs(r)),
                  amax=max(st["amax"], abs(math.atan2(w, u))), nzmax=max(st["nzmax"], abs(nz)))
    return dict(c, first_bad=first_bad, err=err, vmax_kt=st["vmax"] / KT, vmin_kt=st["vmin"] / KT,
                hmin=st["hmin"], hmax=st["hmax"], pqrmax=st["pqrmax"], amax_deg=math.degrees(st["amax"]),
                nzmax=st["nzmax"], final_h=f["position/h-sl-ft"], final_v_kt=f["velocities/vt-fps"] * FT / KT)


def cmd_stress(a) -> int:
    if a.orig:
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            res = pool.map(_stress_orig_one, [(c, a.sec) for c in _stress_cases()], chunksize=1)
    else:
        res = _stress_gpu(a)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=0), encoding="utf-8")
    for r in res:
        print(f"{r['scen']:12s} {r['mode']:4s} psi{r['psi']:5.0f}  비유한@{r['first_bad']:5d}  "
              f"V {r['vmin_kt']:7.1f}-{min(r['vmax_kt'], 99999):7.1f} kt  h {r['hmin']:8.0f}-{min(r['hmax'], 1e7):8.0f}  "
              f"pqr {min(r['pqrmax'], 999):6.2f}  a {r['amax_deg']:6.1f}  끝 h {r['final_h']:8.0f} V {r['final_v_kt']:7.1f} "
              f"{r.get('err', '')}")
    nbad = sum(r["first_bad"] >= 0 for r in res)
    print(f"\n비유한 {nbad} / {len(res)}")
    return int(a.check and nbad > 0)


# =============================================================================
# obs -- 극단 궤적에서 학습 경로 관측 대 채점 경로 관측
# =============================================================================

#: vt_kt, alpha, phi, theta, p, q, r, h_ft
OBS_SEEDS = [
    (325, 3, 0, 3, 0, 0, 0, 20000), (325, 3, 180, 0, 0, 0, 0, 20000), (325, 3, 90, 0, 0, 0, 0, 20000),
    (150, 35, 0, 35, 0, 0, 0, 20000), (150, 45, 20, 0, 2.0, 0.3, 1.5, 20000), (40, 0, 0, 85, 0, 0, 0, 20000),
    (60, 0, 0, -88, 0, 0, 0, 20000), (1000, 0, 0, -10, 0, 0, 0, 20000), (500, 2, 0, 2, 0, 2.0, 0, 20000),
    (325, 3, 0, 3, 0, 0, 3.0, 20000), (400, 0, 180, -60, 0, 0, 0, 20000), (600, 0, 0, 89.5, 0, 0, 0, 20000),
]


def _obs_tape(n_pairs, steps, seed):
    """극단 씨앗 두 기체를 가까이 붙여 무작위 행동으로 굴린 궤적 (T, P, 2, 9)."""
    import rbdyn as RB
    from combat_plant import FullDynamics
    dt = torch.float64
    rng = np.random.default_rng(seed)
    dyn = FullDynamics(n_pairs, device="cpu", dtype=dt)
    S = torch.zeros(n_pairs, 2, 9, dtype=dt)
    S[..., 2] = 20000 * FT
    psi = torch.tensor(rng.uniform(-math.pi, math.pi, (n_pairs, 2)))
    S[..., 5] = psi
    S[..., 6], S[..., 7] = 325 * KT * torch.sin(psi), 325 * KT * torch.cos(psi)
    dyn.reset(S)
    rb = dyn.rb
    kind = []
    with torch.no_grad():
        for p in range(n_pairs):
            mode = p % 4        # 0 무작위 근접, 1 정면 교차(거리 0 을 지난다), 2 꼬리 60 m, 3 극단 둘
            for s in range(2):
                i = 2 * p + s
                pick = mode == 3 or (s == 0 and mode == 0)
                vt, al, ph, th, pp, qq, rr, h = OBS_SEEDS[int(rng.integers(len(OBS_SEEDS)))] if pick \
                    else OBS_SEEDS[0]
                ps = float(psi[p, s])
                if s == 1 and mode == 1:
                    ps = float(psi[p, 0]) + math.pi
                if s == 1 and mode == 2:
                    ps = float(psi[p, 0])
                V, al = vt * KT, math.radians(al)
                rb.uvw[i] = torch.tensor([V * math.cos(al), 0.0, V * math.sin(al)], dtype=dt)
                rb.quat[i] = RB.quat_from_euler(*(torch.tensor(x, dtype=dt) for x in
                                                  (math.radians(ph), math.radians(th), ps)))
                rb.pqr[i] = torch.tensor([pp, qq, rr], dtype=dt)
                rb.pos_ned[i, 2] = -h * FT
            ps0 = float(psi[p, 0])
            if mode in (1, 2):
                dist = 400.0 if mode == 1 else 60.0
                off = torch.tensor([dist * math.cos(ps0), dist * math.sin(ps0), 0.0], dtype=dt)
            else:
                d = rng.normal(size=3)
                off = torch.tensor(d / np.linalg.norm(d) * rng.uniform(40, 600), dtype=dt)
            # 쌍마다 출발점을 1~5 km 옮긴다 -- 모든 궤적이 원점에서 출발하면 느린 씨앗(2 kt)의
            # 판 경계가 위치 점프(75 m)로 안 잡혀 채점 경로만 리셋을 건너뛴다 (시험의 허점).
            b = rng.uniform(-math.pi, math.pi)
            rr_ = rng.uniform(1000.0, 5000.0)
            base = torch.tensor([rr_ * math.cos(b), rr_ * math.sin(b), 0.0], dtype=dt)
            rb.pos_ned[2 * p] += base
            rb.pos_ned[2 * p + 1] = rb.pos_ned[2 * p] + off
            kind.append(mode)
        rb._fresh.fill_(True)
    head_on = torch.tensor(np.array(kind) == 1)
    tape = np.zeros((steps, n_pairs, 2, 9))
    act = np.zeros((steps, n_pairs), dtype=np.int64)
    with torch.no_grad():
        for k in range(steps):
            tape[k] = rb.to_contract().reshape(n_pairs, 2, 9).numpy()
            ai = rng.integers(0, 9, n_pairs)
            bi = rng.integers(0, 27, n_pairs)
            act[k] = ai
            d = torch.zeros(n_pairs, 2, 3, dtype=dt)
            d[:, 0, 0] = torch.tensor(np.array(H_GRID)[ai // 3])
            d[:, 0, 1] = torch.tensor(np.array(V_GRID)[ai % 3])
            d[:, 1, 0] = torch.tensor(np.array(H_GRID)[bi // 9])
            d[:, 1, 1] = torch.tensor(np.array(V_GRID)[(bi // 3) % 3])
            d[:, 1, 2] = torch.tensor(np.array(A_GRID)[bi % 3])
            if k < 60:
                d[head_on] = 0.0            # 교차 판은 첫 3 초 직진 -- 정말로 스치게
            dyn.step(None, d[..., 0], d[..., 1], d[..., 2])
    return tape, act


def cmd_obs(a) -> int:
    import my_network as MN
    import my_observation_v2 as M
    from aircombat_gym.wvr import obs as O
    import obs_v2 as G2
    t0 = time.time()
    tape, act = _obs_tape(a.pairs, a.steps, a.seed)
    if not a.f64_input:
        # 채점 환경의 원시 관측은 float32 (`aircombat_gym.wvr.obs.encode`), 학습 엔진 S 도 float32
        tape = tape.astype(np.float32).astype(np.float64)
    r = np.linalg.norm(tape[:, :, 1, :3] - tape[:, :, 0, :3], axis=-1)
    print(f"테이프 {a.pairs} 쌍 x {a.steps} 스텝 ({time.time() - t0:.0f} s): 최소 거리 {r.min():.2f} m, "
          f"|theta| 최대 {np.degrees(np.abs(tape[..., 4]).max()):.2f} deg, 입력 "
          f"{'float64' if a.f64_input else 'float32 (채점 환경과 같다)'}")
    L = P = a.pairs
    seq = [[(j + q) % P for q in range(3)] for j in range(L)]
    T = 3 * a.steps

    def raw(s9):
        v = np.zeros(O.STATE_DIM, dtype=np.float64)
        for k, who in enumerate(("own", "opp")):
            for j, nm in enumerate(NINE):
                v[O.index(f"{who}_{nm}")] = s9[k, j]
        return v

    # 채점 경로: 레인마다 State 하나, 판 경계는 위치 점프 감지 (`policy.Policy.act` 와 같다)
    ref = np.zeros((L, T, M.DIM))
    det = 0
    for j in range(L):
        st = MN.make_state(2, t_max=200.0)
        for q, p in enumerate(seq[j]):
            for k in range(a.steps):
                ref[j, q * a.steps + k] = st(raw(tape[k, p]))
                det += int(st.new_episode)
                st.note_action(int(act[k, p]))
    ref16 = np.stack([MN.policy_input(x, 2) for x in ref.astype(np.float32).reshape(-1, M.DIM)])
    ref16 = ref16[:, :M.DIM].reshape(L, T, M.DIM)
    print(f"채점 경로 점프 감지 {det} / 판 경계 {2 * L}")
    fails = int(det != 2 * L)
    groups = (("스칼라", 0, M.VEC0), ("벡터", M.VEC0, M.HIST0), ("행동 이력", M.HIST0, M.V10),
              ("v1 전술", M.V10, M.TACT0), ("1위 스칼라", M.TACT0, M.PHYS0),
              ("물리 재구성", M.PHYS0, M.ATT0), ("자세 벡터", M.ATT0, M.MEM0), ("기억", M.MEM0, M.DIM))
    passes = [("float64", torch.float64, False), ("float32", torch.float32, False)]
    if a.fused:
        passes.append(("float32 융합 커널", torch.float32, True))
    for label, dtype, fused in passes:
        dev = "cuda" if fused else "cpu"
        st = G2.BatchState(L, dt=DT, t_max=200.0, device=dev, dtype=dtype)
        st.reset()
        fo = None
        if fused:
            import fused_obs
            fo = fused_obs.FusedObs(st)
        out = np.zeros((L, T, M.DIM))
        for t in range(T):
            q, k = divmod(t, a.steps)
            bnd = k == 0 and q > 0
            S = torch.tensor(np.stack([tape[k, seq[j][q]] for j in range(L)]), dtype=dtype,
                             device=dev)
            acts = torch.tensor([int(act[k, seq[j][q]]) for j in range(L)], device=dev)
            if fo is not None:                  # 학습 경로 (`vec._body`, 융합 관측)
                out[:, t] = fo(S, done=torch.full((L,), bnd, device=dev)).double().cpu().numpy()
                fo.note_action(acts)
            else:
                if bnd:
                    st.reset(torch.ones(L, dtype=torch.bool))       # 학습 경로 (`vec._body`)
                out[:, t] = st(S).double().numpy()
                st.note_action(acts)
        e = np.abs(out - ref).reshape(-1, M.DIM).max(0)
        print(f"\n[학습 경로 {label}] 반올림 전 |차|")
        for nm, lo, hi in groups:
            kk = lo + int(e[lo:hi].argmax())
            print(f"    {nm:<10} {hi - lo:>4} 채널  최대 {e[lo:hi].max():.3e}  ({M.NAMES[kk]})")
        if dtype == torch.float64:
            fails += int(e.max() > 1e-6)
            continue
        tr16 = torch.tensor(out, dtype=torch.float32).to(torch.float16).float().numpy()
        d16 = np.abs(tr16 - ref16)
        ulp = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(ref16), 6.1e-5))) - 10)
        big = (d16 > 1.01 * ulp) & (d16 > 1e-5)
        print(f"\n[fp16 반올림 뒤 -- 정책이 보는 값]  다른 칸 {100 * (d16 > 0).mean():.3f} %, "
              f"최대 |차| {d16.max():.2e}, 한 ulp 넘는 칸 {int(big.sum()):,}")
        fails += int(not a.f64_input and big.any())
    return int(a.check and fails > 0)


# =============================================================================
# dist -- 결과 분포
# =============================================================================

_POL = None


def _dist_orig_one(job):
    mode, seed = job
    global _POL
    from aircombat_gym.wvr import obs as O
    from aircombat_gym.wvr.baselines import Ace
    from aircombat_gym.wvr.envs.base import DuelEnv
    if mode in ("v1", "v2") and _POL is None:
        torch.set_num_threads(1)
        import policy
        _POL = policy.Policy(weights=str(W_V1 if mode == "v1" else W_V2), t_max=200.0)
    rng = np.random.default_rng(seed)
    c = _combat()
    snap = c.reset(_abeam(rng))
    ace_r, ace_b = Ace(), Ace()
    ra = np.random.default_rng(seed + 7_000_000)
    if _POL is not None:
        _POL.reset()
    reason = ""
    for _ in range(4000):
        if mode == "ace":
            a_r = ace_r.act(snap["red"])
        else:
            i = int(ra.integers(9)) if mode == "rand" else _POL.act(
                O.encode(c.ac["red"].state, c.ac["blue"].state, snap["red"]))
            a_r = (H_GRID[i // 3], V_GRID[i % 3], 0.0)
        snap = c.step({"red": a_r, "blue": ace_b.act(snap["blue"])})
        ended, _won, reason = DuelEnv.verdict(_Seat(), c)
        if ended:
            break
    return dict(seed=seed, outcome=reason or "timeout", t=c.t)


def _dist_gpu(a):
    dev = torch.device(a.device)
    n = a.n
    first = torch.full((n,), -1, dtype=torch.int64)
    t_end = torch.zeros(n)
    #: 자동 리셋 뒤의 **둘째 판**도 센다 -- 리셋이 깨끗하면 첫 판과 같은 분포다.
    second = torch.full((n,), -1, dtype=torch.int64)
    t_start2 = torch.zeros(n)
    t_end2 = torch.zeros(n)
    rng = torch.Generator().manual_seed(a.seed + 99)
    with torch.no_grad():
        if a.mode in ("v1", "v2"):
            import my_network as MN
            import vec as V
            env = V.GpuVec(n, device=a.device, opponent="ace", graph=False, seed=a.seed,
                           dtype=getattr(torch, a.dtype),
                           bootstrap=False, log_envs=0, replay_env=None,
                           obs_version=1 if a.mode == "v1" else 2,
                           fused_obs=None if dev.type == "cuda" else False)   # 학습과 같게
            obs = env.reset(seed=a.seed)
            pol = MN.load(str(W_V1 if a.mode == "v1" else W_V2), a.device).policy
            pol.set_training_mode(False)
        else:
            eng = C.BatchEngine(n, device=dev, dtype=getattr(torch, a.dtype), seed=a.seed)
            eng.reset()
        t0 = time.time()
        for k in range(8100 if a.second else 4100):
            if a.mode in ("v1", "v2"):
                obs, _, done, info = env.step(pol._predict(obs, deterministic=True))
                oc = info["outcome"]
            elif a.mode == "ace":
                _, info = eng.step(None, C.ace_deltas(eng.S).to(eng.dtype))
                done, oc = info["done"], info["outcome"]
            else:
                idx = torch.randint(0, 9, (n,), generator=rng).to(dev)
                _, info = eng.step_vs_ace(None, idx)
                done, oc = info["done"], info["outcome"]
            dn, occ = done.cpu(), oc.cpu()
            new2 = dn & (first >= 0) & (second < 0)
            second[new2] = occ[new2]
            t_end2[new2] = (k + 1) * DT - t_start2[new2]
            new = dn & (first < 0)
            first[new] = occ[new]
            t_end[new] = (k + 1) * DT
            t_start2[new] = (k + 1) * DT
            if (k + 1) % 800 == 0:
                print(f"  {k + 1} 스텝  끝난 판 {int((first >= 0).sum())}/{n}  {time.time() - t0:.0f} s",
                      flush=True)
            if bool((first >= 0).all()) and (not a.second or bool((second >= 0).all())):
                break
    name = lambda c: C.OUTCOME_NAMES[int(c)] if c >= 0 else "unfinished"   # noqa: E731
    return [dict(outcome=name(first[i]), t=float(t_end[i]),
                 **(dict(outcome2=name(second[i]), t2=float(t_end2[i])) if a.second else {}))
            for i in range(n)]


def cmd_dist(a) -> int:
    t0 = time.time()
    if a.side == "orig":
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            res = list(pool.imap_unordered(_dist_orig_one, [(a.mode, a.seed0 + i) for i in range(a.n)],
                                           chunksize=4))
    else:
        res = _dist_gpu(a)
    Path(a.out).write_text(json.dumps(res), encoding="utf-8")
    print(a.side, a.mode, dict(Counter(r["outcome"] for r in res)), f"{time.time() - t0:.0f} s")
    return 0


def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def cmd_cmp(a) -> int:
    o = json.loads(Path(a.a).read_text(encoding="utf-8"))
    g = json.loads(Path(a.b).read_text(encoding="utf-8"))
    if a.b_second:
        g = [dict(outcome=r["outcome2"], t=r["t2"]) for r in g]
    co, cg = Counter(r["outcome"] for r in o), Counter(r["outcome"] for r in g)
    no, ng = len(o), len(g)
    print(f"A {a.a} n={no}   B {a.b} n={ng}")
    worst = 1.0
    for k in ("kill", "died", "mutual", "timeout"):
        x, y = co[k], cg[k]
        p = (x + y) / (no + ng)
        se = math.sqrt(max(p * (1 - p) * (1 / no + 1 / ng), 1e-18))
        z = (y / ng - x / no) / se
        pv = math.erfc(abs(z) / math.sqrt(2)) if p > 0 else 1.0
        worst = min(worst, pv)
        lo1, hi1 = _wilson(x, no)
        lo2, hi2 = _wilson(y, ng)
        print(f"  {k:8s} A {100 * x / no:5.1f}% [{lo1:4.1f},{hi1:4.1f}]  B {100 * y / ng:5.1f}% "
              f"[{lo2:4.1f},{hi2:4.1f}]  차 {100 * (y / ng - x / no):+5.1f}pp  p={pv:.3f}")
    to, tg = sorted(r["t"] for r in o), sorted(r["t"] for r in g)
    print(f"  끝난 시각 중앙 A {to[no // 2]:.1f} s / B {tg[ng // 2]:.1f} s")
    print(f"  가장 작은 p {worst:.3f} (결과 넷 -- 본페로니 기준 0.05/4 = 0.0125)")
    return int(a.check and worst < 0.0125)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reset")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("step")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--mode", default="ace", choices=("ace", "rand", "cont"))
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("stress")
    p.add_argument("--orig", action="store_true", help="원본 JSBSim 으로 (여러 프로세스)")
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--sec", type=float, default=120.0)
    p.add_argument("--out", default="")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("obs")
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--f64-input", action="store_true", help="9 값을 float64 그대로 (반올림 민감도)")
    p.add_argument("--fused", action="store_true", help="CUDA 융합 관측 커널도 (GPU)")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("dist")
    p.add_argument("--side", required=True, choices=("orig", "gpu"))
    p.add_argument("--mode", default="ace", choices=("ace", "rand", "v1", "v2"))
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--seed0", type=int, default=500_000, help="원본 쪽 시드 시작")
    p.add_argument("--seed", type=int, default=11, help="학습 환경 쪽 시드")
    p.add_argument("--dtype", default="float32", help="학습 환경 쪽 정밀도")
    p.add_argument("--second", action="store_true", help="자동 리셋 뒤 둘째 판도 센다 (gpu 쪽)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p = sub.add_parser("cmp")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--b-second", action="store_true", help="B 의 둘째 판(자동 리셋 뒤)으로")
    p.add_argument("--check", action="store_true")
    a = ap.parse_args()
    return dict(reset=cmd_reset, step=cmd_step, stress=cmd_stress, obs=cmd_obs, dist=cmd_dist,
                cmp=cmd_cmp)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

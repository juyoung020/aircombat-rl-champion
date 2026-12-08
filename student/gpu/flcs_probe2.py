"""FLCS 조사 2 -- kinematic(레이트 제한기)·scheduled_gain·switch 의 정확한 규칙.

probe1 에서 확인된 것: FCS 는 alpha / p,q,r-aero / n-pilot-* 를 **한 프레임 늦게**
읽고, attitude/* 는 같은 프레임에서 읽는다.  PID 3 개는 trigger 가 1 이라
**적분항이 아예 안 돈다** (JSBSim 규약: trigger != 0 이면 적분 정지).

여기서 확인할 것:
  - rudder 는 PID 와 kinematic 이 **같은 프로퍼티**(fcs/rudder-pos-norm)에 쓴다.
    FGKinematic 이 Run() 첫머리에 출력 프로퍼티를 다시 읽으므로 실제 동작은
    "PID 출력에서 출발해 yaw-scheduler 쪽으로 5 /s 로 제한 이동" 이다.
  - aileron / elevator kinematic 은 단순 레이트 제한기 (6.667 /s).
  - tef kinematic 은 detent 가 [-1,0,1] / time [3,0,3] 이라 비대칭.
  - scheduled_gain 의 독립변수(mach, vg)도 한 프레임 늦은가.
  - lef / tef switch 와 gear 상태.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
DT = 1.0 / 120.0


def load(name: str, case: int = 0):
    d = np.load(REF / f"{name}.npz", allow_pickle=True)
    ch = list(d["channels"])
    data = d["data"].T
    m = d["case_id"] == case
    return {c: data[m, i].astype(np.float64) for i, c in enumerate(ch)}


def rep(tag, a, b):
    e = np.abs(np.asarray(a) - np.asarray(b))
    e = e[np.isfinite(e)]
    print(f"  {tag:46s} max={e.max():.3e}  med={np.median(e):.3e}")


def ratelim(start, target, rate, dt=DT):
    """한 프레임 레이트 제한 이동."""
    d = target - start
    step = np.clip(d, -rate * dt, rate * dt)
    return start + step


def tab(xs, ys, x):
    return np.interp(np.clip(x, xs[0], xs[-1]), xs, ys)


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "random"
    case = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    S = load(name, case)
    n = len(S["t"])
    print(f"{name} case{case}: {n} rows")
    lag = lambda k: np.concatenate([[np.nan], S[k][:-1]])  # noqa: E731

    print("\n[A] gear 상태 (lef switch 분기를 정한다)")
    for k in ("gear_control",):
        print(f"  {k}: min={S[k].min()} max={S[k].max()}")

    print("\n[B] aileron-position kinematic: out_k = ratelim(out_{k-1}, in_k, 6.667)")
    inp = S["roll_rate_command"]          # fbw-override=0 이므로 switch 통과
    out = S["aileron_position"]
    pred = ratelim(np.concatenate([[0.0], out[:-1]]), inp, 2.0 / 0.3)
    rep("pred vs actual", out[1:], pred[1:])

    print("\n[C] elevator kinematic")
    ein = S["pitch_scheduler"]
    eout = S["elevator_pos_rad"] / 0.436
    pred = ratelim(np.concatenate([[0.0], eout[:-1]]), ein, 2.0 / 0.3)
    rep("pred vs actual", eout[1:], pred[1:])

    print("\n[D] rudder kinematic: 출발점이 직전 출력인가, 이번 프레임 PID 출력인가")
    rin = S["yaw_scheduler"]
    rout = S["rudder_pos_rad"] / 0.524
    p_prev = ratelim(np.concatenate([[0.0], rout[:-1]]), rin, 2.0 / 0.4)
    p_pid = ratelim(S["yaw_load_pid"], rin, 2.0 / 0.4)
    rep("출발 = 직전 rudder-pos-norm", rout[1:], p_prev[1:])
    rep("출발 = 이번 프레임 yaw-load-pid", rout[1:], p_pid[1:])

    print("\n[E] tef kinematic (detent [-1,0,1], time [3,0,3])")
    tin = S["tef_pos_rad"] * 2.864789
    tout = S["tef_control"]
    for r in (1.0 / 3.0, 2.0 / 3.0):
        pred = ratelim(np.concatenate([[0.0], tout[:-1]]), tin, r)
        rep(f"rate={r:.4f}", tout[1:], pred[1:])
    d = np.diff(tout) * 120.0
    print(f"  상승 최대 {d.max():.5f} /s, 하강 최대 {d.min():.5f} /s")

    print("\n[F] tef-pos-rad switch: vc<250 -> 0.349 (vc 는 어느 프레임?)")
    pred_same = np.where(S["vc_kts"] < 250.0, 0.349, 0.0)
    pred_prev = np.where(lag("vc_kts") < 250.0, 0.349, 0.0)
    rep("same frame vc", S["tef_pos_rad"][1:], pred_same[1:])
    rep("prev frame vc", S["tef_pos_rad"][1:], pred_prev[1:])

    print("\n[G] lef-pos-rad switch (gear 내려가 있으면 0.436 분기는 죽는다)")
    a_prev = lag("alpha_rad")
    m_prev = lag("mach")
    pred = np.where(a_prev > 0.0873, 0.262, 0.0)
    pred = np.where(m_prev > 0.9, -0.0349, pred)   # 마지막 test 는 우선순위 낮음
    pred2 = np.where(a_prev > 0.0873, 0.262, np.where(m_prev > 0.9, -0.0349, 0.0))
    rep("prev-alpha, gear down", S["lef_pos_rad"][1:], pred2[1:])
    pred3 = np.where(S["alpha_rad"] > 0.0873, 0.262, 0.0)
    rep("same-alpha, gear down", S["lef_pos_rad"][1:], pred3[1:])

    print("\n[H] aileron-speed-compensated = left-aileron-pos-norm * g(mach)")
    g_same = tab([0.0, 1.0], [1.0, 0.15], S["mach"])
    g_prev = tab([0.0, 1.0], [1.0, 0.15], lag("mach"))
    rep("same frame mach", S["aileron_speed_comp"][1:],
        (S["left_ail_pos_norm"] * g_same)[1:] if "left_ail_pos_norm" in S
        else (S["aileron_position"] * g_same)[1:])
    rep("prev frame mach", S["aileron_speed_comp"][1:],
        (S["aileron_position"] * g_prev)[1:])

    print("\n[I] flaperon: L=clip(-tef-ail_sc), R=clip(tef-ail_sc), mix=1.4324*(L+R)")
    asc = S["aileron_speed_comp"]
    L = np.clip(-S["tef_control"] - asc, -1, 1)
    R = np.clip(S["tef_control"] - asc, -1, 1)
    rep("left", S["left_flaperon_norm"], L)
    rep("right", S["right_flaperon_norm"], R)
    rep("mix_rad", S["flaperon_mix_rad"], 1.4324 * (L + R))

    print("\n[J] elevator-scheduler = limiter * table(alpha)")
    xs = [-0.5236, -0.5, 0.0, 0.5, 0.5236]
    ys = [0.0, 0.11, 1.0, 0.11, 0.0]
    lim = S["elevator_cmd_limiter"]
    rep("prev alpha", S["elevator_scheduler"][1:],
        (lim * tab(xs, ys, a_prev))[1:])
    rep("same alpha", S["elevator_scheduler"][1:],
        (lim * tab(xs, ys, S["alpha_rad"]))[1:])

    print("\n[K] yaw-rate-norm = r_aero * table(vg_fps)")
    vg = np.sqrt(S["vn_fps"] ** 2 + S["ve_fps"] ** 2)
    xs, ys = [80.0, 100.0, 150.0], [0.0, 15.0, 100.0]
    vg_prev = np.concatenate([[np.nan], vg[:-1]])
    rep("prev frame r, prev vg", S["yaw_rate_norm"][1:],
        (lag("r_aero_rad_s") * tab(xs, ys, vg_prev))[1:])
    rep("prev frame r, same vg", S["yaw_rate_norm"][1:],
        (lag("r_aero_rad_s") * tab(xs, ys, vg))[1:])

    print("\n[L] yaw-trim-error = rud_cmd + yaw-rate-norm + yaw-load-norm")
    rep("", S["yaw_trim_error"], S["rud_cmd"] + S["yaw_rate_norm"] + S["yaw_load_norm"])

    print("\n[M] yaw-scheduler = clip(rud_cmd + yaw_trim_cmd + yaw-load-pid, +-1)")
    rep("", S["yaw_scheduler"],
        np.clip(S["rud_cmd"] + S["yaw_trim_cmd"] + S["yaw_load_pid"], -1, 1))

    print("\n[N] pitch-trim-error / pitch-scheduler")
    rep("trim-error", S["pitch_trim_error"],
        S["elevator_scheduler"] + S["pitch_rate_norm"] - S["g_load_norm"])
    rep("scheduler", S["pitch_scheduler"],
        np.clip(S["elevator_scheduler"] + S["alpha_limiter_norm"]
                + S["g_load_pid"], -1, 1))

    print("\n[O] g-load-pid 상수 오프셋 (적분기 잔재)")
    off = S["g_load_pid"] - np.clip(0.3 * S["pitch_trim_error"], -1, 1)
    print(f"  mean={off.mean():.3e} std={off.std():.3e} "
          f"min={off.min():.3e} max={off.max():.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

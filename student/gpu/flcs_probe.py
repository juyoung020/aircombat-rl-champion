"""FLCS 요소 의미론을 기준 궤적에서 직접 확인한다 (일회성 조사용).

f16.xml 의 <flight_control> 을 torch 로 옮기기 전에 **JSBSim 이 실제로 무엇을
읽는지** 를 확정한다.  제일 중요한 것은 프레임 안 실행 순서다:

    propagate -> input -> inertial -> atmosphere -> winds -> FCS
    -> auxiliary -> propulsion -> aerodynamics -> ... -> accelerations

FCS 는 auxiliary/accelerations 보다 **먼저** 돈다.  그래서 FCS 가 읽는
aero/alpha-rad, velocities/p-aero-rad_sec, accelerations/n-pilot-z-norm 은
**이전 프레임 값**이고, attitude/* 는 propagate 가 먼저 도니까 이번 프레임 값이다.
그 가설을 여기서 수치로 확인한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"


def load(name: str):
    d = np.load(REF / f"{name}.npz", allow_pickle=True)
    ch = list(d["channels"])
    data = d["data"].T  # (rows, ch)
    cid = d["case_id"]
    return {c: data[:, i].astype(np.float64) for i, c in enumerate(ch)}, cid


def rep(tag, a, b):
    e = np.abs(a - b)
    print(f"  {tag:44s} max={e.max():.3e}  med={np.median(e):.3e}")


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "random"
    D, cid = load(name)
    m = cid == 0            # 한 케이스만 (경계에서 섞이지 않게)
    S = {k: v[m] for k, v in D.items()}
    n = len(S["t"])
    print(f"{name} case0: {n} rows")

    def lag(k):             # 이전 프레임
        return np.concatenate([[np.nan], S[k][:-1]])

    print("\n[1] alpha-limiter-norm = 1.0472 * alpha  -- 같은 프레임? 이전 프레임?")
    rep("same frame", S["alpha_limiter_norm"][1:], 1.0472 * S["alpha_rad"][1:])
    rep("prev frame", S["alpha_limiter_norm"][1:], 1.0472 * lag("alpha_rad")[1:])

    print("\n[2] roll-rate-norm = 0.31821 * p_aero")
    rep("same frame", S["roll_rate_norm"][1:], 0.31821 * S["p_aero_rad_s"][1:])
    rep("prev frame", S["roll_rate_norm"][1:], 0.31821 * lag("p_aero_rad_s")[1:])

    print("\n[3] pitch-rate-norm = 6.2 * q_aero")
    rep("same frame", S["pitch_rate_norm"][1:], 6.2 * S["q_aero_rad_s"][1:])
    rep("prev frame", S["pitch_rate_norm"][1:], 6.2 * lag("q_aero_rad_s")[1:])

    print("\n[4] n-pilot-z-correction = cos(theta)*cos(phi)")
    rep("same frame", S["n_pilot_z_corr"][1:],
        (np.cos(S["theta_rad"]) * np.cos(S["phi_rad"]))[1:])
    rep("prev frame", S["n_pilot_z_corr"][1:],
        (np.cos(lag("theta_rad")) * np.cos(lag("phi_rad")))[1:])

    print("\n[5] g-load-corrected = n_pilot_z - correction")
    rep("same frame npz", S["g_load_corrected"][1:],
        (S["n_pilot_z"] - S["n_pilot_z_corr"])[1:])
    rep("prev frame npz", S["g_load_corrected"][1:],
        (lag("n_pilot_z") - S["n_pilot_z_corr"])[1:])

    print("\n[6] g-load-norm = 0.020 * g-load-corrected")
    rep("", S["g_load_norm"][1:], 0.020 * S["g_load_corrected"][1:])

    print("\n[7] elevator-cmd-limiter = clip(ele_cmd + pitch_trim, -1, 0.44)")
    rep("", S["elevator_cmd_limiter"][1:],
        np.clip(S["ele_cmd"] + S["pitch_trim_cmd"], -1.0, 0.44)[1:])

    print("\n[8] roll PID: 적분기가 실제로 도는가 (trigger=1 이면 멈춘다)")
    err = S["roll_trim_error"]
    dval = np.concatenate([[np.nan], np.diff(err) * 120.0])
    pid_nod = 3.0 * err - 0.00125 * dval          # ki 없음
    rep("kp*e + kd*de/dt (ki=0)", S["roll_rate_pid"][1:], pid_nod[1:])
    # 적분이 돌았다면 (AB2)
    iacc = np.cumsum(np.concatenate([[0.0], 1.5 * err[1:] - 0.5 * err[:-1]])) / 120.0
    rep("... + ki*int (AB2)", S["roll_rate_pid"][1:],
        (pid_nod + 0.0005 * iacc)[1:])

    print("\n[9] roll-trim-error = ail_cmd - roll_rate_norm")
    rep("", S["roll_trim_error"][1:],
        (S["ail_cmd"] - S["roll_rate_norm"])[1:])

    print("\n[10] roll-rate-command = clip(pid + ail_cmd, -1, 1)")
    rep("", S["roll_rate_command"][1:],
        np.clip(S["roll_rate_pid"] + S["ail_cmd"], -1, 1)[1:])

    print("\n[11] aileron-control(=aileron-pos-rad) = 0.375 * roll-rate-command")
    rep("", S["aileron_control"][1:], 0.375 * S["roll_rate_command"][1:])

    print("\n[12] aileron-position kinematic rate (|d/dt| 최대, 6.667/s 예상)")
    r = np.abs(np.diff(S["aileron_position"])) * 120.0
    print(f"  max rate = {r.max():.4f} /s   (2/0.3 = {2/0.3:.4f})")
    print(f"  상위 5개: {np.sort(r)[-5:]}")

    print("\n[13] rudder kinematic rate (2/0.4 = 5.0 예상)")
    r = np.abs(np.diff(S["rudder_control"] / 0.524)) * 120.0
    print(f"  max rate = {r.max():.4f} /s")

    print("\n[14] elevator kinematic rate (6.667/s 예상)")
    epn = S["elevator_pos_rad"] / 0.436
    r = np.abs(np.diff(epn)) * 120.0
    print(f"  max rate = {r.max():.4f} /s")

    print("\n[15] pitch PID: g-load-pid")
    perr = S["pitch_trim_error"]
    rep("kp*e (ki=kd=0)", S["g_load_pid"][1:], np.clip(0.3 * perr, -1, 1)[1:])

    print("\n[16] yaw PID: yaw-load-pid, kp=0.1055 kd=0.00005")
    yerr = S["yaw_trim_error"]
    yd = np.concatenate([[np.nan], np.diff(yerr) * 120.0])
    rep("kp*e + kd*de/dt", S["yaw_load_pid"][1:],
        np.clip(0.1055 * yerr - 0.0 + 0.00005 * yd, -1, 1)[1:])

    print("\n[17] yaw-rate-norm 스케줄 (vg-fps 표)  -- vg 는 어느 프레임?")
    print("     (vg-fps 는 저장 안 했으므로 생략)")

    print("\n[18] yaw-load-norm = 0.25 * n_pilot_y")
    rep("same frame", S["yaw_load_norm"][1:], 0.25 * S["n_pilot_y"][1:])
    rep("prev frame", S["yaw_load_norm"][1:], 0.25 * lag("n_pilot_y")[1:])

    print("\n[19] throttle1 = 2 * throttle-cmd")
    rep("", S["throttle1"][1:], 2.0 * S["thr_cmd"][1:])

    print("\n[20] tef-pos-rad 스위치 / lef-pos-rad 스위치 -- 실제 값 분포")
    for k in ("tef_pos_rad", "lef_pos_rad", "speedbrake_pos_rad",
              "tef_control", "flaperon_mix_rad"):
        v = S[k]
        print(f"  {k:22s} min={v.min():+.5f} max={v.max():+.5f} "
              f"uniq={len(np.unique(np.round(v,6)))}")

    print("\n[21] 알파 범위 / mach 범위")
    for k in ("alpha_rad", "mach", "vc_kts"):
        print(f"  {k:12s} min={S[k].min():+.4f} max={S[k].max():+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""JSBSim 을 직접 캐어 강체 적분기가 맞춰야 할 사실을 확정한다.

여기서 나온 숫자가 `rbdyn.py` 의 상수와 가정의 근거다.  추측하지 않는다.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, r"C:\aircombat-rl-private")

import jsbsim  # noqa: E402

from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16  # noqa: E402

FT = 0.3048
LBF = 4.4482216152605
SLUGFT2 = 1.35581794833
DEG = math.pi / 180.0

INTEGRATOR_NAMES = {
    0: "None", 1: "RectEuler", 2: "Trapezoidal", 3: "AdamsBashforth2",
    4: "AdamsBashforth3", 5: "AdamsBashforth4", 6: "Buss1", 7: "Buss2",
    8: "LocalLinearization", 9: "AdamsBashforth5",
}


def get(fdm, prop, default=None):
    try:
        v = fdm[prop]
    except Exception:
        return default
    return v


def main() -> None:
    be = JSBSimF16()
    be.reset(x=0.0, y=0.0, psi=0.3, v_kt=450.0)
    fdm = be._fdm

    print("=" * 78)
    print("1. 적분기 설정 (JSBSim 기본값)")
    print("=" * 78)
    for key in ("simulation/integrator/rate/rotational",
                "simulation/integrator/rate/translational",
                "simulation/integrator/position/rotational",
                "simulation/integrator/position/translational"):
        v = get(fdm, key)
        name = INTEGRATOR_NAMES.get(int(v), "?") if v is not None else "없음"
        print(f"  {key:52s} = {v}  ({name})")
    print(f"  dt = {fdm['simulation/dt']}  ->  {1.0 / fdm['simulation/dt']:.1f} Hz")

    print()
    print("=" * 78)
    print("2. 질량 / 관성  (연료 소모로 변하는가)")
    print("=" * 78)
    for key in ("inertia/mass-slugs", "inertia/weight-lbs",
                "inertia/empty-weight-lbs",
                "propulsion/total-fuel-lbs",
                "inertia/ixx-slugs_ft2", "inertia/iyy-slugs_ft2",
                "inertia/izz-slugs_ft2", "inertia/ixy-slugs_ft2",
                "inertia/ixz-slugs_ft2", "inertia/iyz-slugs_ft2",
                "inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in"):
        print(f"  {key:34s} = {get(fdm, key)}")

    m0 = fdm["inertia/mass-slugs"]
    f0 = get(fdm, "propulsion/total-fuel-lbs", 0.0)
    ixx0 = fdm["inertia/ixx-slugs_ft2"]
    ixz0 = fdm["inertia/ixz-slugs_ft2"]
    # 전투기동 5 분 = 교전 한 판보다 훨씬 길다.  풀 애프터버너로 돌려 본다.
    be.set_controls(0.0, 0.0, 0.0, 1.0)
    for _ in range(120 * 300):
        fdm.run()
    m1 = fdm["inertia/mass-slugs"]
    f1 = get(fdm, "propulsion/total-fuel-lbs", 0.0)
    print(f"\n  300 s 풀 AB 후:")
    print(f"    mass  {m0:.3f} -> {m1:.3f} slugs   ({(m1 / m0 - 1) * 100:+.3f} %)")
    print(f"    fuel  {f0:.1f} -> {f1:.1f} lbs")
    print(f"    ixx   {ixx0:.1f} -> {fdm['inertia/ixx-slugs_ft2']:.1f}")
    print(f"    ixz   {ixz0:.1f} -> {fdm['inertia/ixz-slugs_ft2']:.1f}")
    print("  (백엔드가 constant_mass=True 로 refuel 을 켜 두었다)")

    print()
    print("=" * 78)
    print("3. 힘/모멘트 규약 -- fbx-total 이 중력을 포함하는가")
    print("=" * 78)
    be.reset(x=0.0, y=0.0, psi=0.3, v_kt=450.0)
    be.set_controls(0.3, 0.4, 0.0, 0.8)
    for _ in range(60):
        fdm.run()

    mass_slug = fdm["inertia/mass-slugs"]
    fbx = fdm["forces/fbx-total-lbs"]
    fby = fdm["forces/fby-total-lbs"]
    fbz = fdm["forces/fbz-total-lbs"]
    udot = fdm["accelerations/udot-ft_sec2"]
    vdot = fdm["accelerations/vdot-ft_sec2"]
    wdot = fdm["accelerations/wdot-ft_sec2"]
    u = fdm["velocities/u-fps"]
    v = fdm["velocities/v-fps"]
    w = fdm["velocities/w-fps"]
    p = fdm["velocities/p-rad_sec"]
    q = fdm["velocities/q-rad_sec"]
    r = fdm["velocities/r-rad_sec"]
    phi = fdm["attitude/phi-rad"]
    theta = fdm["attitude/theta-rad"]
    g = fdm["accelerations/gravity-ft_sec2"]

    print(f"  fb_total [lbs]        = ({fbx:.2f}, {fby:.2f}, {fbz:.2f})")
    print(f"  mass [slug]           = {mass_slug:.3f}")
    print(f"  JSBSim udot,vdot,wdot = ({udot:.4f}, {vdot:.4f}, {wdot:.4f}) ft/s^2")
    print(f"  gravity               = {g:.5f} ft/s^2")

    # 가설 A: udot = fbx/m - (q w - r v)   (중력 미포함 -> 직접 더해야)
    aA = (fbx / mass_slug - (q * w - r * v) - g * math.sin(theta),
          fby / mass_slug - (r * u - p * w) + g * math.sin(phi) * math.cos(theta),
          fbz / mass_slug - (p * v - q * u) + g * math.cos(phi) * math.cos(theta))
    # 가설 B: fb_total 이 이미 중력 포함
    aB = (fbx / mass_slug - (q * w - r * v),
          fby / mass_slug - (r * u - p * w),
          fbz / mass_slug - (p * v - q * u))
    print(f"  가설A(중력 별도 추가)  = ({aA[0]:.4f}, {aA[1]:.4f}, {aA[2]:.4f})"
          f"   잔차 {math.dist(aA, (udot, vdot, wdot)):.4f}")
    print(f"  가설B(fb에 중력 포함)  = ({aB[0]:.4f}, {aB[1]:.4f}, {aB[2]:.4f})"
          f"   잔차 {math.dist(aB, (udot, vdot, wdot)):.4f}")

    print()
    print("  -- 공력/추력 성분 따로 --")
    for key in ("forces/fbx-aero-lbs", "forces/fby-aero-lbs", "forces/fbz-aero-lbs",
                "forces/fbx-prop-lbs", "forces/fby-prop-lbs", "forces/fbz-prop-lbs",
                "forces/fbx-gear-lbs", "forces/fbx-external-lbs",
                "moments/l-total-lbsft", "moments/m-total-lbsft",
                "moments/n-total-lbsft",
                "moments/l-aero-lbsft", "moments/m-aero-lbsft",
                "moments/n-aero-lbsft",
                "propulsion/engine[0]/thrust-lbs"):
        print(f"    {key:34s} = {get(fdm, key)}")

    print()
    print("=" * 78)
    print("4. 각가속도: J^-1 (M - w x Jw) 가 맞는가 (부호/ixz 규약 확인)")
    print("=" * 78)
    ixx = fdm["inertia/ixx-slugs_ft2"]
    iyy = fdm["inertia/iyy-slugs_ft2"]
    izz = fdm["inertia/izz-slugs_ft2"]
    ixz = fdm["inertia/ixz-slugs_ft2"]
    L = fdm["moments/l-total-lbsft"]
    M = fdm["moments/m-total-lbsft"]
    N = fdm["moments/n-total-lbsft"]
    pdot = fdm["accelerations/pdot-rad_sec2"]
    qdot = fdm["accelerations/qdot-rad_sec2"]
    rdot = fdm["accelerations/rdot-rad_sec2"]
    print(f"  ixx,iyy,izz,ixz = {ixx}, {iyy}, {izz}, {ixz}")
    print(f"  L,M,N           = {L:.2f}, {M:.2f}, {N:.2f}")
    print(f"  JSBSim pqr_dot  = ({pdot:.5f}, {qdot:.5f}, {rdot:.5f})")

    import numpy as np
    for sign, label in ((-1.0, "J[0,2] = -ixz_prop (negated 규약)"),
                        (+1.0, "J[0,2] = +ixz_prop")):
        J = np.array([[ixx, 0.0, sign * ixz],
                      [0.0, iyy, 0.0],
                      [sign * ixz, 0.0, izz]])
        w_ = np.array([p, q, r])
        Mv = np.array([L, M, N])
        acc = np.linalg.solve(J, Mv - np.cross(w_, J @ w_))
        res = float(np.linalg.norm(acc - np.array([pdot, qdot, rdot])))
        print(f"  {label:34s} -> ({acc[0]:.5f}, {acc[1]:.5f}, {acc[2]:.5f})  잔차 {res:.3e}")

    print()
    print("=" * 78)
    print("5. 평평한 지구가 통하는가 -- 코리올리/수송률 크기")
    print("=" * 78)
    for key in ("simulation/gravity-model",
                "accelerations/gravity-ft_sec2",
                "position/h-sl-ft", "position/radius-to-vehicle-ft",
                "velocities/vtrue-fps"):
        print(f"  {key:38s} = {get(fdm, key)}")
    OMEGA = 7.292115e-5
    vt = fdm["velocities/vtrue-fps"] * FT
    print(f"\n  지구자전 코리올리 2*Omega*V = {2 * OMEGA * vt:.5f} m/s^2")
    print(f"  수송률(구면) V^2/R          = {vt * vt / 6.371e6:.5f} m/s^2")
    print(f"  60 s 누적 위치 영향 ~0.5*a*t^2 = "
          f"{0.5 * (2 * OMEGA * vt) * 3600:.1f} m (코리올리), "
          f"{0.5 * (vt * vt / 6.371e6) * 3600:.1f} m (수송률)")
    print(f"  중력 고도 변화: 20000ft 대비 지표 g 차이 "
          f"= {9.80665 * (1 - (6.371e6 / (6.371e6 + 6096.0)) ** 2):.5f} m/s^2")

    print()
    print("=" * 78)
    print("6. 오일러각 적분 vs 쿼터니언 -- JSBSim 이 무엇을 들고 있나")
    print("=" * 78)
    for key in ("attitude/roll-rad", "attitude/phi-rad",
                "velocities/phidot-rad_sec", "velocities/thetadot-rad_sec",
                "velocities/psidot-rad_sec"):
        print(f"  {key:34s} = {get(fdm, key)}")
    phidot = p + (q * math.sin(phi) + r * math.cos(phi)) * math.tan(theta)
    thetadot = q * math.cos(phi) - r * math.sin(phi)
    psidot = (q * math.sin(phi) + r * math.cos(phi)) / math.cos(theta)
    print(f"  손계산 phidot,thetadot,psidot = "
          f"({phidot:.6f}, {thetadot:.6f}, {psidot:.6f})")

    print()
    print("=" * 78)
    print("7. 속도 규약: ENU 계약 vs JSBSim NED")
    print("=" * 78)
    st = be.state
    print(f"  state.x(east)={st.x:.2f}  y(north)={st.y:.2f}  h={st.h:.2f}")
    print(f"  v-north-fps={fdm['velocities/v-north-fps'] * FT:.3f} m/s")
    print(f"  v-east-fps ={fdm['velocities/v-east-fps'] * FT:.3f} m/s")
    print(f"  v-down-fps ={fdm['velocities/v-down-fps'] * FT:.3f} m/s")
    print(f"  h-dot-fps  ={fdm['velocities/h-dot-fps'] * FT:.3f} m/s (= -v_down?)")
    print(f"  state.h_dot={st.h_dot:.3f}")
    # obs.py 규약: vx=east, vy=north, vz=up
    vh = st.v * math.cos(st.gamma)
    print(f"  obs.py 식:  vx={math.sin(st.track) * vh:.3f}  "
          f"vy={math.cos(st.track) * vh:.3f}  vz={st.h_dot:.3f}")
    print("  -> 직접 v-east/v-north 와 비교 (바람 0 이면 같아야)")


if __name__ == "__main__":
    main()

"""`accelerations/n-pilot-*-norm` 을 기준 궤적에서 재구성해 정확한 식을 못 박는다.

세 사람 해석이 미묘하게 갈린 자리라 실측으로 합의한다.  FLCS 는 이 값을
**입력으로만** 쓰지만, 피치 채널의 g 루프가 통째로 여기에 걸려 있어서 조금만
틀려도 고하중에서 조종면이 어긋난다.

확정해야 할 것 넷:
  (1) 어느 프레임의 힘으로 만들어지는가
  (2) 조종석 레버암 항(각가속도 x r, 원심)이 들어가는가
  (3) 각속도·각가속도가 동체축인가 관성축인가
  (4) 나누는 중력이 해수면 중력인가 그 고도의 국소 중력인가

JSBSim 프레임 순서:
    propagate -> ... -> FCS -> **auxiliary** -> propulsion -> aerodynamics
    -> ... -> accelerations
`n-pilot-*` 는 FGAuxiliary 가 만든다.  FGAuxiliary 는 FGAccelerations 보다
**앞**에 돌므로 그 프레임에서 쓸 수 있는 vBodyAccel / vPQRidot 은 **직전
프레임 끝에 계산된 값**이다.  자세·위치는 이번 프레임 propagate 값이다.

    python flcs_npilot_probe.py [데이터셋]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"

INCH2FT = 1.0 / 12.0
SL_GRAVITY = 32.17404855643044      # JSBSim in.SLGravity (해수면 중력)


def load(name: str, case: int):
    d = np.load(REF / f"{name}.npz", allow_pickle=True)
    ch = list(d["channels"])
    data = d["data"].T
    m = d["case_id"] == case
    return {c: data[m, i].astype(np.float64) for i, c in enumerate(ch)}


def rep(tag, a, b, unit="g"):
    e = np.abs(a - b)
    e = e[np.isfinite(e)]
    print(f"  {tag:52s} max={e.max():.4e}  p99={np.quantile(e,0.99):.4e}  "
          f"med={np.median(e):.4e}  [{unit}]")


def cross(a, b):
    """(3, N) x (3, N)."""
    return np.stack([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "random"
    case = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    S = load(name, case)
    n = len(S["t"])
    print(f"{name} case{case}: {n} 프레임\n")

    def lag(k, m=1):
        v = S[k]
        return np.concatenate([np.full(m, np.nan), v[:-m]])

    # --- ToEyePt: FGMassBalance::StructuralToBody --------------------------
    # 구조축은 x 뒤·y 오른쪽·z 위, 동체축은 x 앞·y 오른쪽·z 아래라 180 deg 돌아 있다.
    #   ToEyePt = ( (cg_x - eye_x)/12, (eye_y - cg_y)/12, (cg_z - eye_z)/12 )  [ft]
    eye = np.array([-336.2, 0.0, 29.5])          # metrics/eyepoint-*-in (상수)
    cgx, cgy, cgz = S["cg_x_in"], S["cg_y_in"], S["cg_z_in"]
    r = np.stack([(cgx - eye[0]) * INCH2FT,
                  (eye[1] - cgy) * INCH2FT,
                  (cgz - eye[2]) * INCH2FT])
    print(f"ToEyePt [ft] = ({r[0,0]:+.4f}, {r[1,0]:+.4f}, {r[2,0]:+.4f})  "
          f"(cg_x={cgx[0]:.2f} in, 전 프레임 일정={np.allclose(cgx, cgx[0])})")

    N_now = np.stack([S["Nx"], S["Ny"], S["Nz"]])
    N_prev = np.stack([lag("Nx"), lag("Ny"), lag("Nz")])
    npilot = np.stack([S["n_pilot_x"], S["n_pilot_y"], S["n_pilot_z"]])

    pqr_now = np.stack([S["p_rad_s"], S["q_rad_s"], S["r_rad_s"]])
    pqr_prev = np.stack([lag("p_rad_s"), lag("q_rad_s"), lag("r_rad_s")])
    pqri_prev = np.stack([lag("pi_rad_s"), lag("qi_rad_s"), lag("ri_rad_s")])
    dot_now = np.stack([S["pdot_rad_s2"], S["qdot_rad_s2"], S["rdot_rad_s2"]])
    dot_prev = np.stack([lag("pdot_rad_s2"), lag("qdot_rad_s2"),
                         lag("rdot_rad_s2")])
    g_loc = S["g_ft_s2"]

    def lever(wdot, w, gdiv):
        return (cross(wdot, r) + cross(w, cross(w, r))) / gdiv

    Z = 2   # n-pilot-z 만 표로 (g 루프가 쓰는 성분)
    print("\n=== fcs 가 아니라 프로퍼티 자체를 재구성한다 (n-pilot-z-norm) ===")
    print("--- (a) 어느 프레임의 힘인가 / 레버암을 넣는가 ---")
    rep("N_z(k)              힘=같은 프레임, 레버암 없음",
        npilot[Z], N_now[Z])
    rep("N_z(k-1)            힘=직전 프레임, 레버암 없음",
        npilot[Z][1:], N_prev[Z][1:])
    rep("N_z(k-1) + 레버암(직전 pqr/pqrdot, SL 중력)",
        npilot[Z][1:],
        (N_prev + lever(dot_prev, pqr_prev, SL_GRAVITY))[Z][1:])
    rep("N_z(k)   + 레버암(같은 프레임, SL 중력)",
        npilot[Z], (N_now + lever(dot_now, pqr_now, SL_GRAVITY))[Z])

    print("\n--- (b) 각속도: 동체축 pqr vs 관성축 pqri ---")
    rep("직전 프레임, 동체축 pqr",
        npilot[Z][1:], (N_prev + lever(dot_prev, pqr_prev, SL_GRAVITY))[Z][1:])
    rep("직전 프레임, 관성축 pqri",
        npilot[Z][1:], (N_prev + lever(dot_prev, pqri_prev, SL_GRAVITY))[Z][1:])

    print("\n--- (c) 나누는 중력: 해수면 vs 국소 ---")
    rep("SL 중력 32.17405",
        npilot[Z][1:], (N_prev + lever(dot_prev, pqr_prev, SL_GRAVITY))[Z][1:])
    rep("국소 중력 accelerations/gravity-ft_sec2",
        npilot[Z][1:], (N_prev + lever(dot_prev, pqr_prev, g_loc))[Z][1:])

    print("\n--- (d) 각가속도 프레임 ---")
    for tag, wd in (("pqrdot(k-1)", dot_prev), ("pqrdot(k)", dot_now)):
        rep(f"레버암 각가속도 = {tag}",
            npilot[Z][1:], (N_prev + lever(wd, pqr_prev, SL_GRAVITY))[Z][1:])

    best = N_prev + lever(dot_prev, pqr_prev, SL_GRAVITY)
    print("\n--- (e) 최선 식으로 x/y/z 세 성분 ---")
    for i, ax in enumerate("xyz"):
        rep(f"n-pilot-{ax}-norm", npilot[i][1:], best[i][1:])

    print("\n--- (f) 레버암 항이 얼마나 큰가 (빼먹으면 이만큼 틀린다) ---")
    lv = lever(dot_prev, pqr_prev, SL_GRAVITY)
    for i, ax in enumerate("xyz"):
        v = np.abs(lv[i][1:])
        print(f"  |레버암_{ax}|  max={v.max():.4f} g  p99={np.quantile(v,0.99):.4f} g"
              f"  med={np.median(v):.4f} g")

    print("\n--- (g) 항별 기여 분해 (z 성분) ---")
    ang = (cross(dot_prev, r) / SL_GRAVITY)[Z][1:]
    cen = (cross(pqr_prev, cross(pqr_prev, r)) / SL_GRAVITY)[Z][1:]
    print(f"  각가속도 x r   max={np.abs(ang).max():.4f} g  "
          f"p99={np.quantile(np.abs(ang),0.99):.4f} g")
    print(f"  원심 w x(w x r) max={np.abs(cen).max():.4f} g  "
          f"p99={np.quantile(np.abs(cen),0.99):.4f} g")

    # -----------------------------------------------------------------------
    # (핵심) accelerations/Nz 는 n-pilot-z-norm 과 **부호 규약이 반대**다.
    #   Nx =  vBodyAccel_x / g      Ny =  vBodyAccel_y / g
    #   Nz = -vBodyAccel_z / g      <-- 수평비행에서 +1 이 되도록 뒤집혀 있다
    #   n-pilot-*-norm = vPilotAccel_* / SLGravity   (수평비행에서 z 가 -1)
    # 그래서 재구성하려면 Nz 를 되뒤집어 vBodyAccel 로 되돌린 뒤 레버암을 더하고
    # 해수면 중력으로 나눠야 한다.
    print("\n--- (h) vBodyAccel 로 되돌린 뒤 재구성 (Nz 부호 되뒤집기) ---")
    lev_raw_prev = cross(dot_prev, r) + cross(pqr_prev, cross(pqr_prev, r))
    lev_raw_now = cross(dot_now, r) + cross(pqr_now, cross(pqr_now, r))
    g_prev = lag("g_ft_s2")
    for gname, G in (("SL", SL_GRAVITY), ("국소(k-1)", g_prev),
                     ("국소(k)", g_loc)):
        ab = np.stack([N_prev[0] * G, N_prev[1] * G, -N_prev[2] * G])
        for g2name, G2 in (("SL", SL_GRAVITY), ("국소(k)", g_loc)):
            pred = (ab + lev_raw_prev) / G2
            e = np.abs(npilot[Z][1:] - pred[Z][1:])
            e = e[np.isfinite(e)]
            print(f"  Nz->vBodyAccel(x{gname:9s}) / {g2name:8s}  "
                  f"max={e.max():.4e}  p99={np.quantile(e,0.99):.4e}  "
                  f"med={np.median(e):.4e}")
    # 세 성분 전부, 최선 조합으로
    ab = np.stack([N_prev[0] * SL_GRAVITY, N_prev[1] * SL_GRAVITY,
                   -N_prev[2] * SL_GRAVITY])
    bestv = (ab + lev_raw_prev) / SL_GRAVITY
    print("  --- 세 성분 ---")
    for i, ax in enumerate("xyz"):
        rep(f"  n-pilot-{ax}-norm", npilot[i][1:], bestv[i][1:])
    print("  --- 같은 조합에서 레버암/프레임만 바꿔 보기 ---")
    rep("  레버암 생략", npilot[Z][1:], (ab / SL_GRAVITY)[Z][1:])
    rep("  레버암을 같은 프레임 pqr 로",
        npilot[Z][1:], ((ab + lev_raw_now) / SL_GRAVITY)[Z][1:])
    abn = np.stack([N_now[0] * SL_GRAVITY, N_now[1] * SL_GRAVITY,
                    -N_now[2] * SL_GRAVITY])
    rep("  힘도 같은 프레임", npilot[Z], ((abn + lev_raw_now) / SL_GRAVITY)[Z])

    # -----------------------------------------------------------------------
    # FGAuxiliary 는 FCS 뒤 · FGAccelerations 앞에 돈다.  그래서 한 프레임 안에서
    # **입력마다 나이가 다르다**:
    #   vBodyAccel, vPQRidot  <- FGAccelerations(k-1) 이 만든 값 (직전 프레임)
    #   vPQR                  <- FGPropagate(k) 가 이번 프레임에 적분한 값
    # accelerations/N* 도 FGAuxiliary 가 같은 vBodyAccel 로 만들므로, 기록된
    # N*(행 k) 자체가 이미 "직전 프레임 힘" 이다 -- 여기서 또 한 칸 미루면 안 된다.
    print("\n--- (h3) 나이가 섞인다: 힘·각가속도는 직전, 각속도는 이번 프레임 ---")
    pqri_now = np.stack([S["pi_rad_s"], S["qi_rad_s"], S["ri_rad_s"]])
    ab_now = np.stack([N_now[0], N_now[1], -N_now[2]]) * SL_GRAVITY
    ab_prv = np.stack([N_prev[0], N_prev[1], -N_prev[2]]) * SL_GRAVITY
    combos = [
        ("N(k), wdot(k-1), w(k) 동체축   <- FGAuxiliary 그대로",
         ab_now, dot_prev, pqr_now),
        ("N(k), wdot(k-1), w(k) 관성축", ab_now, dot_prev, pqri_now),
        ("N(k), wdot(k),   w(k)  (전부 이번)", ab_now, dot_now, pqr_now),
        ("N(k), wdot(k-1), w(k-1)", ab_now, dot_prev, pqr_prev),
        ("N(k-1), wdot(k-1), w(k)", ab_prv, dot_prev, pqr_now),
        ("N(k-1), wdot(k-1), w(k-1) (전부 직전)", ab_prv, dot_prev, pqr_prev),
    ]
    for tag, ab, wd, w in combos:
        pred = (ab + cross(wd, r) + cross(w, cross(w, r))) / SL_GRAVITY
        e = np.abs(npilot[Z][1:] - pred[Z][1:])
        e = e[np.isfinite(e)]
        print(f"  {tag:46s} max={e.max():.4e}  p99={np.quantile(e,0.99):.4e}"
              f"  med={np.median(e):.4e}")

    print("\n--- (h4) 최선 조합의 세 성분 + N 의 중력 규약 ---")
    for gname, G in (("SL", SL_GRAVITY), ("국소", g_loc)):
        ab = np.stack([N_now[0], N_now[1], -N_now[2]]) * G
        pred = (ab + cross(dot_prev, r)
                + cross(pqr_now, cross(pqr_now, r))) / SL_GRAVITY
        for i, ax in enumerate("xyz"):
            e = np.abs(npilot[i][1:] - pred[i][1:])
            e = e[np.isfinite(e)]
            print(f"  N x {gname:4s} -> n-pilot-{ax}  max={e.max():.4e}"
                  f"  p99={np.quantile(e,0.99):.4e}  med={np.median(e):.4e}")

    print("\n--- (h2) 0.024 g 잔차를 만들 수 있는 흔한 실수들 ---")
    cands = [
        ("힘만 직전, 레버암을 같은 프레임 pqr/pqrdot 으로",
         N_prev + lever(dot_now, pqr_now, SL_GRAVITY)),
        ("레버암 통째로 생략", N_prev),
        ("국소 중력으로 나눔", N_prev + lever(dot_prev, pqr_prev, g_loc)),
        ("원심항만 생략",
         N_prev + cross(dot_prev, r) / SL_GRAVITY),
        ("각가속도항만 생략",
         N_prev + cross(pqr_prev, cross(pqr_prev, r)) / SL_GRAVITY),
        ("eyepoint 대신 cg (레버암 0) = N_prev", N_prev),
        ("부호 규약: z 뒤집힘", -(N_prev + lever(dot_prev, pqr_prev,
                                                SL_GRAVITY))),
    ]
    for tag, v in cands:
        rep(tag, npilot[Z][1:], v[Z][1:])

    print("\n--- (i) FLCS 가 실제로 읽는 값 (한 프레임 더 늦다) ---")
    rep("fcs/g-load-corrected vs n_pilot_z(k-1) - cos(th)cos(phi)(k)",
        S["g_load_corrected"][1:],
        (np.concatenate([[np.nan], npilot[Z][:-1]])
         - np.cos(S["theta_rad"]) * np.cos(S["phi_rad"]))[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""학습 환경 리셋의 트림 표 -- 원본 백엔드(`aircombat_gym`)가 `do_trim(1)` 로 푼 값.

`combat_plant.FullDynamics.reset` 이 판 시작 상태를 이 표에서 보간한다.  원본은
판마다 JSBSim 트림을 푸는데 GPU 는 못 푸니까, 같은 조건(20,000 ft, 교전장 위도,
급유 램프, 트림 뒤 스틱 중립 + 스로틀 0.5)에서 원본이 푼 값을 표로 들고 있다.

    python gpu/gym_trim.py            # 표를 다시 잰다 (원본 백엔드 do_trim 678 회, CPU)

## 옛 표(`f16_core._TRIM_ROWS`)에 없던 것 (2026-09-23)

1. **트림 뱅크.**  교전장 위도(37.57 N)에서 수평 직진을 하려면 코리올리 옆힘
   2 Omega sin(lat) V 를 뱅크로 받아야 한다.  JSBSim 트림은 그래서 **-0.08 deg
   (300 kt) ~ -0.16 deg (600 kt)** 로 왼쪽으로 기운다 (속도에 비례).  기수에 따라
   1e-5 rad 쯤 더 움직인다 (외트뵈시로 양력이 바뀌어 같은 옆힘에 필요한 뱅크가 바뀐다)
   -- `k_phi sin(psi)`.
   옛 표는 날개 수평(0)으로 시작해 판마다 첫 1~2 초에 옆으로 흘렀다.
2. **기수에 따른 피치 (외트뵈시).**  동쪽으로 날면 원심 몫이 커져 필요한 양력이
   준다: theta(V, psi) = theta0(V) + k(V) sin(psi).  k 는 325 kt 에서 -1.9e-4 rad,
   600 kt 에서 -9.7e-5.  ABEAM(남북)에서는 sin(psi) ~ 0 이라 거의 안 보이지만 원형
   배치는 기수가 아무 쪽이다.
3. **트림 스로틀과 트림 프레임의 비력.**  판의 첫 물리 프레임은 트림 프레임이라 JSBSim 은 트림이 푼
   스로틀을 들고 있다 (`fcs/throttle-pos-norm` / 2).  옛 코드는 오토파일럿 바이어스
   0.45 를 넣었다.
4. **격자 2 kt** (옛 10 kt).  받음각이 대략 1/V^2 이라 볼록해서 10 kt 격자면 칸
   가운데서 9e-5 rad 빗나갔다.

열 순서는 `COLS`.  속도 격자는 진대기속도 [ft/s] (`VT_FPS`).
"""
from __future__ import annotations

import math
import os
import sys

#: 표의 열.  theta0/alpha0/phi 는 북향(psi=0) 값, k_e·k_phi 는 sin(psi) 계수 [rad].
COLS = ("theta0", "k_e", "alpha0", "phi", "pitch_trim", "elevator_rad", "n2",
        "throttle", "ab_x", "ab_y", "ab_z", "npz", "k_phi")

KT_TO_FPS = 1.6878098571
V_KT = tuple(float(v) for v in range(250, 701, 2))
H_FT = 20000.0
FT = 0.3048
G_STD_FPS2 = 32.174049


# ---------------------------------------------------------------- 런타임 (리셋)

class GymTrim:
    """표를 디바이스에 올려 두고 리셋 값을 만든다.  `FullDynamics.reset` 과
    `F16Stick.reset_contract` 가 **같은 인스턴스 식**을 불러 비트까지 같은 값을 얻는다
    (`guards` [11]).  전부 텐서 연산이라 CUDA 그래프 안에서 돈다."""

    def __init__(self, device, dtype) -> None:
        import torch
        from student.gpu import gym_trim_table as T
        self.vt0, self.vt1 = float(T.VT_FPS[0]), float(T.VT_FPS[-1])
        self.n = len(T.VT_FPS)
        self.vt = torch.tensor(T.VT_FPS, device=device, dtype=dtype)
        self.rows = torch.tensor(T.ROWS, device=device, dtype=dtype)

    def at(self, vt_fps):
        """`(N, len(COLS))` -- 속도로 선형보간 (경계는 파이썬 상수로 자른다)."""
        import torch
        v = vt_fps.clamp(self.vt0, self.vt1)
        i = torch.bucketize(v, self.vt).clamp(1, self.n - 1)
        v0, v1 = self.vt[i - 1], self.vt[i]
        w = ((v - v0) / (v1 - v0)).clamp(0.0, 1.0).unsqueeze(-1)
        return self.rows[i - 1] * (1.0 - w) + self.rows[i] * w

    def reset_values(self, psi, speed_ms) -> dict:
        """기수 `psi` [rad] 와 진대기속도 `speed_ms` 로 판 시작 값 전부.

        속도 벡터는 **트림이 만든 것**으로 다시 세운다: 동체축 (V cos a, 0, V sin a)
        (옆미끄럼 0 -- JSBSim 트림 5e-6 rad) 를 트림 자세로 NED 에 돌린다.  기수
        방향 그대로 두면 트림 뱅크 때문에 옆미끄럼이 생긴다 (300 kt 에서 v_body
        -0.063 ft/s, JSBSim +0.003).
        """
        import torch
        from student.gpu import rbdyn as RB
        (theta0, k_e, alpha_n, phi_n, ptrim, ele, n2, thr,
         abx, aby, abz, npz, k_phi) = self.at(speed_ms / FT).unbind(-1)
        spsi = torch.sin(psi)
        theta = theta0 + k_e * spsi
        alpha = alpha_n + k_e * spsi
        phi = phi_n + k_phi * spsi
        t_l2b = RB.dcm_l2b(RB.quat_from_euler(phi, theta, psi))
        uvw = torch.stack((speed_ms * torch.cos(alpha), torch.zeros_like(speed_ms),
                           speed_ms * torch.sin(alpha)), dim=-1)
        v_ned = torch.einsum("...ji,...j->...i", t_l2b, uvw)
        a_trim = torch.stack((abx, aby, abz), dim=-1)
        return dict(theta=theta, alpha=alpha, phi=phi, pitch_trim=ptrim,
                    elevator_rad=ele, n2=n2, throttle=thr, a_trim=a_trim,
                    n_pilot=a_trim / G_STD_FPS2, npz=npz, v_ned=v_ned)


def build(path: str | None = None) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16

    be = JSBSimF16(dt_physics=1.0 / 120.0, h0_ft=H_FT)
    rows = []

    def trim(v, psi_deg):
        be.reset(x=0.0, y=0.0, psi=math.radians(psi_deg), v_kt=v, h_ft=H_FT)
        f = be._fdm
        return dict(theta=f["attitude/theta-rad"], phi=f["attitude/phi-rad"],
                    alpha=f["aero/alpha-rad"], ptrim=f["fcs/pitch-trim-cmd-norm"],
                    ele=f["fcs/elevator-pos-rad"], n2=f["propulsion/engine[0]/n2"],
                    thr=0.5 * f["fcs/throttle-pos-norm"], ok=be._trim_ok,
                    # 트림 프레임의 비중력 비력 [ft/s^2] (동체축) -- 조종석 하중배수의
                    # 첫 프레임 씨앗.  옛 식 g(sin a, 0, -cos a) 는 표준중력을 써서
                    # z 가 0.086 ft/s^2 빗나갔고 뱅크·코리올리를 몰랐다.
                    ab=[f[f"forces/fb{c}-total-lbs"] / f["inertia/mass-slugs"] for c in "xyz"],
                    npz=f["accelerations/n-pilot-z-norm"])

    bad, vts = [], []
    for v in V_KT:
        n, e, w = trim(v, 0.0), trim(v, 90.0), trim(v, 270.0)
        if not (n["ok"] and e["ok"] and w["ok"]):
            # JSBSim do_trim 이 가끔 안 모인다 (실측: 298 kt, 스폰 범위 300~600 밖).
            # 원본은 그때 **트림 안 된 상태로** 시작한다 -- 표에서 빼고 이웃으로 보간.
            bad.append(v)
            continue
        vts.append(v)
        k_e = 0.5 * (e["theta"] - w["theta"])
        k_phi = 0.5 * (e["phi"] - w["phi"])
        rows.append((n["theta"], k_e, n["alpha"], n["phi"], n["ptrim"], n["ele"],
                     n["n2"], n["thr"], *n["ab"], n["npz"], k_phi))
        print(f"  {v:5.0f} kt  theta {math.degrees(n['theta']):+8.4f}  "
              f"k_e {k_e:+.2e}  phi {math.degrees(n['phi']):+.4f}  n2 {n['n2']:7.3f}  "
              f"thr {n['thr']:.4f}", flush=True)
    if bad:
        print(f"  트림이 안 모인 속도 (표에서 뺐다): {bad}")
    if any(300.0 <= v <= 600.0 for v in bad):
        raise RuntimeError(f"스폰 범위 안에서 트림 실패: {bad}")
    out = path or os.path.join(here, "gym_trim_table.py")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('"""`gym_trim.py` 가 만든 표.  손으로 고치지 말 것 -- `python gpu/gym_trim.py`."""\n')
        fh.write(f"# 열: {COLS}\n")
        fh.write("VT_FPS = (\n")
        for v in vts:
            fh.write(f"    {v * KT_TO_FPS!r},\n")
        fh.write(")\nROWS = (\n")
        for r in rows:
            fh.write("    (" + ", ".join(repr(float(x)) for x in r) + "),\n")
        fh.write(")\n")
    print(f"{len(rows)} 행 -> {out}")


if __name__ == "__main__":
    build()

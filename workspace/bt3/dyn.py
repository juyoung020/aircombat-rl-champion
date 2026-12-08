"""기체 응답 모형을 numpy 로 굴린다 (봇 안에서 쓰는 꼴).  상태는 열 벡터 묶음 -- 후보 여러 개를 한꺼번에."""
import math

import sys

import numpy as np

sys.path.insert(0, r"C:ircombat-rl-private")
import ap

KT = 0.514444
FT = 0.3048
DT = 0.05
COLS = ("phi", "th", "psi", "p", "q", "r", "v", "vz", "nx", "ny", "nz", "off", "h", "t", "x", "y")
I = {n: i for i, n in enumerate(COLS)}


class Model:
    def __init__(self, path="model.npz"):
        z = np.load(path)
        self.W = [(z[f"w{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(len([k for k in z.files if k.startswith("w")]))]
        self.ymu, self.ysd = z["ymu"].astype(np.float64), z["ysd"].astype(np.float64)

    def net(self, X):
        for i, (w, b) in enumerate(self.W):
            X = X @ w + b
            if i < len(self.W) - 1:
                X = X / (1.0 + np.exp(-np.clip(X, -50.0, 50.0)))            # SiLU
        return X * self.ysd + self.ymu

    def step(self, S, d, dv):
        """S: (N, 16) 상태, d · dv: (N,) 명령.  한 스텝 뒤 상태 (새 배열)."""
        phi = S[:, I["phi"]]
        ail, dphi, mb, dnz, nzc = ap.controls(phi, S[:, I["p"]], S[:, I["r"]], S[:, I["v"]], S[:, I["h"]], S[:, I["vz"]], S[:, I["nz"]], d)
        X = np.stack([np.sin(phi), np.cos(phi), S[:, I["th"]] * 3.0, S[:, I["p"]], S[:, I["q"]] * 3.0, S[:, I["r"]] * 3.0, (S[:, I["v"]] - 500.0) / 100.0,
                      S[:, I["vz"]] / 50.0, S[:, I["nx"]], S[:, I["ny"]], S[:, I["nz"]] / 4.0, S[:, I["off"]] * 5.0, (S[:, I["h"]] - 20000.0) / 500.0,
                      S[:, I["t"]] / 100.0, ail, dphi, mb, dnz / 3.0, nzc / 5.0, dv / 20.0], axis=1)
        Y = self.net(X)
        N = S.copy()
        N[:, I["phi"]] = np.arctan2(np.sin(phi + Y[:, 0]), np.cos(phi + Y[:, 0]))
        N[:, I["th"]] = S[:, I["th"]] + Y[:, 1]
        N[:, I["psi"]] = S[:, I["psi"]] + Y[:, 2]
        N[:, I["p"]], N[:, I["q"]], N[:, I["r"]] = Y[:, 3], Y[:, 4], Y[:, 5]
        N[:, I["v"]] = S[:, I["v"]] + Y[:, 6]
        N[:, I["vz"]] = Y[:, 7]
        N[:, I["nx"]], N[:, I["ny"]], N[:, I["nz"]] = Y[:, 8], Y[:, 9], Y[:, 10]
        N[:, I["off"]] = Y[:, 11]
        vzm = 0.5 * (S[:, I["vz"]] + N[:, I["vz"]])
        N[:, I["h"]] = S[:, I["h"]] + vzm * DT / FT
        vh = np.sqrt(np.maximum((N[:, I["v"]] * KT) ** 2 - N[:, I["vz"]] ** 2, 1.0))
        chi = N[:, I["psi"]] + N[:, I["off"]]
        N[:, I["x"]] = S[:, I["x"]] + vh * np.sin(chi) * DT
        N[:, I["y"]] = S[:, I["y"]] + vh * np.cos(chi) * DT
        N[:, I["t"]] = S[:, I["t"]] + DT
        return N


def from_obs(o, t):
    """관측 15 칸 -> 상태 한 줄."""
    x, y, h, vx, vy, vz, nx, ny, nz, phi, th, psi, p, q, r = (float(v) for v in o[:15])
    v = math.sqrt(vx * vx + vy * vy + vz * vz) / KT
    off = math.atan2(math.sin(math.atan2(vx, vy) - psi), math.cos(math.atan2(vx, vy) - psi))
    return np.array([phi, th, psi, p, q, r, v, vz, nx, ny, nz, off, h / FT, t, x, y], dtype=np.float64)


if __name__ == "__main__":
    # 열린 고리 검증: 검증 자료의 임의 시작점에서 기록된 명령대로 굴려 실제와 견준다
    import sys
    z = np.load("d_val.npz")
    D, lens = z["data"].astype(np.float64), z["lens"]
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    m = Model(sys.argv[1] if len(sys.argv) > 1 else "model.npz")
    rng = np.random.default_rng(0)
    H = 100
    rows = []
    for s, n in zip(start, lens):
        for _ in range(40):
            if n <= H + 2:
                continue
            a = s + int(rng.integers(0, n - H - 1))
            rows.append(a)
    rows = np.array(rows)
    S = np.stack([from_obs(D[a, :15], D[a, 17]) for a in rows])
    S0 = S.copy()
    err = {}
    for k in range(1, H + 1):
        S = m.step(S, D[rows + k - 1, 15], D[rows + k - 1, 16])
        if k in (20, 40, 60, 80, 100):
            T = np.stack([from_obs(D[a + k, :15], D[a + k, 17]) for a in rows])
            w = lambda a: np.degrees(np.arctan2(np.sin(a), np.cos(a)))      # noqa: E731
            e = dict(psi=w(S[:, I["psi"]] - T[:, I["psi"]]), th=w(S[:, I["th"]] - T[:, I["th"]]), phi=w(S[:, I["phi"]] - T[:, I["phi"]]),
                     h=S[:, I["h"]] - T[:, I["h"]], v=S[:, I["v"]] - T[:, I["v"]], pos=np.hypot(S[:, I["x"]] - T[:, I["x"]], S[:, I["y"]] - T[:, I["y"]]))
            print(f"{k * DT:.0f} 초 뒤 | " + " | ".join(f"{n} 중앙 {np.median(np.abs(v)):.2f} 90% {np.percentile(np.abs(v), 90):.2f} 최대 {np.abs(v).max():.1f}" for n, v in e.items()))
            over = np.abs(np.degrees(T[:, I["phi"]])) > 95
            if over.any():
                print(f"     과뱅크 구간 ({int(over.sum())} 개): 고도 오차 90% {np.percentile(np.abs(e['h'][over]), 90):.0f} ft, 뱅크 오차 90% {np.percentile(np.abs(e['phi'][over]), 90):.0f} 도")

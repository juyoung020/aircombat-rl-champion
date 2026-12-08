"""궤적 하나를 위에서 본 그림으로.  한 번 쓰고 지운다."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

f = Path(sys.argv[1])
d = json.loads(f.read_text(encoding="utf-8"))
m, cols, fr = d["meta"], d["cols"], np.array(d["frames"], dtype=float)
c = {k: i for i, k in enumerate(cols)}

ox, oy = fr[:, c["own_x"]], fr[:, c["own_y"]]
px, py = fr[:, c["opp_x"]], fr[:, c["opp_y"]]
t = fr[:, c["t"]]
wz, wo = fr[:, c["in_wez"]], fr[:, c["opp_in_wez"]]
hp_o, hp_p = fr[:, c["own_health"]], fr[:, c["opp_health"]]

fig, ax = plt.subplots(1, 2, figsize=(15, 7))

a = ax[0]
a.plot(ox, oy, "-", color="#2a7", lw=1.4, label="own")
a.plot(px, py, "-", color="#d44", lw=1.4, label="opp")
a.plot(ox[0], oy[0], "o", color="#2a7", ms=11, mec="k")
a.plot(px[0], py[0], "o", color="#d44", ms=11, mec="k")
a.plot(ox[-1], oy[-1], "X", color="#2a7", ms=15, mec="k")
a.plot(px[-1], py[-1], "X", color="#d44", ms=15, mec="k")
# WEZ 에 든 구간
k = wz > 0.5
if k.any():
    a.plot(ox[k], oy[k], ".", color="#2a7", ms=5, alpha=.9)
k = wo > 0.5
if k.any():
    a.plot(px[k], py[k], ".", color="#d44", ms=5, alpha=.9)
# 20 초마다 궤적 위에 시각을 적는다 (200 s 판이면 눈금 11 개)
for s in range(0, int(t[-1]) + 1, 20):
    i = int(np.argmin(np.abs(t - s)))
    a.annotate(f"{s}s", (ox[i], oy[i]), fontsize=8, color="#2a7")
    a.annotate(f"{s}s", (px[i], py[i]), fontsize=8, color="#d44")
a.set_aspect("equal")
a.grid(alpha=.3)
a.legend(loc="upper right")
a.set_title(f"{m.get('opp_key')} · {m.get('outcome')} · {t[-1]:.0f}s\n"
            f"O = start, X = end, dots = in WEZ", fontsize=11)
a.set_xlabel("x [m]")
a.set_ylabel("y [m]")

b = ax[1]
r = np.hypot(ox - px, oy - py)
b.plot(t, r, color="#333", lw=1.4, label="range [m]")
b.axhline(1500, color="#fa0", ls="--", lw=1, label="WEZ max 1500")
b.axhline(150, color="#f00", ls="--", lw=1, label="WEZ min 150")
b.set_ylabel("range [m]")
b.set_xlabel("t [s]")
b.grid(alpha=.3)
b2 = b.twinx()
b2.plot(t, hp_o, color="#2a7", lw=1.8, label="own hp")
b2.plot(t, hp_p, color="#d44", lw=1.8, ls=":", label="opp hp")
b2.set_ylabel("health")
b2.set_ylim(-.02, 1.05)
b.legend(loc="upper left", fontsize=8)
b2.legend(loc="upper right", fontsize=8)
b.set_title("range and health", fontsize=11)

out = Path(sys.argv[2])
fig.tight_layout()
fig.savefig(out, dpi=100)
print(f"{out}  ({m.get('opp_key')} {m.get('outcome')} {t[-1]:.0f}s "
      f"min_range {r.min():.0f}m)")

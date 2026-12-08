"""궤적의 **각 우위**를 시간축으로 그린다.  한 번 쓰고 지운다.

    ATA  내 기수와 상대 방향 사이 각 (0 = 정확히 겨눔)
    AA   상대의 꼬리 방향과 나 사이 각 (0 = 상대 후방 = 좋다)
    tail_score = (1 + (cos AA + cos ATA)/2)/2   0.5 가 중립, 1 이 완전한 후방 점유
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(len(sys.argv) - 2, 1, figsize=(13, 4.2 * (len(sys.argv) - 2)),
                         squeeze=False)

for row, path in enumerate(sys.argv[1:-1]):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    m, cols, fr = d["meta"], d["cols"], np.array(d["frames"], dtype=float)
    c = {k: i for i, k in enumerate(cols)}
    t = fr[:, c["t"]]
    ox, oy = fr[:, c["own_x"]], fr[:, c["own_y"]]
    px, py = fr[:, c["opp_x"]], fr[:, c["opp_y"]]
    # psi 는 NED 기수각 [deg].  x=north, y=east 로 두고 방위를 맞춘다.
    opsi = np.radians(fr[:, c["own_psi"]])
    ppsi = np.radians(fr[:, c["opp_psi"]])

    dx, dy = px - ox, py - oy
    rng = np.hypot(dx, dy)
    los = np.arctan2(dy, dx)                      # 나 -> 상대 방위
    ata = np.abs(np.degrees(np.arctan2(np.sin(los - opsi), np.cos(los - opsi))))
    # AA: 상대 꼬리에서 나를 본 각.  상대 기수 반대 방향과 (상대->나) 사이.
    los_b = np.arctan2(-dy, -dx)                  # 상대 -> 나
    aa = np.abs(np.degrees(np.arctan2(np.sin(los_b - ppsi), np.cos(los_b - ppsi))))
    aa = 180.0 - aa                               # 0 = 내가 상대 후방

    score = (1.0 + (np.cos(np.radians(aa)) + np.cos(np.radians(ata))) / 2.0) / 2.0

    a = axes[row][0]
    a.plot(t, ata, color="#2a7", lw=1.3, label="ATA (내 조준 오차)")
    a.plot(t, aa, color="#d44", lw=1.3, label="AA (내가 상대 후방에 있나, 0=후방)")
    a.axhline(30, color="#fa0", ls="--", lw=1, label="WEZ 콘 30 deg")
    a.set_ylabel("angle [deg]")
    a.set_ylim(0, 185)
    a.grid(alpha=.3)
    a.legend(loc="upper left", fontsize=8)
    a2 = a.twinx()
    a2.plot(t, score, color="#333", lw=2.2, label="tail_score")
    a2.axhline(0.5, color="#888", ls=":", lw=1)
    a2.set_ylabel("tail_score (0.5 = 중립)")
    a2.set_ylim(0, 1)
    a2.legend(loc="upper right", fontsize=8)
    k = fr[:, c["in_wez"]] > .5
    if k.any():
        a.plot(t[k], np.full(k.sum(), 175), "|", color="#2a7", ms=8)
    k = fr[:, c["opp_in_wez"]] > .5
    if k.any():
        a.plot(t[k], np.full(k.sum(), 168), "|", color="#d44", ms=8)
    a.set_title(f"{m.get('opp_key')} · {m.get('outcome')} · {t[-1]:.0f}s   "
                f"(위 눈금: 초록=내가 쏠 수 있는 구간, 빨강=상대가 쏠 수 있는 구간)"
                f"   tail_score 평균 {score.mean():.3f}", fontsize=10)

axes[-1][0].set_xlabel("t [s]")
fig.tight_layout()
fig.savefig(sys.argv[-1], dpi=100)
print(sys.argv[-1])

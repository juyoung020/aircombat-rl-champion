"""실험 그림 두 가지.  라벨은 영문 (한글 폰트 회피).

    궤적   python gpu/rev_probe_plot.py out.png name1=traj1.json name2=traj2.json
    곡선   python gpu/rev_probe_plot.py --curve out.png name=eval_T1.json,eval_T2.json,...
    기동   python gpu/rev_probe_plot.py --man out.png name1=traj1.json,...
    시드   python gpu/rev_probe_plot.py --seed out.png name=T,om,vv;T,om,vv;...

궤적: 왼쪽 큰 칸이 위에서 본 경로, 오른쪽 네 칸이 시간에 따른 각도·속도·하중배수
·스로틀.  경로에는 2 초마다 점을 찍는다 -- 점 간격이 곧 속도, 곡률이 곧 반경이다.

곡선: `peak_probe.py eval` 이 남긴 JSON 들에서 **기수 회전각(T)** 을 뽑아 그린다.
왼쪽이 각도, 오른쪽이 그것을 T 로 나눈 평균 회전율.  회전율 곡선이 T 가 작을 때
높고 커지며 내려오면, 그 내려오는 구간이 곧 "과도 기동의 이득이 씻기는" 구간이다.
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

COLORS = ["#2a7", "#d44", "#37c", "#c8a", "#888"]


def curve(argv):
    """`peak_probe.py eval` JSON 들에서 기수 회전각(T) 곡선을 그린다."""
    out = argv[0]
    series = []
    for spec in argv[1:]:
        name, _, paths = spec.partition("=")
        rows = []
        for p in paths.split(","):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            T = d["t_meas"]
            rows.append(dict(T=T, om=d["omega_win"]["mean"],
                             omv=d["omega_win_vv"]["p50"],
                             ang=d["omega_win"]["mean"] * T,
                             thr=d["win_median"]["thr"],
                             nz=d["win_median"]["nz"],
                             bank=d["win_median"]["bank"],
                             v=d["win_median"]["v"]))
        rows.sort(key=lambda r: r["T"])
        series.append((name, rows))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    for k, (name, rows) in enumerate(series):
        col = COLORS[k % len(COLORS)]
        T = [r["T"] for r in rows]
        ax[0].plot(T, [r["ang"] for r in rows], "o-", color=col, label=name)
        ax[1].plot(T, [r["om"] for r in rows], "o-", color=col, label=name)
        ax[1].plot(T, [r["omv"] for r in rows], "s--", color=col, alpha=.55,
                   label=name + " (velocity vector)")
        ax[2].plot(T, [r["thr"] for r in rows], "o-", color=col, label=name)
        ax[3].plot(T, [r["nz"] for r in rows], "o-", color=col, label=name)
        ax[3].plot(T, [r["bank"] / 10.0 for r in rows], "s--", color=col,
                   alpha=.55, label=name + "  bank/10 [deg]")
    for a, ttl, yl in zip(ax, ("nose rotation in window",
                               "nose rotation rate",
                               "throttle (window median)",
                               "load factor (window median)"),
                          ("deg", "deg/s", "", "g")):
        a.set_xscale("log"); a.grid(alpha=.3)
        a.set_title(ttl, fontsize=11); a.set_xlabel("window T [s]")
        a.set_ylabel(yl); a.legend(fontsize=7)
    ax[1].axhline(10.1, color="#000", ls=":", lw=1)
    ax[3].axhline(5.95, color="#000", ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print("->", out)


def man(argv):
    """창(시계가 도는 구간)에 맞춰 여러 기동을 겹쳐 본다.  판마다 한 줄.

    `rev_probe_plot.py` 의 기본 궤적 그림은 **준비 구간이 화면을 다 먹어서**
    정작 점수가 나는 1~3 초가 안 보인다 (실제로 그렇게 그려 보고 알았다).
    여기서는 x 축을 `t - t_entry` 로 옮기고 창 앞 3 초까지만 같이 보여 준다.

        python gpu/rev_probe_plot.py --man out.png "이름=traj.json,이름2=..." [주석]

    마지막 인자를 주면 각 줄 제목 뒤에 붙는다 (`판0주석;판1주석;...`).
    """
    out = argv[0]
    runs = []
    for spec in argv[1].split(","):
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as f:
            runs.append((name, json.load(f)))
    notes = argv[2].split(";") if len(argv) > 2 else []
    nrow = max(len(d["series"]) for _, d in runs)
    has_vv = "omv" in runs[0][1]["series"][0]
    last = "velocity-vector rotation rate" if has_vv else "throttle"
    fig = plt.figure(figsize=(19, 3.9 * nrow))
    gs = fig.add_gridspec(nrow, 5, width_ratios=[1.5, 1, 1, 1, 1],
                          wspace=.3, hspace=.42)
    for r in range(nrow):
        ax = fig.add_subplot(gs[r, 0])
        pan = [fig.add_subplot(gs[r, c]) for c in range(1, 5)]
        v0 = None
        for k, (name, d) in enumerate(runs):
            if r >= len(d["series"]):
                continue
            s_ = d["series"][r]
            v0 = s_.get("v0", v0)
            col = COLORS[k % len(COLORS)]
            te = d.get("t_entry", 0.0)
            w0 = int(round(te * 20))
            t = [x - te for x in s_["t"]]
            lo = max(0, w0 - 60)                      # 창 앞 3 초
            x0, y0 = s_["x"][w0], s_["y"][w0]
            X = [(a - x0) / 1000.0 for a in s_["x"]]
            Y = [(b - y0) / 1000.0 for b in s_["y"]]
            wom = s_["om"][w0:]
            lab = "%s  (%.2f deg/s)" % (name, sum(wom) / max(1, len(wom)))
            ax.plot(X[lo:w0 + 1], Y[lo:w0 + 1], "-", color=col, lw=1.0, alpha=.35)
            ax.plot(X[w0:], Y[w0:], "-", color=col, lw=2.2, label=lab)
            ax.plot(X[w0], Y[w0], "s", color=col, ms=9, mec="k")
            ax.plot(X[-1], Y[-1], "X", color=col, ms=11, mec="k")
            keys = ("om", "bank", "nz", "omv" if has_vv else "thr")
            for p_, key in zip(pan, keys):
                p_.plot(t[lo:w0 + 1], s_[key][lo:w0 + 1], "-", color=col,
                        lw=1.0, alpha=.35)
                p_.plot(t[w0:], s_[key][w0:], "-", color=col, lw=2.0, label=name)
        ax.set_aspect("equal", "datalim"); ax.grid(alpha=.3)
        ttl = "ground track, origin = clock start"
        if v0 is not None:
            ttl = "start %.0f kt -- " % v0 + ttl
        if r < len(notes):
            ttl += "\n" + notes[r]
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("east [km]"); ax.set_ylabel("north [km]")
        ax.legend(fontsize=7, loc="best")
        for p_, t_, yl in zip(pan, ("NOSE rotation rate", "bank angle",
                                    "load factor", last),
                              ("deg/s", "deg", "g",
                               "deg/s" if has_vv else "")):
            p_.grid(alpha=.3); p_.set_title(t_, fontsize=9)
            p_.set_xlabel("t - t_entry [s]"); p_.set_ylabel(yl, fontsize=8)
            p_.axvline(0.0, color="#000", ls=":", lw=1.0)
        pan[0].axhline(10.1, color="#000", ls="--", lw=.8)
        pan[1].axhline(82.5, color="#000", ls="--", lw=.8)
        pan[1].axhline(90.0, color="#a00", ls=":", lw=1.0)
        pan[2].axhline(5.95, color="#000", ls="--", lw=.8)
        if has_vv:
            pan[3].axhline(10.1, color="#000", ls="--", lw=.8)
        pan[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print("->", out)


def seedplot(argv):
    """`각도(T)` 곡선을 **시드 산포와 함께** 그린다.

    🔴 시드 하나로 낸 곡선은 "T 별 최적" 이 아니라 "T 별로 시드 하나가 우연히
    떨어진 골짜기" 다.  점을 전부 찍고 최댓값을 잇는다.
    """
    out = argv[0]
    pts = []
    for grp in argv[1].split(";"):
        T, om, vv = (float(x) for x in grp.split(","))
        pts.append((T, om, vv))
    Ts = sorted({p[0] for p in pts})
    best, bslip, bvv = [], [], []
    for t in Ts:
        grp = [p for p in pts if p[0] == t]
        b = max(grp, key=lambda p: p[1])
        best.append(b[1]); bvv.append(b[2]); bslip.append(b[1] / b[2])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for T, om, vv in pts:
        ax[0].plot(T, om, "o", color="#37c", ms=6, alpha=.75)
        ax[1].plot(T, vv, "o", color="#2a7", ms=6, alpha=.75)
        ax[2].plot(T, om / vv, "o", color="#d44", ms=6, alpha=.75)
    ax[0].plot(Ts, best, "-", color="#37c", lw=1.8, label="best seed")
    ax[1].plot(Ts, bvv, "-", color="#2a7", lw=1.8, label="best seed")
    ax[2].plot(Ts, bslip, "-", color="#d44", lw=1.8, label="best seed")
    ax[0].axhline(10.1, color="#000", ls="--", lw=.8)
    ax[1].axhline(10.1, color="#000", ls="--", lw=.8)
    ax[1].set_ylim(0, 13)
    ax[2].axhline(1.0, color="#000", ls="--", lw=.8)
    for a, ttl, yl in ((ax[0], "NOSE rotation rate (each dot = one seed)", "deg/s"),
                       (ax[1], "VELOCITY-VECTOR rotation rate  <-- flat", "deg/s"),
                       (ax[2], "slip = nose rate / velocity-vector rate", "")):
        a.set_xscale("log"); a.grid(alpha=.3); a.set_title(ttl, fontsize=11)
        a.set_xlabel("window T [s]"); a.set_ylabel(yl); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print("->", out)


def main(argv):
    if argv and argv[0] == "--man":
        return man(argv[1:])
    if argv and argv[0] == "--seed":
        return seedplot(argv[1:])
    if argv and argv[0] == "--curve":
        return curve(argv[1:])
    out = argv[0]
    runs = []
    for spec in argv[1:]:
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as f:
            runs.append((name, json.load(f)))
    v0s = [s["v0"] for s in runs[0][1]["series"]]
    nrow = len(v0s)
    fig = plt.figure(figsize=(17, 3.6 * nrow))
    gs = fig.add_gridspec(nrow, 5, width_ratios=[1.7, 1, 1, 1, 1],
                          hspace=.35, wspace=.3)
    for r, v0 in enumerate(v0s):
        ax = fig.add_subplot(gs[r, 0])
        pan = [fig.add_subplot(gs[r, c]) for c in range(1, 5)]
        for k, (name, d) in enumerate(runs):
            s = next((x for x in d["series"] if abs(x["v0"] - v0) < 1e-6), None)
            if s is None:
                continue
            col = COLORS[k % len(COLORS)]
            x = [a / 1000.0 for a in s["x"]]
            y = [a / 1000.0 for a in s["y"]]
            te = d["t_end"][d["series"].index(s)]
            lab = "%s  %s" % (name, ("%.1f s" % te) if te else "no goal")
            ax.plot(x, y, "-", color=col, lw=1.6, label=lab)
            ax.plot(x[0], y[0], "o", color=col, ms=8, mec="k")
            ax.plot(x[-1], y[-1], "X", color=col, ms=12, mec="k")
            for j in range(0, len(x), 40):                # 2 s
                ax.plot(x[j], y[j], ".", color=col, ms=4, alpha=.9)
            # 시계가 도는 순간 (준비 끝) -- 여기부터가 점수 구간이다
            w0 = int(round(d.get("t_entry", 0.0) * 20))
            if 0 < w0 < len(x):
                ax.plot(x[w0], y[w0], "s", color=col, ms=9, mec="k")
            t = s["t"]
            for p, key in zip(pan, ("ang", "v", "nz", "thr")):
                p.plot(t, s[key], "-", color=col, lw=1.5)
                if w0:
                    p.axvline(t[min(w0, len(t) - 1)], color=col, ls=":", lw=.8)
        ax.set_aspect("equal", "datalim")
        ax.grid(alpha=.3)
        ax.set_title("start %.0f kt -- ground track (dot = 2 s, "
                     "square = clock start)" % v0, fontsize=10)
        ax.set_xlabel("east [km]"); ax.set_ylabel("north [km]")
        ax.legend(fontsize=8, loc="best")
        for p, ttl, yl in zip(pan,
                              ("rotation since clock start [deg]",
                               "speed [kt]", "load factor [g]", "throttle"),
                              ("deg", "kt", "g", "")):
            p.grid(alpha=.3); p.set_title(ttl, fontsize=9)
            p.set_xlabel("t [s]"); p.set_ylabel(yl, fontsize=8)
        pan[0].axhline(175, color="#000", ls="--", lw=.8)
        pan[2].axhline(5.95, color="#000", ls="--", lw=.8)   # 양력 한계 (표)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1:])

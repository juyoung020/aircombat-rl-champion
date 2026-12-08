"""극좌표 바둑판 + 속도 띠 기록 -> 속도 약점 리포트 (12-01 사용자 "우리 모델이 내는 속도 범위 안에서 랜덤 -- 어느 곳에서 양력을 잃어도 벗어나는지,
속도가 높으면 어디서나 잘 이용하는지, 어디서나 못 하면 고친다").

    python polar_weakness.py <sim_lab/0020.json> [0021.json ...]      (상대마다 기록 하나 -- 합쳐서 본다)

1 단계 판 (배치마다 우리 속도 느림 · 보통 · 빠름 한 판씩, 짝지은 비교) 으로 비율을 내고, 2 단계 (많이 진 배치를 흔들어 3 번 더) 로 "반복해도 지는" 약점을 거른다.
"어디서나" = 자리 (거리 x 방위, 방향 · 상대를 모은 것) 마다 본다.
- 느림: 자리마다 패배율, 보통보다 얼마나 더 지나 (짝), 느린 출발에서 속도를 되찾나 (450 kt 까지 걸린 시간) · 되찾기 전에 맞나.
- 빠름: 자리마다 승률이 보통보다 높나 (속도를 이용하나), 먼저 사격 구역에 드나, 속도 우위를 얼마나 지키나.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "viewer"))
import board_weakness as BW  # noqa: E402
import sim_report as R  # noqa: E402

DT, KT = 0.05, 0.514444
RB = (("1 km 안", 0.0, 1.05), ("1 ~ 2 km", 1.05, 2.05), ("2 ~ 3.5 km", 2.05, 3.5), ("3.5 km 밖", 3.5, 99.0))


def rband(r):
    return next(n for n, lo, hi in RB if lo <= r < hi)


def wdl(lst):
    n = max(1, len(lst))
    c = Counter(lst)
    return c["win"] / n, c["draw"] / n, c["loss"] / n


def fmt(lst):
    w, d, l_ = wdl(lst)
    return f"승 {w:4.0%} · 무 {d:4.0%} · 패 {l_:4.0%} ({len(lst)})"


def main():
    args = list(sys.argv[1:])
    reanalyze = "--reanalyze" in args
    if reanalyze:
        args.remove("--reanalyze")
    files = [Path(a) for a in args]
    rows = []          # 1 단계 판
    conf = defaultdict(list)   # (파일, geo, band) -> 결과들 (1 단계 + 2 단계)
    bands_ko = ["느림", "보통", "빠름"]
    per_opp = []
    for f in files:
        m = json.loads(f.read_text(encoding="utf-8"))["meta"]
        if m.get("layout") != "polar":
            print(f"{f.name}: 극좌표 기록이 아니다 -- 건너뜀")
            continue
        bands_ko = m.get("band_ko", ["느림", "보통", "빠름"])
        z = np.load(f.with_suffix(".npz"))
        off, S, W = z["off"], z["S"], z["wez"]
        H, A = z["health"], z["act"]
        opp = m["blue"].get("label") or m["blue"]["spec"]
        po = defaultdict(list)
        for c in m["cells"]:
            res = c["result"]["red"]
            conf[(f.stem, c["geo"], c["band"])].append(res)
            if c["stage"] != 1:
                continue
            a, b = int(off[c["k"]]), int(off[c["k"] + 1])
            v = np.sqrt((S[a:b, :, 6:9] ** 2).sum(-1)) / KT
            wr, wb = W[a:b, 0], W[a:b, 1]
            fr = int(np.argmax(wr)) if wr.any() else 10 ** 9
            fb = int(np.argmax(wb)) if wb.any() else 10 ** 9
            hit = np.where(np.diff(H[a:b, 0]) < -1e-6)[0]
            reach = np.where(v[:, 0] >= 450.0)[0]
            sit, _band, r = BW.situation(c["red"], c["blue"])
            dv2 = float(A[a:min(b, a + 40), 0, 1].mean()) if b > a else 0.0
            if reanalyze:
                rep = R.analyze(R.frames_np(S[a:b], H[a:b], A[a:b], W[a:b]))
                codes = {it["code"] for it in rep["items"] if it["side"] == "red"}
            else:
                codes = {code for sd, code, _ in c.get("codes", []) if sd == "red"}
            rows.append(dict(f=f.stem, opp=opp, geo=c["geo"], band=c["band"], rng=c["rng"], brg=c["brg"], hrel=c["hrel"], sit=sit,
                             res=res, how=c["result"]["how"], rkt=c["rkt"], dv2=dv2,
                             first_shot=("우리" if fr < fb else "상대" if fb < fr else "없음"),
                             t_hit=(hit[0] + 1) * DT if len(hit) else None,
                             t_450=reach[0] * DT if len(reach) else None,
                             dv20=float(v[min(len(v) - 1, 400), 0] - v[min(len(v) - 1, 400), 1]),
                             codes=codes))
            po[c["band"]].append(res)
        per_opp.append((opp, po))
    if not rows:
        return
    nb = len(bands_ko)
    print(f"# 속도 약점 리포트 -- 극좌표 바둑판 {len(per_opp)} 상대, 1 단계 {len(rows)} 판 (배치마다 우리 속도 {' · '.join(bands_ko)})")
    print("\n## 상대 x 우리 속도 (1 단계)")
    for opp, po in per_opp:
        print(f"- {opp}: " + " | ".join(f"{bands_ko[b]} {fmt(po[b])}" for b in range(nb)))
    allb = defaultdict(list)
    for x in rows:
        allb[x["band"]].append(x["res"])
    print("- 합: " + " | ".join(f"{bands_ko[b]} {fmt(allb[b])}" for b in range(nb)))

    print("\n## 출발 상황 x 우리 속도 (1 단계, 모든 상대)")
    for s in BW.ORDER:
        line = []
        for b in range(nb):
            lst = [x["res"] for x in rows if x["sit"] == s and x["band"] == b]
            if lst:
                line.append(f"{bands_ko[b]} {fmt(lst)}")
        if line:
            print(f"- {s}: " + " | ".join(line))
    print("\n## 거리 x 우리 속도 (1 단계)")
    for n_, lo, hi in RB:
        print(f"- {n_}: " + " | ".join(f"{bands_ko[b]} {fmt([x['res'] for x in rows if lo <= x['rng'] < hi and x['band'] == b])}"
                                       for b in range(nb)))

    # 짝 비교 -- 같은 배치 (파일, geo) 의 띠끼리
    pair = defaultdict(dict)
    for x in rows:
        pair[(x["f"], x["geo"])][x["band"]] = x
    sc = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    print("\n## 짝 비교 (같은 배치, 우리 속도만 다름) -- 점수 승 1 · 무 0.5 · 패 0")
    for b in range(nb):
        if b == 1:
            continue
        d = [sc[p[b]["res"]] - sc[p[1]["res"]] for p in pair.values() if b in p and 1 in p]
        better = sum(x > 0 for x in d) / max(1, len(d))
        worse = sum(x < 0 for x in d) / max(1, len(d))
        print(f"- {bands_ko[b]} - 보통: 평균 {np.mean(d):+.3f} · 나아짐 {better:.0%} · 나빠짐 {worse:.0%} ({len(d)} 짝)")
    # 극단 속도 짝 비교 (<400 kt · >=620 kt) 및 출발 직후 감속 비율
    d_sl400 = [sc[p[0]["res"]] - sc[p[1]["res"]] for p in pair.values() if 0 in p and 1 in p and p[0]["rkt"] < 400.0]
    d_fs620 = [sc[p[2]["res"]] - sc[p[1]["res"]] for p in pair.values() if 2 in p and 1 in p and p[2]["rkt"] >= 620.0]
    if d_sl400:
        print(f"- 깊은 저속 (<400 kt) - 보통: 평균 {np.mean(d_sl400):+.3f} ({len(d_sl400)} 짝)")
    if d_fs620:
        print(f"- 극고속 (>=620 kt) - 보통: 평균 {np.mean(d_fs620):+.3f} ({len(d_fs620)} 짝)")
    sl_brk = sum(x["dv2"] < -2.0 for x in rows if x["band"] == 0)
    fs_brk = sum(x["dv2"] < -10.0 for x in rows if x["band"] == nb - 1)
    n_sl = max(1, sum(x["band"] == 0 for x in rows))
    n_fs = max(1, sum(x["band"] == nb - 1 for x in rows))
    print(f"- 첫 2 초 감속 명령: 느림 중 감속 (dv<-2) {sl_brk / n_sl:.1%} · 빠름 중 급감속 (dv<-10) {fs_brk / n_fs:.1%}")

    # 어디서나 -- 자리 (거리 x 방위) 마다
    print("\n## 어디서나? -- 자리 (거리 x 방위, 방향 · 상대 모음) 마다")
    pos = defaultdict(lambda: defaultdict(list))
    for x in rows:
        pos[(x["rng"], x["brg"])][x["band"]].append(sc[x["res"]])
    npos = len(pos)
    for b in range(nb):
        weak = [k for k, v in pos.items() if v[b] and np.mean([s_ == 0.0 for s_ in v[b]]) >= 0.3]
        print(f"- {bands_ko[b]}: 패배율 30 % 넘는 자리 {len(weak)} / {npos} ({len(weak) / npos:.0%})"
              + (f" -- 거리별 {dict(Counter(rband(k[0]) for k in weak))}" if weak else ""))
    gain = [k for k, v in pos.items() if v[2] and v[1] and np.mean(v[2]) > np.mean(v[1]) + 0.05]
    flat = [k for k, v in pos.items() if v[2] and v[1] and abs(np.mean(v[2]) - np.mean(v[1])) <= 0.05]
    lose = [k for k, v in pos.items() if v[2] and v[1] and np.mean(v[2]) < np.mean(v[1]) - 0.05]
    print(f"- 빠름이 보통보다 점수 0.05 넘게 높은 자리 {len(gain)} ({len(gain) / npos:.0%}) · 비슷 {len(flat)} ({len(flat) / npos:.0%}) · "
          f"오히려 낮은 자리 {len(lose)} ({len(lose) / npos:.0%})")
    if lose:
        print("  오히려 낮은 자리 거리별: " + str(dict(Counter(rband(k[0]) for k in lose))) + " · 방위별: "
              + str(dict(Counter(int(k[1]) for k in lose).most_common(6))))
    slow_bad = [k for k, v in pos.items() if v[0] and v[1] and np.mean(v[0]) < np.mean(v[1]) - 0.15]
    print(f"- 느림이 보통보다 점수 0.15 넘게 낮은 자리 {len(slow_bad)} ({len(slow_bad) / npos:.0%})"
          + (f" -- 거리별 {dict(Counter(rband(k[0]) for k in slow_bad))}" if slow_bad else ""))

    print("\n## 느린 출발 -- 속도를 되찾나 (450 kt 까지) · 되찾기 전에 맞나")
    sl = [x for x in rows if x["band"] == 0]
    t450 = [x["t_450"] for x in sl if x["t_450"] is not None]
    never = sum(x["t_450"] is None for x in sl)
    early = sum(1 for x in sl if x["t_hit"] is not None and (x["t_450"] is None or x["t_hit"] < x["t_450"]))
    print(f"- 느림 {len(sl)} 판: 450 kt 까지 중앙 {np.median(t450) if t450 else float('nan'):.1f} 초 (90 % {np.percentile(t450, 90) if t450 else float('nan'):.1f} 초), "
          f"끝까지 못 되찾음 {never} ({never / max(1, len(sl)):.0%}), 되찾기 전에 맞음 {early} ({early / max(1, len(sl)):.0%})")
    for n_, lo, hi in RB:
        g = [x for x in sl if lo <= x["rng"] < hi]
        e = sum(1 for x in g if x["t_hit"] is not None and (x["t_450"] is None or x["t_hit"] < x["t_450"]))
        print(f"  - {n_}: 되찾기 전에 맞음 {e / max(1, len(g)):.0%}, 패 {wdl([x['res'] for x in g])[2]:.0%} ({len(g)} 판)")
    lc = Counter(c for x in sl if x["res"] == "loss" for c in x["codes"])
    print("- 느림 진 판의 우리 리포트: " + ", ".join(f"{BW.KO.get(k, k)} {v}" for k, v in lc.most_common(6)))

    print("\n## 빠른 출발 -- 속도를 이용하나")
    for b in range(nb):
        g = [x for x in rows if x["band"] == b]
        fs = Counter(x["first_shot"] for x in g)
        dv = np.median([x["dv20"] for x in g])
        print(f"- {bands_ko[b]}: 먼저 사격 구역 우리 {fs['우리'] / max(1, len(g)):.0%} · 상대 {fs['상대'] / max(1, len(g)):.0%}, "
              f"20 초 뒤 속도 차 (우리 - 상대) 중앙 {dv:+.0f} kt")
    fl = Counter(c for x in rows if x["band"] == nb - 1 and x["res"] == "loss" for c in x["codes"])
    print("- 빠름 진 판의 우리 리포트: " + ", ".join(f"{BW.KO.get(k, k)} {v}" for k, v in fl.most_common(6)))

    print("\n## 반복해도 지는 배치 (2 단계: 원판 + 흔든 3 번 중 2/3 넘게 패)")
    rob = defaultdict(Counter)
    total = Counter()
    for (fs_, geo, b), v in conf.items():
        if len(v) < 2:
            continue
        total[b] += 1
        if sum(x == "loss" for x in v) >= 2 * len(v) / 3:
            x0 = next((x for x in rows if x["f"] == fs_ and x["geo"] == geo and x["band"] == b), None)
            if x0:
                rob[b][(x0["sit"], rband(x0["rng"]))] += 1
    for b in range(nb):
        n_ = sum(rob[b].values())
        print(f"- {bands_ko[b]}: {n_} / 확인 {total[b]} -- " + ", ".join(f"{s} {r} {v}" for (s, r), v in rob[b].most_common(6)))
    # 속도 띠 전체에서 반복 패배 (속도 무관 약점)
    geos_s2 = {(fs_, geo) for (fs_, geo, _b), v in conf.items() if len(v) >= 2}
    all3 = sum(1 for fs_, geo in geos_s2
               if all(len(conf[(fs_, geo, b)]) >= 2 and sum(x == "loss" for x in conf[(fs_, geo, b)]) >= 2 * len(conf[(fs_, geo, b)]) / 3
                      for b in range(nb)))
    if geos_s2:
        print(f"- 3 띠 모두 반복 패 (속도 무관 기하 약점): {all3} / {len(geos_s2)} ({all3 / len(geos_s2):.1%})")
    # 새 속도 · 원거리 판정기 빈도 (--reanalyze 또는 새 기록)
    new_codes = ("brakedump", "fastwide", "lowenergy", "farorbit")
    if any(c in x["codes"] for x in rows for c in new_codes):
        print("\n## 속도 · 원거리 리포트 코드 (1 단계 뜬 판 수)")
        for code in new_codes:
            parts = []
            for b in range(nb):
                sub = [x for x in rows if x["band"] == b and code in x["codes"]]
                nb_tot = max(1, sum(x["band"] == b for x in rows))
                l_rate = sum(x["res"] == "loss" for x in sub) / max(1, len(sub))
                parts.append(f"{bands_ko[b]} {len(sub)} ({len(sub) / nb_tot:.1%}, 패 {l_rate:.0%})")
            print(f"- {BW.KO.get(code, code)} ({code}): " + " | ".join(parts))


if __name__ == "__main__":
    main()

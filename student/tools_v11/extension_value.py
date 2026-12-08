"""이격 (Extension) 이 쓸모 있었나 -- 바둑판 기록의 판마다 우리 모델의 이격 구간을 찾아 돌아선 뒤 30 초를 본다 (12-01 사용자 "이격은 전략일 수 있다, 유리한 각에 싸우는 것").

    python extension_value.py <sim_lab/0015.json> [--side red|blue]

이격 = `sim_report` 와 같은 규칙 (상대를 등지고 ATA > 120 · 거리가 5 m/s 넘게 벌어짐 · 3 km 밖 10 초 넘게).
돌아선 뒤 30 초 (판이 먼저 끝나면 거기까지):
  쓸모 있음   우리가 먼저 사격 구역 (상대보다 먼저 · 상대는 못 잡음) 이거나, 피해 차 +0.1 넘게, 또는 공세 시간 > 방어 시간 x 2
  손해        상대가 먼저 사격 구역이거나 피해 차 -0.1 넘게, 또는 방어 시간 > 공세 시간 x 2
  헛것        그 밖 (다시 붙어도 이득 없음 · 그대로 떨어져 있음)
  완전 이탈   끝까지 안 돌아옴
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "viewer"))
import sim_report as R  # noqa: E402

DT = 0.05
WIN = 600            # 30 초


def main():
    f = Path(sys.argv[1])
    m = json.loads(f.read_text(encoding="utf-8"))["meta"]
    side = sys.argv[sys.argv.index("--side") + 1] if "--side" in sys.argv else (
        "red" if "s68" in (m["red"].get("label", "") + m["red"].get("spec", "")) else "blue")
    opp = "blue" if side == "red" else "red"
    z = np.load(str(f).replace(".json", ".npz"))
    off, S, H, A, W = z["off"], z["S"], z["health"], z["act"], z["wez"]
    cnt = Counter()
    by_hp = {k: Counter() for k in ("우세", "같음", "열세")}
    dur = {k: [] for k in ("쓸모 있음", "손해", "헛것", "완전 이탈")}
    games_with = 0
    res_by = {k: Counter() for k in ("이격 있음", "이격 없음")}
    for k, c in enumerate(m["cells"]):
        a, b = int(off[k]), int(off[k + 1])
        G = R._geom(R.frames_np(S[a:b], H[a:b], A[a:b], W[a:b]))
        P, r, n = G["P"], G["r"], G["n"]
        me, op = P[side], P[opp]
        away = (me["ata"] > 120) & (G["rdot"] > 5) & (r > 3000)
        segs = R._segments(away, 200)
        win = "win" if side == "red" else "loss"
        loss = "loss" if side == "red" else "win"
        o = "승" if c["result"]["red"] == win else "패" if c["result"]["red"] == loss else "무"
        res_by["이격 있음" if segs else "이격 없음"][o] += 1
        if segs:
            games_with += 1
        for i0, i1 in segs:
            lead = me["hp"][i0] - op["hp"][i0]
            hp = "우세" if lead > 0.02 else "열세" if lead < -0.02 else "같음"
            back = np.where(me["ata"][i1:] < 60)[0]
            if len(back) == 0:
                lab = "완전 이탈"
            else:
                j0 = i1 + int(back[0])
                j1 = min(n, j0 + WIN)
                mw, ow = me["wez"][j0:j1], op["wez"][j0:j1]
                fm = np.where(mw)[0]
                fo = np.where(ow)[0]
                first_me = len(fm) and (not len(fo) or fm[0] < fo[0])
                first_op = len(fo) and (not len(fm) or fo[0] < fm[0])
                dd = (op["hp"][j0] - op["hp"][j1 - 1]) - (me["hp"][j0] - me["hp"][j1 - 1])
                offn, dfn = me["off"][j0:j1].sum(), me["dfn"][j0:j1].sum()
                if first_me or dd > 0.1 or offn > 2 * max(dfn, 10):
                    lab = "쓸모 있음"
                elif first_op or dd < -0.1 or dfn > 2 * max(offn, 10):
                    lab = "손해"
                else:
                    lab = "헛것"
            cnt[lab] += 1
            by_hp[hp][lab] += 1
            dur[lab].append((i1 - i0) * DT)
    tot = sum(cnt.values())
    print(f"# 이격 값어치 -- #{m['no']} ({len(m['cells'])} 판), 우리 = {m[side].get('label')}, 상대 = {m[opp].get('label')}")
    print(f"이격이 있던 판 {games_with} / {len(m['cells'])} ({games_with / len(m['cells']):.0%}), 이격 {tot} 번")
    for lab in ("쓸모 있음", "헛것", "손해", "완전 이탈"):
        d = dur[lab]
        print(f"- {lab:6s} {cnt[lab]:5d} ({cnt[lab] / max(1, tot):4.0%})  평균 {np.mean(d) if d else 0:4.1f} 초 등지고 감")
    print("체력 상황별 (이격을 시작할 때):")
    for hp, cc in by_hp.items():
        t = sum(cc.values())
        if t:
            print(f"- {hp}: {t} 번 -- " + " · ".join(f"{lab} {cc[lab] / t:.0%}" for lab in ("쓸모 있음", "헛것", "손해", "완전 이탈")))
    print("판 결과 (우리 기준):")
    for k_, cc in res_by.items():
        t = sum(cc.values())
        if t:
            print(f"- {k_}: {t} 판 -- 승 {cc['승'] / t:.0%} · 무 {cc['무'] / t:.0%} · 패 {cc['패'] / t:.0%}")


if __name__ == "__main__":
    main()

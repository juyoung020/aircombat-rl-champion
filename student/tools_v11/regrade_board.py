"""바둑판 기록을 지금 판정 규칙으로 다시 매긴다 (12-01 Neon High 자문 검토) -- json 의 칸 결과 · 리포트 코드 · 요약만 고친다 (npz 궤적은 그대로).

    python regrade_board.py <sim_lab/0015.json> [0016.json ...]

- 결과: 둘 다 살아 있는데 시간 전에 끝난 판 = 고도 실격 (옛 기록은 판정패 · "판정 0.02 이하" 무승부로 찍혔다 -- `sim_worker._result`).
  실격한 쪽 = 마지막 프레임 고도가 20,000 ft 에서 더 먼 쪽.
- 리포트: `sim_report.analyze` 를 다시 돌린다 (완전 이탈 · 원뿔 30 도 · 고도 실격선 근접 · 정면 교환 손해 · 맞은 기하).
- 요약 `codes` = 코드가 뜬 판 수, `codes_ev` = 이벤트 수.
고치기 전 json 은 같은 폴더 `<번호>.json.bak_regrade` 로 남긴다 (이미 있으면 그대로 둔다).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "viewer"))
import sim_report as R  # noqa: E402

DT = 0.05
FT = 0.3048


def regrade(path: Path) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    m = rec["meta"]
    z = np.load(path.with_suffix(".npz"))
    off, S, H, A, W = z["off"], z["S"], z["health"], z["act"], z["wez"]
    t_max = float(m.get("t_max", 120.0))
    fixed = 0
    codes, codes_ev = {}, {}
    rw = bw = dr = 0
    for c in m["cells"]:
        k = int(c["k"])
        a, b = int(off[k]), int(off[k + 1])
        res = dict(c["result"])
        hr, hb = float(H[b - 1, 0]), float(H[b - 1, 1])
        alive = hr > 0 and hb > 0
        early = res["t"] < t_max - 0.5 * DT
        if alive and early and res["how"] in ("판정", "판정 0.02 이하", "동시 격추"):
            alt = np.abs(S[b - 1, :, 2] / FT - 20000.0)
            if res["how"] == "동시 격추":
                res = dict(res, red="draw", how="동시 고도 실격")
            else:
                res = dict(res, red="loss" if alt[0] > alt[1] else "win", how="고도 실격")
            fixed += 1
        c["result"] = res
        rep = R.analyze(R.frames_np(S[a:b], H[a:b], A[a:b], W[a:b]))
        c["codes"] = [[it["side"], it["code"], it["sev"]] for it in rep["items"]]
        seen = set()
        for it in rep["items"]:
            key = f"{it['side']}:{it['code']}"
            codes_ev[key] = codes_ev.get(key, 0) + 1
            seen.add(key)
        for key in seen:
            codes[key] = codes.get(key, 0) + 1
        rw += res["red"] == "win"
        bw += res["red"] == "loss"
        dr += res["red"] == "draw"
    m["summary"] = dict(m.get("summary", {}), n=len(m["cells"]), red_win=rw, blue_win=bw, draw=dr, codes=codes, codes_ev=codes_ev)
    bak = path.with_name(path.name + ".bak_regrade")
    if not bak.exists():
        shutil.copy2(path, bak)
    path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    idx = path.parent / "index.jsonl"                 # 뷰어 기록 목록은 같은 id 의 마지막 줄을 쓴다
    if idx.exists():
        with open(idx, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in m.items() if k != "cells"}, ensure_ascii=False) + "\n")
    return dict(file=path.name, n=len(m["cells"]), dq_fixed=fixed, red_win=rw, blue_win=bw, draw=dr)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(regrade(Path(a)))

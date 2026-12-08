"""착취자 사본 고정을 성향마다 최신 사본으로 (12-02 사용자 "착취자 사본은 언제 학습 풀에 들어가 -- 바로바로").

착취자가 약점을 찾으면 사본 (`rival_xs_<성향>_it<이터>`) 이 라이벌 후보로 바로 들어가지만, live.json `rival_pin` 이 특정 이터로
박혀 있어 새 사본이 앉지 못했다.  10 분마다 성향마다 가장 새 사본으로 고정을 바꾼다 (live.json 은 학습이 바로 다시 읽는다).
  - Main 이 그 사본을 80 % 넘게 이기면 (2,000 판 이상) 고정에서 뺀다 (승률 낮은 상대 위주)
  - 3 배 무게 (`rival_heavy`) 에 있던 성향은 새 사본으로 옮긴다
  - 도주형 · 약한 출력층 (`exp_to_rival.skip`) 은 넣지 않는다

    python pin_latest_xs.py [초]      # 기본 600 초마다, 바뀐 것만 적는다
"""
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

RUN = Path("C:/aircombat-ab/hunt/s68/s68")
LIVE, POOL = RUN / "live.json", RUN / "pool_w.json"
EVERY = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
EASY_P, EASY_N = 0.80, 2000


def once() -> str | None:
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    pw = json.loads(POOL.read_text(encoding="utf-8"))
    lg = pw.get("league", {})
    st, rv = lg.get("status") or {}, lg.get("rivals") or {}
    skip = set((live.get("exp_to_rival") or {}).get("skip") or [])
    latest = {}
    for t, s in st.items():
        m = re.match(r"rival_xs_(.+)_it(\d+)$", t)
        if m and s != "dropped" and m.group(1) not in skip:
            nm, it = m.group(1), int(m.group(2))
            if it > latest.get(nm, (-1, ""))[0]:
                latest[nm] = (it, t)
    pins = [p for p in (live.get("rival_pin") or []) if not p.startswith("xs_")]
    heavy_styles = {re.match(r"xs_(.+)_it\d+", p).group(1) for p in (live.get("rival_heavy") or [])
                    if re.match(r"xs_(.+)_it\d+", p)}
    heavy = [p for p in (live.get("rival_heavy") or []) if not p.startswith("xs_")]
    notes = []
    for nm, (it, tag) in sorted(latest.items()):
        r = rv.get(tag) or {}
        wr, n = r.get("win_rate"), float(r.get("n") or 0)
        if wr is not None and n >= EASY_N and wr >= EASY_P:
            notes.append(f"{nm} {it} 뺌 (Main 승 {wr:.0%})")
            continue
        pins.append(f"xs_{nm}_it{it}$")
        if nm in heavy_styles:
            heavy.append(f"xs_{nm}_it{it}$")
    if pins == live.get("rival_pin") and heavy == live.get("rival_heavy"):
        return None
    old = [p for p in (live.get("rival_pin") or []) if p.startswith("xs_")]
    live["rival_pin"], live["rival_heavy"] = pins, heavy
    live["_memo_pin_latest_xs"] = f"{datetime.now():%m-%d %H:%M} pin_latest_xs.py: 착취자 사본 고정 = 성향마다 최신 (Main 80 % 넘게 이기면 뺌)"
    t = LIVE.with_suffix(".tmp")
    t.write_text(json.dumps(live, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(t, LIVE)
    new = [p for p in pins if p.startswith("xs_")]
    return f"{datetime.now():%H:%M} 사본 고정 {old} -> {new}" + (f" | {'; '.join(notes)}" if notes else "")


if __name__ == "__main__":
    while True:
        try:
            msg = once()
            if msg:
                print(msg, flush=True)
        except Exception as e:                       # noqa: BLE001 -- 파일을 쓰는 중이면 다음 회차
            print(f"{datetime.now():%H:%M} 건너뜀: {e}", flush=True)
        if EVERY <= 0:
            break
        time.sleep(EVERY)

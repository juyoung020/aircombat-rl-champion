"""쉬는 착취자가 찾은 약점 사본을 쉬는 동안만 학습 풀에 3 배로 고정 (12-02 사용자 "약점 보완이 느리다" -> 1 번 적용).

착취자가 약점을 찾아 쉬면 (league.json `exp_rest`) 그 약점을 찾은 가중치 (`exp_reg[이름].pick_it` = 라이벌 `rival_xs_<이름>_it<이터>`)
를 live.json `rival_pin` 과 `rival_heavy` (3 배 무게) 에 더한다.  다시 배우기 시작하면 (exp_rest 에서 빠지면) 뺀다.
사용자가 정한 기본 고정 · 3 배 목록은 pin_base.json 에 두고 늘 그대로 둔다 (새 사본을 함부로 앉히지 않는다).

    python pin_resting_xs.py [초]      # 기본 300 초마다, 바뀐 것만 적는다 (0 = 한 번)
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

R = Path("C:/aircombat-ab/hunt/s68")
RUN = R / "s68"
LIVE, LEAGUE, POOL, BASE = RUN / "live.json", RUN / "league.json", RUN / "pool_w.json", R / "pin_base.json"
EVERY = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0


def once() -> str | None:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    lj = json.loads(LEAGUE.read_text(encoding="utf-8"))
    st = json.loads(POOL.read_text(encoding="utf-8")).get("league", {}).get("status") or {}
    rest = sorted(lj.get("exp_rest") or [])
    reg = lj.get("exp_reg") or {}
    add = []
    for nm in rest:
        it = (reg.get(nm) or {}).get("pick_it")
        if it is not None and f"rival_xs_{nm}_it{int(it)}" in st:
            add.append(f"xs_{nm}_it{int(it)}$")
    pins = list(base["rival_pin"]) + [p for p in add if p not in base["rival_pin"]]
    heavy = list(base["rival_heavy"]) + [p for p in add if p not in base["rival_heavy"]]
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    if pins == live.get("rival_pin") and heavy == live.get("rival_heavy"):
        return None
    live["rival_pin"], live["rival_heavy"] = pins, heavy
    live["_memo_pin_resting_xs"] = f"{datetime.now():%m-%d %H:%M} pin_resting_xs.py: 쉬는 착취자 {rest} 의 약점 사본 3 배 고정 {add}"
    t = LIVE.with_suffix(".tmp")
    t.write_text(json.dumps(live, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(t, LIVE)
    return f"{datetime.now():%H:%M} 쉬는 착취자 {rest} -> 약점 사본 3 배 고정 {add}"


if __name__ == "__main__":
    while True:
        try:
            m = once()
            if m:
                print(m, flush=True)
        except Exception as e:                       # noqa: BLE001 -- 쓰는 중인 파일이면 다음 회차
            print(f"{datetime.now():%H:%M} 건너뜀: {e}", flush=True)
        if EVERY <= 0:
            break
        time.sleep(EVERY)

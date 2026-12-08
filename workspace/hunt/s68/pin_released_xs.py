"""학습 모델이 약점을 해결한 순간 그 약점 사본을 학습 풀에 넣는다 (12-02 사용자 "본체가 약점을 해결한 순간 투입해야 하는데 바로 투입돼 있는 게 이상하다").

흐름: 착취자가 약점을 찾으면 쉰다 (얼림) -> 학습 모델은 그 착취자 본체 (착취자 좌석) 와 싸워 약점을 메운다 -> 학습 모델 패배율이
10 % 아래 (live `exp_release_loss`) 로 25 이터 이어지면 휴식이 풀린다 (= 해결) -> **이때** 그 약점을 찾았던 가중치
(`rival_xs_<이름>_it<pick_it>`) 를 과거 착취자로 학습 풀 (pin_base.json 의 rival_pin, 보통 무게) 에 넣고, 착취자는 다시 배운다.
쉬는 동안에는 약점 사본을 학습 풀에 넣지 않는다.

5 분마다 league.json `exp_rest` 를 전 회차와 견줘, 빠진 착취자 (= 해결) 의 사본을 pin_base.json 에 더하고 live.json 고정 목록을
pin_base.json 과 같게 맞춘다.  전 회차 상태는 pin_released_state.json.

    python pin_released_xs.py [초]      # 기본 300 초, 0 = 한 번
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

R = Path("C:/aircombat-ab/hunt/s68")
RUN = R / "s68"
LIVE, LEAGUE, POOL = RUN / "live.json", RUN / "league.json", RUN / "pool_w.json"
BASE, STATE = R / "pin_base.json", R / "pin_released_state.json"
EVERY = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0


def _write(p: Path, d: dict) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(t, p)


def once() -> str | None:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    lj = json.loads(LEAGUE.read_text(encoding="utf-8"))
    st = json.loads(POOL.read_text(encoding="utf-8")).get("league", {}).get("status") or {}
    rest = set(lj.get("exp_rest") or [])
    reg = lj.get("exp_reg") or {}
    prev = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {"rest": sorted(rest), "pick": {}}
    msg = []
    # 쉬는 동안 찾은 사본 번호를 기억 (풀린 뒤 exp_reg 가 다음 약점으로 바뀌어도 그 약점의 사본을 넣게)
    pick = dict(prev.get("pick") or {})
    for nm in rest:
        it = (reg.get(nm) or {}).get("pick_it")
        if it is not None:
            pick[nm] = int(it)
    for nm in sorted(set(prev.get("rest") or []) - rest):          # 휴식이 풀림 = 학습 모델이 그 약점을 해결
        it = pick.get(nm)
        tag = f"rival_xs_{nm}_it{it}" if it is not None else None
        if tag and tag in st:
            pat = f"xs_{nm}_it{it}$"
            if pat not in base["rival_pin"]:
                base["rival_pin"].append(pat)
                msg.append(f"{nm} 해결 -> 과거 착취자 {tag} 학습 풀에 넣음")
        pick.pop(nm, None)
    if msg:
        _write(BASE, base)
    _write(STATE, {"rest": sorted(rest), "pick": pick, "t": f"{datetime.now():%m-%d %H:%M}"})
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    if live.get("rival_pin") != base["rival_pin"] or live.get("rival_heavy") != base["rival_heavy"]:
        live["rival_pin"], live["rival_heavy"] = base["rival_pin"], base["rival_heavy"]
        live.pop("_memo_pin_resting_xs", None)
        live["_memo_pin_released_xs"] = f"{datetime.now():%m-%d %H:%M} pin_released_xs.py: 고정 = pin_base.json (해결된 약점 사본만 더함)"
        _write(LIVE, live)
        msg.append("live.json 고정 = pin_base.json")
    return f"{datetime.now():%H:%M} " + " | ".join(msg) if msg else None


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

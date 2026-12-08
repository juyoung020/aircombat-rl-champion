"""뷰어 실험 요청 하나를 뷰어 일꾼 없이 돌린다 (병렬 · 긴 실험용, 12-01) -- 결과 기록은 `--out` 에, 목록 (`index.jsonl`) 에 한 줄.

    python sim_run.py <요청.json> [--out C:/aircombat-ab/hunt/sim_lab]

요청은 뷰어 `/api/sim_run` 과 같은 꼴 (kind grid · fork, layout board · arena · polar ...).  GPU 메모리가 빠듯하면 `AIRCOMBAT_GRID_CHUNK` 를 줄인다.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
os.chdir(STUDENT)
import sim_worker as W  # noqa: E402


def main():
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("C:/aircombat-ab/hunt/sim_lab")
    req["out_dir"] = str(out)
    r = W.run(req, lambda o: print(o.get("text", o.get("type")), flush=True))
    with open(out / "index.jsonl", "a", encoding="utf-8") as f:
        for m in list(r.get("more") or []) + [r["meta"]]:
            f.write(json.dumps({k: v for k, v in m.items() if k != "cells"}, ensure_ascii=False) + "\n")
    s = r["meta"]["summary"]
    print(f"기록 #{r['meta']['no']} {s['n']} 판 -- 빨강 승 {s['red_win']} · 파랑 승 {s['blue_win']} · 무 {s['draw']}"
          + (f" | 갈라 치기 {s.get('fork')}" if s.get("fork") else ""), flush=True)


if __name__ == "__main__":
    main()

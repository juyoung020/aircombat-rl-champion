"""학습 중 라이벌 자동 빼기 (11-29 사용자: "패배 없이 98 % 면 알아서 빼줘" -> "패배 없이 승리하는 무승부도 빼도 돼": 패 0 판이면 뺀다).

    python auto_retire.py <실행 폴더 (league.json 있는 곳)> [최소 판 수=1000] [승률=0 (패 0 판이면 승·무 상관없이)]

남은 라이벌 중 최근 성적 (form 창 합) 이 판 수 >= 최소 판 수, 승 >= 승률, 패 0 판인 것을
`retire_request.txt` 에 적는다 -- 학습기가 다음 이터에 은퇴시킨다 (은퇴 라이벌은 되돌아오지 않는다).
뺀 기록은 같은 폴더 `auto_retire.log` 에 남긴다.
"""
import json
import sys
import time
from pathlib import Path

run = Path(sys.argv[1])
n_min = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
th = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

try:
    d = json.loads((run / "league.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(0)                                  # 학습기가 쓰는 중 -- 다음 차례에
form = d.get("form", {})
pick = []
for m in d["members"]:
    if m["kind"] != "rival" or m["retired_it"] not in (None, -1):
        continue
    v = form.get(str(m["mid"]))
    if not v:
        continue
    n = sum(b[1] for b in v)
    w = sum(b[2] for b in v)
    loss = sum(b[5] for b in v)
    if n >= n_min and loss == 0 and w / n >= th:
        pick.append((m["tag"], int(n), w / n))
if pick:
    rq = run / "retire_request.txt"
    old = rq.read_text(encoding="utf-8").split() if rq.is_file() else []
    rq.write_text("\n".join(sorted(set(old) | {t for t, _, _ in pick})) + "\n", encoding="utf-8")
    with open(run / "auto_retire.log", "a", encoding="utf-8") as f:
        for t, n, r in pick:
            f.write(f"{time.strftime('%m-%d %H:%M')}  이터 {d.get('it')}  {t}  승 {r * 100:.1f}%  패 0  판 {n}\n")

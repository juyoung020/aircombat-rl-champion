# D52f 사본 (policy.py 에 판마다 고른 경로를 파일로 남기는 두 줄만 더함) 을 교수님 원본 새 환경 match.py 로 돌려, 판마다 고른 경로와 match.py 의 실제 출발을 맞춰 본다
cd /c/aircombat-fresh/src/templates/project_wvr; V=/c/aircombat-fresh/venv/Scripts/python.exe
for o in ace pursuit; do
  rm -f /c/aircombat-fresh/route_log.txt
  PYTHONUTF8=1 $V match.py --red players/probe_d52f --blue $o --n 3 --seed0 777 --out > /c/aircombat-fresh/route_$o.txt 2>&1
  J=$(grep -o "wrote .*json" /c/aircombat-fresh/route_$o.txt | sed 's/wrote //')
  PYTHONUTF8=1 $V - "$J" <<'PY'
import json, sys
names = {0: "나란히", 1: "쫓음", 2: "쫓김", 3: "정면"}
want = {"abeam": 0, "abeam swapped": 0, "chase": 1, "chase swapped": 2, "head-on": 3}
d = json.load(open(sys.argv[1], encoding="utf-8"))
got = [int(l) for l in open("C:/aircombat-fresh/route_log.txt", encoding="utf-8") if l.strip()]
st = [e["starts"] for e in d["engagements"]]
ok = sum(1 for s, g in zip(st, got) if want[s] == g)
print(f"  판 {len(st)} · 기록된 경로 {len(got)} · 맞음 {ok}")
for s, g in zip(st, got): print(f"    {s:14s} -> {names[g]}{'' if want[s] == g else '  <-- 틀림'}")
PY
done

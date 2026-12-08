"""스위스 상위 300 최종 순위 위 N 개를 교수님 대진 형식 (players 폴더) 으로 내보낸다 -- 하이브리드 D52f 와 공식 match.py 로 붙이기 위해."""
import json, glob, re, sys, subprocess, os
from pathlib import Path
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
W = Path("C:/aircombat-ab/hunt/swiss_1202"); OUT = Path("C:/aircombat-ab/hunt/swiss_hyb/players"); OUT.mkdir(parents=True, exist_ok=True)
cat = {}
for f in glob.glob(str(W / "cat_*.jsonl")):
    for l in open(f, encoding="utf-8"):
        c = json.loads(l); cat[c["name"]] = c
names = []
for l in open(W / "top300" / "swiss_final.txt", encoding="utf-8"):
    m = re.match(r"\s+(\d+)\s+(\S+)\s+\d+", l)
    if m: names.append(m.group(2))
names = names[:N]
PY = "C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
sys.path.insert(0, "C:/aircombat-rl-private/student")
from my_submit_hybrid import ckpt_grid
for i, nm in enumerate(names, 1):
    c = cat[nm]; src = c["src"]; dst = OUT / f"r{i:03d}_{nm.split('/')[-1]}"[:80]
    if (dst / "policy_net.zip").exists(): continue
    g = ckpt_grid(src) if src.endswith(".zip") else None
    env = dict(os.environ, PYTHONUTF8="1")
    if g: env["AIRCOMBAT_ACTION_GRID"], env["AIRCOMBAT_ACTION_FACTOR"] = g[0], "1"
    elif c.get("H"): env["AIRCOMBAT_ACTION_GRID"] = "h=" + ",".join(f"{x:g}" for x in c["H"]) + ";v=" + ",".join(f"{x:g}" for x in c["V"])
    r = subprocess.run([PY, "my_submit.py", src, str(dst)], cwd="C:/aircombat-rl-private/student", env=env, capture_output=True, text=True, encoding="utf-8")
    print(i, nm, "ok" if (dst / "policy_net.zip").exists() else "실패 " + (r.stdout + r.stderr)[-200:].replace("\n", " "), flush=True)

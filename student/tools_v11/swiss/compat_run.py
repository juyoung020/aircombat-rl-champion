import json, os, subprocess, sys
W = "C:/aircombat-ab/hunt/swiss_1202"; PY = "C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "servers.py"), encoding="utf-8").read()
ns = {}
exec(src.split("if sys.argv[1] ==")[0].replace('W = pathlib.Path', 'W = pathlib.Path'), ns)   # BASE · DROP · fmt
cat = {json.loads(l)["id"]: json.loads(l) for f in os.listdir(W) if f.startswith("cat_") for l in open(f"{W}/{f}", encoding="utf-8")}
mes = [int(x) for x in sys.argv[1].split(",")]; opps = sys.argv[2]
for me in mes:
    c = cat[me]
    env = {k: v for k, v in os.environ.items() if not k.startswith("AIRCOMBAT_") and k not in ns["DROP"]}
    env.update(ns["BASE"]); env["VAL_MLP"] = os.environ.get("VAL_MLP", "torch")
    if (tuple(c["H"]), tuple(c["V"])) != ((-30.0, 0.0, 30.0), (-20.0, 0.0, 20.0)):
        env["AIRCOMBAT_ACTION_GRID"] = "h=" + ",".join(map(ns["fmt"], c["H"])) + ";v=" + ",".join(map(ns["fmt"], c["V"]))
        env["AIRCOMBAT_ACTION_FACTOR"] = "1" if c.get("factor") else "0"
    r = subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compat.py"), str(me), opps], cwd="C:/aircombat-rl-private/student", env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith(("OK", "ERR", "Traceback")) or "Error" in line[:40]:
            print(f"[개체 v{c['v']} {me}] {line[:330]}", flush=True)

"""스위스 12-02: 격자마다 GPU 검증 서버 (val_kernel serve) 를 띄우고 servers.json 을 쓴다.

    python servers.py up      # 띄우기
    python servers.py down    # 큐마다 STOP
`launch(s)` / `restart(s)` 는 swiss.py 가 부른다 (요청이 CUDA 오류로 깨지면 그 서버만 다시 띄운다 -- CUDA 오류는 프로세스에 남는다).
"""
import json
import os
import pathlib
import subprocess
import sys
import time
from collections import Counter

W = pathlib.Path("C:/aircombat-ab/hunt/swiss_1202")
PY = "C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
BASE = dict(PYTHONUTF8="1", VAL_CACHE_N="1", VAL_MLP="torch",
            AIRCOMBAT_FOE_NOTE_DELTAS="1", AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_FLEE_LOSS="0", AIRCOMBAT_FOE_FLEE_WIN="0",
            AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", AIRCOMBAT_SPAWN_SPEED_P_TAIL="0", AIRCOMBAT_RAND_START_P="0",
            AIRCOMBAT_START_POS_M="0", AIRCOMBAT_MATCH5_P="0.6", AIRCOMBAT_MATCH5_HEADON_P="0.3333", AIRCOMBAT_MATCH5_EXACT_P="1",
            AIRCOMBAT_MATCH5_SCHED="1", AIRCOMBAT_MATCH_RECORD="1",
            AIRCOMBAT_REWARD_FILE="C:/aircombat-ab/hunt/reward_v105/reward.yaml",
            AIRCOMBAT_REWARD_PLUGIN="C:/aircombat-ab/hunt/reward_v105/plugin_v10.py")
DROP = ("AIRCOMBAT_ACTION_GRID", "AIRCOMBAT_ACTION_FACTOR", "AIRCOMBAT_OBS_DROP", "AIRCOMBAT_FLEE_TIME_S", "AIRCOMBAT_FOE_FLEE_TIME_S",
        "AIRCOMBAT_ALT_BAND_FT", "AIRCOMBAT_TIMEOUT_BY_HEALTH", "VAL_MLP")


def fmt(x):
    return f"{x:g}"


def catalog():
    c = [json.loads(l) for f in sorted(W.glob("cat_*.jsonl")) for l in open(f, encoding="utf-8")]
    return [x for x in c if "err" not in x and not x.get("cont") and x.get("H") is not None]


def fam(c):
    return json.dumps([c["H"], c["V"], bool(c.get("factor"))])


def env_for(f, cap):
    H, V, factor = json.loads(f)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AIRCOMBAT_") and k not in DROP}
    env.update(BASE)
    env["VAL_MEM_CAP_MB"] = str(cap)
    if (tuple(H), tuple(V)) != ((-30.0, 0.0, 30.0), (-20.0, 0.0, 20.0)):
        env["AIRCOMBAT_ACTION_GRID"] = "h=" + ",".join(map(fmt, H)) + ";v=" + ",".join(map(fmt, V))
        env["AIRCOMBAT_ACTION_FACTOR"] = "1" if factor else "0"
    return env


def launch(s):
    q = pathlib.Path(s["q"]); q.mkdir(exist_ok=True)
    (q / "STOP").unlink(missing_ok=True)
    for f in q.glob("req_*"):
        f.unlink(missing_ok=True)
    log = open(q / "server.log", "a", encoding="utf-8")
    p = subprocess.Popen([PY, "-u", "-m", "gpu.val_kernel", "serve", str(q)], cwd="C:/aircombat-rl-private/student",
                         env=env_for(s["fam"], s["cap"]), stdout=log, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    s["pid"] = p.pid
    return p.pid


def kill(s):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(s["pid"])], capture_output=True)


def restart(s):
    kill(s); time.sleep(2)
    return launch(s)


if __name__ == "__main__":
    if sys.argv[1] == "down":
        for s in json.load(open(W / "servers.json", encoding="utf-8")):
            pathlib.Path(s["q"], "STOP").write_text("1")
            kill(s)
        sys.exit(0)
    cat = catalog()
    if os.environ.get("SV_IDS"):                 # 일부만 (예: 상위 300 재대회) -- 그 모델들에 있는 격자만 서버
        keep = set(json.load(open(os.environ["SV_IDS"], encoding="utf-8")))
        cat = [c for c in cat if c["id"] in keep]
    cnt = Counter(fam(c) for c in cat)
    plan = []
    for f, n in cnt.most_common():
        # 12-02 본 실행: 서버 하나가 PC 커밋을 3 ~ 5 GB 잡는다 -- 10 개면 커밋 한도 (114 GB) 를 넘어 MemoryError.  모델 25 개 미만 격자는
        # 서버 없이 상대 좌석으로만 (swiss.py 짝짓기가 받아 줄 개체를 찾는다), 가장 큰 격자만 둘
        if n < int(os.environ.get("SV_MIN_MODELS", "25")):
            continue
        k = 2 if n >= 1500 else 1
        cap = 4500 if n >= 1500 else (3500 if n >= 1000 else (2500 if n >= 200 else 1500))
        # 일부만 대회 (SV_IDS): 가장 많은 격자에 일이 몰린다 (12-02 풀리그: 9 칸 격자 한 서버에 4,233 짝, 1.5 GB 상한에서 메모리 부족 25 번)
        if os.environ.get("SV_IDS") and f == cnt.most_common(1)[0][0]:
            k = int(os.environ.get("SV_BIG_K", "2"))
        if os.environ.get("SV_CAP"):
            cap = int(os.environ["SV_CAP"])
        for _j in range(k):
            plan.append(dict(fam=f, n=n, cap=cap, q=str(W / f"q_{len(plan)}").replace("\\", "/")))
    for s in plan:
        launch(s)
        g = env_for(s["fam"], s["cap"]).get("AIRCOMBAT_ACTION_GRID", "legacy")
        print(f"서버 {pathlib.Path(s['q']).name}: 격자 {g[:50]} 모델 {s['n']} 상한 {s['cap']} MiB pid {s['pid']}", flush=True)
    json.dump(plan, open(W / "servers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

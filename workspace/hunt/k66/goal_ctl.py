# 목표 조정기 (11-27 사용자 /goal: "검증 모델 하나씩 마음대로 학습에 넣으면서 검증 모델 승률이 최대화되게").
# 지표 = 대회 팀 6 개 (round3 team*) 상대 승 % -- 시드 3 개 x 64 판, 결정론.  팀 6 개는 학습에 넣지 않는다.
# 한 바퀴: 후보 중 지금 Main 이 가장 약한 상대 하나를 라이벌로 넣고 (학습 중 rivals_sync_request) TRIAL 이터 학습
#   -> CHECK 이터마다 스냅샷을 팀 6 개로 재서 최고가 지금까지 최고보다 높으면 채택 (라이벌 유지),
#      아니면 그 후보를 빼고, 지금 Main 이 최고보다 DROP 이상 낮으면 최고 체크포인트로 되돌려 다시 띄운다.
# 후보가 다 끝나면 같은 주기로 계속 재고 최고를 갱신한다.  상태 goal/state.json, 기록 goal/goal.log, 최고 가중치 goal/best.zip
# 멈추기: goal/STOP
import json, pathlib, re, shutil, subprocess, time

H = pathlib.Path("C:/aircombat-ab/hunt"); R = H / "k66"; RD = R / "k66"; Q = R / "valq"
RIV = R / "rivals"; TT = H / "val_past/to_train"; SN = R / "snaps"; G = R / "goal"; G.mkdir(exist_ok=True)
TEAMS = sorted(pathlib.Path("C:/aircombat-ab/comp/results/round3.zips").glob("team*.zip"))
SEEDS = [153260, 271828, 314159]
CANDS = ["past_x512_it66010", "past_x512_it50100", "past_h1_2147", "past_c512_it23900",
         "past_h1_final", "past_w128_it14710", "past_w256_it2980"]
TRIAL, CHECK, DROP = 1500, 300, 5.0
ST = G / "state.json"


def log(s):
    with open(G / "goal.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n")


def fw(p): return str(p).replace("\\", "/")


def measure(zips, extra=()):
    """zips 각각의 {상대 이름: 승 %} (시드 평균) 와 팀 6 개 평균 (승, 패)."""
    opps = [[t.stem, fw(t)] for t in TEAMS] + [[p.stem, fw(p)] for p in extra]
    acc = {}
    for i, s in enumerate(SEEDS):
        for k in range(0, len(zips), 3):
            out = G / f"m{int(time.time()*1000)}.out"
            req = dict(zips=[fw(z) for z in zips[k:k + 3]], opps=opps, games=64, seed=s, out=fw(out))
            p = Q / f"req_{out.stem}.json"; t = p.with_suffix(".tmp")
            t.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8"); t.replace(p)
            done = pathlib.Path(str(out) + ".done"); t0 = time.time()
            while not done.exists():
                time.sleep(3)
                if time.time() - t0 > 1800: raise RuntimeError("검증 서버 응답 없음")
            cur = None
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.startswith("== "): cur = pathlib.Path(line[3:].split("  (")[0].strip()).name
                m = re.match(r"^\s+(\S+)\s+(?:[\d.]+|nan)%\s+([\d.]+)%\s+([\d.]+)%", line)   # 전부 무 -> nan%
                if m and cur:
                    d = acc.setdefault(cur, {}).setdefault(m[1], [0.0, 0.0, 0]); d[0] += float(m[2]); d[1] += float(m[3]); d[2] += 1
            for f in (out, done, pathlib.Path(str(out) + ".games.json")): f.unlink(missing_ok=True)
    res = {}
    for z in zips:
        a = acc.get(pathlib.Path(z).name, {})
        per = {o: v[0] / v[2] for o, v in a.items()}
        tw = [a[t.stem] for t in TEAMS if t.stem in a]
        W = sum(v[0] / v[2] for v in tw) / max(1, len(tw)); L = sum(v[1] / v[2] for v in tw) / max(1, len(tw))
        res[pathlib.Path(z).name] = dict(W=round(W, 2), L=round(L, 2), per=per)
    return res


def iters(): return json.loads((RD / "last.json").read_text(encoding="utf-8"))["iters"]


def snap_at(it):
    """이터 it 이상 첫 스냅샷 (val_loop 이 100 이터마다 남긴다)."""
    while True:
        c = sorted((int(p.stem.split("_it")[1]), p) for p in SN.glob("k66_it*.zip"))
        for n, p in c:
            if n >= it: return p
        time.sleep(30)


def sync(): (RD / "rivals_sync_request.txt").write_text("goal_ctl\n", encoding="utf-8")


def ps(cmd): return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout


def rollback(z):
    log(f"되돌림 -> {z.name}")
    (R / "STOP").touch()
    pat = "'tra'+'in\\.sh|run_cap'+'ped'"
    for _ in range(3):
        ps(f"$p={pat}; Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match $p }} | "
           "ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }")
        time.sleep(5)
    a = RD / f"_rollback_{iters()}"; a.mkdir(exist_ok=True)
    for f in ("league.json", "pool_w.json"):
        if (RD / f).exists(): shutil.move(str(RD / f), str(a / f))
    if (RD / "league").exists(): shutil.move(str(RD / "league"), str(a / "league"))
    (RD / "league").mkdir()
    shutil.copy(RD / "last.zip", a / "last.zip"); shutil.copy(z, RD / "last.zip")
    (R / "STOP").unlink()
    ps("Start-Process -WindowStyle Hidden 'C:\\Program Files\\Git\\bin\\bash.exe' -ArgumentList "
       "'-l','-c','\"cd /c/aircombat-ab/hunt/k66 && bash train.sh > /dev/null 2>&1\"'")
    time.sleep(240)


def save(s): ST.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def take_best(s, z, m):
    shutil.copy(z, G / "best.zip")
    s.update(best_W=m["W"], best_L=m["L"], best_zip=z.name); save(s)
    log(f"★ 최고 갱신 {z.name}  팀6 승 {m['W']} 패 {m['L']}")


def trial_window(start):
    zs = [snap_at(start + CHECK * k) for k in range(1, TRIAL // CHECK + 1)]
    m = measure(zs)
    for z in zs: log(f"   {z.name}  팀6 승 {m[z.name]['W']} 패 {m[z.name]['L']}")
    bz = max(zs, key=lambda z: (m[z.name]["W"], -m[z.name]["L"]))
    return zs, m, bz


MULF = R / "plugin_mul.json"
MUL_NAMES = ("draw", "blind", "pos", "guard", "aim", "low", "re", "late", "floor", "slice", "lock", "dive", "esc", "rev", "vsh", "tail", "ho", "tailed")


def set_mul(name, v):
    d = json.loads(MULF.read_text(encoding="utf-8")) if MULF.exists() else {}
    if v == 1.0: d.pop(name, None)
    else: d[name] = v
    MULF.write_text(json.dumps(d), encoding="utf-8")


def get_mul(name):
    d = json.loads(MULF.read_text(encoding="utf-8")) if MULF.exists() else {}
    return float(d.get(name, 1.0))


def build_queue(pending):
    """라이벌 후보와 보상 실험을 번갈아.  보상: 먼저 항마다 끄기 (0), 그다음 남은 항 두 배 (2)."""
    rw = [dict(kind="reward", name=n, val=0.0) for n in MUL_NAMES] + [dict(kind="reward", name=n, val=2.0) for n in MUL_NAMES]
    rv = [dict(kind="rival", name=c) for c in pending]
    q = []
    while rw or rv:
        if rv: q.append(rv.pop(0))
        if rw: q.append(rw.pop(0))
    return q


def begin(s, e):
    if e["kind"] == "rival" and e.get("fixed"):     # 사용자 지목 (11-27 정면 돌격형 teamA_aggro 패 20 %)
        log(f"[라이벌] {e['name']} 넣음 (지목)")
        shutil.copy(TT / f"{e['name']}.zip", RIV / f"{e['name']}.zip"); sync()
    elif e["kind"] == "rival":
        now = snap_at(iters())
        pend = [x["name"] for x in s["queue"] if x["kind"] == "rival"] + [e["name"]]
        m = measure([now], [TT / f"{p}.zip" for p in pend])
        per = m[now.name]["per"]
        c = min(pend, key=lambda p: per.get(p, 0.0))
        if c != e["name"]:     # 가장 약한 상대부터 -- 큐의 그 후보와 자리 바꾼다
            for x in s["queue"]:
                if x["kind"] == "rival" and x["name"] == c: x["name"] = e["name"]
            e["name"] = c
        log(f"[라이벌] 후보 상대 승률 {', '.join(f'{p} {per.get(p, 0):.0f}' for p in pend)} -> {c} 넣음")
        shutil.copy(TT / f"{c}.zip", RIV / f"{c}.zip"); sync()
    else:
        e["prev"] = get_mul(e["name"])
        if e["prev"] == e["val"] or (e["val"] == 2.0 and e["prev"] == 0.0):
            return False   # 이미 그 값이거나, 끄기가 채택된 항은 두 배 안 해 본다
        set_mul(e["name"], e["val"])
        log(f"[보상] {e['name']} 배수 {e['prev']:g} -> {e['val']:g}")
    return True


def undo(e):
    if e["kind"] == "rival":
        (RIV / f"{e['name']}.zip").unlink(missing_ok=True); sync()
    else:
        set_mul(e["name"], e["prev"])


def main():
    s = json.loads(ST.read_text(encoding="utf-8")) if ST.exists() else None
    if s is None:
        for c in CANDS: (RIV / f"{c}.zip").unlink(missing_ok=True)
        sync()
        base = SN / "k66_it97200.zip"; now = snap_at(iters())
        m = measure([base, now])
        s = dict(queue=build_queue(CANDS), accepted=[], rejected=[], cur=None)
        bz = max([base, now], key=lambda z: m[z.name]["W"]); take_best(s, bz, m[bz.name])
    if "queue" in s:
        pass
    else:   # 옛 상태 (라이벌만) 옮기기
        cur = s.get("cur")
        q = build_queue([p for p in s["pending"] if p != cur])
        s = dict(queue=q, accepted=s["accepted"], rejected=s["rejected"], best_W=s["best_W"], best_L=s["best_L"],
                 best_zip=s["best_zip"], cur=dict(kind="rival", name=cur) if cur else None, start=s.get("start"))
        save(s)
    while not (G / "STOP").exists():
        e = s.get("cur")
        if e is None and s["queue"]:
            e = s["queue"].pop(0)
            if not begin(s, e):
                save(s); continue
            s.update(cur=e, start=iters()); save(s)
        start = s.get("start") or iters()
        zs, m, bz = trial_window(start)
        tag = f"{e['kind']}:{e['name']}" + (f"={e['val']:g}" if e and e["kind"] == "reward" else "") if e else None
        if m[bz.name]["W"] > s["best_W"]:
            take_best(s, bz, m[bz.name])
            if e: s["accepted"].append(tag); log(f"채택 {tag}")
        elif e:
            undo(e); s["rejected"].append(tag); log(f"기각 {tag} (최고 {s['best_W']} 못 넘음)")
        s.update(cur=None, start=None); save(s)
        last = zs[-1]
        if m[last.name]["W"] < s["best_W"] - DROP:
            rollback(G / "best.zip")
        if not s["queue"]:
            s["start"] = iters(); save(s)


if __name__ == "__main__":
    log("조정기 시작")
    while not (G / "STOP").exists():
        try:
            main(); break
        except Exception as e:
            log(f"오류 {e!r} -- 60 초 뒤 다시")
            time.sleep(60)

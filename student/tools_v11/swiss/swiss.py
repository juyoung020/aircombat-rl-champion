"""스위스 토너먼트 12-02 -- C:/aircombat-ab 모든 정책 모델 (12-02 하위 50 % 뺀 3,394 개), 지금 대회 규칙 그대로, GPU 검증 서버 여럿.

경기 = 교수님 match.py 한 대진 5 판 (비행 순서: 나란히 · 나란히 바꿈 · 추격 · 추격 바꿈 · 정면, 공식 출발값 그대로, 결정론).
  판정: 격추 · 고도 띠 실격 · 120 초 시간초과는 체력 많은 쪽 승 (같으면 무) -- 커널 기록 그대로.
  도주 (fleeing.judge): 한 대진에서 팀마다 첫 도주 판은 봐주고 (끝까지 난다), 둘째부터는 시계를 채운 순간 그 팀 패, 같은 순간 둘 다면 무.
  경기 승 = 판 승이 많은 쪽, 승점 승 2 · 무 1 · 패 0.
GPU 묶음: 짝마다 한쪽을 우리 좌석 (val_kernel 짝 대결의 개체) 으로 -- 개체는 격자 · 구조 (val_gpu._sig) 가 같아야 한 요청 (bmm 한 번),
  상대 좌석은 구조가 섞여도 서버가 관측 판 · 구조마다 묶는다.  짝의 방향은 그 라운드 묶음 수가 가장 적게 고른다.
  서버는 격자마다 (프로세스 격자 = 개체 격자) -- servers.json.

    python swiss.py <출력 폴더>           # 이어 돌리기: 라운드마다 state.pkl
"""
import csv
import json
import math
import os
import pathlib
import pickle
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

W = pathlib.Path("C:/aircombat-ab/hunt/swiss_1202")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # servers.py
OUT = pathlib.Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
_all = [json.loads(l) for f in sorted(W.glob("cat_*.jsonl")) for l in open(f, encoding="utf-8")]
BAD = [c for c in _all if "err" in c]
CAT = {c["id"]: c for c in _all if "err" not in c}
#: 실험용 (12-02 사용자 "실험용은 버려도 돼") -- 시험 · 진단 · 가중치 수술 · 중단 실행 · 초기화 모델
EXCL = __import__("re").compile(os.environ.get(
    "SW_EXCL", r"^(hunt/)?(_smoke|dn_test|zw_test|v13test|cpu_val|chase_diag|obs9|eh|surgery)/|^hunt/v10/_aborted|_init_|/init$|_init$"))
DROPPED = sorted(c["name"] for c in CAT.values() if EXCL.search(c["name"]))
CAT = {i: c for i, c in CAT.items() if not EXCL.search(c["name"])}
ONLY = os.environ.get("SW_ONLY")             # 일부만: id 목록 (json 문자열) 또는 그 json 파일 경로 (예: 상위 300 재대회)
if ONLY and os.path.isfile(ONLY):
    ONLY = open(ONLY, encoding="utf-8").read()
if ONLY:
    keep = set(json.loads(ONLY))
    CAT = {i: c for i, c in CAT.items() if i in keep}
SERVERS = json.load(open(os.environ.get("SW_SERVERS", str(W / "servers.json")), encoding="utf-8"))
FAM_Q = defaultdict(list)
for s in SERVERS:
    FAM_Q[s["fam"]].append(pathlib.Path(s["q"]))
G = 6                       # 출발 3 x 좌석 2 -- 쓰는 판 0 ~ 4 (정면 바꿈 판 5 는 버린다)
ORDER = ["a", "b", "c", "d", "h"]          # 비행 순서 (개체 = red 기준 출발 글자)
OPPV = {"a": "b", "b": "a", "c": "d", "d": "c", "h": "h"}   # 상대 쪽에서 본 출발
SPAWN_KO = {"a": "나란히", "b": "나란히바꿈", "c": "추격(쫓음)", "d": "추격(쫓김)", "h": "정면"}
MAX_BYTES = float(os.environ.get("SW_MAX_MB", "500")) * 2**20    # 요청 하나의 가중치 파일 합 상한 (개체 + 상대) -- 500 MB 면 약 190 짝
ROUNDS = int(os.environ.get("SW_ROUNDS", "0"))


def fam(c):
    if c.get("cont") or c.get("H") is None:
        return None
    return json.dumps([c["H"], c["V"], bool(c.get("factor"))])


ids = sorted(CAT)
name = {i: CAT[i]["name"] for i in ids}
nbytes = {i: (W / "sd" / f"{i}.pt").stat().st_size for i in ids}
# 관측 판 호환 (12-02 compat.py 실측): 개체 판 -> 상대로 받는 판.  판 2 · 3 은 개체 몸통이 없어 상대로만, 판 10 · 연속은 한쪽만
HOST = {13: {2, 3, 6, 7, 8, 9, 11, 13}, 11: {2, 3, 6, 7, 8, 9, 11}, 10: {2, 3, 6, 7, 8, 9}, 9: {2, 3, 6, 7, 8, 9},
        8: {2, 3, 6, 7, 8, 9}, 7: {2, 3, 6, 7, 8, 9}, 6: {2, 3, 6, 7, 8, 9}}
me_ok = {i: fam(CAT[i]) is not None and fam(CAT[i]) in FAM_Q and CAT[i]["v"] in HOST for i in ids}
host = lambda m, o: me_ok[m] and CAT[o]["v"] in HOST[CAT[m]["v"]]   # noqa: E731
can = lambda a, b: host(a, b) or host(b, a)   # noqa: E731
opp_ok = {i: any(CAT[i]["v"] in h for h in HOST.values()) for i in ids}
gkey = {i: (fam(CAT[i]), CAT[i]["sig"]) for i in ids}
pt = lambda i: str(W / "sd" / f"{i}.pt").replace("\\", "/")    # noqa: E731
lk = threading.Lock(); cnt = [0]
TOKEN = f"{int(time.time()) % 100000:05d}"     # 요청 파일 이름 -- 앞 실행이 남긴 요청 · 결과와 안 겹치게
PROG = {}                                         # 라운드 안 진행 (뷰어 토너먼트 탭이 progress.json 으로 읽는다)
from collections import deque  # noqa: E402
RECENT = deque(maxlen=200)                        # 최근 끝난 경기 (red 기준 판 결과) -- progress.json 으로


def write_prog(**kw):
    with lk:
        PROG.update(kw); PROG["t"] = time.time()
        f = OUT / "progress.json"; t = f.with_suffix(".tmp")
        t.write_text(json.dumps(PROG, ensure_ascii=False), encoding="utf-8"); t.replace(f)


import servers as SV   # noqa: E402
SRV = {pathlib.Path(s["q"]): s for s in SERVERS}
srv_lock = defaultdict(threading.Lock)


def req_safe(q, pairs, seed, depth=0):
    """실패하면 (CUDA 오류는 프로세스에 남는다) 그 서버를 다시 띄워 다시, 또 실패하면 반으로 나눠."""
    r = req(q, pairs, seed)
    if all(v is not None for v in r.values()):
        return r
    s = SRV[q]
    print(f"  서버 {q.name} 다시 띄움 (pid {s['pid']} -> {SV.restart(s)})", flush=True)
    time.sleep(20)
    r = req(q, pairs, seed)
    if all(v is not None for v in r.values()) or len(pairs) == 1 or depth >= 6:
        return r
    print(f"  서버 {q.name} 다시 띄우고 반으로 ({len(pairs)} 짝)", flush=True)
    SV.restart(s); time.sleep(20)
    h = len(pairs) // 2
    out = req_safe(q, pairs[:h], seed, depth + 1)
    out.update(req_safe(q, pairs[h:], seed, depth + 1))
    return out


def req(q, pairs, seed):
    """pairs [(개체, 상대)] -> {(개체, 상대): rec 판 6 개 | None}"""
    with lk:
        cnt[0] += 1; k = cnt[0]
    out = OUT / f"r{TOKEN}_{k}.out"
    r = dict(zips=[pt(a) for a, _ in pairs], opps=[[f"o{j}", pt(b)] for j, (_, b) in enumerate(pairs)],
             games=G, seed=seed, out=str(out).replace("\\", "/"), pair=True)
    p = q / f"req_r{TOKEN}_{k}.json"; t = p.with_suffix(".tmp"); t.write_text(json.dumps(r), encoding="utf-8"); t.replace(p)
    done = pathlib.Path(str(out) + ".done")
    t0 = time.time()
    while not done.exists():
        time.sleep(0.3)
        if time.time() - t0 > 1800:
            print(f"  서버 {q.name} 30 분 응답 없음", flush=True)
            p.unlink(missing_ok=True)
            return {pr: None for pr in pairs}
    rec_f = pathlib.Path(str(out) + ".rec.json"); st_f = pathlib.Path(str(out) + ".starts.json")
    res = {}
    if rec_f.exists():
        rec = json.loads(rec_f.read_text(encoding="utf-8"))
        starts = json.loads(st_f.read_text(encoding="utf-8"))["starts"] if st_f.exists() else ""
        if starts[:5] != "abcdh":
            raise RuntimeError(f"출발 순서가 다르다: {starts!r}")
        for j, pr in enumerate(pairs):
            res[pr] = rec.get(f"{j}")
    else:
        msg = out.read_text(encoding="utf-8")[:400] if out.exists() else "?"
        print(f"요청 실패 ({len(pairs)} 짝, {q.name}): {msg}", flush=True)
        for pr in pairs:
            res[pr] = None
    for f in (out, done, rec_f, st_f, pathlib.Path(str(out) + ".games.json")):
        f.unlink(missing_ok=True)
    return res


from judge5 import judge, as_red  # noqa: E402  -- 대진 5 판 채점 (도주 첫 번 봐줌), h2h.py 와 같이 쓴다
#: 풀리그 (12-02 사용자 "상위 100 개와 제출본") -- `SW_RR=1`: 모두가 모두와 한 번 (라운드 1 개), 짝마다 6 판 기록으로 red 대진 · blue 대진
#: 두 경기를 채점 (색 유불리를 뺀다, GPU 는 그대로).  스위스에선 짝마다 개체 = red 한 경기
RR = os.environ.get("SW_RR", "0") == "1"


KEYS = ["kill_w", "kill_l", "mutual", "dec_w", "dec_l", "to_draw", "alt_w", "alt_l", "alt_d", "flee_w", "flee_l", "flee_d",
        "flee_forgiven", "opp_flee_forgiven"]
WHY = {("K", "W"): "kill_w", ("K", "L"): "kill_l", ("K", "D"): "mutual", ("T", "W"): "dec_w", ("T", "L"): "dec_l",
       ("T", "D"): "to_draw", ("Q", "W"): "alt_w", ("Q", "L"): "alt_l", ("Q", "D"): "alt_d", ("F", "W"): "flee_w",
       ("F", "L"): "flee_l", ("F", "D"): "flee_d", ("?", "D"): "to_draw"}
FLIP = {"W": "L", "L": "W", "D": "D"}

N = len(ids); R = 1 if RR else (ROUNDS or (math.ceil(math.log2(N)) + 1))
pts = {a: 0 for a in ids}; gw = {a: 0 for a in ids}; gl = {a: 0 for a in ids}; gd = {a: 0 for a in ids}
met = set(); hist = {a: [] for a in ids}; cum = {a: 0 for a in ids}; mr = {a: [0, 0, 0] for a in ids}
st = {a: Counter() for a in ids}; sp = {a: {k: Counter() for k in ORDER} for a in ids}; miss = {a: 0 for a in ids}
rng = random.Random(0)
VARS = ("pts", "gw", "gl", "gd", "met", "hist", "cum", "mr", "st", "sp", "miss")
CK = OUT / "state.pkl"; rd0 = 0
if CK.exists():
    ck = pickle.load(open(CK, "rb"))
    for k in VARS:
        globals()[k] = ck[k]
    rng.setstate(ck["rng"]); rd0 = ck["rd"] + 1
    print(f"이어 돌림: 라운드 {rd0 + 1} 부터", flush=True)
rawlog = open(OUT / "matches.jsonl", "a", encoding="utf-8")
T0 = time.time()
rd = rd0


def pair_round():
    if RR:
        pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if can(a, b)]
        bad = [(name[a], name[b]) for i, a in enumerate(ids) for b in ids[i + 1:] if not can(a, b)]
        if bad:
            print(f"풀리그: 관측 판 · 격자로 못 붙는 짝 {len(bad)} 개 (예: {bad[:3]})", flush=True)
        return pairs, []
    order = sorted(ids, key=lambda a: (-pts[a], -(gw[a] - gl[a]), rng.random()))
    left = order[:]; pairs = []; byes = []
    while len(left) > 1:
        a = left.pop(0)
        j = next((k for k, b in enumerate(left) if (a, b) not in met and can(a, b)), None)
        if j is None:
            j = next((k for k, b in enumerate(left) if can(a, b)), None)
        if j is None:          # 개체로 못 앉는 것끼리만 남음 -- 부전승
            byes.append(a); continue
        b = left.pop(j); met.add((a, b)); met.add((b, a)); pairs.append((a, b))
    byes += left
    for a in byes:
        pts[a] += 2
    return pairs, byes


def orient(pairs):
    """짝마다 개체 쪽 -- 그 라운드 묶음 수가 적게 (큰 묶음에 몰기)."""
    c = Counter(gkey[x] for a, b in pairs for x in (a, b) if me_ok[x])
    out = []
    for a, b in pairs:
        cand = [x for x, y in ((a, b), (b, a)) if host(x, y)]
        m = max(cand, key=lambda x: (c[gkey[x]], x == a))
        out.append((m, b if m == a else a, m != a))
    return out


def play(pairs, seed):
    fx = orient(pairs)
    grp = defaultdict(list)
    for m, o, flip in fx:
        grp[gkey[m]].append((m, o))
    jobs = []                    # (격자, 짝 묶음)
    for (f, _s), g in grp.items():
        cur, b = [], 0.0
        for pr in g:
            w = nbytes[pr[0]] + nbytes[pr[1]]
            if cur and b + w > MAX_BYTES:
                jobs.append((f, cur)); cur, b = [], 0.0
            cur.append(pr); b += w
        if cur:
            jobs.append((f, cur))
    load = defaultdict(float); byq = defaultdict(list)
    for f, c in sorted(jobs, key=lambda j: -len(j[1])):
        q = min(FAM_Q[f], key=lambda q: load[q]); load[q] += len(c); byq[q].append(c)

    srv = {q.name: [len(byq[q]), 0, sum(len(c) for c in byq[q])] for q in byq}
    write_prog(round=rd + 1, rounds=R, phase="경기", jobs=len(jobs), jobs_done=0, pairs=len(pairs), pairs_done=0,
               round_t0=time.time(), servers=srv, groups=len(grp))

    ori = {(m, o): flip for m, o, flip in fx}
    nmiss = [0]
    sc_lk = threading.Lock()

    def worker(q):
        for c in byq[q]:
            r = req_safe(q, c, seed)
            # 12-02 사용자 "경기가 끝났다는데 아무것도 안 보인다": 요청 하나가 끝나면 바로 채점하고 그 라운드 표를 다시 쓴다
            with sc_lk:
                for (m, o) in c:
                    rows, flip = r.get((m, o)), ori[(m, o)]
                    a, b = (o, m) if flip else (m, o)
                    if not rows:
                        miss[a] += 1; miss[b] += 1; nmiss[0] += 1
                        continue
                    score(a, b, rows, flip)
                rawlog.flush()
                report(f"r{rd + 1:02d}")
            with lk:
                PROG["jobs_done"] += 1; PROG["pairs_done"] += len(c); PROG["servers"][q.name][1] += 1
                PROG["miss"] = nmiss[0]
            write_prog(recent=list(RECENT)[-40:])
    with ThreadPoolExecutor(max(1, len(byq))) as ex:
        list(ex.map(worker, list(byq)))
    return nmiss[0], len(jobs), len(grp)


def score(a, b, rows, flip):
    """rows = 서버 6 판 (개체 좌석 기준).  a, b = 짝 (원래 순서).  스위스: 개체 = red 한 경기, 풀리그: red · blue 두 경기."""
    me, op = (b, a) if flip else (a, b)
    score_rb(me, op, as_red(rows, True))
    if RR:
        score_rb(op, me, as_red(rows, False))


def score_rb(red, blue, rows):
    """rows = red 기준 비행 순서 5 판."""
    js = judge(rows)
    wr = sum(r == "W" for r, *_ in js); lr = sum(r == "L" for r, *_ in js); dr = 5 - wr - lr
    for g, (r, why, fr, fb) in enumerate(js):
        code = ORDER[g]
        sp[red][code][r] += 1; sp[blue][OPPV[code]][FLIP[r]] += 1
        st[red][WHY[(why, r)]] += 1; st[blue][WHY[(why, FLIP[r])]] += 1
        st[red]["flee_forgiven"] += fr; st[red]["opp_flee_forgiven"] += fb
        st[blue]["flee_forgiven"] += fb; st[blue]["opp_flee_forgiven"] += fr
    gw[red] += wr; gl[red] += lr; gd[red] += dr; gw[blue] += lr; gl[blue] += wr; gd[blue] += dr
    sr = 2 if wr > lr else (0 if lr > wr else 1)
    pts[red] += sr; pts[blue] += 2 - sr
    hist[red].append((blue, sr, wr, lr)); hist[blue].append((red, 2 - sr, lr, wr))
    mr[red][0 if sr == 2 else (1 if sr == 1 else 2)] += 1; mr[blue][2 if sr == 2 else (1 if sr == 1 else 0)] += 1
    rawlog.write(json.dumps([rd, name[red], name[blue], rows[:5], js], ensure_ascii=False) + "\n")
    RECENT.append(dict(red=name[red], blue=name[blue], w=wr, d=dr, l=lr, g=[[r, why] for r, why, *_ in js], t=time.time()))


def report(tag):
    buch = {a: sum(pts[o] for o, *_ in hist[a]) for a in ids}
    bc1 = {a: buch[a] - (min(pts[o] for o, *_ in hist[a]) if hist[a] else 0) for a in ids}
    sb = {a: sum(pts[o] * sc / 2 for o, sc, *_ in hist[a]) for a in ids}
    mwp = {a: max(1 / 3, sum(sc / 2 for _o, sc, *_ in hist[a]) / len(hist[a])) if hist[a] else 0 for a in ids}
    gwp = {a: max(1 / 3, gw[a] / max(1, gw[a] + gl[a] + gd[a])) for a in ids}
    omw = {a: sum(mwp[o] for o, *_ in hist[a]) / len(hist[a]) if hist[a] else 0 for a in ids}
    final = sorted(ids, key=lambda a: (-pts[a], -bc1[a], -buch[a], -sb[a], -mr[a][0], -cum[a], -omw[a], -gwp[a]))
    hdr = ["순위", "모델", "승점", "BH-C1", "경기승", "경기무", "경기패", "판승", "판무", "판패"]
    for k in ORDER:
        hdr += [f"{SPAWN_KO[k]}_승", f"{SPAWN_KO[k]}_패", f"{SPAWN_KO[k]}_무"]
    hdr += ["격추승", "격추패", "동시격추", "판정승", "판정패", "시간무", "고도실격승", "고도실격패", "고도실격무",
            "도주실격승", "도주실격패", "도주실격무", "도주봐줌", "상대도주봐줌", "결과없음", "관측판", "원본"]
    tmp = OUT / f"all_{tag}.csv.tmp"                 # 뷰어가 읽는 중 반쯤 쓴 파일을 보지 않게 -- 다 쓰고 바꿔 끼운다
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for k_, a in enumerate(final):
            row = [k_ + 1, name[a], pts[a], bc1[a], *mr[a], gw[a], gd[a], gl[a]]
            for k in ORDER:
                row += [sp[a][k]["W"], sp[a][k]["L"], sp[a][k]["D"]]
            row += [st[a][x] for x in KEYS] + [miss[a], CAT[a]["v"], CAT[a]["src"]]
            w.writerow(row)
    os.replace(tmp, OUT / f"all_{tag}.csv")
    L = [f"스위스 {N} 개 {R} 라운드 ({time.time() - T0:.0f} 초) -- 경기 = 대회 한 대진 5 판, 승점 승 2 · 무 1 · 패 0", ""]
    L.append(f"{'순위':>4}  {'모델':<44} {'승점':>4} {'경기 승-무-패':>12} {'판 승-무-패':>12}  " +
             " ".join(f"{SPAWN_KO[k]:>8}" for k in ORDER) + "   격추승/패 판정승/패 고도실격승/패 도주실격승/패 봐줌")
    for k_, a in enumerate(final[:100]):
        s = st[a]
        L.append(f"{k_ + 1:>4}  {name[a]:<44} {pts[a]:>4} {mr[a][0]:>4}-{mr[a][1]}-{mr[a][2]:<4} {gw[a]:>4}-{gd[a]}-{gl[a]:<4}  " +
                 " ".join(f"{sp[a][k]['W']:>2}/{sp[a][k]['L']:<2}/{sp[a][k]['D']:<2}" for k in ORDER) +
                 f"   {s['kill_w']:>3}/{s['kill_l']:<3} {s['dec_w']:>3}/{s['dec_l']:<3} {s['alt_w']:>3}/{s['alt_l']:<3} "
                 f"{s['flee_w']:>3}/{s['flee_l']:<3} {s['flee_forgiven']}")
    (OUT / f"swiss_{tag}.txt").write_text("\n".join(L), encoding="utf-8")
    return final


print(f"모델 {N} 개 (실험용 뺌 {len(DROPPED)}, 못 읽음 {len(BAD)}: {[c['name'] for c in BAD]}, 개체로 못 앉음 {sum(not v for v in me_ok.values())}, 상대로 못 앉음 "
      f"{sum(not v for v in opp_ok.values())}), {R} 라운드, 서버 "
      f"{len(SERVERS)} 개 (격자 {len(FAM_Q)}), 묶음 종류 {len({gkey[i] for i in ids if me_ok[i]})}", flush=True)
for rd in range(rd0, R):
    t0 = time.time()
    pairs, byes = pair_round()
    nmiss, njobs, ngrp = play(pairs, 1)
    rawlog.flush()
    write_prog(phase="채점")
    for a in ids:
        cum[a] += pts[a]
    print(f"라운드 {rd + 1}/{R} {time.time() - t0:.0f} 초 (경기 {len(pairs)}, 부전승 {len(byes)}, 묶음 {ngrp} 종 · 요청 {njobs}, "
          f"결과 없음 {nmiss})", flush=True)
    report(f"r{rd + 1:02d}")
    ck = {k: globals()[k] for k in VARS}; ck["rng"] = rng.getstate(); ck["rd"] = rd
    pickle.dump(ck, open(str(CK) + ".tmp", "wb")); pathlib.Path(str(CK) + ".tmp").replace(CK)
final = report("final")
write_prog(phase="끝")
print("\n".join((OUT / "swiss_final.txt").read_text(encoding="utf-8").splitlines()[:40]), flush=True)

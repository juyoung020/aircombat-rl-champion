"""검증에서 지는 모델을 하나씩 학습 상대로 넣고 빼지 않는다.
11-28 사용자: "검증모델에서 승률 낮은거 하나씩, 빼지 말고" -> "착취자랑 나 자신 빼고 지는 게 0 이어야 해 모두".
목표 = 착취자 아닌 검증 상대 전부 패 0 (검증 = 결정론 64 판, 대회와 같은 방식).
순서 = 최근 검증 10 회 평균 패가 큰 순, 패 > 0 인 착취자 아닌 고정_* (x512/rivals, exp_* 는 착취자라 뺀다).
       팀6 · 봇은 넣지 않는다 (팀6 = 반 친구 대리 잣대, 봇은 학습 중에 못 넣는다).
넣기 = rivals/cv_<이름>_k1..k3.zip + rivals_sync_request.txt (학습을 멈추지 않는다).  넣은 것은 빼지 않는다.
다음 넣기 = 넣은 뒤 검증에서 그 상대 패 0 이 3 번 연속, 또는 3 시간.
한 시간마다 착취자 아닌 상대 중 아직 지는 것을 기록.  기록 <실행>/curriculum.txt, 상태 curriculum.json, 멈추기 <실행>/STOP_CV
사용: python curriculum_add.py <실행 이름>
"""
import json, re, sys, time, shutil, collections, pathlib, datetime

RN = sys.argv[1]
H = pathlib.Path("C:/aircombat-ab/hunt"); R = H / RN; RD = R / RN; RIV = R / "rivals"; SRC = H / "x512/rivals"
COPIES, NOLOSS, TMAX = 3, 3, 10800
LOG = R / "curriculum.txt"; STF = R / "curriculum.json"
LINE = re.compile(r"^\s+(\S+)\s+(?:[\d.]+|nan)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", re.M)


def log(s):
    s = f"{datetime.datetime.now():%m-%d %H:%M} {s}"; print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(s + "\n")


def evals():
    """[(이터, {이름: (승, 패, 무)})], 오래된 것부터."""
    out = []
    for blk in (R / "eval.txt").read_text(encoding="utf-8").split("### ")[1:]:
        m = re.search(r"이터 (\d+)", blk)
        if m: out.append((int(m[1]), {x[1]: (float(x[2]), float(x[3]), float(x[4])) for x in LINE.finditer(blk)}))
    return out


def is_exp(k): return k.startswith("고정_exp_")


def order(skip):
    A = collections.defaultdict(list)
    for _, d in evals()[-10:]:
        for k, v in d.items():
            if k.startswith("고정_") and not is_exp(k): A[k[3:]].append(v[1])
    L = {k: sum(v) / len(v) for k, v in A.items() if (SRC / f"{k}.zip").is_file() and k not in skip}
    return [[k, round(l, 1)] for k, l in sorted(L.items(), key=lambda x: -x[1]) if l > 0]


def report():
    it, d = evals()[-1]
    mine = [k for k in d if not is_exp(k)]
    bad = sorted(((k, d[k][1]) for k in mine if d[k][1] > 0), key=lambda x: -x[1])
    log(f"이터 {it} 검증: 착취자 아닌 상대 {len(mine)} 중 지는 것 {len(bad)} -- " + ", ".join(f"{k} {l:.1f}%" for k, l in bad))


st = json.load(open(STF, encoding="utf-8")) if STF.exists() else dict(done=[], cur=None)
if "it0" not in st or st.get("ver") != 2:      # 새 기준으로 순서를 다시 짠다 (앞서 넣은 것은 그대로 남는다)
    st = dict(ver=2, done=st.get("done", []) + ([st["cur"]] if st.get("cur") else []), cur=None, t0=0, it0=0, rep=0)
    st["queue"] = order(set(st["done"]))
    log("새 기준 (착취자 아닌 상대 패 0).  순서 (최근 검증 10 회 평균 패): " + ", ".join(f"{k} {l}%" for k, l in st["queue"]))
    report()
while not (R / "STOP_CV").exists():
    if st["cur"] is None and st["queue"]:
        k, l = st["queue"].pop(0)
        for i in range(1, COPIES + 1): shutil.copy(SRC / f"{k}.zip", RIV / f"cv_{k}_k{i}.zip")
        (RD / "rivals_sync_request.txt").touch()
        st.update(cur=k, t0=time.time(), it0=evals()[-1][0])
        log(f"넣음 {k} (검증 패 {l}%, 사본 {COPIES}) -- 남은 {len(st['queue'])}")
    elif st["cur"] is not None:
        ev = [d.get("고정_" + st["cur"]) for it, d in evals() if it > st["it0"]]
        last = [v[1] for v in ev[-NOLOSS:] if v]
        el = time.time() - st["t0"]
        if (len(last) >= NOLOSS and all(x == 0 for x in last)) or el > TMAX:
            log(f"다음으로: {st['cur']} 최근 검증 패 {last} ({el/60:.0f} 분) -- 계속 남겨 둔다")
            st["done"].append(st["cur"]); st["cur"] = None
            continue
    if time.time() - st["rep"] > 3600: report(); st["rep"] = time.time()
    json.dump(st, open(STF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    time.sleep(60)
json.dump(st, open(STF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

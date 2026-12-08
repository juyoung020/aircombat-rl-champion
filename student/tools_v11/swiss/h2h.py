"""모델 하나 (기준) 와 여럿을 대회 한 대진 5 판으로 붙인다 -- GPU 검증 서버, 스위스와 같은 규칙 · 채점 (judge5).

    python h2h.py <기준 이름|id> <상대 이름|id> [...]          # 이름 = 스위스 목록 이름 (예: hunt/keep/s68_it24600_submitted)
    python h2h.py --top 15 hunt/keep/s68_it24600_submitted      # 스위스 최종 상위 15 와

짝마다 6 판 (출발 3 x 좌석 2) 한 번 돌려 **기준이 red 인 대진 · blue 인 대진** 둘 다 채점한다 (정면 · 도주 봐주기 순서가 색에 따라 다르다).
필요한 격자 서버만 잠깐 띄우고 끝나면 끈다.  결과: 표 출력 + `C:/aircombat-ab/hunt/swiss_1202/h2h_<기준>.json`.
"""
import csv
import json
import os
import pathlib
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge5 as J   # noqa: E402
import servers as SV   # noqa: E402

W = pathlib.Path("C:/aircombat-ab/hunt/swiss_1202")
CAT = {}
for f in W.glob("cat_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        c = json.loads(l)
        if "err" not in c:
            CAT[c["id"]] = c
BYNAME = {c["name"]: i for i, c in CAT.items()}
HOST = {13: {2, 3, 6, 7, 8, 9, 11, 13}, 11: {2, 3, 6, 7, 8, 9, 11}, 10: {2, 3, 6, 7, 8, 9}, 9: {2, 3, 6, 7, 8, 9},
        8: {2, 3, 6, 7, 8, 9}, 7: {2, 3, 6, 7, 8, 9}, 6: {2, 3, 6, 7, 8, 9}}
SPK = ["나란히", "나란히바꿈", "추격(쫓음)", "추격(쫓김)", "정면"]


def fam(c):
    return None if c.get("cont") or c.get("H") is None else json.dumps([c["H"], c["V"], bool(c.get("factor"))])


def pick(x):
    return int(x) if str(x).isdigit() else BYNAME[x]


def host_ok(m, o):
    return fam(CAT[m]) is not None and CAT[m]["v"] in HOST and CAT[o]["v"] in HOST[CAT[m]["v"]]


def main():
    a = sys.argv[1:]
    if a[:1] == ["--top"]:
        n = int(a[1]); base = pick(a[2])
        rows = list(csv.DictReader(open(W / "run" / "all_final.csv", encoding="utf-8-sig")))
        opps = [BYNAME[r["모델"]] for r in rows if BYNAME.get(r["모델"]) not in (None, base)][:n]
    else:
        base = pick(a[0]); opps = [pick(x) for x in a[1:]]
    out = W / f"h2h_{CAT[base]['name'].split('/')[-1]}"
    out.mkdir(exist_ok=True)
    # 짝마다 개체 (서버 격자) -- 기준이 받을 수 있으면 기준, 아니면 상대
    jobs = defaultdict(list)
    for o in opps:
        if host_ok(base, o):
            jobs[(fam(CAT[base]), CAT[base]["sig"])].append((base, o))
        elif host_ok(o, base):
            jobs[(fam(CAT[o]), CAT[o]["sig"])].append((o, base))
        else:
            print(f"못 붙임 (관측 판 · 격자): {CAT[o]['name']}", flush=True)
    srv = {}
    for f, _s in sorted(jobs):
        if f not in srv:
            s = dict(fam=f, cap=2500, q=str(W / f"q_h2h_{len(srv)}").replace("\\", "/"))
            SV.launch(s); srv[f] = s
    time.sleep(25)
    pt = lambda i: str(W / "sd" / f"{i}.pt").replace("\\", "/")   # noqa: E731
    got = {}
    try:
        for k, (key, pairs) in enumerate(jobs.items()):
            q = pathlib.Path(srv[key[0]]["q"])
            o = out / f"r{int(time.time())}_{k}.out"
            r = dict(zips=[pt(m) for m, _ in pairs], opps=[[f"o{j}", pt(x)] for j, (_, x) in enumerate(pairs)],
                     games=6, seed=1, out=str(o).replace("\\", "/"), pair=True)
            p = q / f"req_{o.stem}.json"; t = p.with_suffix(".tmp"); t.write_text(json.dumps(r), encoding="utf-8"); t.replace(p)
            while not pathlib.Path(str(o) + ".done").exists():
                time.sleep(0.5)
            rf = pathlib.Path(str(o) + ".rec.json")
            if not rf.exists():
                print("요청 실패:", o.read_text(encoding="utf-8")[:300], flush=True)
                continue
            st = json.loads(pathlib.Path(str(o) + ".starts.json").read_text(encoding="utf-8"))["starts"]
            assert st[:6] == "abcdhh", st
            rec = json.loads(rf.read_text(encoding="utf-8"))
            for j, (m, x) in enumerate(pairs):
                got[(m, x)] = rec[f"{j}"]
    finally:
        for s in srv.values():
            SV.kill(s)
    res = []
    tot = [0, 0, 0]; tw = [0, 0, 0]
    print(f"\n기준 = {CAT[base]['name']}  (판 결과는 기준 쪽, 출발도 기준 쪽에서 본 것)\n")
    print(f"{'상대':<44} {'기준 red':>14} {'기준 blue':>14}   판별 (red 대진 | blue 대진)")
    for o in opps:
        if (base, o) in got:
            rows6, mine = got[(base, o)], True
        elif (o, base) in got:
            rows6, mine = got[(o, base)], False
        else:
            continue
        line = []
        rec_o = dict(opp=CAT[o]["name"])
        for base_red in (True, False):
            # 개체가 red 인가 = (기준이 개체) == (기준이 red)
            rows = J.as_red(rows6, me_red=(mine == base_red))
            js = J.judge(rows)
            w, d, l, sc = J.match_result(js)
            if not base_red:                 # red 기준 결과를 기준 쪽으로
                w, l = l, w; sc = 2 - sc
                js = [(J.FLIP[r], why, fb, fr) for r, why, fr, fb in js]
            tot[0 if sc == 2 else (1 if sc == 1 else 2)] += 1
            tw[0] += w; tw[1] += d; tw[2] += l
            # 기준 쪽에서 본 출발 이름: red 면 그대로, blue 면 나란히 <-> 나란히바꿈 · 추격 <-> 추격(쫓김)
            names = SPK if base_red else ["나란히바꿈", "나란히", "추격(쫓김)", "추격(쫓음)", "정면"]
            cells = [f"{names[g]}:{'승' if r == 'W' else '패' if r == 'L' else '무'}{why}" for g, (r, why, *_x) in enumerate(js)]
            line.append((f"{'승' if sc == 2 else '무' if sc == 1 else '패'} {w}-{d}-{l}", " ".join(cells)))
            rec_o["red" if base_red else "blue"] = dict(w=w, d=d, l=l, score=sc, games=js)
        res.append(rec_o)
        print(f"{CAT[o]['name']:<44} {line[0][0]:>14} {line[1][0]:>14}   {line[0][1]} | {line[1][1]}")
    print(f"\n기준 경기 {tot[0]} 승 {tot[1]} 무 {tot[2]} 패 (대진 {sum(tot)}), 판 {tw[0]}-{tw[1]}-{tw[2]}")
    print("끝 까닭: K 격추 · T 시간 체력 판정 · Q 고도 실격 · F 도주 실격")
    (W / f"h2h_{CAT[base]['name'].split('/')[-1]}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

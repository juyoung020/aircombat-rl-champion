import json, glob, math, collections, sys
sys.path.insert(0, r"C:\aircombat-ab\vert")
from shadow import ata
fs = sorted(set(glob.glob(r"C:\aircombat-ab\**\replays\*.json", recursive=True)))
rows = []
for f in fs:
    try: d = json.load(open(f))
    except Exception: continue
    C = {c:i for i,c in enumerate(d["cols"])}; F = d["frames"]
    for s, o in (("own","opp"),("opp","own")):
        G = lambda x,k: x[C[f"{s}_{k}"]]; E = lambda x,k: x[C[f"{o}_{k}"]]
        st = next((i for i,x in enumerate(F) if G(x,"h") < 6096-100*0.3048), None)
        if st is None: continue
        hs = [G(x,"h") for x in F]; lo = (6096-min(hs))/0.3048
        if lo < 300 or lo > 1000: continue        # 실격 안 한 300~1000 ft 하강만
        x = F[max(0, st-20)]
        af, r = ata(E(x,"x"),E(x,"y"),E(x,"h"),E(x,"psi"),E(x,"theta"),G(x,"x"),G(x,"y"),G(x,"h"))
        am, _ = ata(G(x,"x"),G(x,"y"),G(x,"h"),G(x,"psi"),G(x,"theta"),E(x,"x"),E(x,"y"),E(x,"h"))
        k = hs.index(min(hs)); y = F[min(len(F)-1, k+int(10/(F[1][0]-F[0][0])))]
        af2, r2 = ata(E(y,"x"),E(y,"y"),E(y,"h"),E(y,"psi"),E(y,"theta"),G(y,"x"),G(y,"y"),G(y,"h"))
        am2, _ = ata(G(y,"x"),G(y,"y"),G(y,"h"),G(y,"psi"),G(y,"theta"),E(y,"x"),E(y,"y"),E(y,"h"))
        rows.append((round(x[0]), round(lo), round(af), round(am), round(r), round(af2), round(am2), round(r2), f.split("\\")[-1]))
print(len(rows), "controlled drops 300-1000ft")
b = lambda a: "<45" if a<45 else ("45-90" if a<90 else ">90")
print("시작 전 상대가 나를 겨눔:", collections.Counter(b(r[2]) for r in rows))
print("시작 전 내가 상대를 겨눔:", collections.Counter(b(r[3]) for r in rows))
print("최저점 10s 뒤 내가 상대를 겨눔:", collections.Counter(b(r[6]) for r in rows))
rev = [r for r in rows if r[2] < 60 and r[6] < 45 and r[5] > 60]
print("겨눔당함->역전:", len(rev)); [print(r) for r in rev[:15]]

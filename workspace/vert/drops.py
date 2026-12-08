import json, glob
fs = glob.glob(r"C:\aircombat-ab\**\replays\*.json", recursive=True)
n = 0; big = []
for f in fs:
    try: d = json.load(open(f))
    except Exception: continue
    C = {c:i for i,c in enumerate(d["cols"])}; F = d["frames"]
    for s in ("own","opp"):
        hs = [x[C[s+"_h"]] for x in F]
        if not hs: continue
        lo = (6096 - min(hs))/0.3048
        if lo >= 200:
            k = hs.index(min(hs)); big.append((round(lo), round(F[k][0],1), s, d["meta"].get("opponent"), d["meta"].get("outcome"), f.split("\\")[-3]+"/"+f.split("\\")[-1]))
    n += 1
print(n, "eps;", len(big), "sides dropped >=200ft")
big.sort(key=lambda b: b[1])
for b in big[:25]: print(b)
import collections; print(collections.Counter(min(b[0]//250*250, 1500) for b in big))

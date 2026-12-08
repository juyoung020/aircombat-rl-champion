import json, collections, time
t0 = time.mktime(time.strptime("2026-12-01 10:30", "%Y-%m-%d %H:%M"))
c = collections.Counter(); T = []
for l in open("C:/aircombat-ab/hunt/s68/s68/episodes_0.jsonl", encoding="utf-8"):
    e = json.loads(l)
    if e["opponent"] != "ace" or e["ts"] < t0: continue
    k = e["outcome"] + (" (ace 체력 남음)" if e["outcome"] == "kill" and e["opp_health"] > 0 else ""); c[k] += 1; T.append(e["t"])
print(sum(c.values()), dict(c), round(sum(T) / max(1, len(T)), 1))

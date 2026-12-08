"""eval.txt 를 지켜보다가 검증 한 판이 끝날 때마다 한 줄 요약을 찍는다 (Monitor 용).

    python C:/aircombat-ab/hunt/eval_watch.py <eval.txt> [--from-iter N]
"""
import re
import sys
import time

path = sys.argv[1]
start = int(sys.argv[sys.argv.index("--from-iter") + 1]) if "--from-iter" in sys.argv else 0
seen = set()


def blocks(text):
    for b in text.split("### ")[1:]:
        if "최악" not in b:
            continue
        m = re.match(r"(\S+)", b)
        it = re.search(r"이터 (\d+)", b)
        n = re.search(r"상대마다 (\d+) 판", b)
        rows = {k: (int(w), int(l)) for k, w, l in re.findall(r"^\s+(\S+)\s+.*\((\d+) : (\d+)\)", b, re.M)}
        yield m.group(1), int(it.group(1)) if it else 0, int(n.group(1)) if n else 10, rows


def agg(rows, n, pref):
    ks = [k for k in rows if k.startswith(pref)]
    w = sum(rows[k][0] for k in ks)
    l = sum(rows[k][1] for k in ks)
    t = n * len(ks) or 1
    return f"승{100 * w / t:3.0f} 패{100 * l / t:3.0f} 무{100 * (t - w - l) / t:3.0f}"


while True:
    try:
        text = open(path, encoding="utf-8").read()
    except OSError:
        text = ""
    for name, it, n, rows in blocks(text):
        if name in seen:
            continue
        seen.add(name)
        if it < start:
            continue
        v = " ".join(f"{k.replace('team', '')[:8]}:{w}/{l}" for k, (w, l) in rows.items() if k.startswith("team"))
        print(f"{name} | 검증6 {agg(rows, n, 'team')} | 과거 {agg(rows, n, 'past_')} | ace {rows.get('ace', (0, 0))[0]}/{n} | {v}",
              flush=True)
    time.sleep(15)

"""eval.txt 를 지켜보다 검증 N 번(기본 10)마다 평균 한 줄 (Monitor 용, 알림을 덜 잦게)."""
import re, sys, time
path = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
seen, buf = set(), []
def parse(b):
    it = re.search(r"이터 (\d+)", b); n = re.search(r"상대마다 (\d+) 판", b)
    rows = {k: (int(w), int(l)) for k, w, l in re.findall(r"^\s+(\S+)\s+.*\((\d+) : (\d+)\)", b, re.M)}
    return (int(it.group(1)) if it else 0), (int(n.group(1)) if n else 10), rows
while True:
    try: text = open(path, encoding="utf-8").read()
    except OSError: text = ""
    for b in text.split("### ")[1:]:
        name = b.split()[0]
        if "최악" not in b or name in seen: continue
        seen.add(name); it, n, rows = parse(b)
        if it < start: continue
        buf.append((it, n, rows))
        if len(buf) >= N:
            def agg(pref):
                w = l = t = 0
                for _, n_, r in buf:
                    for k, (a, c) in r.items():
                        if k.startswith(pref): w += a; l += c; t += n_
                return f"승{100*w/max(t,1):3.0f} 패{100*l/max(t,1):3.0f} 무{100*(t-w-l)/max(t,1):3.0f}"
            ace = sum(r.get("ace", (0, 0))[0] for _, _, r in buf); acen = sum(n_ for _, n_, _ in buf)
            per = {}
            for _, n_, r in buf:
                for k, (a, c) in r.items():
                    if k.startswith("team"):
                        x = per.setdefault(k.replace("team", ""), [0, 0]); x[0] += a; x[1] += c
            print(f"이터 {buf[0][0]}~{buf[-1][0]} 평균 ({len(buf)}번) | 검증6 {agg('team')} | 과거 {agg(('past_', 'exp_'))} | ace {ace}/{acen} | "
                  + " ".join(f"{k[:9]}:{w}/{l}" for k, (w, l) in per.items()), flush=True)
            buf = []
    time.sleep(20)

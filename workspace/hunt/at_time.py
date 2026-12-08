"""실행 폴더의 학습 경과 시간 [시간] -> 그 시점 이터 (progress.json 의 time/iter_s 누적).  같은 학습 시간 비교용.

    python at_time.py <실행폴더 v2obs> <시간> [<시간> ...]
"""
import json, sys
run = sys.argv[1]
want = [float(x) * 3600 for x in sys.argv[2:]]
t, out, it = 0.0, {}, 0
for line in open(run + "/progress.json", encoding="utf-8"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    s = r.get("time/iter_s"); i = r.get("time/iterations")
    if s is None or i is None:
        continue
    t += float(s); it = int(i)
    for w in want:
        if w not in out and t >= w:
            out[w] = it
print(f"총 {t / 3600:.2f} 시간, 이터 {it}")
for w in want:
    print(f"  {w / 3600:.2f} 시간 -> 이터 {out.get(w, '아직')}")

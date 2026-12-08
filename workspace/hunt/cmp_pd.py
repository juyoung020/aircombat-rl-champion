"""p512 (PPO) 대 d512 (DQN) 학습 속도 비교 -- 검증 결과를 학습 경과 시간 · 환경 스텝에 맞춰 나란히.

    python cmp_pd.py
"""
import json, re, datetime as dt
H = "C:/aircombat-ab/hunt"
YEAR = 2026


def start_time(run):
    first = open(f"{H}/{run}/restarts.txt", encoding="utf-8").readline()
    m = re.search(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)", first)
    return dt.datetime(YEAR, int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]))


def steps_at(run):
    out = {}
    for l in open(f"{H}/{run}/v2obs/progress.json", encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if "time/iterations" in r and "time/total_timesteps" in r:
            out[int(r["time/iterations"])] = float(r["time/total_timesteps"])
    return out


def rows(run):
    t0, st = start_time(run), steps_at(run)
    t = open(f"{H}/{run}/eval.txt", encoding="utf-8").read()
    res = []
    for b in t.split("### ")[1:]:
        if "최악" not in b:
            continue
        m = re.search(r"\((\d\d)-(\d\d) (\d\d):(\d\d), 이터 (\d+)\)", b)
        when = dt.datetime(YEAR, int(m[1]), int(m[2]), int(m[3]), int(m[4]))
        it = int(m[5]); n = int(re.search(r"상대마다 (\d+) 판", b).group(1))
        d = {k: (int(w), int(l)) for k, w, l in re.findall(r"^\s+(\S+)\s+.*\((\d+) : (\d+)\)", b, re.M)}
        agg = lambda f: (sum(v[0] for k, v in d.items() if f(k)), sum(v[1] for k, v in d.items() if f(k)),  # noqa: E731
                         n * sum(1 for k in d if f(k)))
        v = agg(lambda k: k.startswith("team")); p = agg(lambda k: k.startswith(("past_", "exp_")))
        near = min(st, key=lambda k: abs(k - it)) if st else None
        res.append(((when - t0).total_seconds() / 60, st.get(near, 0) / 1e8, v, p, d.get("ace", (0, 0))[0], n))
    return res


for run, name in (("p512", "PPO"), ("d512", "DQN")):
    print(f"== {name} ({run})")
    rs = rows(run)
    # 5 개씩 묶어 평균
    for i in range(0, len(rs), 5):
        g = rs[i:i + 5]
        vw = sum(x[2][0] for x in g); vl = sum(x[2][1] for x in g); vn = sum(x[2][2] for x in g)
        pw = sum(x[3][0] for x in g); pl = sum(x[3][1] for x in g); pn = sum(x[3][2] for x in g)
        ace = sum(x[4] for x in g); an = sum(x[5] for x in g)
        print(f"  {g[0][0]:5.0f}~{g[-1][0]:4.0f} 분  {g[-1][1]:6.1f} 억 스텝 | 검증6 승 {100*vw/max(1,vn):3.0f} 패 {100*vl/max(1,vn):3.0f} | "
              f"과거 승 {100*pw/max(1,pn):3.0f} 패 {100*pl/max(1,pn):3.0f} | ace {ace}/{an}")

"""검증에서 많이 지는 상대에게 학습 판을 더 준다 (11-28 사용자: "검증 모델에서 아직 패가 많은 모델이 있어, 그 부분 고쳐야 해").
11-28 22:50 사용자 "검증 모델에서 승률 낮은 거 투입해" -- 기준을 패에서 **못 이긴 비율 (100 - 승)** 으로 (무승부도 못 이긴 것).
11-28 22:55 사용자 "기회주의한테 지잖아" -- 진 판은 두 배: 부족분 = (100 - 승) + 패.
라이벌 좌석은 사본 파일 수만큼 나뉜다 -- 상대마다 사본 수 = 1 + 최근 검증 3 회 평균 부족분 / 8 %p (최대 12).  다 이기면 1 (빼지 않는다).
11-28 23:00 사용자 "패배가 10 이상인 검증 평가 모델을 다 넣어" -- 최근 검증 3 회 평균 패 >= 10 % 인 상대는 사본 최대 (12), 좌석이 넘치면 나머지부터 깎는다.
11-28 23:15 사용자 "고르게보다는 약한 상대 위주로" (앞서 "상대 다 만나게") -- 다시 켜되 최소 사본 2 (모두 만난다), 많이 지는 상대에 몰아준다.
11-28 23:20 사용자 "고르게 다 만나는데 약한 상대를 더 만나는" -- 최대 사본 6 (기본 2 의 3 배), 부족분 16 마다 1 개.
11-28 23:25 사용자 "검증 평가 풀에 패배가 1 이라도 뜨면 다 넣어" -- 최근 검증 3 회에 패가 하나라도 있으면 사본 6, 없으면 2 (무승부 기준은 뺐다).
11-29 라이벌 칸 (좌석 204 x 칸 11 = 2,244) -- 사본 합 상한을 칸 수로 (2240).  1,835 개 스냅샷 전부 라이벌 (past_*).
대상 = 검증 상대 중 라이벌로 들어가 있는 것 (rivals/{t6,cv,oe}_<이름>_k*.zip).  봇은 좌석 인자라 못 바꾼다.
검증이 새로 나올 때마다 사본을 맞추고 rivals_sync_request.txt (학습을 멈추지 않는다).  라이벌 좌석을 넘지 않게 사본 합을 SEAT_BUDGET 아래로.
기록 <실행>/focus.txt, 멈추기 <실행>/STOP_FOCUS.  사용: python focus_loss.py <실행 이름>
"""
import re, sys, time, shutil, pathlib, datetime, collections

RN = sys.argv[1]
H = pathlib.Path("C:/aircombat-ab/hunt"); R = H / RN; RD = R / RN; RIV = R / "rivals"
PER, MAXC, SEAT_BUDGET, HARD = 1e9, 6, 2240, 0.01   # 11-28 23:25: 패 하나라도 (최근 3 회 평균 > 0) -> 6, 아니면 2
LINE = re.compile(r"^\s+(\S+)\s+(?:[\d.]+|nan)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", re.M)
PAT = re.compile(r"^(t6|cv|oe)_(.+)_k(\d+)\.zip$")


def log(s):
    s = f"{datetime.datetime.now():%m-%d %H:%M} {s}"; print(s, flush=True)
    with open(R / "focus.txt", "a", encoding="utf-8") as f: f.write(s + "\n")


def evals():
    out = []
    for blk in (R / "eval.txt").read_text(encoding="utf-8").split("### ")[1:]:
        m = re.search(r"이터 (\d+)", blk)
        if m: out.append((int(m[1]), {x[1]: (100.0 - float(x[2]) + float(x[3]), float(x[3])) for x in LINE.finditer(blk)}))
    return out


def val_name(pre, name):
    return name if pre == "t6" else "고정_" + name


last_it = None
while not (R / "STOP_FOCUS").exists():
    ev = evals()
    if ev and ev[-1][0] != last_it:
        last_it = ev[-1][0]
        have = collections.defaultdict(list)                    # (접두사, 이름) -> 사본 번호들
        for f in RIV.glob("*.zip"):
            m = PAT.match(f.name)
            if m: have[(m[1], m[2])].append(int(m[3]))
        others = len(list(RIV.glob("*.zip"))) - sum(len(v) for v in have.values())
        want = {}
        for (pre, nm), ks in have.items():
            ls = [d.get(val_name(pre, nm)) for _, d in ev[-3:]]
            ls = [x for x in ls if x is not None]
            loss = sum(x[0] for x in ls) / len(ls) if ls else 0.0
            lost = sum(x[1] for x in ls) / len(ls) if ls else 0.0
            want[(pre, nm)] = (MAXC if lost >= HARD else min(MAXC, 2 + int(loss / PER)), loss, lost)
        tot = others + sum(c for c, _, _ in want.values())
        if tot > SEAT_BUDGET:                                     # 넘으면 패 10 % 미만 중 큰 것부터 하나씩 깎는다 (그래도 넘으면 패 많은 쪽도)
            for _ in range(tot - SEAT_BUDGET):
                soft = [x for x in want if want[x][2] < HARD and want[x][0] > 2]
                pool = soft or [x for x in want if want[x][0] > 2]
                if not pool: break
                k = max(pool, key=lambda x: want[x][0]); c, l, lo = want[k]
                want[k] = (c - 1, l, lo)
        ch = []
        for (pre, nm), (c, loss, lost) in want.items():
            ks = sorted(have[(pre, nm)])
            src = RIV / f"{pre}_{nm}_k{ks[0]}.zip"
            for i in range(1, c + 1):
                p = RIV / f"{pre}_{nm}_k{i}.zip"
                if not p.exists(): shutil.copy(src, p)
            for i in ks:
                if i > c: (RIV / f"{pre}_{nm}_k{i}.zip").unlink()
            if c != len(ks): ch.append(f"{nm} {len(ks)}->{c} (패 {lost:.1f}%)")
        if ch:
            (RD / "rivals_sync_request.txt").touch()
            log(f"이터 {last_it} 사본 조정: " + ", ".join(ch))
    time.sleep(60)

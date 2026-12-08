"""100 개 풀리그 상위 30 출발별 재측정 집계 (ref_pool.sh 결과 sft/ref/pool_*.pt + 후보 F 담당 모델 · 제출본 · e2 의 sft/ref/*.pt).

    python ref_pool_tally.py [--top 8]

모두 기준 경로 (gpu.val_gpu), 상대 125 · 상대마다 100 판 · 씨앗 0 -- 판 번호마다 출발 · 상대가 같아 판 단위로 맞댄 비교다.
판 결과 1 승 · 2 무 · 3 패 (우리 = 좌석 0),  출발 글자 a 나란히 · b 나란히 바꿈 · c 쫓음 · d 쫓김 · h 정면 (r 그 밖 = 나란히 몫).
출력: 출발마다 상위 모델 (승-패 순) 과 후보 F 담당 모델, 그 출발만 바꿔 끼운 하이브리드 전체 · 팀6 성적.
"""
import sys
from collections import Counter
from pathlib import Path

import torch

R = Path("C:/aircombat-ab/hunt/sft/ref")
SPAWN = {"a": "나란히", "b": "나란히", "r": "나란히", "c": "쫓음", "d": "쫓김", "h": "정면"}
ORDER = ["나란히", "쫓음", "쫓김", "정면"]
F = {"나란히": "ab150", "쫓음": "cb", "쫓김": "hit", "정면": "ho"}      # 후보 F (제출본) 담당 모델의 결과 파일
EXTRA = {"sub": "제출 전 s68_it24600", "e2c_final": "e2 쫓음 파인튜닝"}   # e2 last_keep 은 풀리그 1 위 (pool_r01)


def group(o: str) -> str:
    if o.startswith("team"):
        return "팀6"
    if o.startswith("bt"):
        return "봇"
    if o.startswith("고정_"):
        return "착취자"
    if o == "ext_team":
        return "MC"
    return "풀리그"


def load(p: Path):
    d = torch.load(p, weights_only=False)
    return {o: t[0].tolist() for o, t in d["raw"].items()}, d["starts"]


def cnt(res, starts, spawn=None, grp=None):
    c = Counter()
    for o, r in res.items():
        if grp and group(o) != grp:
            continue
        for j, x in enumerate(r):
            if spawn is None or SPAWN.get(starts[j], "나란히") == spawn:
                c["WDL"[x - 1] if x in (1, 2, 3) else "D"] += 1
    return c


def pct(c):
    n = sum(c.values()) or 1
    return f"{100 * c['W'] / n:3.0f}/{100 * c['L'] / n:3.0f}/{100 * c['D'] / n:3.0f}"


def net(c):
    n = sum(c.values()) or 1
    return (c["W"] - c["L"]) / n


def main():
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 8
    models = {}
    for p in sorted(R.glob("pool_*.pt")):
        models[p.stem[5:]] = load(p)
    for k, lab in {**{v: f"F {s}" for s, v in F.items()}, **EXTRA}.items():
        if (R / f"{k}.pt").exists():
            models[f"[{lab}]"] = load(R / f"{k}.pt")
    st0 = next(iter(models.values()))[1]
    bad = [m for m, (_, s) in models.items() if s != st0]
    if bad:
        print(f"주의: 출발 순서가 다른 결과 {bad} -- 판 맞대기에서 뺀다")
        for m in bad:
            models.pop(m)
    opps0 = set(next(iter(models.values()))[0])
    for m, (res, _) in list(models.items()):
        if set(res) != opps0:
            print(f"주의: {m} 상대 목록이 다르다 ({len(res)} 대 {len(opps0)}) -- 뺀다")
            models.pop(m)
    fk = {s: f"[F {s}]" for s in ORDER}
    print(f"모델 {len(models)} 개 (대표 {sum(1 for m in models if not m.startswith('['))}) · 상대 {len(opps0)} · 판 {len(st0)} / 상대   "
          f"(승/패/무 %, 정렬 = 그 출발 전체 승-패)")
    for s in ORDER:
        rows = []
        for m, (res, st) in models.items():
            rows.append((net(cnt(res, st, s)), m, cnt(res, st, s), cnt(res, st, s, "팀6"), cnt(res, st, s, "풀리그")))
        rows.sort(key=lambda r: -r[0])
        print(f"\n== {s}  ({sum(rows[0][2].values())} 판)")
        print(f"   {'모델':<34s} {'전체':>12s} {'팀6':>12s} {'풀리그':>12s}")
        shown = 0
        for i, (nv, m, c, ct, cl) in enumerate(rows, 1):
            if shown < top or m == fk[s]:
                mark = " <- 후보 F" if m == fk[s] else ""
                print(f"{i:3d} {m:<34s} {pct(c):>12s} {pct(ct):>12s} {pct(cl):>12s}{mark}")
                shown += 1
    # 출발 하나만 바꿔 끼운 하이브리드 (나머지는 후보 F 그대로)
    if all(fk[s] in models for s in ORDER):
        print("\n== 하이브리드 (출발 하나만 상위 30 의 그 출발 1 등으로, 나머지 후보 F)   전체 · 팀6 · 풀리그")

        def hyb(pick):
            c, ct, cl = Counter(), Counter(), Counter()
            for o in opps0:
                for j in range(len(st0)):
                    s = SPAWN.get(st0[j], "나란히")
                    x = models[pick[s]][0][o][j]
                    k = "WDL"[x - 1] if x in (1, 2, 3) else "D"
                    c[k] += 1
                    if group(o) == "팀6":
                        ct[k] += 1
                    if group(o) == "풀리그":
                        cl[k] += 1
            return c, ct, cl
        base = dict(fk)
        c, ct, cl = hyb(base)
        print(f"   후보 F 그대로{'':22s} {pct(c):>12s} {pct(ct):>12s} {pct(cl):>12s}")
        for s in ORDER:
            best = max((m for m in models if not m.startswith("[")), key=lambda m: net(cnt(models[m][0], models[m][1], s)))   # 상위 30 안의 그 출발 1 등
            c, ct, cl = hyb({**base, s: best})
            print(f"   {s} <- {best:<26s} {pct(c):>12s} {pct(ct):>12s} {pct(cl):>12s}")
        allbest = {s: max(models, key=lambda m: net(cnt(models[m][0], models[m][1], s))) for s in ORDER}   # 후보 F 담당 모델까지 넣고 출발마다 1 등
        c, ct, cl = hyb(allbest)
        print(f"   출발마다 1 등 {'':21s} {pct(c):>12s} {pct(ct):>12s} {pct(cl):>12s}   " + " · ".join(f"{s} {m}" for s, m in allbest.items()))


if __name__ == "__main__":
    main()

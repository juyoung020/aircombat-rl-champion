"""풀리그 상위 30 출발별 재측정 (ref_pool.sh) -> 뷰어 토너먼트 탭 형식 (`swiss_1202/spawn30/all_final.csv`, `student/viewer/tourney_api.py` 가 읽는 열).

    python ref_pool_viewer.py [--loop]      (--loop: 60 초마다 다시 써서 진행 중에도 끝난 모델까지 보인다, ref_pool.log 에 "== 끝" 이 나오면 멈춤)

줄 = 모델 x 상대 묶음 (전체 125 · 팀6), 승점 = 판 승 2 · 무 1 (판 단위 -- 대진 묶음이 아니라 경기승 칸은 0 (탭이 정수로 읽는다)).
모델: 상위 30 (r<순위>_...) · 후보 F 담당 모델 넷 · 후보 F 하이브리드 (출발마다 담당 모델의 판을 골라 맞춘 것) · 제출 전 s68_it24600 · e2 쫓음 파인튜닝.
판 결과는 기준 경로 (gpu.val_gpu) 1 승 · 2 무 · 3 패, 출발 글자 a 나란히 · b 나란히 바꿈 · c 쫓음 · d 쫓김 · h 정면 (r = 나란히).
"""
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import torch

R = Path("C:/aircombat-ab/hunt/sft/ref")
OUT = Path("C:/aircombat-ab/hunt/swiss_1202/spawn30")
LOG = Path("C:/aircombat-ab/hunt/sft/ref_pool.log")
KO = {"a": "나란히", "b": "나란히바꿈", "r": "나란히", "c": "추격(쫓음)", "d": "추격(쫓김)", "h": "정면"}
SPAWNS = ["나란히", "나란히바꿈", "추격(쫓음)", "추격(쫓김)", "정면"]
HYB = {"a": "ab150", "b": "ab150", "r": "ab150", "c": "cb", "d": "hit", "h": "ho"}    # 후보 F (제출본) 출발 -> 담당 결과 파일
NAMES = {"ab150": "후보F 나란히 담당 abeam_it150", "cb": "후보F 쫓음 담당 chase_behind", "hit": "후보F 쫓김 담당 chase_ahead_hit",
         "ho": "후보F 정면 담당 headon", "sub": "제출 전 s68_it24600", "e2c_final": "e2 쫓음 파인튜닝"}
GROUPS = ("전체", "팀6")
WAYS = ("격추승", "격추패", "판정승", "판정패", "고도실격승", "고도실격패", "도주실격승", "도주실격패", "동시격추", "시간무", "도주봐줌", "결과없음")


def load(p):
    d = torch.load(p, weights_only=False)
    return {o: t[0].tolist() for o, t in d["raw"].items()}, d["starts"]


def tally(res, starts, gname):
    c = Counter()
    for o, r in res.items():
        if gname == "팀6" and not o.startswith("team"):
            continue
        for j, x in enumerate(r):
            k = "WDL"[x - 1] if x in (1, 2, 3) else "D"
            c[k] += 1
            c[(KO.get(starts[j], "나란히"), k)] += 1
    return c


def write():
    models = {}
    for p in sorted(R.glob("pool_r*.pt")):
        models[p.stem[5:]] = load(p)
    for k, lab in NAMES.items():
        if (R / f"{k}.pt").exists():
            models[lab] = load(R / f"{k}.pt")
    if all((R / f"{k}.pt").exists() for k in set(HYB.values())):
        parts = {k: load(R / f"{k}.pt") for k in set(HYB.values())}
        st = parts["ab150"][1]
        res = {o: [parts[HYB.get(st[j], "ab150")][0][o][j] for j in range(len(st))] for o in parts["ab150"][0]}
        models["후보F 하이브리드 (지금 제출본)"] = (res, st)
    rows = []
    for m, (res, st) in models.items():
        for g in GROUPS:
            c = tally(res, st, g)
            row = {"모델": f"{m} · {g}", "승점": 2 * c["W"] + c["D"], "관측판": 0, "경기승": 0, "경기무": 0, "경기패": 0,
                   "판승": c["W"], "판무": c["D"], "판패": c["L"]}
            for s in SPAWNS:
                row[f"{s}_승"], row[f"{s}_패"], row[f"{s}_무"] = c[(s, "W")], c[(s, "L")], c[(s, "D")]
            row.update({k: 0 for k in WAYS})            # 끝 방식 (격추 · 판정 등) 은 기준 경로 dump 에 없다 -- 탭이 정수 칸을 요구해서 0
            rows.append(row)
    rows.sort(key=lambda r: (GROUPS.index(r["모델"].rsplit(" · ", 1)[1]), -r["승점"]))
    for i, r in enumerate(rows, 1):
        r["순위"] = i
    cols = (["순위", "모델", "승점", "관측판", "경기승", "경기무", "경기패", "판승", "판무", "판패"]
            + [f"{s}_{k}" for s in SPAWNS for k in ("승", "패", "무")] + list(WAYS))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "all_final.csv.tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT / "all_final.csv")
    n30 = sum(1 for m in models if m.startswith("r"))
    (OUT.parent / "spawn30.log").write_text(
        f"풀리그 (rr100) 상위 30 출발별 재측정 -- 기준 경로 gpu.val_gpu, 상대 125 (팀6 · 봇 · 고정 착취자 · ext_team · 풀리그) x 100 판, 씨앗 0\n"
        f"상위 30 중 {n30} 개 끝 (+ 후보 F 담당 넷 · 후보 F 하이브리드 · 제출 전 · e2 쫓음 파인튜닝)\n", encoding="utf-8")
    return n30


if __name__ == "__main__":
    loop = "--loop" in sys.argv
    while True:
        n = write()
        print(f"{time.strftime('%H:%M:%S')} 상위 30 중 {n} 개", flush=True)
        if not loop or (LOG.exists() and "== 끝" in LOG.read_text(encoding="utf-8", errors="replace")):
            break
        time.sleep(60)

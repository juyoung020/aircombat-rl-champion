"""64 상대 공식 검증 (gauntlet_c64.sh) 결과 -> 뷰어 토너먼트 탭 형식 (`swiss_1202/gauntlet64/all_final.csv`, `student/viewer/tourney_api.py` 가 읽는 열).

    python gauntlet_c64_viewer.py [--loop]      (--loop: 60 초마다 다시 써서 진행 중에도 끝난 상대까지 보인다, 다 끝나면 멈춤)

줄 = 우리 모델 x 상대 묶음 (전체 · 팀6 · 무리대표51 · 교수님7) -- 모델마다 끝난 상대까지 (두 모델 비교는 같은 상대 수가 될 때 정확).
판 결과는 match.py `--out` 판별 기록 (txt 끝 "wrote" 줄의 JSON, `engagements`) 에서 센다 -- 우리 = red:
  승 = 격추승 · 판정승 (decided_on health) · 고도실격승 (상대가 띠 벗어남) · 도주실격승 (상대 도주 판정패), 패 = 그 반대,
  무 = 동시격추 (mutual) · 시간무 (timeout), 도주봐줌 = 우리가 도주했지만 대진 첫 번이라 봐준 판.
"""
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

BASE = Path("C:/aircombat-ab/hunt/match5/gauntlet_c64")
OUT = Path("C:/aircombat-ab/hunt/swiss_1202/gauntlet64")
MODELS = {"s68_it24600": "이전 제출본 s68_it24600", "hybF": "후보 F 하이브리드 (10:27 제출본)", "hybG": "후보 G (나란히 = 이전 제출본)", "hybH": "후보 H (나란히 = s68ab 이터 500)", "hybH8": "후보 H8 (나란히 = s68ab 이터 800)", "hybH10": "후보 H10 (나란히 = s68ab 이터 1000)", "hybH23": "후보 H23 (나란히 = s68ab 이터 2300)"}
#: 12-03: make_hyb_merge.sh 가 새 후보 이름을 gauntlet_c64_models.json 에 더한다 -- 뷰어 줄에 자동으로
_EXTRA = Path(__file__).with_name("gauntlet_c64_models.json")
if _EXTRA.exists():
    MODELS.update({k: v for k, v in json.loads(_EXTRA.read_text(encoding="utf-8")).items() if k not in MODELS})
KO = {"abeam": "나란히", "abeam swapped": "나란히바꿈", "chase": "추격(쫓음)", "chase swapped": "추격(쫓김)", "head-on": "정면"}
SPAWNS = list(KO.values())
GROUPS = ("전체", "팀6", "무리대표51", "교수님7")
N_OPP = 64


def grp(o: str) -> str:
    if o.startswith("team"):
        return "팀6"
    if o.startswith("c") and o[1:4].isdigit():
        return "무리대표51"
    return "교수님7"


def classify(e: dict) -> tuple[str, str]:
    """판 하나 (red = 우리) -> (승/패/무, 끝 방식)."""
    res = e.get("result")
    judged = e.get("judged_for_fleeing") or []
    alt = e.get("left_altitude_band")
    dec = e.get("decided_on")
    if res == "red wins":
        if "blue" in judged or dec == "flee":
            return "W", "도주실격"
        if alt == "blue":
            return "W", "고도실격"
        return ("W", "판정") if dec == "health" else ("W", "격추")
    if res == "blue wins":
        if "red" in judged or dec == "flee":
            return "L", "도주실격"
        if alt == "red":
            return "L", "고도실격"
        return ("L", "판정") if dec == "health" else ("L", "격추")
    return "D", ("동시격추" if res == "mutual" else "시간무")


def read(name: str) -> dict:
    out = {}
    for f in sorted((BASE / name).glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if "points (win" not in t:
            continue
        m = re.search(r"wrote (.+\.json)", t)
        if not m or not Path(m.group(1).strip()).exists():
            continue
        out[f.stem] = json.loads(Path(m.group(1).strip()).read_text(encoding="utf-8"))
    return out


def tally(js: list) -> dict:
    c = Counter()
    for d in js:
        for e in d["engagements"]:
            r, how = classify(e)
            c[r] += 1
            c[(r, how)] += 1
            c[(KO.get(e.get("starts"), "?"), r)] += 1
            if e.get("fled") in ("red", "both") and "red" not in (e.get("judged_for_fleeing") or []):
                c["forgiven"] += 1                       # 우리가 도주했지만 대진 첫 번이라 봐준 판
        for mt in d.get("matches", []):
            c["m" + {"red": "W", "blue": "L"}.get(mt["winner"], "D")] += 1
    return c


def write() -> dict:
    data = {m: read(m) for m in MODELS}
    rows = []
    for m, label in MODELS.items():
        for gname in GROUPS:
            sel = [o for o in data[m] if gname == "전체" or grp(o) == gname]
            if not sel:
                continue
            c = tally([data[m][o] for o in sel])
            row = {"모델": f"{label} · {gname} ({len(sel)} 상대)", "승점": 2 * c["mW"] + c["mD"], "관측판": "11",
                   "경기승": c["mW"], "경기무": c["mD"], "경기패": c["mL"], "판승": c["W"], "판무": c["D"], "판패": c["L"],
                   "격추승": c[("W", "격추")], "격추패": c[("L", "격추")], "판정승": c[("W", "판정")], "판정패": c[("L", "판정")],
                   "고도실격승": c[("W", "고도실격")], "고도실격패": c[("L", "고도실격")],
                   "도주실격승": c[("W", "도주실격")], "도주실격패": c[("L", "도주실격")],
                   "동시격추": c[("D", "동시격추")], "시간무": c[("D", "시간무")], "도주봐줌": c["forgiven"],
                   "결과없음": N_OPP - len(data[m]) if gname == "전체" else 0}
            for s in SPAWNS:
                row[f"{s}_승"], row[f"{s}_패"], row[f"{s}_무"] = c[(s, "W")], c[(s, "L")], c[(s, "D")]
            rows.append(row)
    order = {g: i for i, g in enumerate(GROUPS)}
    rows.sort(key=lambda r: (order[r["모델"].split(" · ")[1].split(" (")[0]], -r["승점"]))
    for i, r in enumerate(rows, 1):
        r["순위"] = i
    cols = (["순위", "모델", "승점", "관측판", "경기승", "경기무", "경기패", "판승", "판무", "판패"]
            + [f"{s}_{k}" for s in SPAWNS for k in ("승", "패", "무")]
            + ["격추승", "격추패", "판정승", "판정패", "고도실격승", "고도실격패", "도주실격승", "도주실격패", "동시격추", "시간무", "도주봐줌", "결과없음"])
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "all_final.csv.tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT / "all_final.csv")
    (OUT.parent / "gauntlet64.log").write_text(
        f"모델 {len(MODELS)} 개 · 상대 {N_OPP} 개 (무리 대표 51 + 팀6 6 + 교수님 7), 교수님 match.py seed0 4,000,000 상대마다 5 대진 (--out 판별 기록)\n"
        + "".join(f"{m}: {len(d)}/{N_OPP} 상대 끝\n" for m, d in data.items()), encoding="utf-8")
    return {m: len(d) for m, d in data.items()}


if __name__ == "__main__":
    loop = "--loop" in sys.argv
    while True:
        n = write()
        print(f"{time.strftime('%H:%M:%S')} 상대 끝: {n}", flush=True)
        if not loop or all(x >= N_OPP for x in n.values()):
            break
        time.sleep(60)

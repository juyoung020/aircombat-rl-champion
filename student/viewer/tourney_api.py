"""토너먼트 탭 (12-02) -- `tools_v11/swiss/swiss.py` 가 쓰는 출력 폴더를 읽어 진행 · 순위 · 출발별 · 끝 방식별 · 폴더별을 낸다.

출력 폴더 (기본 `C:/aircombat-ab/hunt/swiss_1202/run`): `all_rNN.csv` (라운드마다 전체 순위) · `all_final.csv` · 로그 `../run.log`.
서버 상태는 `../servers.json` (격자별 검증 서버 pid · 큐).
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

DEFAULT = Path(os.environ.get("TOURNEY_DIR", "C:/aircombat-ab/hunt/swiss_1202/run"))
SPAWNS = ["나란히", "나란히바꿈", "추격(쫓음)", "추격(쫓김)", "정면"]
_cache: dict = {}


def _latest_csv(d: Path) -> Path | None:
    f = d / "all_final.csv"
    if f.exists():
        return f
    rs = sorted(d.glob("all_r*.csv"))
    return rs[-1] if rs else None


def _rows(f: Path) -> list[dict]:
    key = (str(f), f.stat().st_mtime)
    if _cache.get("key") == key:
        return _cache["rows"]
    rows = []
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            o = {"rank": int(r["순위"]), "name": r["모델"], "pts": int(r["승점"]), "v": r.get("관측판", ""),
                 "m": [int(r["경기승"]), int(r["경기무"]), int(r["경기패"])],
                 "g": [int(r["판승"]), int(r["판무"]), int(r["판패"])],
                 "sp": [[int(r[f"{s}_승"]), int(r[f"{s}_패"]), int(r[f"{s}_무"])] for s in SPAWNS]}
            for k, c in (("kill", ("격추승", "격추패")), ("dec", ("판정승", "판정패")), ("alt", ("고도실격승", "고도실격패")),
                         ("flee", ("도주실격승", "도주실격패"))):
                o[k] = [int(r[c[0]]), int(r[c[1]])]
            o["mutual"], o["todraw"] = int(r["동시격추"]), int(r["시간무"])
            o["forg"], o["miss"] = int(r["도주봐줌"]), int(r.get("결과없음") or 0)
            rows.append(o)
    _cache.update(key=key, rows=rows)
    return rows


def _progress(d: Path) -> dict:
    log = d.parent / f"{d.name}.log"                 # 출력 폴더 이름 + .log (run.log · top300.log)
    p = dict(round=0, rounds=0, n=0, round_s=[], start=None, done=(d / "all_final.csv").exists(), log_tail=[])
    if not log.exists():
        return p
    txt = log.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in txt:
        m = re.match(r"모델 (\d+) 개", line)
        if m:
            p["n"] = int(m.group(1))
        m = re.search(r"(\d+) 라운드, 서버", line)
        if m:
            p["rounds"] = int(m.group(1))
        m = re.match(r"라운드 (\d+)/(\d+) (\d+) 초 \(경기 (\d+), 부전승 (\d+), 묶음 (\d+) 종 · 요청 (\d+), 결과 없음 (\d+)\)", line)
        if m:
            p["round"], p["rounds"] = int(m.group(1)), int(m.group(2))
            p["round_s"].append(dict(r=int(m.group(1)), s=int(m.group(3)), matches=int(m.group(4)), groups=int(m.group(6)),
                                     reqs=int(m.group(7)), miss=int(m.group(8))))
    p["log_tail"] = [l for l in txt if "다시 띄움" in l or "실패" in l or "응답 없음" in l][-5:]
    pf = d / "progress.json"                         # 라운드 안 진행 (swiss.py write_prog) -- 요청 · 경기 · 서버별
    if pf.exists():
        try:
            p["live"] = json.loads(pf.read_text(encoding="utf-8"))
        except ValueError:
            pass
    p["start"] = log.stat().st_ctime
    p["mtime"] = log.stat().st_mtime
    return p


def _servers(d: Path) -> list[dict]:
    f = d.parent / "servers.json"
    if not f.exists():
        return []
    out = []
    for s in json.loads(f.read_text(encoding="utf-8")):
        q = Path(s["q"])
        grid = json.loads(s["fam"])
        out.append(dict(q=q.name, grid=f"{len(grid[0])}x{len(grid[1])}{' 분리' if grid[2] else ''}", n=s.get("n"),
                        pending=len(list(q.glob("req_*.json")))))
    return out


def _rate(w, l, d):
    n = w + l + d
    return (w + 0.5 * d) / n if n else 0.0


def dirs() -> list[dict]:
    """고를 수 있는 대회 (스위스 출력 폴더) -- 최근에 쓴 순."""
    out = []
    for x in DEFAULT.parent.iterdir():
        if x.is_dir() and ((x / "progress.json").exists() or (x / "all_final.csv").exists()):
            t = max((f.stat().st_mtime for f in (x / "progress.json", x / "all_final.csv") if f.exists()), default=0)
            out.append(dict(name=x.name, path=str(x).replace("\\", "/"), t=t, done=(x / "all_final.csv").exists()))
    return sorted(out, key=lambda r: -r["t"])


def get(q: dict) -> dict:
    ds = dirs()
    pick = (q.get("dir") or [""])[0]
    d = Path(next((r["path"] for r in ds if r["name"] == pick), ds[0]["path"] if ds else str(DEFAULT)))
    prog = _progress(d)
    prog["servers"] = _servers(d)
    f = _latest_csv(d)
    if f is None:
        return dict(ok=True, progress=prog, rows=[], leaders={}, folders=[], ends={}, csv=None, now=time.time(), dirs=ds, dir=d.name)
    rows = _rows(f)
    top = int((q.get("top") or ["200"])[0])
    find = (q.get("find") or [""])[0].strip().lower()
    shown = [r for r in rows if find in r["name"].lower()][:500] if find else rows[:top]
    # 출발별 1 등 -- 그 출발 판을 가장 많이 친 판 수의 절반 이상 친 모델 중 (승 + 무/2) / 판, 같으면 승 수 · 전체 순위
    leaders = {}
    for i, s in enumerate(SPAWNS):
        nmax = max((sum(r["sp"][i]) for r in rows), default=0)
        pool = [r for r in rows if sum(r["sp"][i]) >= max(1, nmax // 2)]
        pool.sort(key=lambda r: (-_rate(*r["sp"][i]), -r["sp"][i][0], r["rank"]))
        leaders[s] = [dict(name=r["name"], rank=r["rank"], w=r["sp"][i][0], l=r["sp"][i][1], d=r["sp"][i][2]) for r in pool[:10]]
    ends = {}
    for k, lab, idx, rev in (("kill", "격추승 많음", 0, True), ("dec", "판정승 많음", 0, True),
                             ("flee", "도주 실격패 많음 (조심)", 1, True), ("alt", "고도 실격패 많음 (조심)", 1, True)):
        srt = sorted(rows, key=lambda r: (-r[k][idx], r["rank"]))[:8]
        ends[lab] = [dict(name=r["name"], rank=r["rank"], n=r[k][idx]) for r in srt if r[k][idx] > 0]
    fold = {}
    for r in rows:
        parts = r["name"].split("/")
        key = parts[1] if parts[0] == "hunt" and len(parts) > 1 else parts[0]
        fold.setdefault(key, []).append(r)
    folders = []
    for k, rs in fold.items():
        rk = sorted(r["rank"] for r in rs)
        folders.append(dict(folder=k, n=len(rs), best=rk[0], best_name=min(rs, key=lambda r: r["rank"])["name"],
                            median=rk[len(rk) // 2], top100=sum(x <= 100 for x in rk)))
    folders.sort(key=lambda x: x["best"])
    return dict(ok=True, progress=prog, rows=shown, total=len(rows), leaders=leaders, ends=ends, folders=folders,
                csv=str(f).replace("\\", "/"), csv_mtime=f.stat().st_mtime, now=time.time(), dirs=ds, dir=d.name)

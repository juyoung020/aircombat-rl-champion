"""검증 묶음(hunt/val_past) 입학 심사 -- 성적 + 다양성.

    python C:/aircombat-ab/hunt/val_admit.py <후보.zip> [...]            심사만 (판정 출력)
    python C:/aircombat-ab/hunt/val_admit.py <후보.zip> [...] --apply    판정대로 파일을 옮긴다
    python C:/aircombat-ab/hunt/val_admit.py --rebuild --apply           지금 묶음 + val_cand 전부를 처음부터 다시 심사
    python C:/aircombat-ab/hunt/val_admit.py <모델.zip> --calibrate      같은 모델을 다른 시드로 두 번 재서 잡음 크기

기준 (11-19 사용자 "다양성이 만족될 때만 넣자 -- 모든 스타일과 다른 경향이거나, 같은 경향인데 더 좋으면 업그레이드"):
  성향 지문 = 고정 탐침 9 개(ace · 연습1 · 연습2 · 검증 모델 6 개)와 각 20 판(시드 10 x 좌석 2, 결정론)의
             (승 - 패)/판 과 무/판 -> 18 칸.
  경향 유사도 = 두 지문을 각자 평균을 빼고(가운데 맞춤) 잰 코사인 유사도 (= 상관계수).  >= SIM 이면 "같은 경향".
               (11-19 사용자 "코사인 유사도로") -- 누구에게 상대적으로 강하고 약한가의 모양만 본다.  잘하고 못하는
               수준은 빼고 보므로, 같은 모양에 더 강한 모델은 "같은 경향" 으로 잡혀 업그레이드 심사로 간다.
  강함      = 검증 모델 6 개 상대 (승 - 패)/판 평균.
  1. 성적 문턱: 검증 모델 6 개 상대 (승 - 패) < 0 이면 탈락 -- 무승부는 나쁘게 보지 않는다
     (11-19 사용자 "무승부는 안 좋은 게 아닐 수도 있어, 좋은 위치 선정을 하게끔 만들어진 모델이면 무승부 날 수도 있지, 다양성 우선").
  2. 묶음의 누구와도 같은 경향이 아니면 -> 새 경향으로 입학.
  3. 같은 경향인 구성원이 있으면 -> 그 구성원보다 강하고(강함 >=) 맞대결 20 판에서 (승 - 패)/판 >= +0.2 일 때만
     그 구성원을 밀어내고 들어간다 (업그레이드, 밀린 구성원은 val_past/retired/).  아니면 탈락 (중복).
  지문은 val_past/profiles.json 에 캐시 (파일 크기 · 수정 시각이 같으면 다시 안 잰다).  판정은 val_past/admit_log.md 에 쌓는다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import shutil
import sys
from collections import Counter
from pathlib import Path

STUDENT = Path(r"C:\aircombat-rl-private\student")
sys.path.insert(0, str(STUDENT))

HUNT = Path(r"C:\aircombat-ab\hunt")
POOL = HUNT / "val_past"
CAND = HUNT / "val_cand"
TEAMS = Path(r"C:\aircombat-rl-private\templates\project_wvr\players")
VAL6 = Path(r"C:\aircombat-ab\comp\results\round3.zips")
PROBES = {"ace": "ace",
          "연습1": f"team:{(TEAMS / 'policy_01_share').as_posix()}",
          "연습2": f"team:{(TEAMS / 'policy_02_share').as_posix()}"}
PROBES.update({z.stem: z.as_posix() for z in sorted(VAL6.glob("*.zip"))})
VAL_NAMES = [z.stem for z in sorted(VAL6.glob("*.zip"))]
SEED0 = 70_000          # 검증 표(90,000)와 다른 시드 -- 심사가 모니터링 판을 그대로 다시 보지 않게
SIM = 0.80              # 같은 경향 문턱 (가운데 맞춘 코사인).  --calibrate 로 같은 모델 다른 시드 값을 보고 정한다
QUAL_MIN = 0.0          # 검증 6 개 상대 (승-패)/판 평균 하한 (= 강함).  무승부는 0
UP_H2H = 0.20


def _jobs(a: str, b: str, games: int, seed0: int):
    return [(seed0 + i, a, b, red, True) for i in range(games) for red in (True, False)]


def _count(rows):
    c = Counter(o for o, _, _ in rows)
    n = len(rows)
    return dict(n=n, w=c["kill"], l=c["died"], d=n - c["kill"] - c["died"])


PROCS = 12


def _play_all(pool, pairs, games, seed0):
    """[(a, b), ...] -> 쌍마다 A 기준 승패무.  판을 전부 한 번에 작업자에게 나눈다.

    🔴 부를 때마다 **새 작업자 묶음**을 띄운다 (`pool` 인자는 안 쓴다).  작업자는 읽은 모델을 판마다
    다시 안 읽으려고 들고 있어서(`my_h2h._SIDE_CACHE`), 한 묶음으로 모델 19 개를 돌리면 작업자마다
    다 쌓여 MemoryError 가 났다 (11-19).  한 번에 모델 하나 + 탐침만 돌린다.
    """
    import my_h2h
    jobs = [j for a, b in pairs for j in _jobs(a, b, games, seed0)]
    with mp.get_context("spawn").Pool(PROCS) as fresh:
        done = fresh.map(my_h2h._play, jobs, chunksize=1)
    per = 2 * games
    return [_count(done[k * per:(k + 1) * per]) for k in range(len(pairs))]


def _key(p: Path) -> str:
    st = p.stat()
    return f"{p.name}|{st.st_size}|{int(st.st_mtime)}"


def profiles(pool, paths: list[Path], games: int, seed0: int = SEED0, cache: dict | None = None) -> dict:
    cache = {} if cache is None else cache
    need = [p for p in paths if _key(p) not in cache or seed0 != SEED0]
    for p in need:
        res = _play_all(pool, [(p.as_posix(), PROBES[nm]) for nm in PROBES], games, seed0)
        if True:
            prof = dict(zip(PROBES, res))
            if seed0 == SEED0:
                cache[_key(p)] = prof
            else:
                cache[f"{_key(p)}|seed{seed0}"] = prof
    return {p.name: cache[_key(p) if seed0 == SEED0 else f"{_key(p)}|seed{seed0}"] for p in paths}


def vec(prof: dict) -> list[float]:
    out = []
    for nm in PROBES:
        r = prof[nm]
        out += [(r["w"] - r["l"]) / r["n"], r["d"] / r["n"]]
    return out


def sim(a: dict, b: dict) -> float:
    """가운데 맞춘 코사인 (상관계수).  한쪽이 거의 평평하면(모든 상대에게 같은 결과) 모양이 없으니 0."""
    va, vb = vec(a), vec(b)
    ma, mb = sum(va) / len(va), sum(vb) / len(vb)
    ca, cb = [x - ma for x in va], [x - mb for x in vb]
    na, nb = sum(x * x for x in ca) ** 0.5, sum(x * x for x in cb) ** 0.5
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return sum(x * y for x, y in zip(ca, cb)) / (na * nb)


def _win(p: str) -> Path:
    """Git Bash 경로(/c/...)를 윈도 경로로."""
    import re
    m = re.match(r"^/([a-zA-Z])/(.*)$", p)
    return Path(f"{m.group(1).upper()}:/{m.group(2)}") if m else Path(p)


def strength(prof: dict) -> float:
    return sum((prof[nm]["w"] - prof[nm]["l"]) / prof[nm]["n"] for nm in VAL_NAMES) / len(VAL_NAMES)


def valwin(prof: dict) -> float:
    return sum(prof[nm]["w"] for nm in VAL_NAMES) / sum(prof[nm]["n"] for nm in VAL_NAMES)


def judge(pool, cand: Path, members: list[Path], profs: dict, games: int) -> dict:
    pc = profs[cand.name]
    out = dict(name=cand.name, valwin=valwin(pc), strength=strength(pc))
    if out["strength"] < QUAL_MIN:
        out.update(verdict="탈락", why=f"성적 미달 (검증 6 개 상대 지는 판이 더 많다, (승-패)/판 {out['strength']:+.2f})")
        return out
    near = sorted(((sim(pc, profs[m.name]), m) for m in members), key=lambda x: -x[0])
    out["sims"] = {m.name: round(d, 3) for d, m in near}
    same = [(d, m) for d, m in near if d >= SIM]
    if not same:
        nn = f"가장 비슷한 {near[0][1].name} {near[0][0]:.2f}" if near else "묶음이 비었다"
        out.update(verdict="입학", why=f"새 경향 (유사도 < {SIM}, {nn})")
        return out
    h2h = _play_all(pool, [(cand.as_posix(), m.as_posix()) for _, m in same], games, SEED0)
    beaten, kept = [], []
    for (d, m), r in zip(same, h2h):
        s = (r["w"] - r["l"]) / r["n"]
        stronger = out["strength"] >= strength(profs[m.name])
        (beaten if (stronger and s >= UP_H2H) else kept).append((m, d, s, r))
    if beaten and not kept:
        out.update(verdict="업그레이드", replace=[m.name for m, *_ in beaten],
                   why="; ".join(f"{m.name} 와 같은 경향(유사도 {d:.2f}) -- 더 강하고 맞대결 {r['w']}:{r['l']}"
                                 for m, d, s, r in beaten))
    else:
        out.update(verdict="탈락", why="; ".join(
            f"{m.name} 와 같은 경향(유사도 {d:.2f}), 맞대결 {r['w']}:{r['l']}, 강함 {out['strength']:+.2f} vs "
            f"{strength(profs[m.name]):+.2f} -- 업그레이드 아님" for m, d, s, r in kept))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cands", nargs="*")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="지금 묶음 + val_cand 를 강함 순으로 처음부터 다시 심사")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--games", type=int, default=10, help="시드 수 (판 수는 두 배)")
    ap.add_argument("--procs", type=int, default=28)
    a = ap.parse_args()
    for d in (POOL, POOL / "retired", POOL / "excluded", CAND):
        d.mkdir(parents=True, exist_ok=True)
    cf = POOL / "profiles.json"
    cache = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
    global PROCS
    PROCS = a.procs
    pool = None
    if True:
        if a.calibrate:
            p = _win(a.cands[0])
            p1 = profiles(pool, [p], a.games, SEED0, cache)[p.name]
            p2 = profiles(pool, [p], a.games, SEED0 + 5_000, cache)[p.name]
            print(f"잡음: 같은 모델 다른 시드 유사도 {sim(p1, p2):.3f}  (문턱 SIM {SIM})")
            cf.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            return 0
        members = sorted(POOL.glob("*.zip"))
        if a.rebuild:
            cands = members + sorted(CAND.glob("*.zip")) + [_win(c) for c in a.cands]
            members = []
        else:
            cands = [_win(c) for c in a.cands] or sorted(CAND.glob("*.zip"))
        profs = profiles(pool, list({p.name: p for p in cands + members}.values()), a.games, SEED0, cache)
        cf.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        cands.sort(key=lambda p: -strength(profs[p.name]))      # 강한 것부터 -- 같은 경향이면 강한 쪽이 자리를 잡는다
        log = [f"\n## {dt.datetime.now():%m-%d %H:%M} 심사 ({'다시 짓기' if a.rebuild else '후보'}, 유사도 문턱 {SIM}, "
               f"성적 문턱 (승-패)/판 >= {QUAL_MIN:+.1f}, 업그레이드 맞대결 {UP_H2H:+.1f})"]
        for c in cands:
            r = judge(pool, c, members, profs, a.games)
            line = (f"- {c.name}: **{r['verdict']}** -- {r['why']}  (검증 6 개 승률 {r['valwin']:.0%}, "
                    f"강함 {r['strength']:+.2f})")
            print(line)
            log.append(line)
            if r["verdict"] == "입학":
                members.append(c)
            elif r["verdict"] == "업그레이드":
                members = [m for m in members if m.name not in r["replace"]] + [c]
        log.append("- 묶음: " + ", ".join(m.name for m in members))
        print(log[-1])
        if a.apply:
            keep = {m.name for m in members}
            for p in list(POOL.glob("*.zip")):
                if p.name not in keep:
                    shutil.move(str(p), str(POOL / "retired" / p.name))
            for m in members:
                if m.parent != POOL:
                    shutil.move(str(m), str(POOL / m.name))
            for p in list(CAND.glob("*.zip")):
                shutil.move(str(p), str(POOL / "excluded" / p.name))
            with open(POOL / "admit_log.md", "a", encoding="utf-8") as f:
                f.write("\n".join(log) + "\n")
            print("적용함")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

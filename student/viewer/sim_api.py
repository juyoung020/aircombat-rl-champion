"""실험 탭 서버 쪽 (12-01) -- 고를 수 있는 모델 목록 · 시뮬 일꾼 (`sim_worker.py`) 부리기 · 실험 기록 목록.

뷰어 서버 (`server.py`) 가 부른다.  torch 는 일꾼 프로세스만 쓴다 (뷰어 서버는 가볍게 둔다).
실험 기록 폴더 = `<기록 폴더 위>/sim_lab` (`AIRCOMBAT_SIM_LAB` 로 바꿀 수 있다): <id>.json (화면용) · <id>.npz (BC 용) · index.jsonl (목록).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOTS = (("ace_hold", "ace (교수님 봇, 고도 고정)"), ("bt5", "bt5 (새 대회 규칙 봇)"), ("bt2", "bt2 (규칙 봇)"), ("bt3", "bt3 (규칙 봇)"),
        ("bt4", "bt4 (규칙 봇)"),
        ("bt", "bt (규칙 봇 v1)"), ("pursuit", "pursuit (교수님 봇, CPU 만)"), ("lead", "lead (교수님 봇, CPU 만)"),
        ("circler", "circler (교수님 봇, CPU 만)"), ("evader", "evader (교수님 봇, CPU 만)"))


def lab_dir(root: Path) -> Path:
    return Path(os.environ.get("AIRCOMBAT_SIM_LAB") or (Path(root).parent / "sim_lab"))


def _it_of(name: str) -> int:
    m = re.search(r"_it(\d+)", name)
    return int(m.group(1)) if m else -1


def _exp_labels(hunt: Path) -> dict:
    """착취자 자리 이름 -> 화면 이름 (exploiters.yaml 의 labels)."""
    f = hunt / "reward_v105" / "exploiters.yaml"
    out = {}
    try:
        inl = False
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.startswith("labels:"):
                inl = True
                continue
            if inl:
                if not ln.startswith("  ") or not ln.strip():
                    if ln.strip() == "":
                        break
                    inl = False
                    continue
                k, _, v = ln.strip().partition(":")
                out[k.strip()] = v.split("#")[0].strip()
    except OSError:
        pass
    return out


def fav_file(root: Path) -> Path:
    """즐겨찾기 (12-02 사용자 "실험에서 고르기 좋게") -- 기록 폴더 위 sim_favorites.json [{label, spec}], 폰 · PC 가 같이 본다."""
    return Path(os.environ.get("AIRCOMBAT_SIM_FAV") or (Path(root).parent / "sim_favorites.json"))


def favorites(root: Path) -> list[dict]:
    try:
        rows = json.loads(fav_file(root).read_text(encoding="utf-8"))
        return [r for r in rows if isinstance(r, dict) and r.get("spec")]
    except (OSError, ValueError):
        return []


def set_fav(root: Path, spec: str, label: str, on: bool) -> list[dict]:
    """즐겨찾기에 넣기 · 빼기 -> 바뀐 목록."""
    spec = str(spec).replace("\\", "/")
    rows = [r for r in favorites(root) if r["spec"] != spec]
    if on:
        rows.append(dict(label=str(label or spec), spec=spec))
    f = fav_file(root)
    t = f.with_suffix(".tmp")
    t.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(t, f)
    return rows


def models(root: Path) -> list[dict]:
    """[{group, label, spec, fav}] -- 위에서 아래로 화면 순서.  맨 위 묶음이 즐겨찾기 (아래 원래 묶음에도 그대로 있다)."""
    root = Path(root)
    hunt = root.parent
    run = root.name
    out: list[dict] = []

    def add(group, label, spec):
        out.append(dict(group=group, label=label, spec=str(spec).replace("\\", "/")))

    for r in favorites(root):
        add("★ 즐겨찾기", r.get("label") or r["spec"], r["spec"])
        out[-1]["fav"] = True

    last = root / run / "last.zip"
    if last.is_file():
        it = ""
        try:
            it = f" (이터 {json.loads((root / run / 'last.json').read_text(encoding='utf-8')).get('iters')})"
        except (OSError, ValueError):
            pass
        add(f"Main ({run})", f"{run} 최신{it}", last)
    for z in sorted((root / "snaps").glob("*.zip"), key=lambda p: -_it_of(p.name)):
        add(f"Main ({run})", z.stem, z)
    for z in sorted((hunt / "keep").glob("*.zip")):
        add("보관", z.stem, z)
    lab = _exp_labels(hunt)
    for z in sorted((root / run).glob("exp_*.zip")):
        nm = z.stem[4:]
        add(f"착취자 ({run} 지금)", f"{lab.get(nm, nm)} ({nm})", z)
    for z in sorted((hunt.parent / "comp" / "results" / "round3.zips").glob("*.zip")):
        add("검증 상대", z.stem, z)
    for z in sorted((hunt / "val_past").glob("*.zip")):
        add("검증 상대", z.stem, z)
    for z in sorted((hunt / "x512" / "rivals").glob("*.zip")):
        add("검증 상대", "고정_" + z.stem, z)
    mc = hunt / "ext_models" / "ext_team"
    if mc.is_dir():
        add("검증 상대", "ext_team (외부 팀)", "team:" + str(mc))
    riv = hunt / "rivals_leaders_1201"
    if riv.is_dir():
        for p in sorted(riv.iterdir()):
            if p.suffix == ".zip":
                add("라이벌 (무리 1등)", p.stem, p)
            elif p.is_dir() and (p / "policy.py").is_file():
                add("라이벌 (무리 1등)", p.name, "team:" + str(p))
    for spec, label in BOTS:
        add("규칙 봇", label, spec)
    return out


class Worker:
    """`sim_worker.py` 프로세스 하나 -- 처음 요청 때 띄우고 계속 쓴다.  요청은 한 번에 하나 (잠금)."""

    def __init__(self, log: Path):
        self.log = log
        self.p = None
        self.lock = threading.Lock()
        self.busy = None

    def _start(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
        self.p = subprocess.Popen([sys.executable, "-u", str(HERE / "sim_worker.py")], cwd=str(HERE.parent),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(self.log, "ab"), env=env, text=True, encoding="utf-8", bufsize=1)
        while True:                                   # 준비 줄
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError(f"시뮬 일꾼이 시작하다 죽었다 -- {self.log}")
            if ln.lstrip().startswith("{") and '"ready"' in ln:
                return

    def stream(self, req: dict, cb) -> dict:
        """요청 하나 -- 일꾼이 내는 줄 (start · frames · done | error) 을 오는 대로 `cb(줄 글자, 객체)` 로 넘기고 마지막 객체를 돌려준다."""
        with self.lock:
            self.busy = req
            try:
                if self.p is None or self.p.poll() is not None:
                    self._start()
                self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                self.p.stdin.flush()
                while True:
                    ln = self.p.stdout.readline()
                    if not ln:
                        self.p = None
                        raise RuntimeError(f"시뮬 일꾼이 도중에 죽었다 -- {self.log}")
                    if not ln.lstrip().startswith("{"):
                        continue
                    o = json.loads(ln)
                    cb(ln.strip(), o)
                    if o.get("type") in ("done", "error"):
                        return o
            finally:
                self.busy = None


_W: Worker | None = None


def worker(root: Path) -> Worker:
    global _W
    if _W is None:
        _W = Worker(lab_dir(root) / "worker.log")
    return _W


def stream(root: Path, req: dict, cb) -> dict:
    """요청 하나를 실시간으로 -- 줄마다 `cb(글자)`.  끝나면 index.jsonl 에 메타 한 줄."""
    d = lab_dir(root)
    req = dict(req, out_dir=str(d))
    last = worker(root).stream(req, lambda ln, o: cb(ln))
    if last.get("type") == "done":
        m = dict(last["meta"])
        m.pop("cells", None)                         # 격자 칸은 기록 파일에만 (목록 줄을 가볍게)
        with open(d / "index.jsonl", "a", encoding="utf-8") as f:
            for mm in list(last.get("more") or []) + [m]:      # 상대 여럿 바둑판이면 앞 상대들 기록부터
                f.write(json.dumps({k: v for k, v in mm.items() if k != "cells"}, ensure_ascii=False) + "\n")
    return last


def nn(root: Path, eid: str, k: int, f: int, all_: bool = False) -> dict:
    """실험 탭 "신경망" -- 기록 판 하나 · 프레임 하나의 우리 정책망 안 (`sim_worker.run_nn`).  목록에는 안 남긴다."""
    if not re.fullmatch(r"[0-9]{1,6}", eid or ""):
        return dict(error="잘못된 번호")
    req = dict(kind="nn", id=int(eid), k=int(k), f=int(f), all=bool(all_), out_dir=str(lab_dir(root)))
    last = worker(root).stream(req, lambda ln, o: None)
    if last.get("type") == "done":
        return last["meta"]
    return dict(error=last.get("error") or "실패")


def listing(root: Path) -> list[dict]:
    f = lab_dir(root) / "index.jsonl"
    rows = []
    try:
        for ln in f.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    except OSError:
        pass
    seen = {}
    for r in rows:                                    # 같은 id 는 마지막 줄 (이름 고침)
        seen[r.get("id")] = r
    return sorted(seen.values(), key=lambda r: int(r.get("no") or 0), reverse=True)


def get(root: Path, eid: str) -> dict | None:
    """판 번호 ("12" 또는 "0012") -> 기록."""
    if not re.fullmatch(r"[0-9]{1,6}", eid or ""):
        return None
    eid = f"{int(eid):04d}"
    f = lab_dir(root) / f"{eid}.json"
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "report" not in rec.get("meta", {}) and "frames" in rec:          # 리포트 전 기록 -- 불러올 때 만들어 붙인다 (파일은 그대로)
        try:
            import sim_report
            rec["meta"]["report"] = sim_report.analyze(rec["frames"])
        except Exception as e:                       # noqa: BLE001
            rec["meta"]["report"] = dict(error=f"{type(e).__name__}: {e}", items=[])
    return rec


_NPZ: dict = {}          # 격자 npz -- 마지막 하나만 메모리에 (칸을 누를 때마다 다시 풀지 않게)


def cell(root: Path, eid: str, k: int) -> dict | None:
    """격자 기록의 판 하나 -> {meta, frames} (numpy 만 -- 뷰어 서버에 torch 를 올리지 않는다)."""
    if not re.fullmatch(r"[0-9]{1,6}", eid or ""):
        return None
    eid = f"{int(eid):04d}"
    import numpy as np
    import sim_report
    d = lab_dir(root)
    try:
        rec = json.loads((d / f"{eid}.json").read_text(encoding="utf-8"))
        if _NPZ.get("id") != eid:
            z = np.load(d / f"{eid}.npz")
            _NPZ.clear()
            _NPZ.update(id=eid, z={k_: z[k_] for k_ in ("S", "health", "act", "wez", "L", "off") if k_ in z.files})
        return sim_report.grid_cell(rec, _NPZ["z"], int(k))
    except (OSError, KeyError, IndexError, ValueError):
        return None

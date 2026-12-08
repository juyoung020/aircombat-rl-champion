"""관측 설정 요약 (뷰어 "관측 설정" 패널, /api/obs?run=<실행>) -- 12-03 사용자 "관측 항도 요약해서 표시하게끔 뷰어에서".

실행 기록 `run.json` 의 관측 판 (`obs_version`) · 칸 수로 관측 모듈 (`student/my_observation_v*.py`) 의 칸 묶음을 꺼내 보여 준다:
묶음마다 칸 범위 · 이름, 정책망에서 가린 칸 (학습 스크립트의 `AIRCOMBAT_OBS_DROP` json -- 실행 묶음 폴더의 train.sh 에서 찾는다),
가치망만 보는 특권 칸.  관측 모듈은 이름표만 읽는다 (관측을 만들지 않는다).
"""
from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

_STUDENT = Path(__file__).resolve().parents[1]
_CACHE: dict = {}


def _mod(v: int):
    if str(_STUDENT) not in sys.path:
        sys.path.insert(0, str(_STUDENT))
    return importlib.import_module(f"my_observation_v{v}")


def _groups(v: int) -> list[tuple[str, tuple]]:
    """관측 판 -> [(묶음 이름, 칸 이름들)] (순서 = 관측 인덱스)."""
    if v in (9, 10, 11, 12, 13):
        V9 = _mod(9)
        g = [(n, tuple(ns)) for n, ns in V9.GROUPS]
        if v == 10:                                    # 판 9 관측 x 4 프레임 [t-3 | t-2 | t-1 | t]
            return [(f"{n} (t-{3 - k})" if k < 3 else f"{n} (지금)", ns) for k in range(4) for n, ns in g]
        if v in (11, 12, 13):
            g.append(("고도 · 경계 · 상대 명령 시차 (판 11)", tuple(_mod(11).EXTRA)))
        if v == 13:
            g.append(("대회 출발 (판 13)", tuple(_mod(13).EXTRA)))
        return g
    m = _mod(v)
    return [(f"판 {v}", tuple(m.NAMES))]


def _drop(d: Path) -> tuple[list[int], str]:
    """실행 묶음 폴더의 train.sh 에서 `AIRCOMBAT_OBS_DROP=<json>` -> (가린 칸 번호, 까닭)."""
    sh = d.parent / "train.sh"
    if not sh.exists():
        return [], ""
    m = re.search(r"^export AIRCOMBAT_OBS_DROP=(\S+)", sh.read_text(encoding="utf-8", errors="replace"), re.M)
    if not m:
        return [], ""
    p = Path(m.group(1).strip("'\"").replace("/c/", "C:/", 1) if m.group(1).startswith("/c/") else m.group(1).strip("'\""))
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        return [int(x) for x in j.get("drop", [])], str(j.get("_why", ""))
    except (OSError, ValueError):
        return [], ""


def get(d: Path) -> dict:
    f = d / "run.json"
    if not f.exists():
        return dict(ok=False, error="run.json 없음")
    meta = json.loads(f.read_text(encoding="utf-8"))
    v = int(meta.get("obs_version") or 0)
    sh = d.parent / "train.sh"
    ck = (f.stat().st_mtime, sh.stat().st_mtime if sh.exists() else 0)
    if _CACHE.get(str(d), (None,))[0] == ck:
        return _CACHE[str(d)][1]
    try:
        groups = _groups(v)
    except (ImportError, AttributeError) as e:
        return dict(ok=False, error=f"관측 판 {v} 이름표를 못 읽음: {e}")
    drop, why = _drop(d)
    rows, i = [], 0
    for name, ns in groups:
        cells = [dict(i=i + k, n=n, drop=(i + k) in drop) for k, n in enumerate(ns)]
        rows.append(dict(group=name, lo=i, hi=i + len(ns) - 1, n=len(ns), cells=cells, dropped=sum(c["drop"] for c in cells)))
        i += len(ns)
    priv = []
    try:
        priv = list(_mod(9).PRIV_NAMES) if v >= 9 else []
    except (ImportError, AttributeError):
        pass
    names = [c["n"] for r in rows for c in r["cells"]]
    res = dict(ok=True, run=d.name, version=v, obs_dim=meta.get("obs_dim"), frame_stack=meta.get("frame_stack", 1),
               priv_dim=meta.get("priv_dim"), policy_obs_dim=meta.get("policy_obs_dim"), total=len(names),
               match=(meta.get("obs_dim") in (None, len(names))), rows=rows, priv=priv,
               drop=[dict(i=k, n=names[k] if k < len(names) else "?") for k in drop], drop_why=why,
               policy=meta.get("policy", ""))
    _CACHE[str(d)] = (ck, res)
    return res

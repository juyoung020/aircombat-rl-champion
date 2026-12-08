"""보상 설정 요약 (뷰어 "보상 설정" 패널, /api/reward?run=<실행>) -- 12-03 사용자 "리워드가 어떻게 돼 있어? 뷰어에 현재 리워드 설정 요약표".

실행이 실제로 쓰는 보상 파일을 그 실행의 가장 최근 학습 로그 (`<runs>/train_*.log`, 없으면 `<runs>/<실행>/*.log`) 의
`보상 플러그인 -- <경로>` 줄에서 찾는다 -- 가중치는 같은 폴더의 `reward.yaml`, 결과 · 모양 항 상수는 플러그인 파일의
`이름 = 값` 줄 (읽기만, 실행하지 않는다).  규칙 (도주 · 판정 · 출발) 은 로그의 `규칙:` 줄 그대로.

돌려주는 것: files (경로 · 수정 시각) · weights (reward.yaml) · rows (요약표: 언제 · 항목 · 값 · 설명) · off (0 인 모양 항) ·
consts (플러그인의 W_* · K_* 상수 전부) · rules (규칙 줄) · note.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

_CACHE: dict = {}

#: 플러그인 모양 항 (값이 0 이면 꺼짐) -- 이름 -> 설명
SHAPE = {
    "K_AIM": "선착 조준 잠재 함수 (4 km 안 먼저 겨누기)",
    "K_LOW": "아래로 들어가기 잠재 함수 (진입 때 상대보다 낮게)",
    "K_RE": "싸움 거리 잠재 함수 (아직 못 앞섬)",
    "K_KEEP": "싸움 거리 잠재 함수 (앞섬)",
    "K_TAIL": "꼬리 좁히기 잠재 함수 (못 앞설 때)",
    "K_TAIL_LEAD": "꼬리 좁히기 잠재 함수 (앞설 때)",
    "W_FLOOR": "바닥 여유 (3 초 뒤 예측 고도 19,300 ft 아래 감점)",
    "W_FLEE": "일직선 도주 판정승 감점 (옛 11-24 규칙)",
    # 판 21 쫓김 항 (리눅스 s68ac_ahead · 이 PC s68ae)
    "K_D_LT": "쫓김: 리드턴 성공 (판당 한 번)",
    "K_D_SIX": "쫓김: 적 뒤로 가기 (판당 한 번)",
    "K_D_BEHIND": "쫓김: 상대 뒤 머물기 (스텝마다)",
    "K_D_REV": "쫓김: 공격 자리 꼬리 잡기 (스텝마다)",
    "K_D_TURN": "쫓김: 상대 쪽 선회율 (스텝마다)",
    "K_D_ASP": "쫓김: 꼬리 각 옆으로 (스텝마다)",
    "K_D_DIVE": "쫓김: 하강 선회 (스텝마다)",
    "K_D_OPEN": "쫓김: 달아나기 감점",
    "K_D_ACC": "쫓김: 가속해 벌리기",
    "K_D_SPD": "쫓김: 과뱅크 속도 창 470 ~ 500 kt",
    "K_D_OVB": "쫓김: 과뱅크 100 도 넘김",
    "K_D_BANK": "쫓김: 과뱅크 길잡이 (뱅크 70 -> 105 도)",
    "K_D_SINK": "쫓김: 하강률",
    "K_D_ROLL": "쫓김: 롤 속도",
    "K_D_CORNER": "쫓김: 코너 속도 띠 500 kt",
    "K_BRAKE": "쫓김: 감속",
    "R_SEQ": "쫓김: 과뱅크 답지 5 단계",
}


def _num(s: str):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return None


def _plugin_consts(text: str) -> dict:
    """`A = 1.0` · `A, B = 0.0, 2.0` 꼴 (맨 앞 대문자 이름) 만 -- 수식 · 함수 호출은 건너뛴다."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Z][A-Z0-9_]*(?:\s*,\s*[A-Z][A-Z0-9_]*)*)\s*=\s*([^#]+?)\s*(?:#.*)?$", line)
        if not m:
            continue
        names = [x.strip() for x in m.group(1).split(",")]
        vals = [x.strip() for x in m.group(2).split(",")]
        if len(names) != len(vals):
            continue
        for n, v in zip(names, vals):
            x = _num(v)
            if x is not None:
                out[n] = x
    return out


def _yaml_weights(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([-+0-9.eE]+)\s*(?:#.*)?$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def _latest_log(d: Path) -> Path | None:
    logs = sorted(d.parent.glob("train_*.log"), key=lambda f: f.stat().st_mtime)
    if not logs:
        logs = sorted(d.glob("*.log"), key=lambda f: f.stat().st_mtime)
    return logs[-1] if logs else None


def _fmt(x: float) -> str:
    return f"{x:+.2f}".rstrip("0").rstrip(".") if x != 0 else "0"


def get(d: Path) -> dict:
    log = _latest_log(d)
    if log is None:
        return dict(ok=False, error="학습 로그 없음")
    key = (str(log), log.stat().st_mtime if log.stat().st_size < 4 << 20 else log.stat().st_size >> 20)
    head = log.read_text(encoding="utf-8", errors="replace")[:200_000]
    m = re.search(r"보상 플러그인 -- (\S+)", head)
    plug = Path(m.group(1)) if m else None
    rules = re.search(r"규칙: ([^\n]+)", head)
    if plug is None or not plug.exists():
        return dict(ok=False, error=f"보상 플러그인 경로를 로그에서 못 찾음 ({log.name})")
    yml = plug.parent / "reward.yaml"
    ck = (key, plug.stat().st_mtime, yml.stat().st_mtime if yml.exists() else 0,
          (plug.parent / "off.txt").stat().st_mtime if (plug.parent / "off.txt").exists() else 0)
    if _CACHE.get(str(d), (None,))[0] == ck:
        return _CACHE[str(d)][1]
    w = _yaml_weights(yml.read_text(encoding="utf-8", errors="replace")) if yml.exists() else {}
    ptxt = plug.read_text(encoding="utf-8", errors="replace")
    c = _plugin_consts(ptxt)
    # 판 21 이후: 플러그인 옆 off.txt 에 적은 상수는 0 으로 (플러그인 `_apply_off` 와 같은 규칙) -- 원래 값만 보면 뗀 항이 켜진 것처럼 보인다
    offf = plug.parent / "off.txt"
    offed = []
    if offf.exists():
        for line in offf.read_text(encoding="utf-8", errors="replace").splitlines():
            nm = line.split("#", 1)[0].strip()
            if nm:
                offed.append(nm)
                c[nm] = 0.0
    seq = re.search(r"^R_SEQ\s*=\s*\(([^)]*)\)", ptxt, re.M)
    if seq:
        vals = [x for x in (_num(v) for v in seq.group(1).split(",")) if x is not None]
        c["R_SEQ"] = 0.0 if "R_SEQ" in offed else float(sum(vals))
    doc = re.match(r'\s*"""(.*?)"""', ptxt, re.S)
    wl, pg = w.get("win_loss", 1.0), w.get("plugin", 1.0)
    dd, dt = w.get("damage_dealt", 0.0), w.get("damage_taken", 0.0)
    kb, tw, dr = c.get("W_KILL_BONUS", 0.0), c.get("W_TIMEOUT_WIN", 0.0), c.get("W_DRAW", 0.0)
    rows = [
        ["판 끝", "격추승 (상대 고도 실격 · 도주 실격승 포함)", _fmt(wl + pg * kb), f"승패 +{wl:g} + 격추 가점 {pg * kb:g} (W_KILL_BONUS)"],
        ["판 끝", "체력 판정승 (120 초, 체력 차 > 0.02)", _fmt(wl - pg * tw), f"승패 +{wl:g} - {pg * tw:g} (W_TIMEOUT_WIN)"],
        ["판 끝", "무승부 (동시 격추 · 체력 차 0.02 이하)", _fmt(-pg * dr), f"W_DRAW {dr:g}"],
        ["판 끝", "패배 (격추 · 고도 실격 · 도주 실격 · 판정패)", _fmt(-wl), f"승패 -{wl:g}"],
        ["스텝마다", "타격 (상대 체력을 깎은 만큼)", f"+{dd:g} x 깎은 체력", "격추 한 번 (체력 1 -> 0) 이면 합 +%g" % dd],
        ["스텝마다", "피격 (내 체력이 깎인 만큼)", f"-{dt:g} x 깎인 체력", (f"타격의 1/{dd / dt:g}" if dt else "꺼짐")],
    ]
    off = [[k, SHAPE[k]] for k in SHAPE if k in c and c[k] == 0.0]
    on = [[k, SHAPE[k], c[k]] for k in SHAPE if k in c and c[k] != 0.0]
    res = dict(ok=True, run=d.name,
               files=dict(log=str(log).replace("\\", "/"), reward_yaml=str(yml).replace("\\", "/"), plugin=str(plug).replace("\\", "/"),
                          plugin_mtime=time.strftime("%m-%d %H:%M", time.localtime(plug.stat().st_mtime))),
               weights=w, rows=rows, off=off, on=on,
               consts={k: v for k, v in c.items() if re.match(r"^[WK]_", k)},
               rules=rules.group(1).strip() if rules else "",
               note=(doc.group(1).strip().splitlines()[0] if doc else ""), offed=offed)
    _CACHE[str(d)] = (ck, res)
    return res

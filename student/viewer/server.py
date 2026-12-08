"""학습 뷰어 서버 -- 기록 폴더를 읽어 브라우저에 넘긴다.

    python student/viewer/server.py --port 7800

표준 라이브러리만 쓴다.  설치할 것이 없어야 학습 도중에 부담 없이 띄운다.
읽기 전용이다 -- 학습이 쓰는 파일을 열어 보기만 한다.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import threading
import mimetypes
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
RUNS = HERE.parent / "runs"

SAFE = re.compile(r"^[\w.=-]+$")        # 실행 이름과 파일 이름에 허용할 글자
MAX_ROWS = 20_000                       # 한 번에 넘길 판 수 상한
FREEZE_N = 40                           # 졸업한 상대를 얼려 보여줄 판 수 (`my_selfplay.WINDOW`)

# -- 착취자를 **별도 실행**으로 보여준다 (2026-09-18) -------------------------
#
# 착취자 넷(`mirror_a`/`mirror_b`/`aggro`/`cautious`, 옛 실행은 press/guard/drain/flank)은
# Main 과 **한 프로세스·한 배치**에서 돈다.
# 폴더도 Main 것 하나뿐이고, 곡선만 `progress_exp_<성향>.json` 으로 갈라 둔다
# (Main 의 `progress.json` 에 섞으면 x 축에 같은 이터 번호가 네 번 들어와 그래프가
# 뒤로 감긴다 -- `gpu/train_gpu.py` 의 `set_logger` 주석).  그래서 뷰어 목록에는
# Main 하나만 떴고 착취자의 엔트로피·손실 곡선을 볼 방법이 없었다.
#
# 🔴 **폴더를 새로 만들지 않는다.**  `runs/` 밑에 착취자 폴더가 생기면
# `latest.txt` 와 `--resume latest` 가 착취자를 Main 으로 착각할 길이 생긴다
# (이 저장소가 그 파일로 두 번 사고를 냈다).  대신 **서버가 파일 규약을 하나 더
# 알고** 가상 실행을 만들어 목록에 끼운다.  학습 쪽은 한 줄도 안 건드리고,
# 지금 도는 실행에도 **재시작 없이** 바로 먹는다.
#
#: 실행 이름 규칙 -- `<Main 실행 이름>-exploiter-<성향>`.
#: 예) `g0probe` + `progress_exp_aggro.json` -> `g0probe-exploiter-aggro`.
#: 어느 Main 에 딸린 것인지가 이름 앞에 그대로 남고, `SAFE` 를 통과하며,
#: 실제 폴더 이름(`g0_20260917-230422` 꼴)과 겹칠 수 없다.
EXP_TAG = "-exploiter-"
#: 착취자 진행 기록 파일 이름.  `gpu/train_gpu.py` 가 쓰는 이름 그대로다.
EXP_FILE = "progress_exp_{}.json"
EXP_GLOB = "progress_exp_*.json"
#: 착취자 **궤적** 폴더 (2026-09-19).  `train_gpu._Episodes.push_exp` 가 쓴다.
#:
#:     runs/<Main>/exp_<성향>/episodes_<성향>.jsonl
#:     runs/<Main>/exp_<성향>/replays/ep_<성향>_<번호>_<결과>.json
#:
#: 🔴 **Main 폴더의 `episodes_*.jsonl` 옆에 두지 않는다.**  `_runs` 가 그 glob 으로
#: Main 의 판 수를 세므로 같은 자리에 두면 Main 집계가 조용히 오염된다.  하위
#: 폴더라 그 glob 에 안 걸리고, 파일 이름에도 성향이 박혀 있어 파일 하나만 떠
#: 있어도 어느 실행 것인지 알 수 있다.
EXP_DIR = "exp_{}"

# -- `labs` -- 실험용 세 번째 갈래  (2026-09-19) ------------------------------
#
# 선회 훈련처럼 **본학습이 아닌 실험 정책**이 들어가는 자리다.  규약은 하나뿐이다:
#
#     student/runs/labs/<이름>/       <- 이 폴더가 실험 실행 하나
#
# 안에 드는 것은 **평범한 실행 폴더와 똑같다** (`run.json` · `progress.json` ·
# `replays/ep_*.json` · `episodes_*.jsonl`).  전부 선택이고, 있는 것만 화면에 뜬다.
# 자세한 규약은 `student/viewer/README.md` 의 "labs" 절에 있다.
#
# 🔴 **`runs/` 바로 밑에 실험 폴더를 두지 않는다.**  그러면 `latest.txt` 와
# `--resume latest` 가 실험을 본학습으로 착각할 길이 생긴다 (이 저장소가 그
# 파일로 두 번 사고를 냈다).  `runs/labs` 라는 **이름 하나만** 예약하고,
# 그 밑은 뷰어만 본다 -- 학습 코드는 한 줄도 안 건드린다.
LABS_DIR = "labs"
#: 가상 실행 이름 앞머리.  `labs/`(슬래시)는 `SAFE` 를 못 지나므로 `-` 를 쓴다.
LAB_TAG = "labs-"


#: `_lines` 캐시.  경로 -> [읽은 바이트, 센 줄 수].  판 기록은 뒤에 붙기만 하므로
#: 늘어난 바이트만 센다 (전에는 `/api/runs` 마다 9 만 줄을 처음부터 셌다).
_LINES_CACHE: dict[str, list] = {}


def _lines(path: Path) -> int:
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    key = str(path)
    with _JSONL_LOCK:
        ent = _LINES_CACHE.get(key)
        if ent is None or size < ent[0]:
            ent = [0, 0]
            _LINES_CACHE[key] = ent
        if size > ent[0]:
            with path.open("rb") as f:
                f.seek(ent[0])
                chunk = f.read(size - ent[0])
            cut = chunk.rfind(b"\n")
            if cut >= 0:
                ent[1] += sum(1 for ln in chunk[:cut + 1].split(b"\n") if ln.strip())
                ent[0] += cut + 1
        return ent[1]


def _first_ts(paths: list[Path]) -> float | None:
    """기록에 남은 **가장 이른 시각**.  판 기록 첫 줄의 `ts` 다.  없으면 None.

    🔴 경과 시간의 하한이다.  `run.json` 의 `started` 는 **재개할 때마다 다시
    쓰이므로** 그것만 쓰면 19 억 스텝짜리 실행이 "2 분 0 초" 로 뜬다 (실측).
    화면(`app.js elapsed`)은 판 기록에서 이 값을 직접 꺼내 쓰고 있었는데,
    **착취자 가상 실행에는 판 기록이 없어** 거기서만 다시 "이번 구간" 으로
    쪼그라들었다 (Main 18h 11m <-> 같은 프로세스의 착취자 15m 17s).  그래서
    서버가 실행 줄에 같이 실어 보낸다 -- 착취자는 Main 것을 빌려 쓴다.

    첫 줄만 읽는다.  파일이 수 MB 라도 비용이 없다.
    """
    for f in paths:
        try:
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    ts = json.loads(line).get("ts")
                    return float(ts) if ts else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def _progress_stat(path: Path) -> dict:
    """`progress.json` 을 한 번 훑어 **줄 수 · 살아남은 이터 수 · 누적 스텝**을 낸다.

    세 수가 다르다.  이어받기가 체크포인트로 되감으면 그 뒤에 찍힌 줄들은
    **버려진 일**인데 파일에는 그대로 남는다 -- `runs/g0probe` 는 이터가
    225 -> 1, 31 -> 1, 19 -> 1 로 세 번 되감겼고 그런 줄이 15 개 있다.

      rows   파일 줄 수 (되감긴 줄 포함)
      iters  되감긴 줄을 걷어낸 수.  `time/total_timesteps` 가 **단조 증가하도록**
             뒤에서 덮어쓰는 규칙으로 센다.  이 수 x 롤아웃 = `steps` 가 맞는다.
      steps  마지막 줄의 `time/total_timesteps` -- 학습기가 직접 센 누적 스텝.
             화면의 진행도는 반드시 이 값으로 그려야 한다.  `줄 수 x 롤아웃` 로
             잡으면 되감긴 줄만큼 부풀고 롤아웃이 바뀐 구간에서 또 어긋난다
             (실측 2,558,121,984 vs 진짜 1,933,780,992 -- 32 % 과대).
      drop   걷어낸 줄 수.  0 이 아니면 화면에 그렇게 적는다.
    """
    out = dict(rows=0, iters=0, steps=None, drop=0)
    if not path.exists():
        return out
    kept: list[float] = []
    rows = 0
    # `_jsonl` 캐시를 거친다 -- 새로 붙은 줄만 해석하므로 3 만 줄 파일도 수 ms 다
    # (전에는 `/api/runs` 마다 처음부터 `json.loads` 를 3 만 번 돌려 0.33 s 였다).
    for r in _jsonl(path):
        rows += 1
        ts = r.get("time/total_timesteps")
        if ts is None:
            kept.append(kept[-1] if kept else 0)
            continue
        while kept and kept[-1] >= ts:
            kept.pop()
            out["drop"] += 1
        kept.append(ts)
    out["rows"] = rows
    out["iters"] = len(kept)
    out["steps"] = kept[-1] if kept else None
    return out


# pid 가 없는 실행(옛 기록)의 폴백.  `train.py` 는 25,000 스텝마다 val 30 판을
# 도는데 그 동안 기록이 멈춘다 -- 실측 84.3 / 85.9 / 74.7 초였다.  180 초면
# 그 공백은 넘기고 끝난 실행은 3 분 안에 "종료" 로 간다.
LIVE_S = 180.0


def _alive(pid) -> bool | None:
    """그 프로세스가 아직 도는가.  모르면 `None` (pid 없는 옛 실행)."""
    if not pid:
        return None
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
        except (OSError, ValueError):
            return False
        return True
    # 윈도우.  psutil 없이 커널에 직접 묻는다 -- 표준 라이브러리만 쓴다는 규칙.
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259        # STILL_ACTIVE


def _meta(d: Path) -> dict:
    f = d / "run.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


#: 결정 주기 [Hz] 의 **폴백**.  `aircombat_gym` 과 GPU 엔진이 둘 다 20 Hz 다.
#: 지금 실행의 값은 `run.json` 의 `decision_hz` 에서 읽는다 -- 화면이 쓰는 수를
#: 여기 박아 두면 엔진이 바뀌었을 때 조용히 어긋난다.  옛 실행에는 그 칸이 없어
#: 이 값을 쓴다 (그때는 실제로 20 Hz 였다).
DECISION_HZ = 20.0


def _first_ep_it(meta: dict) -> int | None:
    """첫 판이 끝나는 이터.  못 구하면 None.

    **빈 그래프와 고장 난 그래프를 구분하려고** 싣는다.  판 기록으로 그리는
    그래프는 첫 판이 끝나기 전까지 아무것도 못 그리는데, GPU 경로에서는 그
    구간이 꽤 길다 -- 환경이 많아도 한 판의 **길이**는 안 줄기 때문이다.
    `t_max` 200 초면 판 하나가 4,000 스텝이고 `n_steps` 64 면 **63 이터**라,
    8 분 동안 화면이 비어 있다.  그것을 배선 고장으로 읽으면 멀쩡한 실행을
    멈추게 된다 (실제로 그렇게 의심받았다).

    스폰이 동기화돼 있어 판이 **한꺼번에** 끝나므로 이 값은 꽤 정확하다.
    """
    t_max, n_steps = meta.get("t_max"), meta.get("n_steps")
    if not t_max or not n_steps:
        return None
    hz = float(meta.get("decision_hz") or DECISION_HZ)
    return -(-int(t_max * hz) // int(n_steps))              # 올림


def _exp_traits(d: Path) -> list[str]:
    """이 실행 폴더에 진행 기록이 남은 착취자 성향들.  없으면 빈 목록."""
    out = []
    for f in sorted(d.glob(EXP_GLOB)):
        nm = f.stem[len("progress_exp_"):]
        if nm and SAFE.match(nm):
            out.append(nm)
    return out


def _exp_split(root: Path, name: str):
    """가상 실행 이름 -> `(Main 폴더, 성향)`.  착취자 이름이 아니면 `None`.

    이름 규칙은 `EXP_TAG` 를 봐라.  **파일이 실제로 있을 때만** 받아 준다 --
    없는 성향을 받아 주면 빈 실행이 목록 밖에서 열린다.
    """
    if not name or EXP_TAG not in name:
        return None
    main, _, trait = name.partition(EXP_TAG)
    if not (SAFE.match(main) and SAFE.match(trait)):
        return None
    d = root / main
    if not d.is_dir():
        return None
    # 🔴 **곡선이 없어도 궤적만 있으면 받는다** (2026-09-19).  둘은 다른 파일이고
    # 다른 시점에 생긴다 -- 궤적만 있는 실행을 거절하면 `labs` 처럼 목록 밖에서만
    # 열리는 실행이 된다.
    if ((d / EXP_FILE.format(trait)).is_file()
            or (d / EXP_DIR.format(trait)).is_dir()):
        return d, trait
    return None


def _exp_replay_dir(d: Path, trait: str) -> Path:
    """착취자 궤적 폴더.  없을 수도 있다 (옛 실행)."""
    return d / EXP_DIR.format(trait) / "replays"


def _exp_eps(d: Path, trait: str) -> list[dict]:
    """착취자 판 기록 줄.  **Main 의 `episodes_*.jsonl` 과 다른 파일이다.**

    궤적에 상대·결과·리턴을 붙이는 용도로만 쓴다.  Main 의 집계에는 한 줄도
    안 들어간다 (`/api/episodes` 는 착취자에게 여전히 빈 목록을 준다).
    """
    return _jsonl(d / EXP_DIR.format(trait) / f"episodes_{trait}.jsonl")


def _lab_dir(root: Path, name: str):
    """`labs-<이름>` -> `runs/labs/<이름>`.  실험 실행이 아니면 `None`.

    **폴더가 실제로 있을 때만** 받는다 -- 없는 이름을 받아 주면 목록 밖에서
    빈 실행이 열린다 (`_exp_split` 과 같은 규칙).
    """
    if not name or not name.startswith(LAB_TAG):
        return None
    sub = name[len(LAB_TAG):]
    if not sub or not SAFE.match(sub):
        return None
    d = root / LABS_DIR / sub
    return d if d.is_dir() else None


#: `_main_axis` 결과 캐시.  경로 -> (mtime, size, 결과).  `progress.json` 은 6 MB 가
#: 넘어 3 초 폴링마다 다시 읽으면 아깝다.  파일이 자라면 자동으로 무효가 된다.
_AXIS_CACHE: dict[str, tuple] = {}


def _main_axis(path: Path) -> tuple[dict, dict, int]:
    """Main 진행 기록의 **화면 이터 축**.  `(자리, 누적스텝, 줄 수)`.

    뷰어의 이터 축은 `time/iterations` 가 아니라 **되감긴 줄을 걷어낸 뒤의 줄
    번호**다 (`_progress_stat` 과 `app.js cleanUps` 가 같은 규칙을 쓴다).  재개가
    체크포인트로 되감으면 같은 `time/iterations` 가 두 번 찍히기 때문이다
    (`runs/g0probe` 는 4,516 번까지 찍혔는데 살아남은 줄은 4,470 개다).

    그래서 착취자 곡선을 얹으려면 `time/iterations` -> **살아남은 줄 번호**로
    옮겨야 한다.  그 표가 `자리` 다.  `누적스텝` 은 같은 줄의
    `time/total_timesteps` -- 착취자 파일에는 그 칸이 없어 이걸 빌려 쓴다.
    """
    try:
        st = path.stat()
        key = (st.st_mtime, st.st_size)
    except OSError:
        return {}, {}, 0
    hit = _AXIS_CACHE.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    kept: list[tuple] = []                 # (time/iterations, total_timesteps)
    for r in _jsonl(path):                 # 캐시를 거친다 (새 줄만 읽는다)
        ts = r.get("time/total_timesteps")
        if ts is None:
            kept.append((r.get("time/iterations"), kept[-1][1] if kept else 0))
            continue
        while kept and kept[-1][1] >= ts:
            kept.pop()                     # 되감긴 줄 -- 그 구간의 일은 버려졌다
        kept.append((r.get("time/iterations"), ts))
    pos, steps = {}, {}
    for j, (it, ts) in enumerate(kept):
        if it is None:
            continue
        pos[int(it)] = j                   # 뒤에 쓴 줄이 이긴다
        steps[int(it)] = ts
    got = (pos, steps, len(kept))
    _AXIS_CACHE[str(path)] = (key, got)
    return got


def _exp_to_screen(exp: dict | None, pos: dict) -> dict | None:
    """착취자 전적(`pool_w.json` 의 `exp`)의 **이터 번호를 화면 축으로 옮긴다.**

    🔴 리그가 적는 `main_it` 은 학습 루프의 날것 카운터(`it`)다.  뷰어의 이터
    축은 **되감긴 줄을 걷어낸 줄 번호**라 그만큼 앞서 있다 (실측 날것 4,599
    <-> 화면 4,548, 51 차이 = `rewound`).  그대로 찍으면 "얼린 Main 은 이터
    4,599 것" 이 화면의 지금 이터(4,582)보다 **미래**로 보인다.

    🔴 **Main 화면과 착취자 화면이 같은 수를 써야 한다.**  전에는 착취자 가상
    실행(`_api_exp`)에서만 옮겨서, 같은 얼린 Main 을 Main 화면은 4,599 로
    착취자 화면은 4,548 로 적었다.  그래서 두 경로가 이 함수 하나를 쓴다.

    날것은 `main_it_raw` 로 남긴다 -- 학습 로그와 맞춰 볼 때 그 번호가 있어야 한다.
    자리표에 없으면(방금 찍혀 `progress.json` 에 아직 안 내려온 이터) 날것을 둔다.

    🔴 **`last_reset.it` 도 같이 옮긴다** (2026-09-18).  화면이 "리셋 이후 몇
    이터" 를 세는데, 그 뺄셈의 한쪽(`last_reset.it`)이 날것이고 다른 쪽(지금
    이터)이 화면 축이면 되감긴 줄 수만큼 틀린 값이 나온다.  한 화면 안에서
    두 눈금을 섞지 않는다 -- 이 저장소가 `main_it` 으로 이미 한 번 겪은 자리다.
    """
    if not exp:
        return None
    def _screen(v):
        """날것 이터 -> 화면 이터.  자리표에 없으면 `None`."""
        if v is None:
            return None
        j = pos.get(int(v))
        return None if j is None else j + 1

    out = {}
    for name, one in exp.items():
        if not isinstance(one, dict):
            out[name] = one
            continue
        one = dict(one)
        it = one.get("main_it")
        if it is not None:
            one["main_it_raw"] = it
            j = _screen(it)
            if j is not None:
                one["main_it"] = j
        lr = one.get("last_reset")
        if isinstance(lr, dict):
            lr = dict(lr)
            # `peak_it` 도 같이 옮긴다 -- 툴팁 한 줄 안에 `it` 은 화면 축인데
            # `peak_it` 만 날것이면 그 줄에서 두 눈금이 섞인다.
            for k in ("it", "peak_it"):
                if lr.get(k) is None:
                    continue
                lr[f"{k}_raw"] = lr[k]
                j = _screen(lr[k])
                if j is not None:
                    lr[k] = j
            one["last_reset"] = lr
        out[name] = one
    return out


def _exp_stat(path: Path, pos: dict) -> dict:
    """착취자 진행 기록을 한 번 훑는다.

    Main 과 달리 이 파일에는 `time/total_timesteps` 가 없다.  대신 학습기가
    **Main 과 같은 이터 번호**(`time/iterations` = 루프의 `it`)를 찍어 둔다
    (`gpu/train_gpu.py` 의 `L.model.logger.record("time/iterations", it)`).
    그 번호가 두 곡선을 같은 x 축에 얹을 수 있는 유일한 끈이다.

    이터 번호는 `pos`(= `_main_axis` 의 자리표)로 **화면 이터**로 옮긴다.

      rows   파일 줄 수
      first  기록이 시작된 화면 이터 (착취자가 붙은 시점)
      iters  마지막 화면 이터 -- **줄 수가 아니다.**  착취자는 실행 도중에
             붙으므로 줄 수로 이터를 세면 곡선이 통째로 왼쪽으로 당겨진다.
      own    🔴 **이 착취자가 실제로 배운 이터 수.**  `iters` 는 Main 축 위의
             *자리*이고 이것은 *개수*다 -- 착취자가 이터 4,129 에 붙었으면
             `iters` 는 4,915 인데 `own` 은 791 이다.  화면의 `iteration` 카드가
             큰 숫자로 `iters` 를 적으면 "이 실행이 4,915 이터를 돌았다" 는
             거짓말이 된다.  살아남은 자리를 **중복 없이** 센다 (되감겨 같은
             자리에 두 번 찍힌 줄은 `_exp_rows` 가 뒤엣것으로 덮으므로 하나다).
      drop   Main 쪽에서 되감겨 버려진 이터를 가리키던 줄 수
    """
    out = dict(rows=0, first=None, iters=0, own=0, drop=0)
    seen: set[int] = set()
    for r in _jsonl(path):
        out["rows"] += 1
        it = r.get("time/iterations")
        j = pos.get(int(it)) if it is not None else None
        if j is None:
            out["drop"] += 1
            continue
        seen.add(j)
        out["first"] = j + 1 if out["first"] is None else min(out["first"], j + 1)
        out["iters"] = max(out["iters"], j + 1)
    out["own"] = len(seen)
    return out


def _exp_rows(d: Path, trait: str) -> list[dict]:
    """착취자 진행 기록을 **Main 과 같은 이터 눈금** 위에 올려 돌려준다.

    두 가지를 맞춰 준다.

    1. **자리.**  돌려주는 목록의 `j` 번째가 곧 Main 의 `j` 번째 줄(= 이터 `j+1`)
       이다 -- 착취자가 붙기 전 구간은 빈 `{}` 로 채운다.  뷰어는 이터 축에서
       **줄 번호**를 x 로 쓰므로 (`app.js upSeries`), 331 줄을 그대로 주면 이터
       4,175~4,505 짜리 곡선이 1~331 에 그려져 Main 과 겹쳐 놓으면 거짓말이 된다.
       빈 줄은 값이 없어 점이 안 찍히고 (`isFinite` 로 거른다) 자리만 민다.
    2. **누적 타임스텝.**  착취자 파일에는 없다.  같은 이터의 Main 값을 넣어
       준다 -- 어차피 같은 배치·같은 루프라 두 학습기가 지나온 시각이 같고,
       이 값이 있어야 타임스텝 축과 커서가 Main 과 같은 자리를 가리킨다.

    되감긴 자리는 **뒤에 쓴 줄이 이긴다** (같은 이터 번호를 덮어쓴다).
    """
    pos, steps, _ = _main_axis(d / "progress.json")
    by_j: dict[int, dict] = {}
    for r in _jsonl(d / EXP_FILE.format(trait)):
        it = r.get("time/iterations")
        if it is None:
            continue
        it = int(it)
        j = pos.get(it)
        if j is None:
            continue           # Main 쪽에서 되감겨 버려진 이터 -- 같이 버린다
        r = dict(r)
        if steps.get(it) is not None:
            r["time/total_timesteps"] = steps[it]
        by_j[j] = r
    if not by_j:
        return []
    return [by_j.get(j, {}) for j in range(max(by_j) + 1)]


def _exp_yaml(d: Path) -> Path:
    """착취자 설정 파일 -- **학습이 실제로 쓰는 것** (11-26 사용자 "이름표 자동 갱신").  실행 묶음 폴더의 `train.sh` 에서
    `AIRCOMBAT_EXP_REWARD_FILE=...` 를 읽어 (`$V` 같은 셸 변수는 같은 파일의 `V=...` 로 풀어) 그 파일을 쓴다.
    못 찾으면 실행 묶음 폴더의 `exploiters.yaml` 사본."""
    top = d.parent
    try:
        txt = (top / "train.sh").read_text(encoding="utf-8", errors="replace")
        # 줄 끝 주석 (`V=/c/.../reward_v105   # 11-30 ...`) 도 받는다 -- 못 받으면 `$V` 가 안 풀려 이름표가 자리 이름으로 떴다 (11-30)
        env = {k: v.strip().strip('"') for k, v in re.findall(r"^\s*([A-Za-z_]\w*)=(\S+)\s*(?:#.*)?$", txt, re.M)}
        m = re.search(r"AIRCOMBAT_EXP_REWARD_FILE=(\S+)", txt)
        if m:
            v = m.group(1).strip('"')
            for _ in range(3):
                v = re.sub(r"\$\{?(\w+)\}?", lambda x: env.get(x.group(1), x.group(0)), v)
            if re.match(r"^/([a-zA-Z])/", v):
                v = v[1].upper() + ":" + v[2:]
            f = Path(v)
            if f.is_file():
                return f
    except OSError:
        pass
    return top / "exploiters.yaml"


def _exp_label(d: Path, trait: str) -> str:
    """착취자 화면 이름.  학습이 쓰는 착취자 설정 (`_exp_yaml`) 의 `labels: {자리: 이름}`."""
    f = _exp_yaml(d)
    try:
        import yaml
        lab = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("labels") or {}
        return str(lab.get(trait, trait))
    except Exception:
        return trait


def _exp_hist(d: Path) -> dict:
    """착취자 자리별 이름 이력 `{자리: [[이터, 이름], ...]}` (2026-11-21).

    `exploiters.yaml` 의 `label_history:` (자리 -> [[이터, 이름], ...]) 를 쓰고, 없는 자리는 `labels:` 의
    지금 이름 하나로 채운다.  옛 착취자 사본 (`expsnap_mirror_b@42870`) 은 찍힌 이터의 이름으로 보이게 한다."""
    f = _exp_yaml(d)
    try:
        import yaml
        y = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    out = {str(k): sorted([[int(i), str(n)] for i, n in v]) for k, v in (y.get("label_history") or {}).items()}
    for k, n in (y.get("labels") or {}).items():
        out.setdefault(str(k), [[0, str(n)]])
    return out


def _exp_entry(d: Path, trait: str, meta: dict, main: dict, now: float) -> dict:
    """착취자 가상 실행 한 줄 (`/api/runs`).

    Main 과 **같은 프로세스**라 `pid` 를 Main 것 그대로 둔다 -- 그러면 `_alive`
    가 "학습 중" 배지를 알아서 맞춘다.
    """
    f = d / EXP_FILE.format(trait)
    pos, _steps, _n = _main_axis(d / "progress.json")
    st = _exp_stat(f, pos)
    mtime = f.stat().st_mtime if f.exists() else d.stat().st_mtime
    return dict(
        name=f"{d.name}{EXP_TAG}{trait}",
        # 🔴 뷰어가 이 칸으로 착취자를 알아본다.  Main 실행에는 없다 --
        # 칸을 **더하는** 쪽이라 옛 기록도 옛 뷰어도 안 깨진다.
        kind="exploiter",
        main=d.name, exploiter=trait,
        # 화면 이름 (실행 묶음 폴더의 exploiters.yaml `labels:`) -- 없으면 자리 이름 그대로
        label=_exp_label(d, trait),
        mtime=mtime,
        live=(_alive(meta.get("pid")) is not False) and (now - mtime) < LIVE_S,
        age=round(now - mtime, 1),
        model=meta.get("policy", ""),
        seed=meta.get("seed"),
        started=meta.get("started"),
        # 🔴 **경과 시간의 하한은 Main 것을 빌린다.**  착취자에는 판 기록이 없어
        # 스스로는 `run.json` 의 `started`(= 이번 재개) 밖에 못 잡고, 그러면 같은
        # 프로세스인데 Main 18h 11m / 착취자 15m 17s 로 갈라진다 (실측).
        first_ts=main.get("first_ts"),
        # 진행도는 Main 것을 그대로 쓴다 -- 같은 루프에서 한 발씩 같이 나간다.
        total_steps=meta.get("total_steps"),
        steps=main.get("steps"),
        rollout=main.get("rollout"),
        # 🔴 **판 기록은 없고 궤적은 있다** (2026-09-19).  둘은 다른 문제다:
        # 집계에 쓰는 판 기록(`episodes_*.jsonl`)에서는 착취자를 계속 뺀다 --
        # 보상 함수가 달라 Main 의 `rollout/ep_rew_mean` 이 두 목적함수의 평균이
        # 되기 때문이다.  궤적은 평균에 들어가는 수가 아니라 판 하나를 그대로
        # 되돌려 보는 그림이라, **실행별 폴더**에 따로 쌓아도 Main 은 안 오염된다.
        workers=0, games=0,
        replays=len(list(_exp_replay_dir(d, trait).glob("ep_*.json"))),
        updates=st["iters"],           # 줄 수가 아니라 **마지막 이터 번호**
        # 🔴 **이 착취자가 실제로 배운 이터 수** (`_exp_stat` 의 `own`).
        # `updates` 는 Main 축 위의 자리라 화면이 그것을 "이 실행의 이터" 로
        # 적으면 거짓말이 된다.  카드가 큰 숫자로 쓰는 것은 이 값이다.
        own_iters=st["own"],
        log_rows=st["rows"],
        rewound=st["drop"],
        first_it=st["first"],          # 착취자가 붙은 이터
        # `first_ep_it` 은 "첫 판까지 몇 이터" 안내인데 착취자는 판이 영영 없다.
        # `None` 이라야 뷰어가 그 안내를 안 띄운다.
        first_ep_it=None,
        ent_target=meta.get("exp_ent_target"),
    )


def _run_entry(d: Path, now: float, name: str | None = None,
               kind: str | None = None) -> tuple[dict, dict]:
    """실행 폴더 하나 -> 목록 한 줄.  `(줄, run.json)`.

    `labs` 실행도 **같은 함수**를 쓴다 -- 실험 실행은 "평범한 실행 폴더를
    `runs/labs/` 밑에 둔 것" 이라는 규약이라, 여기서 갈래별로 가르면 그 규약이
    두 벌이 된다.  다른 것은 이름(`labs-<이름>`)과 `kind` 뿐이다.
    """
    eps = sorted(d.glob("episodes_*.jsonl"))
    meta = _meta(d)
    mtime = max((f.stat().st_mtime for f in [*eps, d / "progress.json"]
                 if f.exists()), default=d.stat().st_mtime)
    pg = _progress_stat(d / "progress.json")
    row = dict(
        name=name or d.name,
        mtime=mtime,
        live=(_alive(meta.get("pid")) is not False) and (now - mtime) < LIVE_S,
        age=round(now - mtime, 1),
        model=meta.get("policy", ""),          # 예: PPO 42x4=168->MLP[256, 256](Tanh)->9
        seed=meta.get("seed"),
        started=meta.get("started"),
        # 기록에 남은 가장 이른 시각.  `started` 는 재개마다 다시 쓰이므로
        # 경과 시간은 이 값을 하한으로 잡아야 한다 (`_first_ts`).
        first_ts=_first_ts(eps),
        total_steps=meta.get("total_steps"),
        rollout=((meta.get("n_steps") or 0) * (meta.get("n_runners") or 0)) or None,
        workers=len(eps),
        # `games` 는 **기록에 남은 판 수**다.  진짜로 끝난 판 수가 아니다 --
        # `episodes_*.jsonl` 은 이터당 `--ep-per-iter` 줄로 잘린다.
        games=sum(_lines(f) for f in eps),
        updates=pg["iters"],               # 되감긴 줄을 걷어낸 이터 수
        log_rows=pg["rows"],               # 파일 줄 수 (되감긴 줄 포함)
        rewound=pg["drop"],                # 걷어낸 줄 수
        steps=pg["steps"],                 # 학습기가 센 누적 타임스텝
        replays=len(list((d / "replays").glob("ep_*.json"))),
        first_ep_it=_first_ep_it(meta),
    )
    if kind:
        row["kind"] = kind
    return row, meta


def _labs(root: Path, now: float) -> list[dict]:
    """`runs/labs/` 밑의 실험 실행들.  폴더가 없으면 빈 목록이다.

    🔴 **없으면 없는 대로 둔다.**  기존 실험 산출물(`gpu/pk_net_*.pt` 등)을
    여기로 옮기지 않는다 -- 규약만 있고 맞는 것이 있으면 뜬다.
    """
    base = root / LABS_DIR
    out = []
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if not d.is_dir() or not SAFE.match(d.name):
            continue
        row, meta = _run_entry(d, now, name=f"{LAB_TAG}{d.name}", kind="lab")
        row["lab"] = d.name
        # 🔴 **"학습 중" 배지는 pid 가 있을 때만** (2026-09-19).  본학습은 pid 가
        # 없으면 "최근에 파일이 바뀌었다" 로 대신 판정하는데(`LIVE_S`), 실험
        # 산출물은 스크립트가 한 번에 떨구고 끝나는 것이 보통이라 그 규칙이면
        # **방금 만든 폴더가 전부 "training"** 으로 뜬다 (실측).  돌고 있다고
        # 말하려면 `run.json` 에 `pid` 를 적으면 된다 -- 규약에 있다.
        row["live"] = bool(meta.get("pid")) and row["live"]
        out.append(row)
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def _runs(root: Path) -> list[dict]:
    """실행 목록.  최근 것이 앞.

    모델 이름과 "학습 중" 여부를 같이 실어 보낸다.  뷰어가 실행마다 run.json 을
    따로 부르지 않아도 되고, live 판정은 서버 시계로 해야 브라우저 시계와
    어긋나지 않는다.
    """
    now = time.time()
    out = []
    kids: dict[str, list[dict]] = {}          # Main 이름 -> 착취자 가상 실행들
    for d in root.iterdir() if root.exists() else []:
        if not d.is_dir() or d.name == LABS_DIR:
            continue                          # `labs` 는 실행이 아니라 **갈래**다
        # 실행 폴더만 (`run.json` 이나 `progress.json` 이 있는 것).  실행 묶음 폴더에 같이 있는
        # `snaps` (검증 스냅샷) · `__pycache__` · 옛 기록 폴더가 "학습 중" 실행처럼 뜨던 것을 거른다.
        if not ((d / "run.json").exists() or (d / "progress.json").exists()):
            continue
        row, meta = _run_entry(d, now)
        out.append(row)
        kids[d.name] = [_exp_entry(d, t, meta, row, now) for t in _exp_traits(d)]
    out.sort(key=lambda r: r["mtime"], reverse=True)
    # 🔴 착취자는 **자기 Main 바로 뒤**에 끼운다.  mtime 으로 같이 정렬하면
    # 착취자가 Main 보다 앞에 설 수 있고, 그러면 뷰어의 "학습 중인 실행을 따라가기"
    # 가 Main 대신 착취자를 집는다 (`app.js refreshRuns`).  Main 이 기본 선택에서
    # 밀리면 안 된다.
    grouped = []
    for r in out:
        grouped.append(r)
        grouped += kids.get(r["name"], [])
    # 🔴 **실험(`labs`)은 맨 뒤다.**  본학습 목록 사이에 끼면 `latest.txt` 를
    # 고르는 자리(`_latest`)와 화면의 기본 선택이 실험으로 갈 수 있다.
    return grouped + _labs(root, now)


def _latest(root: Path) -> str | None:
    """기본으로 열 실행.

    `latest.txt` 를 쓰되, 그 실행에 아직 아무 기록도 없으면(학습을 막 시작해
    판이 하나도 안 끝난 경우) 데이터가 있는 최신 실행을 대신 고른다.  안 그러면
    뷰어가 빈 화면으로 열린다.
    """
    # 🔴 **착취자·실험 가상 실행은 기본 선택 후보가 아니다.**  착취자는 Main 과
    # 같은 프로세스를 따라 "학습 중" 으로 뜨고 이터도 같아서, 거르지 않으면 기본
    # 화면이 착취자로 열릴 수 있다.  실험(`labs`)은 본학습이 아니다.
    # 화면이 처음 여는 것은 언제나 Main 이어야 한다.
    got = [r for r in _runs(root) if r.get("kind") not in ("exploiter", "lab")]
    if not got:
        return None
    # 끝난 판이 있는 실행 > 업데이트만 있는 실행 > 나머지.  같은 등급 안에서는
    # `latest.txt` 를 존중하고, 없으면 최신 것.
    best = ([r for r in got if r["games"]]
            or [r for r in got if r["updates"]]
            or got)
    names = {r["name"] for r in best}

    f = root / "latest.txt"
    if f.exists() and f.read_text(encoding="utf-8").strip() in names:
        return f.read_text(encoding="utf-8").strip()
    return best[0]["name"]


#: `_jsonl` 캐시.  경로 -> [읽은 바이트, 줄들].  기록 파일은 **뒤에 붙기만** 하므로
#: 새로 붙은 바이트만 읽는다.  전에는 요청마다 34 MB `progress.json` 을 처음부터
#: 다시 읽어, 3 초 폴링이 겹치면 `/api/runs` 가 5~35 초씩 밀렸다 (2026-09-21 실측).
_JSONL_CACHE: dict[str, list] = {}
_JSONL_LOCK = threading.Lock()


def _parse_lines(buf: bytes, out: list) -> None:
    for line in buf.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue          # 쓰는 중이던 줄 -- 그 줄만 버린다


#: 한 시간마다 도는 검증 결과 (`hunt/eval_run.sh` 가 `<실행 폴더 묶음>/eval.txt` 에 쌓는다).
_EVAL_HEAD = re.compile(r"^### (\S+)\s+\((.+)\)")
_EVAL_ROW = re.compile(r"^\s+(\S+)\s+\S+%?\s+\S+%\s+\S+%\s+\S+%\s+\((\d+) : (\d+)\)")



_SKILLS_CACHE: dict = {}
_SKILLS_BUSY: set = set()


def _skills(d: Path) -> dict:
    """11-29: league.json 이 258 MB 라 요청마다 읽으면 5 초 -- 파일 크기 · 시각이 그대로면 앞 결과."""
    try:
        st_ = (d / "league.json").stat()
        sig = (st_.st_size, st_.st_mtime_ns)
    except OSError:
        sig = None
    key = str(d)
    hit = _SKILLS_CACHE.get(key)
    if hit is not None and hit[0] == sig and sig is not None:
        return hit[1]
    if hit is not None:
        # 바뀌었으면 뒤에서 다시 계산하고 지금은 앞 결과 (기다리지 않는다)
        if key not in _SKILLS_BUSY:
            _SKILLS_BUSY.add(key)
            import threading

            def _job():
                try:
                    _SKILLS_CACHE[key] = (sig, _skills_raw(d))
                finally:
                    _SKILLS_BUSY.discard(key)
            threading.Thread(target=_job, daemon=True).start()
        return hit[1]
    out = _skills_raw(d)
    _SKILLS_CACHE[key] = (sig, out)
    return out


def _skills_raw(d: Path) -> dict:
    """학습 기술 상태 (2026-11-26): 퀵스타터 · 고정 상대 졸업 · 흡수(킥스타팅).  `d` = 실행 폴더 (hunt/<실행>/<실행>)."""
    top = d.parent
    out: dict = dict(qs=None, fixed=[], absorb=None, log=[])
    try:
        st = json.loads((d / "league.json").read_text(encoding="utf-8"))
    except Exception:
        st = {}
    mem = {m["mid"]: m for m in st.get("members", [])}
    form = {}
    cnt: dict = {}
    for k, v in (st.get("form") or {}).items():
        m = mem.get(int(k))
        if not m:
            continue
        if m["tag"].startswith("rival_qs_"):          # 퀵스타터는 최근 1,000 판 (감시와 같은 기준)
            n = sc = 0.0
            for c in reversed(v):
                n += c[1]; sc += c[0]
                if n >= 1000:
                    break
        else:
            n = sum(c[1] for c in v)
            sc = sum(c[0] for c in v)
            # 결과 칸 [승, 동시, 시간초과, 패] (옛 창이면 없음) -- 절반씩 줄이기 카드가 "0 % 가 진 건지 비긴 건지" 를 보인다
            if all(len(c) >= 6 for c in v):
                cnt[m["tag"]] = [int(sum(c[i] for c in v)) for i in (2, 3, 4, 5)]
        form[m["tag"]] = (sc / n if n else None, n)
    riv = top / "rivals"
    qs_now = sorted(p.stem[3:] for p in riv.glob("qs_*.zip")) if riv.is_dir() else []
    glog = []
    try:
        glog = (top / "graduation.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        pass
    grads = []
    for line in glog:
        if "퀵스타터 졸업" in line:
            t = line.split("졸업", 1)[1].split()[0].replace("rival_qs_", "")
            if t not in grads and t not in qs_now:
                grads.append(t)
    if qs_now or grads:
        rows = [dict(name=t, rate=form.get("rival_qs_" + t, (None, 0))[0],
                     n=form.get("rival_qs_" + t, (None, 0))[1]) for t in qs_now]
        for b in ("bt", "bt2"):
            if b in form and "--bot-seats" in (top / "train.sh").read_text(encoding="utf-8", errors="ignore"):
                rows.append(dict(name=b, rate=form[b][0], n=form[b][1]))
        rows.sort(key=lambda r: -(r["rate"] or 0))
        out["qs"] = dict(rows=rows, graduated=grads, threshold=0.5, min_n=1000)
    try:
        streak = json.loads((top / "grad_streak.json").read_text(encoding="utf-8"))
    except Exception:
        streak = {}
    for tag in sorted(form):
        if tag == "ace" or tag.startswith("rival_share_"):
            out["fixed"].append(dict(name=tag.replace("rival_share_policy_0", "연습").replace("_share", ""),
                                     rate=form[tag][0], n=form[tag][1], streak=int(streak.get(tag, 0)),
                                     need=10, threshold=0.9995))
    last = None
    try:
        with open(d / "progress.json", "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200_000))
            for line in f.read().decode("utf-8", "ignore").splitlines()[1:]:
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
    except OSError:
        pass
    if last:
        try:
            _rj = json.loads((d / "run.json").read_text(encoding="utf-8")) or {}
        except Exception:
            _rj = {}
        if "train/absorb_coef" in last:
            _ab = _rj.get("absorb") or {}
            out["absorb"] = dict(coef=last.get("train/absorb_coef"), kl=last.get("train/absorb_kl"),
                                 agree=last.get("train/absorb_agree"), it=last.get("time/iterations"),
                                 start_coef=_ab.get("coef"), iters=_ab.get("iters"),
                                 name=Path(str(_ab.get("teacher") or "")).stem)
        # 엔트로피 최대값 = 출력층에 따라 (분리 머리면 ln 기수 + ln 속도, 아니면 ln 칸 수) -- 12-01
        _af = _rj.get("action_factor")
        if _rj.get("action_mode") == "factor" and _af:
            _emax, _edesc = math.log(int(_af[0])) + math.log(int(_af[1])), f"기수 {_af[0]} · 속도 {_af[1]} 분리"
        elif _rj.get("action_mode") == "continuous":
            _emax, _edesc = None, "연속"
        else:
            _n = int(_rj.get("action_n") or 9)
            _emax, _edesc = math.log(_n), f"{_n:,} 칸"
        try:
            _lv = json.loads((d / "live.json").read_text(encoding="utf-8"))
        except Exception:
            _lv = {}
        out["entropy"] = dict(main=last.get("train/entropy_true"), coef=last.get("train/ent_coef"),
                              it=last.get("time/iterations"), max=_emax, desc=_edesc,
                              target=_lv.get("ent_target", _rj.get("ent_target")))
    out["log"] = glog[-8:]
    out["halving"] = _halving_view(d, st, form, cnt)
    out["absorb_hist"] = _absorb_hist(d)
    out["turn"] = _turn_stats(d)
    # 퀵스타터를 켠 횟수 (restarts.txt 의 "퀵스타터 켬" · 처음 수동으로 켠 "퀵스타터:" 줄)
    try:
        rl = (top / "restarts.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        rl = []
    out["qs_uses"] = sum(1 for x in rl if "퀵스타터 켬" in x or "퀵스타터:" in x)
    return out


def _rival_family(tag: str) -> str:
    """라이벌 태그 -> 계열 이름 (`league.League.rival_family` 와 같은 규칙, 앞의 rival_ 만 더 뗀다)."""
    t = re.sub(r"^rival_", "", tag)
    t = re.sub(r"_k\d+$", "", t)
    t = re.sub(r"_it\d+.*$", "", t)
    t = re.sub(r"_\d{4}(_\d+)*$", "", t)
    return t


def _halving_view(d: Path, st: dict, form: dict, cnt: dict | None = None) -> dict | None:
    """상대 풀 절반씩 줄이기 (12-01, `league.RIVAL_HALVING`) -- 단계 · 명단 · 점수율 · 수렴 판정 · 단계 기록."""
    hv = st.get("halving")
    try:
        cfg = (json.loads((d / "live.json").read_text(encoding="utf-8")) or {}).get("rival_halving")
    except Exception:
        cfg = None
    if not hv and not cfg:
        return None
    cfg = cfg if isinstance(cfg, dict) else {}
    hv = hv or {}
    act = list(hv.get("active") or [])
    mg = float(cfg.get("min_games", 48))
    k = int(cfg.get("plateau_checks", 4))
    rows = []
    for t in act:
        r, n = form.get(t, (None, 0))
        rows.append(dict(name=re.sub(r"^rival_", "", t), rate=r, n=n, wdtl=(cnt or {}).get(t)))
    meas = [x for x in rows if x["n"] >= mg and x["rate"] is not None]
    score = (sum(x["rate"] for x in meas) / len(meas)) if meas else None
    hist = list(hv.get("hist") or [])
    gain = (hist[-1][1] - hist[-1 - k][1]) if len(hist) > k else None
    fam: dict = {}
    for t in act:
        f = _rival_family(t)
        fam[f] = fam.get(f, 0) + 1
    meas.sort(key=lambda x: x["rate"])
    # 앉은 라이벌 전부의 전적 (12-01 사용자 "각자 전적을 볼 수 있나") -- 명단 + 고정 상대, 메인 점수율 낮은 (어려운) 순.
    # 순위 근거는 명단 옆 <명단>_meta.json (11-28 스위스 · 라운드로빈 순위, 무리 크기)
    meta = {}
    if cfg.get("list"):
        try:
            mp = Path(str(cfg["list"]))
            meta = json.loads(mp.with_name(mp.stem + "_meta.json").read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    mem = {m["mid"]: m for m in st.get("members", [])}
    seated = [mem[i]["tag"] for i in ((st.get("pool") or {}).get("fixed") or []) if i in mem and mem[i]["tag"].startswith("rival_")]
    aset = set(act)
    roster = []
    for t in sorted(set(seated) | aset):
        r, n = form.get(t, (None, 0))
        mt = meta.get(re.sub(r"_k\d+$", "", t)) or {}
        roster.append(dict(name=re.sub(r"^rival_", "", t), rate=r, n=n, wdtl=(cnt or {}).get(t), pin=t not in aset,
                           swiss=mt.get("swiss"), rr=mt.get("rr"), group=mt.get("group"), basis=mt.get("basis")))
    roster.sort(key=lambda x: (x["rate"] is None, x["rate"] if x["rate"] is not None else 0))
    return dict(on=bool(cfg.get("on", bool(cfg))), stage=int(hv.get("stage") or 0), n=len(act), measured=len(meas), roster_all=roster,
                min_games=int(mg), score=score, hist=hist[-40:], gain=gain, eps=float(cfg.get("eps", 0.01)), k=k,
                checks_left=max(0, k + 1 - len(hist)), min=int(cfg.get("min", 16)), it=st.get("it"),
                start_it=hv.get("start_it"), log=list(hv.get("log") or [])[-12:],
                auto=bool(cfg.get("auto", True)),
                roster=next((x for x in reversed(hv.get("log") or []) if x.get("event") == "list"), None),
                hardest=meas[:8], easiest=meas[-8:][::-1],
                families=sorted(fam.items(), key=lambda kv: -kv[1])[:12])


_TURN_CACHE: dict = {}


def _turn_stats(d: Path) -> dict | None:
    """최대 선회율 (11-26 사용자: "이 모델에서 최대 선회율 몇인지").  progress.json 을 처음 한 번 다 훑고 그 뒤로는
    늘어난 부분만 읽는다 (캐시: 파일 위치 · 최고 기록 · 최근 200 이터 값)."""
    f = d / "progress.json"
    try:
        size = f.stat().st_size
    except OSError:
        return None
    c = _TURN_CACHE.get(str(f))
    if c is None or size < c["pos"]:
        c = dict(pos=0, best=None, best_it=None, best_mean=None, best_mean_it=None, recent=[])
    try:
        with open(f, "rb") as fh:
            fh.seek(c["pos"])
            chunk = fh.read()
    except OSError:
        return None
    end = chunk.rfind(b"\n") + 1
    for line in chunk[:end].decode("utf-8", "ignore").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        hi, mean, it = r.get("rollout/max_turn_dps_high"), r.get("rollout/max_turn_dps_mean"), r.get("time/iterations")
        if hi is None:
            continue
        if c["best"] is None or hi > c["best"]:
            c["best"], c["best_it"] = hi, it
        if mean is not None and (c["best_mean"] is None or mean > c["best_mean"]):
            c["best_mean"], c["best_mean_it"] = mean, it
        c["recent"].append([it, round(hi, 2), None if mean is None else round(mean, 2)])
    c["recent"] = c["recent"][-200:]
    c["pos"] += end
    _TURN_CACHE[str(f)] = c
    return dict(best=c["best"], best_it=c["best_it"], best_mean=c["best_mean"], best_mean_it=c["best_mean_it"],
                recent=c["recent"], ref=dict(x512=18.87, v9q=17.46))


def _absorb_hist(d: Path) -> list[dict]:
    """끝난 흡수 기록 (2026-11-26).  run.json 의 `absorb` 가 끝나면 (`ended_it`) 그때 한 번 progress.json 을 훑어
    마지막 KL · 일치율 · 전후 평균 최저 고도를 재 `absorb_history.json` 에 붙여 둔다 (다음부터는 파일만 읽는다)."""
    hf = d / "absorb_history.json"
    try:
        hist = json.loads(hf.read_text(encoding="utf-8"))
    except Exception:
        hist = []
    try:
        a = (json.loads((d / "run.json").read_text(encoding="utf-8")) or {}).get("absorb") or {}
    except Exception:
        a = {}
    if a.get("ended_it") is not None and not any(h.get("teacher") == a.get("teacher") and h.get("start_it") == a.get("start_it")
                                               for h in hist):
        s, e = int(a.get("start_it") or 0), int(a["ended_it"])
        kl = ag = None
        before, after = [], []
        try:
            with open(d / "progress.json", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    it = r.get("time/iterations") or 0
                    alt = r.get("rollout/min_alt_ft_mean")
                    if alt and s - 100 <= it < s:
                        before.append(alt)
                    if alt and e - 100 <= it <= e:
                        after.append(alt)
                    if s <= it <= e and r.get("train/absorb_kl") is not None:
                        kl, ag = r.get("train/absorb_kl"), r.get("train/absorb_agree")
        except OSError:
            pass
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None   # noqa: E731
        hist.append(dict(teacher=a.get("teacher"), name=Path(str(a.get("teacher") or "")).stem, start_it=s, ended_it=e,
                         iters=a.get("iters"), coef=a.get("coef"), why=a.get("ended_why"), kl=kl, agree=ag,
                         alt_before=mean(before), alt_after=mean(after), alt_target=a.get("alt")))
        try:
            hf.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
    return hist


_RMETA_CACHE: dict = {}
_RMETA_KEYS = ("opp_key", "opponent", "t", "reward", "won", "step", "min_range", "wez_time", "env",
               "own_health", "opp_health", "min_alt_ft", "max_alt_ft", "mean_alt_ft", "max_turn_dps")


def _start_kind(cols: list, fr: list) -> str:
    """판 첫 프레임 -> 출발 종류 (12-02 사용자 "교수님이 알려준 다섯에 바둑판까지 여섯").  우리 (학습자, own) 기준:
      abeam 나란히 (우리가 서쪽 = 교수님 red 자리)  abeam_sw 나란히 바꿈 (우리가 동쪽)  chase 추격 (우리가 쫓음)  chase_sw 추격 바꿈 (우리가 쫓김)
      headon 정면  board 바둑판 (아무 위치 · 거리 · 방향).  other = 판 중간부터 녹화된 궤적 (재시작 직후) -- 재생 목록에서 뺀다
    학습 출발 (`gpu/combat._spawn_from`) 은 배치마다 모양이 뚜렷해 첫 자리 · 기수로 가른다 (위치 흔들기 +-300 m, 기수 +-10 도까지)."""
    try:
        g = dict(zip(cols, fr))
        if float(g.get("t", 0.0)) > 0.3:
            return "other"
        ox, oy, px, py = (float(g[k]) for k in ("own_x", "own_y", "opp_x", "opp_y"))
        oh, ph = (math.degrees(float(g[k])) % 360.0 for k in ("own_psi", "opp_psi"))
    except (KeyError, TypeError, ValueError):
        return ""

    def near(a, b, tol):                      # 각 차 (도)
        return abs((a - b + 180.0) % 360.0 - 180.0) <= tol
    if abs(oy) < 450 and abs(py) < 450 and ox * px < 0:
        if 550 <= abs(ox) <= 1450 and 550 <= abs(px) <= 1450 and near(oh, 90, 16) and near(ph, 90, 16):
            return "chase" if ox < px else "chase_sw"
        if 4550 <= abs(ox) <= 5450 and 4550 <= abs(px) <= 5450:
            wh, eh = (oh, ph) if ox < px else (ph, oh)
            if near(wh, 90, 6) and near(eh, 270, 6):
                return "headon"
            if near(wh, 0, 16) and near(eh, 180, 16):
                return "abeam" if ox < px else "abeam_sw"
    return "board"


def _replay_meta(f: Path, st) -> dict:
    """궤적 파일 머리 `{"meta":{...}` 에서 상대 · 결과 칸만.  meta 는 평평한 dict 라 첫 `}` 까지가 meta 다."""
    key = (str(f), st.st_size)
    hit = _RMETA_CACHE.get(key)
    if hit is not None:
        return hit
    out = {}
    try:
        with f.open("rb") as fh:
            head = fh.read(4096).decode("utf-8", "ignore")
        i = head.find('"meta":')
        j = head.find("}", i)
        if i >= 0 and j > i:
            m = json.loads(head[i + 7:j + 1])
            out = {k: m[k] for k in _RMETA_KEYS if k in m}
            # 출발 종류 -- 칸 이름 줄 · 첫 프레임 (머리 4 KB 안에 있다)
            ci, fi = head.find('"cols":'), head.find('"frames":[[')
            if ci >= 0 and fi > ci:
                cols = json.loads(head[ci + 7:head.find("]", ci) + 1])
                fr = json.loads(head[fi + 10:head.find("]", fi + 11) + 1])
                out["start"] = _start_kind(cols, fr)
    except (OSError, ValueError):
        out = {}
    if len(_RMETA_CACHE) > 20000:
        _RMETA_CACHE.clear()
    _RMETA_CACHE[key] = out
    return out


def _evals(root: Path) -> list[dict]:
    """`eval.txt` -> `[{name, time, n, rows: [{opp, w, l}]}]` (스냅샷 순서 그대로).

    상대마다 판 수는 `(상대마다 N 판` 줄에서 읽는다.  무승부 = N - 승 - 패.
    """
    f = root / "eval.txt"
    if not f.exists():
        return []
    out, cur = [], None
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _EVAL_HEAD.match(line)
        if m:
            # 머리줄 괄호 = "시각, 이터 N[, 재는 방식]" (12-03 부터 재는 방식 -- `tools/val_loop.sh` cfg_label).  없으면 옛 방식
            parts = [x.strip() for x in m.group(2).split(",", 2)]
            cur = dict(name=m.group(1), time=", ".join(parts[:2]), cfg=(parts[2] if len(parts) > 2 else "이전 방식 (대회 비율 · 씨앗 회차마다)"),
                       n=None, rows=[])
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"상대마다 (\d+) 판", line)
        if m:
            cur["n"] = int(m.group(1))
            continue
        m = _EVAL_ROW.match(line)
        if m:
            cur["rows"].append(dict(opp=m.group(1), w=int(m.group(2)), l=int(m.group(3))))
    # 12-02 출발별 승률 (사용자 "검증도 스폰별로") -- `val_games/<이름>.games.json` (상대 -> 판별 결과 W/D/L) 와
    # `<이름>.starts.json` (판별 출발 글자, `gpu/val_kernel.start_code`) 가 있는 회차만 {상대: {출발 글자: [승, 패, 판]}}
    vg = root / "val_games"
    if vg.is_dir():
        # 12-03 끝 방식 (사용자 "잘못 평가하는 부분 근원적으로 없게") -- `<이름>.ends.json` (판별 K 격추 · J 둘 다 살아 끝) 이 있는 회차만
        #   ends = {all: [격추승, 판정승, 격추패, 판정패, 무, 판], team: 같은 꼴 (팀6 만)}.  판정승/패 = 체력 판정 · 상대/우리 실격 포함
        for e in out:
            gf, ef = vg / f"{e['name']}.games.json", vg / f"{e['name']}.ends.json"
            if not (gf.exists() and ef.exists()):
                continue
            try:
                games = next(iter(json.loads(gf.read_text(encoding="utf-8")).values()))
                ends = next(iter(json.loads(ef.read_text(encoding="utf-8")).values()))
                tot, team = [0] * 6, [0] * 6
                for opp, rs in games.items():
                    ks = ends.get(opp, "")
                    for i, ch in enumerate(rs):
                        k = ks[i] if i < len(ks) else "J"
                        j = 4 if ch == "D" else ((0 if k == "K" else 1) if ch == "W" else (2 if k == "K" else 3))
                        for t in ((tot, team) if opp.startswith("team") else (tot,)):
                            t[j] += 1
                            t[5] += 1
                e["ends"] = dict(all=tot, team=team)
            except (OSError, ValueError, StopIteration):
                continue
        for e in out:
            gf, sf = vg / f"{e['name']}.games.json", vg / f"{e['name']}.starts.json"
            if not (gf.exists() and sf.exists()):
                continue
            try:
                key = (str(gf), gf.stat().st_mtime, sf.stat().st_mtime)
                hit = _SPAWN_CACHE.get(key)
                if hit is None:
                    games = json.loads(gf.read_text(encoding="utf-8"))
                    st = json.loads(sf.read_text(encoding="utf-8")).get("starts", "")
                    res = next(iter(games.values())) if games else {}
                    hit = {}
                    for opp, rs in res.items():
                        c = {}
                        for i, ch in enumerate(rs):
                            k = st[i] if i < len(st) else "?"
                            x = c.setdefault(k, [0, 0, 0])
                            x[0] += ch == "W"
                            x[1] += ch == "L"
                            x[2] += 1
                        hit[opp] = c
                    _SPAWN_CACHE[key] = hit
                e["spawn"] = hit
            except (OSError, ValueError, StopIteration):
                continue
    return out


_SPAWN_CACHE: dict = {}


def _jsonl(path: Path) -> list[dict]:
    """한 줄이 깨져 있어도 (쓰는 중이라) 그 줄만 버린다.

    **줄끝(`\n`)까지 온 줄만 캐시에 넣는다.**  마지막 줄이 줄끝 없이 끝나면 그
    줄은 이번 응답에만 붙이고 다음에 다시 읽는다 -- 쓰는 중인 줄을 반쪽으로 굳히지
    않는다.  파일이 줄었으면(새로 쓴 실행) 처음부터 다시 읽는다.
    돌려주는 목록은 사본이다 (호출자가 정렬해도 캐시가 안 바뀐다).  줄 dict 는
    공유하므로 **고치지 말 것** -- 고칠 때는 `dict(r)` 로 복사한다 (`_exp_rows`).
    """
    try:
        size = path.stat().st_size
    except OSError:
        return []
    key = str(path)
    with _JSONL_LOCK:
        ent = _JSONL_CACHE.get(key)
        if ent is None or size < ent[0]:
            ent = [0, []]
            _JSONL_CACHE[key] = ent
        tail: list = []
        if size > ent[0]:
            with path.open("rb") as f:
                f.seek(ent[0])
                chunk = f.read(size - ent[0])
            cut = chunk.rfind(b"\n")
            if cut >= 0:
                n0 = len(ent[1])
                _parse_lines(chunk[:cut + 1], ent[1])
                _fold_rivals(ent[1], n0)
                ent[0] += cut + 1
                chunk = chunk[cut + 1:]
            _parse_lines(chunk, tail)
            _fold_rivals(tail, 0)
        return ent[1] + tail


def _fold_rivals(rows: list, start: int) -> None:
    """11-29: 라이벌 2,000 개가 상대마다 `league/rival_*` 칸을 남긴 줄 (78 KB) -- 합계 `league/rival_all` 한 칸으로 접는다.
    뷰어 표가 라이벌을 한 줄로 보이므로 개별 칸은 필요 없다.  학습 쪽도 11-29 부터 합계만 적는다."""
    for i in range(start, len(rows)):
        r = rows[i]
        ks = [k for k in r if k.startswith("league/rival_") and k != "league/rival_all"]
        if len(ks) < 2:
            continue
        sc = n = 0.0
        for k in ks:
            v = r.pop(k)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                sc += float(v[0]); n += float(v[1])
        if n > 0:
            r["league/rival_all"] = [sc, n]


def _from(q: dict, total: int) -> int:
    """`?from=N` -- 부르는 쪽이 이미 가진 줄 수.  범위를 벗어나면 0 (처음부터)."""
    try:
        k = int((q.get("from") or ["0"])[0])
    except ValueError:
        return 0
    return k if 0 <= k <= total else 0


class Handler(BaseHTTPRequestHandler):
    root: Path = RUNS
    #: 한 번에 넘길 판 수 상한.  `--max-rows` 로 낮춰 잘림 표시를 확인할 수 있다.
    max_rows: int = MAX_ROWS

    def log_message(self, *a) -> None:          # 콘솔을 조용히
        pass

    # -- 응답 도우미 ---------------------------------------------------------

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        # 큰 응답은 gzip 으로 보낸다.  처음 여는 학습 기록이 34 MB 라 Tailscale 처럼
        # 느린 길에서는 전송이 첫 화면을 붙잡았다.  JSON 은 잘 줄고, 압축 수준 1 은
        # 빠르다.  브라우저가 받는다고 할 때(`Accept-Encoding`)만.
        gz = (len(body) > 64 * 1024
              and "gzip" in (self.headers.get("Accept-Encoding") or ""))
        if gz:
            body = gzip.compress(body, compresslevel=1)
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, BrokenPipeError):
            # 브라우저가 응답 도중에 끊었다 -- 새로고침하거나 3 초 폴링이 겹쳐
            # 이전 요청이 취소되면 늘 난다.  서버가 할 일은 없고, 스택을 찍으면
            # 학습 창 옆의 대시보드 창이 도배된다.
            self.close_connection = True

    def _json(self, obj, code: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", code)

    def _run_dir(self, q: dict) -> Path | None:
        name = (q.get("run") or [None])[0] or _latest(self.root)
        if not name:
            return None
        # 실험 실행(`labs-<이름>`)은 `runs/labs/<이름>` 으로 간다.  **그 아래는
        # 평범한 실행 폴더와 같은 모양**이라, 여기서 한 번 옮겨 주면 meta ·
        # metrics · episodes · replays 가 전부 옛 코드 그대로 돈다.
        lab = _lab_dir(self.root, name)
        if lab is not None:
            return lab
        if not SAFE.match(name):
            return None
        d = self.root / name
        return d if d.is_dir() else None

    # -- 라우팅 --------------------------------------------------------------

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path.startswith("/api/"):
            return self._api(u.path[5:], q)
        return self._static(u.path)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        if u.path == "/api/sim_fav":                 # 실험 탭 즐겨찾기 넣기 · 빼기 (12-02) -- {spec, label, on}
            import sim_api
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                return self._json(dict(ok=True, favs=sim_api.set_fav(self.root, req["spec"], req.get("label", ""), bool(req.get("on", True)))))
            except (ValueError, KeyError, OSError) as e:
                return self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 400)
        if u.path != "/api/sim_run":
            return self._json(dict(error="not found"), 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except (ValueError, OSError) as e:
            return self._json(dict(ok=False, error=f"요청을 못 읽었다: {e}"), 400)
        import sim_api
        # 실시간 -- 일꾼이 내는 줄 (start · frames · done | error) 을 오는 대로 흘려보낸다 (길이 없이, 끝나면 연결을 닫는다)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
        except (ConnectionError, BrokenPipeError):
            return
        self.close_connection = True

        def out(line: str) -> None:
            try:
                self.wfile.write((line + "\n").encode("utf-8"))
                self.wfile.flush()
            except (ConnectionError, BrokenPipeError):
                pass                                 # 화면이 닫혀도 판은 끝까지 돌려 기록한다
        try:
            sim_api.stream(self.root, req, out)
        except Exception as e:                       # noqa: BLE001 -- 화면에 그대로
            out(json.dumps(dict(type="error", ok=False, error=f"{type(e).__name__}: {e}"), ensure_ascii=False))

    def _api_sim(self, name: str, q: dict) -> None:
        """실험 탭 (`sim_api`) -- 모델 목록 · 실험 목록 · 실험 하나."""
        import sim_api
        if name == "sim_models":
            return self._json(dict(models=sim_api.models(self.root)))
        if name == "sim_list":
            return self._json(dict(rows=sim_api.listing(self.root)))
        if name == "sim_cell":
            rec = sim_api.cell(self.root, (q.get("id") or [""])[0], int((q.get("k") or ["0"])[0]))
            return self._json(rec if rec is not None else dict(error="없는 판"), 200 if rec is not None else 404)
        if name == "sim_nn":
            g = lambda k_, d_: (q.get(k_) or [d_])[0]   # noqa: E731
            rec = sim_api.nn(self.root, g("id", ""), int(g("k", "0")), int(g("f", "0")), g("all", "0") == "1")
            return self._json(rec, 200 if "error" not in rec else 400)
        if name == "sim_spawn_ref":                  # 출발 칸 참조 학습 따라 (`tools_v11/spawn_ref.py loop`, 12-02)
            f = Path(os.environ.get("AIRCOMBAT_SPAWN_REF", "C:/aircombat-ab/hunt/spawn_ref/s68.jsonl"))
            rows = []
            if f.is_file():
                for ln in f.read_text(encoding="utf-8").splitlines():
                    try:
                        rows.append(json.loads(ln))
                    except ValueError:
                        pass
            rows.sort(key=lambda r: r.get("it", 0))
            return self._json(dict(rows=rows))
        if name == "sim_get":
            rec = sim_api.get(self.root, (q.get("id") or [""])[0])
            return self._json(rec if rec is not None else dict(error="없는 실험"), 200 if rec is not None else 404)
        return self._json(dict(error="unknown api"), 404)

    def _api(self, name: str, q: dict) -> None:
        if name.startswith("sim_"):
            return self._api_sim(name, q)
        if name == "tourney":                        # 토너먼트 탭 (12-02) -- 스위스 진행 · 순위 (`tourney_api`)
            import tourney_api
            try:
                return self._json(tourney_api.get(q))
            except (OSError, ValueError, KeyError) as e:
                return self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 500)
        if name == "runs":
            # 11-29: 실행 목록 계산이 1.8 초 -- 30 초 동안은 앞 결과
            import time as _t
            _rc = getattr(type(self), "_runs_cache", None)
            if _rc is not None and _t.time() - _rc[0] < 30:
                return self._json(_rc[1])
            runs = _runs(self.root)
            for r in runs:                       # 착취자 이름 이력 (Main 실행에만)
                if not r.get("kind"):
                    h = _exp_hist(self.root / r["name"])
                    if h:
                        r["exp_labels"] = h
            _body = dict(runs=runs, latest=_latest(self.root))
            type(self)._runs_cache = (_t.time(), _body)
            return self._json(_body)
        if name == "evals":
            return self._json(dict(evals=_evals(self.root)))

        # 착취자 가상 실행.  폴더가 없으므로 여기서 갈라 낸다.
        run = (q.get("run") or [None])[0] or ""
        exp = _exp_split(self.root, run)
        if exp is not None:
            return self._api_exp(run, exp[0], exp[1], name, q)

        d = self._run_dir(q)
        if d is None:
            return self._json(dict(error="run not found"), 404)

        if name == "skills":
            return self._json(_skills(d))
        if name == "obs":                            # 관측 설정 요약 (12-03, `obs_api`) -- run.json 관측 판 + 관측 모듈 이름표 + 가린 칸
            import obs_api
            try:
                return self._json(obs_api.get(d))
            except (OSError, ValueError) as e:
                return self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"))
        if name == "reward":                         # 보상 설정 요약 (12-03, `reward_api`) -- 학습 로그의 플러그인 경로 + reward.yaml
            import reward_api
            try:
                return self._json(reward_api.get(d))
            except (OSError, ValueError) as e:
                return self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"))
        if name == "meta":
            f = d / "run.json"
            return self._json(dict(
                run=d.name,
                meta=json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}))

        if name == "metrics":
            # `?from=N` 이면 N 번째 줄부터만 보낸다 (`progress.json` 은 뒤에 붙기만
            # 한다).  `start` 가 0 이면 부르는 쪽은 가진 것을 버리고 새로 받는다.
            rows = _jsonl(d / "progress.json")
            k = _from(q, len(rows))
            # 11-29: 처음 열 때 (k = 0) 7 만 줄을 통째로 보내면 Tailscale 에서 수십 초 -- 최근 FULL 줄은 그대로,
            # 그 앞은 STRIDE 줄에 하나.  `next` = 다음에 받을 줄 자리 (부르는 쪽은 줄 수 대신 이것을 `from` 으로).
            FULL, STRIDE = 3000, 10
            dec = None
            if k == 0 and len(rows) > FULL * 2:
                n_old = len(rows) - FULL
                old = rows[:n_old:STRIDE]
                send = old + rows[n_old:]
                dec = dict(stride=STRIDE, n_old=n_old, n_sent_old=len(old))   # 부르는 쪽이 원래 줄 수로 다시 편다 (줄 번호 = 이터)
            else:
                send = rows[k:]
            return self._json(dict(run=d.name, rows=send, start=k, next=len(rows), dec=dec,
                                   total=len(rows)))

        if name == "pool":
            # 상대풀이 지금 어떤 비중으로 상대를 뽑고 있는지.  **두 경로가 같은
            # 파일을 쓴다**: CPU 는 `my_selfplay.Pool.publish` 가 전적이 바뀔 때마다,
            # GPU 리그는 `gpu/league.League.publish` 가 이터마다 낸다.
            f = d / "pool_w.json"
            if not f.exists():
                return self._json(dict(run=d.name, elo=None, w={}))
            try:
                got = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return self._json(dict(run=d.name, elo=None, w={}))
            # `fixed` 는 고정 상대(스크립트 봇) 이름들 -- 뷰어가 셀프플레이 슬롯과 갈라 그린다.
            # `league` 는 리그 경로에만 있는 칸(좌석·그룹·구성원)이고, CPU 실행에서는 None 이다.
            # `rec` 는 **상대별 전적**이 실릴 자리다 (리그 담당이 작업 중).
            # 모양은 `{태그: {"n": 판수, "win": 승, "loss": 패, "draw": 무}}` 또는
            # `{태그: [점수합, 판수]}` 둘 다 받는다 -- 뷰어가 알아서 읽는다.
            # 이 칸이 생기면 전적 표가 잘린 판 기록 대신 이것을 쓴다.
            # `exp` 는 **착취자 셋이 Main 을 몇 % 로 이기는지** (2026-09-18).
            # 리그가 착취자를 데리고 도는 실행에만 있고, 그 전 실행과 CPU 실행에는
            # 없다 -- 없으면 `None` 이고 뷰어가 그 칸을 통째로 안 그린다.  칸을
            # **더하는** 쪽이라 옛 실행도 옛 뷰어도 안 깨진다.
            # 모양: `{성향: {n, win, loss, draw, rate, recent: {n, rate}, ...}}`
            # 🔴 `exp` 의 `main_it` 은 **화면 이터 축으로 옮겨서** 보낸다
            # (`_exp_to_screen`).  착취자 화면과 같은 수여야 한다.
            pos, _s, _n = _main_axis(d / "progress.json")
            return self._json(dict(run=d.name, elo=got.get("elo"),
                                   fixed=got.get("fixed") or [],
                                   league=got.get("league"),
                                   rec=got.get("rec") or got.get("record"),
                                   exp=_exp_to_screen(got.get("exp"), pos),
                                   w=got.get("w") or {}))

        if name == "episodes":
            rows = []
            for f in sorted(d.glob("episodes_*.jsonl")):
                rows += _jsonl(f)
            rows.sort(key=lambda r: r.get("ts", 0.0))
            # 🔴 **잘랐으면 잘랐다고 말한다** (2026-09-18).  전에는 `rows[-MAX_ROWS:]`
            # 로 조용히 잘라 보냈다 -- 상한에 닿는 순간부터 화면의 판 기록 곡선과
            # ⚠ 표본 칸이 **앞쪽을 잃은 창**인데, 화면 어디에도 그 말이 없어서
            # "옛 구간이 원래 저랬다" 로 읽히게 된다.  말없이 잘리면 화면이 조용히
            # 틀려지므로 분모(`total`)와 창 크기(`cap`)를 같이 싣는다.
            cap = self.max_rows
            k = _from(q, len(rows))
            new = rows[k:] if k else rows
            return self._json(dict(run=d.name, rows=new[-cap:], start=k,
                                   total=len(rows), cap=cap,
                                   truncated=len(rows) > cap))

        if name == "opponents":
            # 🔴 **이것은 모집단이 아니다.**  `episodes_*.jsonl` 은 이터당
            # `--ep-per-iter` 줄로 잘린 표본이고, 판이 동기화돼 있어 **시간초과는 한
            # 이터에 몰려 오고 격추는 흩어져 온다** -- 몰려 온 쪽만 잘려 짧은 판이
            # 과대표집된다.  실측(g0probe): 이 표본으로 self@200 이 승률 62 % 인데
            # 진행 기록(`league/self@200`, 55,924 판)은 점수율 0.500 = 전부 무승부다.
            # 쓰는 쪽이 반드시 "표본"이라고 적어야 한다 (`sample` 칸).
            #
            # 판 기록 전체를 훑는다 -- `episodes` 는 최근 MAX_ROWS 만 넘기므로
            # 졸업한 상대는 시간이 지나면 그 창에서 빠져 표에서 사라진다.
            #
            # 졸업한 상대는 **졸업 당시로 프리징**해서 보여준다: 졸업 판정이 본 것과 같은
            # 마지막 `FREEZE_N` 판(= `my_selfplay.WINDOW`)이다.  새 판이 안 생기니 값이 변하지 않는다.
            by = {}
            for f in sorted(d.glob("episodes_*.jsonl")):
                for r in _jsonl(f):
                    by.setdefault(r.get("opp_key") or r.get("opponent") or "?", []).append(r)
            out = []
            for k, all_rows in by.items():
                all_rows.sort(key=lambda r: r.get("ts", 0.0))
                rs = all_rows[-FREEZE_N:]
                kills = [r for r in rs if r.get("won")]
                n = len(rs)
                out.append(dict(
                    key=k, n=n, total=len(all_rows),
                    win=len(kills),
                    loss=sum(1 for r in rs if r.get("outcome") == "died"),
                    draw=sum(1 for r in rs if r.get("outcome") in ("timeout", "mutual")),
                    wez=sum(float(r.get("wez_time", 0.0)) for r in rs) / max(1, n),
                    track=sum(float(r.get("longest_track", 0.0)) for r in rs) / max(1, n),
                    tkill=(sum(float(r.get("t", 0.0)) for r in kills) / len(kills)
                           if kills else None),
                    trend=[1 if r.get("won") else 0 for r in rs],
                    last_ts=all_rows[-1].get("ts", 0.0),
                    last_step=all_rows[-1].get("step", 0),
                ))
            return self._json(dict(run=d.name, rows=out, sample="episodes"))

        if name == "replays":
            got = []
            for f in sorted((d / "replays").glob("ep_*.json")):
                bits = f.stem.split("_")          # ep_<worker>_<n>_<outcome>
                try:
                    st = f.stat()
                except OSError:
                    # 러너가 `REPLAY_KEEP` 를 넘겨 방금 지웠다.  목록을 만든 뒤 stat 하는
                    # 사이에 사라질 수 있어, 그대로 두면 이 요청이 통째로 500 이 된다.
                    continue
                # 상대 · 결과는 궤적 파일 머리의 meta 에서 바로 붙인다 (11-26: 판 기록 줄과 짝이 안 맞는 궤적 -- 오염 판
                # 거르기 · 판 기록 상한 -- 은 목록에 상대가 "?" 로 떴다).  파일 이름 + 크기로 캐시.
                meta = _replay_meta(f, st)
                if meta.get("start") == "other":
                    # 12-02 사용자 "출발은 교수님 다섯 + 바둑판 하나뿐": 판 중간부터 녹화된 궤적 (재시작 직후) 은 출발 종류가 아니라 목록에서 뺀다
                    continue
                if meta.get("start") == "board":
                    # 12-02 15시 사용자 "바둑판도 빼자": 학습 · 검증 출발이 교수님 다섯뿐 -- 옛 바둑판 판도 목록에서 뺀다
                    continue
                if float(meta.get("t") or 99.0) < 5.0:
                    # 12-02 사용자 "뷰어 또 2 초만 뜬다": 학습 위치 흔들기 (+-300 m) 로 추격이 사거리 (1.5 km) 안에서 시작해 2 초 만에 끝난 판 --
                    # 공식 대진에는 없는 판이라 목록에서 뺀다 (출발 쪽도 `gpu/combat` 에서 막았다)
                    continue
                got.append(dict(id=f.name, worker=bits[1], ep=bits[2],
                                outcome=bits[3] if len(bits) > 3 else "",
                                size=st.st_size, mtime=st.st_mtime, **meta))
            got.sort(key=lambda r: r["mtime"], reverse=True)
            return self._json(dict(run=d.name, replays=got))

        if name == "replay":
            rid = (q.get("id") or [""])[0]
            f = d / "replays" / rid
            if not SAFE.match(rid) or not f.is_file():
                return self._json(dict(error="replay not found"), 404)
            return self._send(f.read_bytes(), "application/json; charset=utf-8")

        return self._json(dict(error=f"unknown api {name!r}"), 404)

    def _api_exp(self, run: str, d: Path, trait: str, name: str,
                 q: dict) -> None:
        """착취자 가상 실행의 응답.

        **칸을 지어내지 않는다.**  없는 것은 빈 채로 주고 `why` 에 왜 없는지를
        적어 보낸다 -- 뷰어가 그 문장을 화면에 그대로 쓴다.  빈 그래프와 고장 난
        그래프를 구분하지 못하면 멀쩡한 실행을 멈추게 된다 (이 저장소가 실제로
        겪은 일이라 `first_ep_it` 안내가 생겼다).
        """
        #: 착취자에 **없는 것**과 그 이유.  화면에 그대로 나간다.
        #: 궤적·판 기록은 `exp_<성향>/` 에 따로 있다.  Main 의 `episodes_*.jsonl` 에는
        #: 안 들어간다 (Main 의 rollout/ep_rew_mean 을 깨끗이 두려고).
        why = ("착취자 판 기록·재생은 "
               f"{EXP_DIR.format(trait)}/ 아래에 있다 — Main episodes_*.jsonl 에는 없다 "
               "(gpu/vec.py seat_bnd[:main_seats+1])")
        #: 착취자 궤적이 **아직 없는 실행**(2026-09-19 이전)의 이유.
        #: 🔴 앞에 "no replay — " 를 붙이지 않는다.  부르는 쪽(`replay.js`)이 이미
        #: 그 말머리를 붙이고 있어 두 번 나온다 (실측).
        why_old = ("착취자별 재생(2026-09-19)보다 옛 실행이다; "
                   f"{EXP_DIR.format(trait)}/replays/ 가 없다")
        if name == "meta":
            meta = dict(_meta(d))
            # 착취자 쪽 값으로 덮어쓰는 칸.  엔트로피 목표가 다른 것이 이 기능의
            # 핵심이라 (`Main 1.40 / 착취자 1.80`) 화면의 기준선이 그 값이어야 한다.
            if meta.get("exp_ent_target") is not None:
                meta["ent_target"] = meta["exp_ent_target"]
            meta["exploiter"] = trait
            meta["exploiter_of"] = d.name
            # 출력층이 Main 과 다른 착취자 (`gpu/exp_heads.py`) -- 재생 화면의 내 출력층 이름이 이 착취자의 것이어야 한다
            hd = (meta.get("exp_heads") or {}).get(trait)
            if hd:
                meta.update(action_mode=hd.get("action_mode"), action_n=hd.get("action_n"),
                            action_grid=hd.get("action_grid"), action_factor=None)
            meta["progress_file"] = EXP_FILE.format(trait)
            meta["note"] = why
            return self._json(dict(run=run, meta=meta, kind="exploiter", why=why))

        if name == "metrics":
            # 줄 자리는 Main 축이라 Main 이 되감기면 앞쪽이 밀린다.  그래서
            # `sig`(Main 에서 버려진 줄 수)가 바뀌면 부르는 쪽이 처음부터 받는다.
            rows = _exp_rows(d, trait)
            _pos, _st, n_kept = _main_axis(d / "progress.json")
            sig = len(_jsonl(d / "progress.json")) - int(n_kept)
            k = _from(q, len(rows))
            try:
                if int((q.get("sig") or ["-1"])[0]) != sig:
                    k = 0
            except ValueError:
                k = 0
            return self._json(dict(run=run, rows=rows[k:], start=k,
                                   total=len(rows), sig=sig))

        if name == "pool":
            # 상대별 좌석 배분은 **Main 것**이라 여기 실으면 안 된다 (착취자는
            # 얼린 Main 하고만 붙는다).  대신 그 착취자의 전적 한 줄만 싣는다.
            f = d / "pool_w.json"
            got = {}
            if f.exists():
                try:
                    got = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    got = {}
            lg = got.get("league") or {}
            # 🔴 **이터 번호를 화면 축으로 옮긴다** (`_exp_to_screen`).  Main 화면이
            # 쓰는 것과 **같은 함수**다 -- 전에는 여기서만 옮겨서 같은 얼린 Main 을
            # 두 화면이 다른 번호로 적었다.
            pos, _s, _n = _main_axis(d / "progress.json")
            one = (_exp_to_screen(got.get("exp"), pos) or {}).get(trait)
            # `exp_baseline` 은 "같은 좌석에서 Main 자신이 내는 점수" 다 -- 착취자
            # 표의 기준선이라 같이 보낸다.  좌석·구성원 같은 Main 전용 칸은 뺀다.
            # `exp_reset` 은 리셋 문턱표다 -- 표의 "우위 / 상태" 칸이 문턱을
            # 지어내지 않고 이것을 읽는다 (`gpu/league.exp_reset_due`).
            slim = {k: lg[k] for k in
                    ("exp_baseline", "exp_seats_each", "exp_ent_target",
                     "exp_reset", "main_seats", "seats", "it") if k in lg} or None
            return self._json(dict(run=run, elo=None, fixed=[], league=slim,
                                   rec=None, exp=({trait: one} if one else None),
                                   w={}, kind="exploiter", why=why))

        if name == "episodes":
            # 착취자 **자기** 판 기록 (`exp_<성향>/episodes_<성향>.jsonl`).  이 가상
            # 실행 화면에만 나가므로 Main 의 판 기록과 한 칸에 섞이지 않는다
            # (2026-09-21 -- 전적 표의 t_kill·wez·track·trend 를 채우려고 연다).
            rows = _exp_eps(d, trait)
            rows.sort(key=lambda r: r.get("ts", 0.0))
            cap = self.max_rows
            k = _from(q, len(rows))
            new = rows[k:] if k else rows
            return self._json(dict(run=run, rows=new[-cap:], start=k,
                                   total=len(rows), cap=cap,
                                   truncated=len(rows) > cap, kind="exploiter"))

        if name == "opponents":
            return self._json(dict(run=run, rows=[], kind="exploiter", why=why))

        if name == "replays":
            # 🔴 **메타를 여기 같이 싣는다.**  Main 은 궤적 목록과 판 기록을
            # 뷰어가 `/api/episodes` 로 이어 붙이는데, 착취자는 그 경로가 (위
            # 이유로) 영영 비어 있다.  그래서 같은 폴더의 판 기록을 서버가 붙여
            # 보낸다 -- 목록에 상대·결과·리턴이 뜨고, Main 경로는 안 건드린다.
            rp = _exp_replay_dir(d, trait)
            by_file = {r.get("replay"): r for r in _exp_eps(d, trait)
                       if r.get("replay")}
            got = []
            for f in sorted(rp.glob("ep_*.json")) if rp.is_dir() else []:
                bits = f.stem.split("_")      # ep_<성향>_<판>_<결과>
                try:
                    st = f.stat()
                except OSError:
                    continue                  # 상한을 넘겨 방금 지웠다
                e = by_file.get(f.name) or {}
                got.append(dict(
                    id=f.name, worker=bits[1], ep=bits[2],
                    outcome=bits[3] if len(bits) > 3 else "",
                    size=st.st_size, mtime=st.st_mtime,
                    # 붙인 판 기록.  없으면 칸이 빠진 채로 간다 (지어내지 않는다).
                    **{k: e[k] for k in
                       ("opp_key", "opponent", "t", "reward", "won", "step",
                        "min_range", "wez_time", "env", "exploiter")
                       if k in e}))
            got.sort(key=lambda r: r["mtime"], reverse=True)
            return self._json(dict(run=run, replays=got, kind="exploiter",
                                   # 🔴 **옛 실행 호환.**  궤적이 없는 과거 실행을
                                   # 열어도 안 깨지고, 왜 없는지를 정직하게 적는다.
                                   why=(why if rp.is_dir() else why_old)))

        if name == "replay":
            rid = (q.get("id") or [""])[0]
            f = _exp_replay_dir(d, trait) / rid
            if not SAFE.match(rid) or not f.is_file():
                return self._json(dict(error="replay not found"), 404)
            return self._send(f.read_bytes(), "application/json; charset=utf-8")

        return self._json(dict(error=f"unknown api {name!r}"), 404)

    #: 탭 아이콘.  없으면 브라우저가 매번 /favicon.ico 로 404 를 찍어 콘솔이 지저분해진다.
    ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
            '<rect width="16" height="16" rx="3" fill="#0f141a"/>'
            '<path d="M2 9l6-6 6 6-6 2z" fill="#60a5fa"/></svg>').encode()

    def _static(self, path: str) -> None:
        if path == "/favicon.ico":
            return self._send(self.ICON, "image/svg+xml")
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (STATIC / rel).resolve()
        if not str(f).startswith(str(STATIC.resolve())) or not f.is_file():
            return self._json(dict(error="not found"), 404)
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix in (".js", ".mjs"):
            ctype = "text/javascript"            # 윈도우 레지스트리가 엉뚱한 값을 줄 때가 있다
        if ctype.startswith("text/") or ctype.endswith("json"):
            ctype += "; charset=utf-8"
        self._send(f.read_bytes(), ctype)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # 기본 대기열은 5 다.  큰 progress.json 을 읽는 동안 accept 가 밀리면, 페이지가
    # 한꺼번에 보내는 요청(style.css · app.js · /api/* 여럿) 중 6 번째부터 OS 가
    # 끊어 브라우저에 ERR_CONNECTION_REFUSED 가 떴다 (서버는 살아 있었다).
    request_queue_size = 128

    def handle_error(self, request, client_address) -> None:
        """끊긴 연결은 조용히.  나머지는 평소대로 찍는다."""
        if isinstance(sys.exc_info()[1], (ConnectionError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--runs", default=str(RUNS), help="실행 기록 폴더")
    ap.add_argument("--max-rows", type=int, default=MAX_ROWS,
                    help="한 번에 넘길 판 수 상한 (넘으면 화면에 잘렸다고 적힌다)")
    args = ap.parse_args()

    Handler.root = Path(args.runs).resolve()
    Handler.max_rows = max(1, int(args.max_rows))
    print(f"기록 폴더  {Handler.root}")
    print(f"뷰어       http://{args.host}:{args.port}/")
    Server((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

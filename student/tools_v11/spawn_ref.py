"""출발 칸 참조를 학습 따라 잰다 (12-02 사용자 "신경망이 첫 스폰을 얼마나 참조하는지 점점").

    python tools_v11/spawn_ref.py record <판 13 제출 폴더> <출력 npz>
        교수님 match.py (대회 다섯 출발 x 바꿈) 로 우리 정책이 실제로 받은 입력 129 칸을 모은다 -- 상대 bt5 · bt4 · 검증 팀 둘.
        이 묶음이 "잣대" -- 스냅샷마다 같은 입력으로 잰다.
    python tools_v11/spawn_ref.py measure <잣대 npz> <스냅샷 zip>...       한 줄씩 출력
    python tools_v11/spawn_ref.py loop <잣대 npz> <스냅샷 폴더> <결과 jsonl> [초]
        판 13 스냅샷 (입력 129) 중 아직 안 잰 것을 재서 jsonl 에 붙인다 (뷰어 실험 탭 "신경망" 칸의 학습 따라 그래프).

재는 값은 `interp_net.spawn_reliance` (출발 지우기 · 바꿔 끼우기 · 입력 기여 몫 · 첫 층 가중치 비).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
PY = sys.executable
WVR = Path("C:/aircombat-rl-private/templates/project_wvr")
#: 교수님 match.py 를 우리 봇 (bt4 · bt5) 등록 뒤 부르는 껍데기
MATCH_BOTS = Path("C:/aircombat-ab/hunt/bt5/match_bt5.py")
OPPS = ("bt5", "bt4", "C:/aircombat-ab/comp/pack/teamB_turnfight", "C:/aircombat-ab/comp/pack/teamC_energy")

REC_PATCH = '''
import atexit as _atexit
_REC_ROWS = []


def _rec_save():
    import os as _os
    f = _os.environ.get("SPAWN_REC_OUT")
    if f and _REC_ROWS:
        np.save(f, np.stack(_REC_ROWS).astype(np.float32))


_atexit.register(_rec_save)
'''


def record(team: str, out: str) -> int:
    """제출 폴더 사본의 `wrappers.State` 가 낸 입력 줄을 모은다."""
    work = Path(out).with_suffix("")
    rec = work / "team"
    if rec.exists():
        shutil.rmtree(rec)
    shutil.copytree(team, rec)
    w = rec / "wrappers.py"
    s = w.read_text(encoding="utf-8")
    old = "        return np.concatenate((self.obs(obs), self._pad))"
    if old not in s:
        raise SystemExit("wrappers.py 의 State.__call__ 꼴이 다르다")
    s = s.replace(old, "        _r = np.concatenate((self.obs(obs), self._pad))\n        _REC_ROWS.append(_r)\n        return _r")
    head, sep, tail = s.rpartition("\nVERSION = ")          # 실은 소스 안의 VERSION 말고 끝의 것
    s = head + REC_PATCH + sep + tail
    w.write_text(s, encoding="utf-8")
    import numpy as np
    parts = []
    for i, o in enumerate(OPPS):
        f = work / f"rows_{i}.npy"
        env = dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="", SPAWN_REC_OUT=str(f))
        r = subprocess.run([PY, str(MATCH_BOTS), "--red", str(rec), "--blue", o, "--n", "2", "--seed0", "5000000"], cwd=WVR, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        pts = [ln for ln in r.stdout.splitlines() if "points" in ln]
        print(f"  {Path(o).name}: {pts[-1] if pts else r.stdout[-300:] + r.stderr[-300:]}", flush=True)
        if f.is_file():
            parts.append(np.load(f))
    X = np.concatenate(parts)
    import interp_net as IN
    cls = X[:, IN.SP0:IN.SP0 + IN.SP_N].argmax(1)
    np.savez_compressed(out, X=X)
    print(f"{out}: 줄 {len(X):,}  출발별 " + " · ".join(f"{IN.SPAWN_KO[c]} {(cls == c).sum():,}" for c in range(IN.SP_N)))
    return 0


def _it(p: Path) -> int:
    m = re.search(r"_it(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def measure_one(X, z: str) -> dict | None:
    import interp_net as IN
    net = IN.load_policy(z)
    r = IN.spawn_reliance(net, X)
    if r is None:
        return None
    r.update(it=_it(Path(z)), model=Path(z).stem, t=time.strftime("%m-%d %H:%M"))
    return r


def _load(npz: str):
    import numpy as np
    with np.load(npz) as d:
        return d["X"]


def measure(npz: str, zips: list) -> int:
    X = _load(npz)
    for z in zips:
        print(json.dumps(measure_one(X, z), ensure_ascii=False))
    return 0


def loop(npz: str, snaps: str, out: str, every: float = 300.0) -> int:
    import torch
    torch.set_num_threads(4)
    X = _load(npz)
    o = Path(out)
    while True:
        done = set()
        if o.is_file():
            for ln in o.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(ln)["model"])
                except (ValueError, KeyError):
                    pass
        for z in sorted(Path(snaps).glob("*_it*.zip"), key=_it):
            if z.stem in done or time.time() - z.stat().st_mtime < 20:
                continue
            try:
                r = measure_one(X, str(z))
            except Exception as e:                          # 쓰는 중 · 깨진 파일 -- 다음 회차
                print(f"{z.name}: {e}", flush=True)
                continue
            if r is None:
                continue
            with o.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{z.stem}: 지우면 {r['zero']:.1%} · 바꾸면 {r['swap']:.1%} · 기여 {r.get('ig', 0):.2%} · 가중치 비 {r['w']:.3f}", flush=True)
        time.sleep(every)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "record":
        sys.exit(record(a[1], a[2]))
    if a[0] == "measure":
        sys.exit(measure(a[1], a[2:]))
    if a[0] == "loop":
        sys.exit(loop(a[1], a[2], a[3], float(a[4]) if len(a) > 4 else 300.0))
    raise SystemExit(__doc__)

"""하드코딩 추격 보상 (탐색 유도용) 을 뺄 때를 본다 (12-02 사용자 "탐색이 됐다 싶으면 알아서 빼줘").

30 분마다 최신 스냅샷 하나를 잰다:
  (1) 대회 입력 잣대 (hunt/spawn_ref/ruler.npz) 의 쫓김 처음 20 초 스텝에서 속도 "-" 확률 P(-)   -- 기준 11 %
  (2) GPU 추격 진단 (diag.py, bt5 + 팀6 x 60 판): 쫓김 도주패 · 공격 자리 잡은 판 · 처음 10 초 선회율, 쫓음 공격 자리 시간 · 무승부
결과 한 줄씩 watch.log.  두 번 연속 기준을 넘거나 (P(-) >= 35 % · 쫓김 도주패 <= 5 % · 쫓김 공격 자리 잡음 >= 50 % · 쫓음 공격 자리 시간 >= 50 %)
12-03 14:00 이 지나면 (마감 전에 임시 항 없이 학습할 시간) 끝낸다 -- 끝나면 Claude 가 항을 0 으로 하고 학습을 다시 띄운다.
"""
import collections
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve().parent
SNAPS = Path("C:/aircombat-ab/hunt/s68/snaps")
LOG = HERE / "watch.log"
EVERY = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0
DEADLINE = datetime(2026, 12, 3, 14, 0)


def p_minus(z: str) -> float:
    sys.path[:0] = ["C:/aircombat-rl-private/student/tools_v11", "C:/aircombat-rl-private/student"]
    import numpy as np
    import torch
    import interp_net as IN
    X = np.load("C:/aircombat-ab/hunt/spawn_ref/ruler.npz")["X"]
    x = torch.tensor(X, dtype=torch.float32)
    m = (x[:, 108:114].argmax(1) == 3) & ((1 - x[:, 51]) * 120 < 20)
    net = IN.load_policy(z)
    with torch.no_grad():
        lg = net(x[m][:, :net.n_obs])
    pv = torch.softmax(lg[:, net.nh:], -1)
    return float((pv * (net.sp_grid < 0)).sum(-1).mean())


def diag(z: str) -> dict:
    out = HERE / "watch_diag.json"
    subprocess.run([PY, str(HERE / "diag.py"), z, "60", str(out)], cwd="C:/aircombat-rl-private/student",
                   env=dict(os.environ, PYTHONUTF8="1"), capture_output=True, text=True, encoding="utf-8", errors="replace")
    R = json.load(open(out, encoding="utf-8"))
    rows = [r for v in R.values() for r in v]
    d = [r for r in rows if r["scen"] == "쫓김"]
    c = [r for r in rows if r["scen"] == "쫓음"]
    n = max(1, len(d))
    hc = collections.Counter(r["how"] for r in d)
    hcc = collections.Counter(r["how"] for r in c)
    return dict(flee=hc["도주패"] / n, off=sum(r["t_off"] is not None for r in d) / n,
                turn10=sum(r["turn10"] for r in d) / n, v10=sum(r["v10"] for r in d) / n,
                chase_off=sum(r["off_frac"] for r in c) / max(1, len(c)), chase_draw=(hcc["무"]) / max(1, len(c)),
                d_win=(hc["격추승"] + hc["판정승"] + hc["상대실격"]) / n, d_loss=(hc["피격패"] + hc["판정패"] + hc["도주패"] + hc["고도실격"]) / n)


def main():
    last, ok_streak = None, 0
    while True:
        zs = sorted(SNAPS.glob("s68_it*.zip"), key=lambda p: int(re.search(r"it(\d+)", p.stem).group(1)))
        z = zs[-1] if zs else None
        if z is not None and z != last and time.time() - z.stat().st_mtime > 30:
            last = z
            try:
                pm = p_minus(str(z))
                g = diag(str(z))
            except Exception as e:                      # 깨진 파일 · 쓰는 중 -- 다음 회차
                with LOG.open("a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.now():%m-%d %H:%M} {z.stem}: {e}\n")
                time.sleep(EVERY)
                continue
            ok = pm >= 0.35 and g["flee"] <= 0.05 and g["off"] >= 0.5 and g["chase_off"] >= 0.5
            ok_streak = ok_streak + 1 if ok else 0
            line = (f"{datetime.now():%m-%d %H:%M} {z.stem}: 쫓김 P(-) {pm:.0%} · 도주패 {g['flee']:.0%} · 공격자리 잡음 {g['off']:.0%} · "
                    f"10초 선회 {g['turn10']:.1f}°/s 속도 {g['v10']:.0f}kt · 승 {g['d_win']:.0%} 패 {g['d_loss']:.0%} | "
                    f"쫓음 공격자리 시간 {g['chase_off']:.0%} 무 {g['chase_draw']:.0%} | 기준 {'넘음' if ok else '아직'} ({ok_streak}/2)")
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            print(line, flush=True)
            if ok_streak >= 2:
                print("탐색 기준 두 번 연속 넘음 -- 하드코딩 추격 보상 뺄 때", flush=True)
                return
        if datetime.now() >= DEADLINE:
            print("12-03 14:00 -- 마감 전 임시 항 빼는 시각", flush=True)
            return
        time.sleep(EVERY)


if __name__ == "__main__":
    main()

"""행동 격자 (`my_actions`) 가 학습 · CPU 맞대결 · 제출 · 교수님 환경에서 **같은 값**인가.

    python test/test_actions.py            # 9 칸 · q27 · q33 · q21 · q15 를 프로세스 하나씩 (CPU)

격자는 프로세스가 뜰 때 `AIRCOMBAT_ACTION_GRID` 로 정해지므로 격자마다 프로세스를 따로 띄운다.

1. 교수님 풀이      `templates/project_wvr/arena.decoder` (팀의 ACTION_MODE 로 푼다) 가 칸마다 격자 값을 낸다 --
                   잘게 자른 격자는 continuous 로 [-1, 1] 두 값, 9 칸은 discrete 칸 번호
2. CPU 관측         `my_observation.action_deltas` (제출 `wrappers.State.note_action` 이 부른다) 가 같은 값 (float32 비트)
3. GPU 엔진 · 관측  `gpu/combat.decode_action` · `GpuVec._decode` 가 같은 값 (float32 비트), 델타 -> 칸 되찾기가 제자리
4. 9 칸 구성원      `league.StackedActor.to_run_grid` 로 옮긴 머리의 행동 분포가 옛 9 칸과 같다 (합산 순서 차 1e-5 안,
                   argmax 전부 일치), 없는 칸 확률은 정확히 0
5. 엔트로피 목표    칸 수가 늘면 목표가 커지고 ln(칸 수) 를 안 넘는다
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
REPO = STUDENT.parent
GRIDS = ("", "q27", "q33", "q21", "q15")


def check() -> int:
    import numpy as np
    import torch

    sys.path.insert(0, str(STUDENT))
    sys.path.insert(0, str(STUDENT / "gpu"))
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "templates" / "project_wvr"))
    import my_actions as ACT
    import my_observation as O
    from gpu import combat as C
    from gpu import league as L
    import arena

    bad = 0
    tbl, unit = ACT.TABLE, ACT.unit_table()
    n = ACT.N
    print(f"== {ACT.SPEC or '9 칸 (기본)'}: {ACT.name()}")

    # 1. 교수님 풀이
    dec = arena.decoder("continuous" if ACT.QUANT else "discrete")
    got = np.array([dec(unit[i] if ACT.QUANT else i)[:2] for i in range(n)], dtype=np.float64)
    e1 = float(np.abs(got - tbl).max())
    bad += e1 > 0.0
    print(f"  1. 교수님 arena.decoder 대 격자        최대차 {e1:.1e}")

    # 2. CPU 관측 (제출 경로)
    cpu = np.array([O.action_deltas(unit[i] if ACT.QUANT else i) for i in range(n)], dtype=np.float32)
    e2 = float(np.abs(cpu.astype(np.float64) - tbl.astype(np.float32).astype(np.float64)).max())
    bad += e2 > 0.0
    print(f"  2. my_observation.action_deltas        최대차 {e2:.1e} (float32)")

    # 3. GPU 엔진 · 관측
    idx = torch.arange(n)
    dh, dv = C.decode_action(idx)
    gpu = torch.stack((dh, dv), -1).numpy()
    e3 = float(np.abs(gpu.astype(np.float64) - cpu.astype(np.float64)).max())
    bad += e3 > 0.0 or C.ACTION_N != n
    from gpu import vec as V
    v = V.GpuVec(n, device="cpu", opponent="static", graph="off", log_envs=0, replay_env=None, obs_version=8)
    d0, d1 = v._decode(idx)
    back = v._deltas_to_index(torch.stack((d0, d1, torch.zeros_like(d0)), -1))
    e3b = float((torch.stack((d0, d1), -1).float() - torch.from_numpy(gpu)).abs().max())
    bad += e3b > 0.0 or not torch.equal(back, idx) or int(v._static[0]) != ACT.NOOP or v.action_n != n
    print(f"  3. combat.decode_action · GpuVec._decode  최대차 {e3:.1e} / {e3b:.1e}, 칸 되찾기 "
          f"{'제자리' if torch.equal(back, idx) else '어긋남'}, 변화 0 칸 {ACT.NOOP}")

    # 4. 9 칸 구성원을 이 격자로
    g = torch.Generator().manual_seed(3)
    sd = {"action_net.weight": torch.randn(9, 32, generator=g), "action_net.bias": torch.randn(9, generator=g)}
    out = L.StackedActor.to_run_grid(sd)
    h = torch.randn(4096, 32, generator=g)
    p_old = torch.softmax(h @ sd["action_net.weight"].t() + sd["action_net.bias"], -1)
    p_new = torch.softmax(h @ out["action_net.weight"].t() + out["action_net.bias"], -1)
    ix = torch.as_tensor(ACT.embed(ACT.LEGACY_TABLE))
    dp = float((p_new[:, ix] - p_old).abs().max())
    arg = bool(torch.equal(ix[p_old.argmax(-1)], p_new.argmax(-1)))
    off = torch.ones(n, dtype=torch.bool)
    off[ix] = False
    rest = float(p_new[:, off].max()) if bool(off.any()) else 0.0
    moved = np.abs(tbl[ix.numpy()] - ACT.LEGACY_TABLE).max()
    bad += dp > 1e-5 or (not arg) or rest != 0.0 or moved > 1e-6 or (not ACT.QUANT and out is not sd)
    print(f"  4. 9 칸 머리 -> {n} 칸: 분포 최대차 {dp:.1e}, argmax {'전부 일치' if arg else '어긋남'}, "
          f"없는 칸 확률 최대 {rest:.1e}, 칸 값 차 {moved:.1e}" + ("" if ACT.QUANT else "  (같은 격자 -- 손대지 않음)"))

    # 5. 엔트로피 목표
    t = ACT.ent_target(1.40, n)
    ok5 = (t == 1.40) if n == 9 else (1.40 < t < math.log(n))
    bad += not ok5
    print(f"  5. 엔트로피 목표 {t} (9 칸 1.40, 상한 ln {n} = {math.log(n):.3f})")
    print("  통과" if not bad else f"  실패 {bad}")
    return int(bad)


def main() -> int:
    if os.environ.get("_ACTIONS_CHILD") == "1":
        return check()
    fails = 0
    for gname in GRIDS:
        env = dict(os.environ, AIRCOMBAT_ACTION_GRID=gname, _ACTIONS_CHILD="1", PYTHONUTF8="1")
        r = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, capture_output=True,
                           text=True, encoding="utf-8")
        lines = [ln for ln in r.stdout.splitlines() if ln.strip() and "JSB" not in ln]
        print("\n".join(lines))
        if r.returncode != 0:
            fails += 1
            print("\n".join(r.stderr.splitlines()[-12:]))
    print("\n=== 통과 ===" if not fails else f"\n=== 실패 {fails} ===")
    return fails


if __name__ == "__main__":
    raise SystemExit(main())

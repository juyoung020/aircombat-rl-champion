"""정책 입력 관측을 실제 판에서 모은다 -- 출력층 바꾸기 (`tools_v11/regrid.py --fit`) 가 새 머리를 맞출 표본 (12-01).

    set AIRCOMBAT_ACTION_GRID=<그 정책의 격자>
    python tools_v11/collect_obs.py <정책.zip> <출력.pt> [--games 32] [--every 4] [--opp 이름=스펙 ...]

`gpu/val_gpu.run` (검증 맞대결, 결정론) 을 그대로 돌리면서 우리 정책 묶음이 받는 입력 (`_Group.act` 의 x, 정책이 보는 열만)
을 `--every` 스텝마다 저장한다.  출력 = {"x": (행, 입력 폭) fp16}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gpu"))

DEFAULT_OPPS = [
    "teamA_aggro=C:/aircombat-ab/comp/results/round3.zips/teamA_aggro.zip",
    "teamA_turtle=C:/aircombat-ab/comp/results/round3.zips/teamA_turtle.zip",
    "teamB_hitrun=C:/aircombat-ab/comp/results/round3.zips/teamB_hitrun.zip",
    "teamB_turnfight=C:/aircombat-ab/comp/results/round3.zips/teamB_turnfight.zip",
    "teamC_energy=C:/aircombat-ab/comp/results/round3.zips/teamC_energy.zip",
    "teamC_headon=C:/aircombat-ab/comp/results/round3.zips/teamC_headon.zip",
    "bt3=bt3", "bt4=bt4",
    "ext_team=team:C:/aircombat-ab/hunt/ext_models/ext_team",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--opp", nargs="*", default=DEFAULT_OPPS)
    ap.add_argument("--t-max", type=float, default=60.0, help="판 길이 [초] -- 한 스텝씩 도는 길이라 짧게 (교전은 앞 1 분에 몰린다)")
    a = ap.parse_args()
    from gpu import val_gpu as VG

    rows, step = [], [0]
    orig = VG._Group.act

    def act(self, x):
        out = orig(self, x)
        if getattr(self, "_own_rec", False):
            if step[0] % a.every == 0:
                xs = x[:, :self.d] if self.cols is None else x.index_select(1, self.cols)
                rows.append(xs.detach().to(torch.float16).cpu())
            step[0] += 1
        return out

    orig_init = VG._Group.__init__

    def init(self, sds, lo, m, device, own=False):
        orig_init(self, sds, lo, m, device, own=own)
        self._own_rec = bool(own)

    VG._Group.act = act
    VG._Group.__init__ = init
    opps = [tuple(o.split("=", 1)) for o in a.opp]
    res = VG.run([a.zip], opps, a.games, graph=False, t_max=a.t_max)
    x = torch.cat(rows)
    torch.save({"x": x}, a.out)
    print(f"관측 {x.shape[0]:,} 행 x {x.shape[1]} 칸 -> {a.out}  (상대 {len(opps)}, 판 {a.games}, {a.every} 스텝마다)")
    for z, r in res.items():
        for o, v in r.items():
            print(f"  {o}: 승 {v[0]} 무 {v[1]} 패 {v[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""크리틱 (가치망 V(s)) 이 실제 승패를 맞히나 (12-01 사용자 "성능 재는 건 크리틱이 잘하지 않나 -- 그 상태 때 크리틱 확률 보면 되잖아").

    python critic_check.py [--snap s68_it19300.zip] [--per 100]

극좌표 바둑판 기록 #18 ~ #23 (검증 상대 6) 1 단계 출발에서 상대마다 `per` 개를 같은 출발로 GPU 로 다시 돌려 (결과도 새로) 출발 · 1 · 3 · 5 초의
V(s) 를 크리틱 입력 (정책 입력 108 + 특권 14) 으로 계산 -> 승 vs 패 AUC, 결과별 V 평균, 근거리 방어 · 측면 위협만 따로.
V(s) = 지금 정책으로 이 상태에서 앞으로 받을 보상 (승패 + 모양 항) 할인 합의 예상값 -- 승률이 아니다.
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
sys.path.insert(0, str(HERE))
os.chdir(STUDENT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sim_worker as W  # noqa: E402
import board_weakness as BW  # noqa: E402

LAB = Path("C:/aircombat-ab/hunt/sim_lab")
TS = (0.0, 1.0, 3.0, 5.0)


class Critic(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        g = lambda k: sd[k].float()  # noqa: E731
        self.shift, self.scale, self.keep = g("vf_features_extractor.shift"), g("vf_features_extractor.scale"), sd["vf_features_extractor.keep"].bool()
        self.w = [(g("mlp_extractor.value_net.0.weight"), g("mlp_extractor.value_net.0.bias")),
                  (g("mlp_extractor.value_net.2.weight"), g("mlp_extractor.value_net.2.bias"))]
        self.head = (g("value_net.weight"), g("value_net.bias"))

    @torch.no_grad()
    def forward(self, x):
        z = ((x.float() - self.shift) * self.scale).clamp(-10, 10)
        h = torch.where(self.keep, z, torch.zeros_like(z))
        for w, b in self.w:
            h = torch.tanh(h @ w.T + b)
        return (h @ self.head[0].T + self.head[1])[:, 0]


def auc(pos, neg):
    """승 (pos) 의 V 가 패 (neg) 의 V 보다 클 확률."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    snap = sys.argv[sys.argv.index("--snap") + 1] if "--snap" in sys.argv else "C:/aircombat-ab/hunt/s68/snaps/s68_it19300.zip"
    per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 100
    sd = torch.load(io.BytesIO(zipfile.ZipFile(snap).read("policy.pth")), map_location="cpu", weights_only=False)
    crit = Critic(sd)
    rng = np.random.default_rng(0)
    rows = []
    for no in range(18, 24):
        m = json.loads((LAB / f"{no:04d}.json").read_text(encoding="utf-8"))["meta"]
        z = np.load(LAB / f"{no:04d}.npz")
        cells = [c for c in m["cells"] if c["stage"] == 1]
        pick = [cells[i] for i in rng.choice(len(cells), size=min(per, len(cells)), replace=False)]
        S0 = [z["S"][int(z["off"][c["k"]])].tolist() for c in pick]
        B = W._gpu_batch(snap, m["blue"]["spec"], S0, [[1.0, 1.0]] * len(pick), 120.0, 0, record_obs=False, full_obs_steps=int(TS[-1] / 0.05) + 2)
        XF = torch.tensor(B["XF"].astype(np.float32))
        for i, c in enumerate(pick):
            res = {1: "win", 2: "loss", 3: "draw", 4: "draw"}[int(B["OC"][i])]
            hr, hb = float(B["H"][i, int(B["L"][i]) - 1, 0]), float(B["H"][i, int(B["L"][i]) - 1, 1])
            if int(B["OC"][i]) in (1, 2) and hr > 0 and hb > 0 and abs(hr - hb) <= 0.02 and int(B["L"][i]) >= int(120.0 / 0.05) - 1:
                res = "draw"
            L = int(B["L"][i])
            vs = [float(crit(XF[i, min(int(t / 0.05), L - 1)][None])) for t in TS]
            sit, band, r = BW.situation(c["red"], c["blue"])
            rows.append(dict(opp=m["blue"]["label"], res=res, v=vs, sit=sit, r=r, L=L))
        print(f"#{no} {m['blue']['label']}: {len(pick)} 판 (GPU {B['sim_s']:.0f} 초)", flush=True)
    print(f"\n# 크리틱 V(s) vs 실제 결과 -- {len(rows)} 판 (승 {sum(r['res'] == 'win' for r in rows)} · 무 {sum(r['res'] == 'draw' for r in rows)} · 패 {sum(r['res'] == 'loss' for r in rows)})")
    for j, t in enumerate(TS):
        alive = [r for r in rows if r["L"] * 0.05 > t]
        w = [r["v"][j] for r in alive if r["res"] == "win"]
        lo = [r["v"][j] for r in alive if r["res"] == "loss"]
        d = [r["v"][j] for r in alive if r["res"] == "draw"]
        print(f"- {t:.0f} 초 ({len(alive)} 판 살아 있음): 승 vs 패 AUC {auc(w, lo):.2f} · V 평균 승 {np.mean(w):+.2f} / 무 {np.mean(d) if d else float('nan'):+.2f} / 패 {np.mean(lo):+.2f}")
    near = [r for r in rows if r["r"] < 2100 and r["sit"] in ("방어 출발", "측면 위협")]
    for j, t in enumerate(TS):
        alive = [r for r in near if r["L"] * 0.05 > t]
        w = [r["v"][j] for r in alive if r["res"] == "win"]
        lo = [r["v"][j] for r in alive if r["res"] == "loss"]
        print(f"  근거리 방어 · 측면 위협 {t:.0f} 초 ({len(alive)} 판): AUC {auc(w, lo):.2f} · 승 {len(w)} 패 {len(lo)}")
    for opp in sorted({r["opp"] for r in rows}):
        g = [r for r in rows if r["opp"] == opp]
        print(f"  {opp}: 출발 AUC {auc([r['v'][0] for r in g if r['res'] == 'win'], [r['v'][0] for r in g if r['res'] == 'loss']):.2f} · "
              f"3 초 AUC {auc([r['v'][2] for r in g if r['res'] == 'win' and r['L'] > 60], [r['v'][2] for r in g if r['res'] == 'loss' and r['L'] > 60]):.2f}")


if __name__ == "__main__":
    main()

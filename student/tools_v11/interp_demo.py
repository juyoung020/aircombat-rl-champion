"""신경망 내부 보기 맛보기 (12-01) -- Captum · nnsight · SAELens 를 우리 정책망 (판 11, 108 -> 512 -> 512 -> 기수 121 + 속도 81) 에.

    python interp_demo.py [--snap s68_it19300.zip] [--src 22]       (CPU 만 -- 학습이 GPU 를 쓴다)

극좌표 바둑판 기록 (`--src`) 에서 진 근거리 방어 · 측면 위협 출발 12 판과 공세 출발 12 판을 같은 출발로 10 초씩 다시 돌려 (CPU 배치 시뮬) 정책 입력을 모은 뒤
1. Captum (Integrated Gradients) -- 기수 결정이 관측 108 칸 중 어느 칸에 기대나
2. nnsight -- 방어 상황에서 더 켜지는 둘째 층 뉴런, 그 뉴런을 끄면 기수 결정이 바뀌나
3. SAELens (TopK SAE) -- 둘째 층 512 칸을 특징 1,024 개로 쪼개 방어 상황에만 켜지는 특징, 그 특징과 같이 움직이는 관측 칸
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("AIRCOMBAT_SIM_DEVICE", "cpu")
HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
sys.path.insert(0, str(HERE))
os.chdir(STUDENT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import sim_worker as W  # noqa: E402  (행동 격자 환경 변수 -- 학습과 같은 121 x 81)
import board_weakness as BW  # noqa: E402
import my_observation_v11 as O11  # noqa: E402

torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


class PolicyNet(nn.Module):
    """체크포인트 정책망을 이름 붙은 층으로 -- norm -> fc1 -> act1 (tanh) -> fc2 -> act2 (tanh) -> head (기수 121 + 속도 81 logits)."""

    def __init__(self, sd: dict, nh: int):
        super().__init__()
        self.register_buffer("shift", sd["pi_features_extractor.shift"].float())
        self.register_buffer("scale", sd["pi_features_extractor.scale"].float())
        self.register_buffer("keep", sd["pi_features_extractor.keep"].bool())
        self.fc1 = nn.Linear(*sd["mlp_extractor.policy_net.0.weight"].shape[::-1])
        self.fc2 = nn.Linear(*sd["mlp_extractor.policy_net.2.weight"].shape[::-1])
        self.head = nn.Linear(*sd["action_net.weight"].shape[::-1])
        self.act1, self.act2 = nn.Tanh(), nn.Tanh()
        with torch.no_grad():
            for a, b in ((self.fc1, "mlp_extractor.policy_net.0"), (self.fc2, "mlp_extractor.policy_net.2"), (self.head, "action_net")):
                a.weight.copy_(sd[b + ".weight"]); a.bias.copy_(sd[b + ".bias"])
        self.nh = nh

    def forward(self, obs108):
        x = torch.cat([obs108, torch.zeros(obs108.shape[0], self.shift.numel() - obs108.shape[1], dtype=obs108.dtype)], 1)
        z = ((x - self.shift) * self.scale).clamp(-10, 10)
        z = torch.where(self.keep, z, torch.zeros_like(z))
        return self.head(self.act2(self.fc2(self.act1(self.fc1(z)))))


def main():
    snap = sys.argv[sys.argv.index("--snap") + 1] if "--snap" in sys.argv else "C:/aircombat-ab/hunt/s68/snaps/s68_it19300.zip"
    src = int(sys.argv[sys.argv.index("--src") + 1]) if "--src" in sys.argv else 22
    lab = Path("C:/aircombat-ab/hunt/sim_lab")
    m = json.loads((lab / f"{src:04d}.json").read_text(encoding="utf-8"))["meta"]
    z = np.load(lab / f"{src:04d}.npz")
    dfn, off_ = [], []
    for c in m["cells"]:
        if c.get("stage", 1) != 1:
            continue
        s, band, r = BW.situation(c["red"], c["blue"])
        if s in ("방어 출발", "측면 위협") and r < 1100 and c["result"]["red"] == "loss":
            dfn.append(c)
        elif s == "공세 출발" and r < 2100:
            off_.append(c)
    dfn, off_ = dfn[:12], off_[:12]
    cells = dfn + off_
    S0 = [z["S"][int(z["off"][c["k"]])].tolist() for c in cells]
    print(f"# 기록 #{src} ({m['blue'].get('label')}) -- 근거리 방어 · 측면 위협 진 판 {len(dfn)} + 공세 출발 {len(off_)}, 같은 출발로 10 초씩 CPU 로 다시")
    B = W._gpu_batch(snap, m["blue"]["spec"], S0, [[1.0, 1.0]] * len(cells), 10.0, 0, record_obs=True)
    X, A, L = B["X"].astype(np.float32), B["A"], B["L"]

    zf = zipfile.ZipFile(snap)
    sd = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=False)
    nh = int(sd["act_factor"][0])
    net = PolicyNet(sd, nh).eval()
    names = list(O11.NAMES)
    # 정책 입력 프레임 모으기 (판 길이 안, 처음 6 초)
    rows, tag = [], []
    for i in range(len(cells)):
        n = min(int(L[i]), 120)
        rows.append(X[i, :n, :108]); tag += [1 if i < len(dfn) else 0] * n
    obs = torch.tensor(np.concatenate(rows))
    tag = np.array(tag)
    with torch.no_grad():
        logit = net(obs)
    hd_grid = torch.arange(nh, dtype=torch.float32) * (60.0 / (nh - 1)) - 30.0
    chosen = logit[:, :nh].argmax(1)
    rec = np.concatenate([A[i, :min(int(L[i]), 120), 0, 0] for i in range(len(cells))])
    ok = np.mean(np.abs(hd_grid[chosen].numpy() - rec) < 1e-3)
    print(f"정책망 복원 확인: 다시 만든 망의 기수 argmax 가 시뮬이 낸 기수 명령과 같은 프레임 {ok:.1%} ({len(rec)} 프레임)")

    # 1. Captum
    from captum.attr import IntegratedGradients
    f_hd = lambda x: net(x)[:, :nh]  # noqa: E731
    ig = IntegratedGradients(f_hd)
    sel = np.where(tag == 1)[0][::4]
    base = net.shift[:108].unsqueeze(0).expand(len(sel), -1)      # 정규화 0 = 평균 상태
    att = ig.attribute(obs[sel], baselines=base, target=chosen[sel], n_steps=32).detach().numpy()
    imp = np.abs(att).mean(0)
    print("\n## 1. Captum -- 근거리 방어 · 측면 위협 출발 (진 판) 에서 기수 결정이 기대는 관측 칸 (IG |기여| 평균, 상위 12)")
    for j in np.argsort(-imp)[:12]:
        print(f"- {names[j]:22s} {imp[j]:.3f}  (부호 평균 {att[:, j].mean():+.3f})")

    # 2. nnsight
    from nnsight import NNsight
    nm = NNsight(net)
    with nm.trace(obs):
        h2 = nm.act2.output.save()
    h2 = h2.detach() if hasattr(h2, "detach") else h2.value.detach()
    d = (h2[tag == 1].mean(0) - h2[tag == 0].mean(0)).numpy()
    top = np.argsort(-np.abs(d))[:8]
    print("\n## 2. nnsight -- 둘째 층에서 방어 상황 (vs 공세 출발) 에 가장 다르게 켜지는 뉴런")
    print("   " + ", ".join(f"#{j} {d[j]:+.2f}" for j in top))
    idx = torch.tensor(top[:5])
    with nm.trace(obs[tag == 1]):
        nm.act2.output[:, idx] = 0.0
        out_ab = nm.head.output.save()
    out_ab = out_ab.detach() if hasattr(out_ab, "detach") else out_ab.value.detach()
    ch2 = out_ab[:, :nh].argmax(1)
    c0 = chosen[torch.tensor(tag == 1)]
    dpsi = (hd_grid[ch2] - hd_grid[c0]).abs()
    print(f"   위 다섯 뉴런을 끄면 (방어 프레임 {len(c0)}) 기수 선택이 바뀐 프레임 {(ch2 != c0).float().mean():.0%}, 바뀐 크기 평균 {dpsi.mean():.1f} 도 · 최대 {dpsi.max():.1f} 도")

    # 3. SAELens
    from sae_lens import TopKTrainingSAE, TopKTrainingSAEConfig
    cfg = TopKTrainingSAEConfig(d_in=512, d_sae=1024, k=16)
    sae = TopKTrainingSAE(cfg)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    H = h2.float()
    for step in range(600):
        b = H[torch.randint(0, len(H), (512,))]
        rec_ = sae.decode(sae.encode(b))
        loss = ((rec_ - b) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        f = sae.encode(H)
        ev = 1 - ((sae.decode(f) - H) ** 2).sum() / ((H - H.mean(0)) ** 2).sum()
    fd, fo = (f[tag == 1] > 0).float().mean(0), (f[tag == 0] > 0).float().mean(0)
    spec = (fd - fo).numpy()
    zo = ((obs - net.shift[:108]) * net.scale[:108]).numpy()
    print(f"\n## 3. SAELens (TopK, 특징 1,024 · 한 프레임에 16 개) -- 둘째 층 복원 설명력 {ev:.0%}")
    print("   방어 상황에서만 자주 켜지는 특징 (켜지는 비율 방어 / 공세) 과 같이 움직이는 관측 칸:")
    for j in np.argsort(-spec)[:5]:
        a = f[:, j].numpy()
        cor = np.array([np.corrcoef(a, zo[:, q])[0, 1] if zo[:, q].std() > 1e-6 and a.std() > 1e-6 else 0.0 for q in range(108)])
        top3 = np.argsort(-np.abs(np.nan_to_num(cor)))[:3]
        print(f"   - 특징 #{j}: {fd[j]:.0%} / {fo[j]:.0%}  -- " + ", ".join(f"{names[q]} {cor[q]:+.2f}" for q in top3))


if __name__ == "__main__":
    main()

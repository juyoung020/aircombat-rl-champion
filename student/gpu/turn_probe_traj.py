"""학습된 정책이 **실제로 무엇을 하는지** 궤적으로 본다 (일회성).

보상 곡선이 올랐다는 것만으로는 "선회를 잘하게 됐다" 고 말할 수 없다.
여기서 보는 것: 정말 한 원을 그리며 도나, 아니면 좌우로 떨거나 나선 강하를 하나.
"""
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import combat as C                                  # noqa: E402
from turn_probe import TurnEnv, Net                 # noqa: E402

DEG = 180.0 / math.pi
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "tp_net.pt")
RANDOM = "--random" in sys.argv
V0 = [320.0, 400.0, 480.0, 560.0, 640.0]
n = len(V0)

env = TurnEnv(n, t_max=1e5, seed=11, device="cuda", graph=True,
              grid=(torch.tensor(V0), torch.full((n,), 20000.0)))
S = env.eng.reset()
env.obs.reset(); env.stack.zero_(); env.prev_v.copy_(S[:, 0, 6:9])
o = env.stack
env._push(env.obs(S)); env.diag2_init(S)

net = None
if not RANDOM:
    net = Net(env.obs_dim, C.ACTION_N).to("cuda")
    net.load_state_dict(torch.load(CKPT, map_location="cuda"))
    net.eval()

T = int(90 * C.DECISION_HZ)
rec, acts, sfull = [], [], []
with torch.no_grad():
    for t in range(T):
        if net is None:
            a = torch.randint(0, C.ACTION_N, (n,), device="cuda")
        else:
            a = net(o)[0].argmax(-1)
        acts.append(a.clone())
        o, r, done, Sf = env.step(a)
        sfull.append(Sf.clone())
        sp, hh, ph, th, cl = env.diag(Sf)
        dchi, nz, al, x, y = env.diag2(Sf)
        rec.append(torch.stack((r * C.DECISION_HZ, sp, hh, ph, th, cl,
                                dchi, nz, al, x, y), -1))
R = torch.stack(rec).cpu()
A = torch.stack(acts).cpu()
SFULL = torch.stack(sfull).cpu()          # (T, n, 2, 9)

# --- 궤적을 저장소의 리플레이 형식으로 저장 (plot_replay.py 가 읽는다) -------
if "--save-replay" in sys.argv:
    import json
    outdir = sys.argv[sys.argv.index("--save-replay") + 1]
    os.makedirs(outdir, exist_ok=True)
    COLS = ["t", "own_x", "own_y", "own_h", "own_phi", "own_theta", "own_psi",
            "opp_x", "opp_y", "opp_h", "opp_phi", "opp_theta", "opp_psi",
            "own_health", "opp_health", "in_wez", "opp_in_wez", "track_time",
            "own_a", "own_dh", "own_dv", "opp_a", "opp_dh", "opp_dv",
            "own_ail", "own_ele", "own_rud", "own_thr",
            "opp_ail", "opp_ele", "opp_rud", "opp_thr"]
    HD = (-30.0, 0.0, 30.0)
    SD = (-20.0, 0.0, 20.0)
    for i, v0 in enumerate(V0):
        fr = []
        for t in range(0, T, 2):                       # stride 2 = 0.1 s
            s0, s1 = SFULL[t, i, 0], SFULL[t, i, 1]
            a = int(A[t, i])
            fr.append([round((t + 1) / C.DECISION_HZ, 2)]
                      + [round(float(s0[k]), 4) for k in
                         (C.IX, C.IY, C.IH, C.IPHI, C.ITHETA, C.IPSI)]
                      + [round(float(s1[k]), 4) for k in
                         (C.IX, C.IY, C.IH, C.IPHI, C.ITHETA, C.IPSI)]
                      + [1.0, 1.0, 0, 0, 0.0]
                      + [a, HD[a // 3], SD[a % 3], 4, 0.0, 0.0]
                      + [0.0, 0.0, 0.0, round(float(R[t, i, 4]), 4)]
                      + [0.0, 0.0, 0.0, 0.0])
        meta = dict(ts=0.0, worker=0, ep=i, step=0, steps=len(fr),
                    t=round(T / C.DECISION_HZ, 2), outcome="timeout",
                    won=False, opponent="static", swapped=None, opp_rate=None,
                    opp_key="static", env=i, own_health=1.0, opp_health=1.0,
                    wez_time=0.0, first_wez=None, longest_track=0.0,
                    min_range=0.0, reward=0.0,
                    note="turn-probe: 선회율만 보상한 정책, 시작 %.0f kt" % v0)
        p = os.path.join(outdir, "ep_0_%d_timeout.json" % i)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(dict(meta=meta, cols=COLS, stride=2, frames=fr), f)
        print("replay ->", p)

print("정책:", "무작위" if RANDOM else CKPT)
for i, v0 in enumerate(V0):
    tail = R[int(20 * C.DECISION_HZ):, i]
    dch = tail[:, 6]
    net_c, abs_c = float(dch.sum()), float(dch.abs().sum())
    print("\n--- 시작 %.0f kt ---" % v0)
    print("  마지막 70 초 평균: omega %.2f d/s  v %.1f kt  bank %.1f  nz %.2f"
          "  alpha %.1f  thr %.2f  climb %.1f ft/s  h %.0f ft"
          % (float(tail[:, 0].mean()), float(tail[:, 1].mean()),
             float(tail[:, 3].mean()), float(tail[:, 7].mean()),
             float(tail[:, 8].mean()), float(tail[:, 4].mean()),
             float(tail[:, 5].mean()), float(tail[:, 2].mean())))
    print("  원선회 비율 %.3f  (|부호합| %.0f deg / 절대합 %.0f deg)"
          % (abs(net_c) / max(abs_c, 1e-6), abs(net_c), abs_c))
    print("  고도 최저/최고 %.0f / %.0f ft  (스폰 20,000)"
          % (float(tail[:, 2].min()), float(tail[:, 2].max())))
    ah = torch.bincount(A[:, i], minlength=9).float()
    ah = ah / ah.sum()
    print("  행동 %% : " + " ".join("%.0f" % (100 * x) for x in ah)
          + "   기수(-30/0/+30) %.0f/%.0f/%.0f  속도(-20/0/+20) %.0f/%.0f/%.0f"
          % (100 * ah[0:3].sum(), 100 * ah[3:6].sum(), 100 * ah[6:9].sum(),
             100 * (ah[0] + ah[3] + ah[6]), 100 * (ah[1] + ah[4] + ah[7]),
             100 * (ah[2] + ah[5] + ah[8])))
    print("  궤적 (10 초마다  x, y, h, v, bank):")
    for t in range(0, T, int(10 * C.DECISION_HZ)):
        print("    t=%4.0fs  x %8.0f  y %8.0f  h %6.0f  v %5.1f  bank %5.1f"
              % (t / C.DECISION_HZ, R[t, i, 9], R[t, i, 10], R[t, i, 2],
                 R[t, i, 1], R[t, i, 3]))

# =============================================================================
# 🔴 시간에 따라 정책이 바뀌나 -- 스윕이 원리적으로 못 찾는 것
#
# 급유 램프로 중량이 판 내내 늘어난다.  "최적 속도" 가 고정이면 아래 표의 v 가
# 평평할 것이고, 시간에 따라 움직이면 정책이 중량에 맞춰 속도를 옮기고 있다는 뜻.
# =============================================================================
print("\n\n=== 경과 시간별 거동 (시작 속도 전부 합친 평균) ===")
print(" t 창   | omega | v kt  | bank | nz   | thr  | climb | 기수-30/0/+30 |"
      " 속도-20/0/+20")
W = int(10 * C.DECISION_HZ)
for w in range(0, R.shape[0] // W):
    sl = slice(w * W, (w + 1) * W)
    seg, a = R[sl], A[sl].reshape(-1)
    ah = torch.bincount(a, minlength=9).float()
    ah = ah / ah.sum()
    print("%3d-%3d | %5.2f | %5.1f | %4.1f | %4.2f | %4.2f | %5.1f |"
          " %3.0f/%3.0f/%3.0f | %3.0f/%3.0f/%3.0f"
          % (w * 10, w * 10 + 10, float(seg[..., 0].mean()),
             float(seg[..., 1].mean()), float(seg[..., 3].mean()),
             float(seg[..., 7].mean()), float(seg[..., 4].mean()),
             float(seg[..., 5].mean()),
             100 * ah[0:3].sum(), 100 * ah[3:6].sum(), 100 * ah[6:9].sum(),
             100 * (ah[0] + ah[3] + ah[6]), 100 * (ah[1] + ah[4] + ah[7]),
             100 * (ah[2] + ah[5] + ah[8])))

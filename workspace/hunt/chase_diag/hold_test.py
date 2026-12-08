import os, sys
os.environ.update(AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_MATCH5_P="0.75", AIRCOMBAT_MATCH5_HEADON_P="0.3333", AIRCOMBAT_RAND_START_P="0.1",
                  AIRCOMBAT_RAND_DIST_M="400,5000", AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", AIRCOMBAT_START_POS_M="300", PYTHONUTF8="1",
                  AIRCOMBAT_REWARD_FILE="C:/aircombat-ab/hunt/reward_v20/reward.yaml", AIRCOMBAT_REWARD_PLUGIN="C:/aircombat-ab/hunt/reward_v20/plugin_v20.py")
sys.path[:0] = ["C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student", "C:/aircombat-rl-private"]
import numpy as np, torch
from gpu import vec as V
from gpu import reward_t as GR
GR.PLUGIN.DEBUG = True
N, T = 384, 2400
v = V.GpuVec(N, device="cpu", opponent="ace", t_max=120.0, seed=5, graph="none", log_envs=0, replay_env=None, bootstrap=True, obs_version=13)
v.reset(seed=5)
rng = np.random.default_rng(1)
keys = ("brake", "c_aim", "c_close", "c_ovs", "d_turn", "d_asp", "d_rev", "d_corner", "d_open", "h_hold", "h_pen", "t_close", "t_aim")
acc = {k: torch.zeros(N) for k in keys}
cls = None; done_any = torch.zeros(N, dtype=torch.bool)
for k in range(T):
    v.step(torch.as_tensor(rng.integers(0, 9, N)))
    L = GR.PLUGIN.LAST
    if k == 2:
        cls = torch.where(L["_chased"] > 0.5, 1, torch.where(L["_chasing"] > 0.5, 2, 0))
    live = ~done_any
    for kk in keys:
        acc[kk] += L[kk].float() * live
    done_any |= (v.eng.n_step == 0)
for c, nm in ((1, "쫓김"), (2, "쫓음"), (0, "그 외")):
    m = cls == c
    print(f"{nm} {int(m.sum())} 판 (첫 판만, 120 초 · 무작위 행동 · 상대 ace): " + " · ".join(f"{kk} {float(acc[kk][m].mean()):+.3f}" for kk in keys))

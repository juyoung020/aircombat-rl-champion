import os, sys
os.environ.update(AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_RAND_START_P="0",
                  AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", AIRCOMBAT_START_POS_M="300", PYTHONUTF8="1",
                  AIRCOMBAT_REWARD_FILE="C:/aircombat-ab/hunt/reward_v20/reward.yaml", AIRCOMBAT_REWARD_PLUGIN="C:/aircombat-ab/hunt/reward_v20/plugin_v20.py")
sys.path[:0] = ["C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student", "C:/aircombat-rl-private"]
import numpy as np, torch
from gpu import vec as V
from gpu import reward_t as GR
GR.PLUGIN.DEBUG = False
N = 256
v = V.GpuVec(N, device="cuda", opponent="self", t_max=30.0, seed=3, graph="full", log_envs=0, replay_env=None, bootstrap=True, obs_version=13)
v.reset(seed=3)
rng = np.random.default_rng(0)
tot = cnt = bad = 0; ch = []
sp = v.stack[:, 108:115].clone()
for k in range(300):
    v.step(torch.as_tensor(rng.integers(0, 9, N)).cuda())
    rin = v.rw.rw if hasattr(v.rw, "rw") else v.rw
    c = rin._pstate[:, 9]; b = torch.zeros_like(c)
    pos = b > 0
    cnt += int(pos.sum()); tot += N
    bad += int((pos & ((c < 0.5) | (rin.cmd >= 0))).sum())
    if k == 5:
        ch = c.clone()
        obs_chased = v.stack[:, 111].clone()          # spawn_chase_ahead = 쫓김
print(f"brake>0 스텝 {cnt}/{tot}, 조건 어긋남 {bad}")
print(f"5 스텝째 쫓김 판 (플러그인) {int((ch > 0.5).sum())} / 관측 칸 쫓김 {int((obs_chased > 0.5).sum())} / 일치 {int(((ch > 0.5) == (obs_chased > 0.5)).sum())}/{N}")
print("brake 값", float(b.max()))

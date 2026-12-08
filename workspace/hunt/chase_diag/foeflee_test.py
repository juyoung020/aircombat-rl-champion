import os, sys, math
os.environ.update(AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_RAND_START_P="0",
                  AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", AIRCOMBAT_START_POS_M="0", AIRCOMBAT_FLEE_TIME_S="15",
                  AIRCOMBAT_FOE_FLEE_WIN="1", PYTHONUTF8="1",
                  AIRCOMBAT_REWARD_FILE="C:/aircombat-ab/hunt/reward_v20/reward.yaml", AIRCOMBAT_REWARD_PLUGIN="C:/aircombat-ab/hunt/reward_v20/plugin_v20.py")
sys.path[:0] = ["C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student", "C:/aircombat-rl-private"]
import numpy as np, torch
from gpu import vec as V, combat as C
N = 128
v = V.GpuVec(N, device="cpu", opponent="static", t_max=120.0, seed=3, graph="none", log_envs=0, replay_env=None, bootstrap=True, obs_version=13)
v.reset(seed=3)
tab = torch.stack(v._decode(torch.arange(9)), -1)[:, :2].float()
first_done = torch.zeros(N, dtype=torch.bool); res = {}
for k in range(2400):
    eng = C.look_batch(v.eng.S); side = torch.sign(eng["ata_signed"][:, 0].float())
    dh, dv = torch.clamp(eng["ata_signed"][:, 0].float() * 57.3, -30, 30), torch.full((N,), -20.0)   # 상대를 겨누며 감속 -- 상대 (곧게 감) 가 멀어져 도주 조건
    a = ((tab[None, :, 0] - dh[:, None]) ** 2 + (tab[None, :, 1] - dv[:, None]) ** 2).argmin(1)
    out = v.step(a)
    rew = out[1] if isinstance(out, tuple) else None
    oc = v.eng.last_outcome if hasattr(v.eng, "last_outcome") else None
    nd = (v.eng.n_step == 0) & ~first_done
    if nd.any():
        for i in nd.nonzero().flatten().tolist():
            res[i] = (k * 0.05, float(rew[i]) if rew is not None else None)
        first_done |= nd
    if first_done.all(): break
ts = [t for t, r in res.values()]; rs = [r for t, r in res.values() if r is not None]
print(f"끝난 판 {len(res)}/{N}, 끝난 시각 중앙 {np.median(ts):.1f}s (30 초 근처면 상대 도주 실격), 마지막 스텝 보상 중앙 {np.median(rs) if rs else 'n/a'}")
print("끝난 시각 분포", np.percentile(ts, [10, 50, 90]).round(1) if ts else None)

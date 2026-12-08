"""쫓김 판 보상이 사용자 순서 (기다리기 -> 꺾기 -> 감속 -> 꼬리 잡기) 를 가장 높게 치는지 -- 규칙 조종 셋을 ace (쫓는 쪽) 상대로."""
import os, sys, math
os.environ.update(AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_RAND_START_P="0",
                  AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", AIRCOMBAT_START_POS_M="300", AIRCOMBAT_FLEE_TIME_S="15", PYTHONUTF8="1",
                  AIRCOMBAT_ACE_ALT_HOLD="1",
                  AIRCOMBAT_REWARD_FILE="C:/aircombat-ab/hunt/reward_v20/reward.yaml", AIRCOMBAT_REWARD_PLUGIN="C:/aircombat-ab/hunt/reward_v20/plugin_v20.py")
sys.path[:0] = ["C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student", "C:/aircombat-rl-private"]
import numpy as np, torch
from gpu import vec as V, combat as C
from gpu import reward_t as GR
GR.PLUGIN.DEBUG = True
N, T = 1024, 1200
KEYS = ("d_corner", "d_open", "d_turn", "d_asp", "brake", "d_rev")
def run(policy):
    v = V.GpuVec(N, device="cuda", opponent="ace", t_max=60.0, seed=7, graph="none", log_envs=0, replay_env=None, bootstrap=True, obs_version=13)
    v.reset(seed=7)
    tab = torch.stack(v._decode(torch.arange(9, device='cuda')), -1)[:, :2].float()      # 칸 -> (기수, 속도)
    acc = {k: torch.zeros(N, device='cuda') for k in KEYS}; tot = torch.zeros(N, device='cuda'); alive = torch.ones(N, dtype=torch.bool, device='cuda')
    win = torch.zeros(N, device='cuda'); loss = torch.zeros(N, device='cuda')
    chased = None
    for k in range(T):
        S = v.eng.S.float(); eng = C.look_batch(v.eng.S)
        r = eng["r"][:, 0].float(); rdot = eng["r_dot"][:, 0].float(); side = torch.sign(eng["ata_signed"][:, 0].float())
        ata_me, ata_op = eng["ata"][:, 0].float(), eng["ata"][:, 1].float()
        kt = torch.sqrt((S[:, 0, 6:9] ** 2).sum(-1)) / C.KT_TO_MS
        dh, dv = policy(r, rdot, side, ata_me, ata_op, kt, k * 0.05)
        a = ((tab[None, :, 0] - dh[:, None]) ** 2 + (tab[None, :, 1] - dv[:, None]) ** 2).argmin(1)
        out = v.step(a)
        L = GR.PLUGIN.LAST
        if chased is None:
            chased = L["_chased"] > 0.5
        for kk in KEYS:
            acc[kk] += L[kk].float() * alive
        tot += L["chased"].float() * alive + L["brake"].float() * alive
        oc = v.eng.last_outcome if hasattr(v.eng, "last_outcome") else None
        nd = (v.eng.n_step == 0) & alive
        alive &= ~nd
    m = chased
    return {kk: float(acc[kk][m].mean()) for kk in KEYS}, float(tot[m].mean()), int(m.sum())
corner = lambda kt: torch.where(kt < 490, torch.full_like(kt, 20.), torch.where(kt > 510, torch.full_like(kt, -20.), torch.zeros_like(kt)))
def run_away(r, rdot, side, am, ao, kt, t):
    return torch.zeros_like(r), torch.full_like(r, 20.)
def break_now(r, rdot, side, am, ao, kt, t):
    return 30. * side, corner(kt)
def sequence(r, rdot, side, am, ao, kt, t):
    off = (am < math.radians(45)) & (ao > math.pi / 2) & (r < 3000)
    near = r < 1800
    face = (t > 10.0) & (rdot > -5.0) & (am > math.radians(45))
    dh = torch.where(near | off | face, 30. * side, torch.zeros_like(r))
    brake = near & (rdot < -15) & (kt > 420) & ~off
    dv = torch.where(brake, torch.full_like(r, -20.), corner(kt))
    return dh, dv
for nm, p in (("곧게 달아나기", run_away), ("바로 꺾기", break_now), ("순서대로", sequence)):
    a, t, n = run(p)
    print(f"{nm:8s} 쫓김 {n} 판  추격 항 합 {t:+.3f}  | " + " · ".join(f"{k} {v:+.3f}" for k, v in a.items()), flush=True)

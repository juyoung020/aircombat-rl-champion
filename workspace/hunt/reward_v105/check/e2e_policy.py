"""학습 환경 (`gpu/vec.GpuVec`, 관측 판 9 · 6 자유도 엔진) 을 CPU 에서 그대로 띄워 판 10 플러그인을 꽂고 판 끝까지 돌린다 (호출 시험).

    python e2e_cpu.py <환경 수> <스텝 수> [q27]          예: python e2e_cpu.py 24 2460 q27   (CPU 로 약 3 분)

보는 것: 임포트 · init · terms · reset 이 학습 호출 순서대로 돈다, 보상 · 관측이 유한하다, 판이 끝난 환경의 플러그인 상태가
0 으로 돌아간다, 판 끝 스텝의 판정 규칙 항이 결과 코드와 맞는다.  상대는 ace, 행동은 절반 무작위 · 절반 한쪽 최대 선회.
GPU 를 쓰지 않는다 (CUDA_VISIBLE_DEVICES 를 비운다) -- CUDA 그래프 캡처는 이 시험에 없다 (graphlint.py 머리말).
"""
import collections
import os
import sys
import time

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # reward_v105
os.environ["AIRCOMBAT_REWARD_FILE"] = os.path.join(R, "reward.yaml")
os.environ["AIRCOMBAT_REWARD_PLUGIN"] = os.path.join(R, "plugin_v10.py")
os.environ["AIRCOMBAT_EXP_REWARD_FILE"] = os.path.join(R, "exploiters.yaml")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if len(sys.argv) > 3:
    os.environ["AIRCOMBAT_ACTION_GRID"] = sys.argv[3]
os.environ["AIRCOMBAT_TAIL_START_P"] = "0.25"
STUDENT = r"C:\aircombat-rl-private\student"
sys.path.insert(0, os.path.join(STUDENT, "gpu"))
sys.path.insert(0, STUDENT)

import torch  # noqa: E402

torch.set_num_threads(4)
import vec as V  # noqa: E402
from gpu import combat as C  # noqa: E402
from gpu import reward_t as GR  # noqa: E402

n, steps = int(sys.argv[1]), int(sys.argv[2])
P = GR.PLUGIN
assert P is not None and P.__file__.endswith("plugin_v10.py"), "플러그인이 안 실렸다"
P.DEBUG = True
env = V.GpuVec(n, device="cpu", opponent="ace", graph=False, seed=3, t_max=120.0, bootstrap=False,
               log_envs=0, replay_env=None, obs_version=9, fused_obs=False)
obs = env.reset(seed=3)
print("관측", tuple(obs.shape), " 행동 칸", C.ACTION_N, " 보상 가중치", {k: v for k, v in env.rw.w.items() if v}, flush=True)
g = torch.Generator().manual_seed(0)
tot = torch.zeros(n)
ends = []
bad = 0
t0 = time.time()
st = env.rw._pstate
import my_network as N
pol = N.load(r"C:/aircombat-ab/hunt/s65/snaps/s65_it78000.zip", "cpu").policy
pol.set_training_mode(False)
for k in range(steps):
    with torch.no_grad():
        a = pol.get_distribution(obs.float()).distribution.logits.argmax(-1)   # 학습자 = 제출본 (이기는 판 · 판정승 · 무가 나오게)
    a[: n // 8] = torch.randint(0, C.ACTION_N, (n // 8,), generator=g)          # 몇 자리는 무작위 (지는 판)
    obs, rew, done, aux = env.step(a)
    rew = rew.clone()
    bad += int((~torch.isfinite(rew)).sum()) + int((~torch.isfinite(obs)).sum())
    tot += rew
    if bool(done.any()):
        oc = aux["outcome"]
        for i in done.nonzero().flatten().tolist():
            ends.append((k, i, int(oc[i]), float(tot[i]), {t: float(v[i]) for t, v in P.LAST.items()}))
            tot[i] = 0.0
        assert float(st[done].abs().max()) == 0.0, "끝난 판의 플러그인 상태가 안 지워졌다"
print(f"{steps} 스텝 x {n} 환경  {time.time() - t0:.0f} 초  끝난 판 {len(ends)}  유한하지 않은 값 {bad}")
names = {C.KILL: "kill", C.DIED: "died", C.MUTUAL: "mutual", C.TIMEOUT: "timeout"}
print("결과", dict(collections.Counter(names[e[2]] for e in ends)))
for e in ends[:8]:
    print(f"  스텝 {e[0]:5d} 환경 {e[1]:3d} {names[e[2]]:8s} 판 합 {e[3]:+.3f}  끝 스텝 항 " +
          " ".join(f"{t}={v:+.3f}" for t, v in e[4].items()))
for e in ends:
    L = e[4]                                   # 판 10.5 결과 항 (11-30): draw · kb (격추 가점) · tw (판정승 감점) · flee
    nm = names[e[2]]
    if nm in ("mutual", "timeout"):
        assert abs(L["draw"] + P.W_DRAW) < 1e-6 and L["kb"] == 0 and L["tw"] == 0, e
    if nm == "died":
        assert L["kb"] == 0 and L["tw"] == 0, e
    if nm == "kill":
        assert (abs(L["kb"] - P.W_KILL_BONUS) < 1e-6 and L["tw"] == 0) or (L["kb"] == 0 and abs(L["tw"] + P.W_TIMEOUT_WIN) < 1e-6)             or (abs(L["draw"] + P.W_DRAW) < 1e-6), e     # 격추 / 판정승 / 0.02 이하 판정 (무승부로 바로잡힘)
c = collections.Counter((names[e[2]], "kb" if e[4]["kb"] else "tw" if e[4]["tw"] else "draw" if e[4]["draw"] else "-") for e in ends)
print("결과 x 붙은 항", dict(c))
assert bad == 0
print("통과" if ends else "끝난 판이 없다 (스텝 수를 늘린다)")

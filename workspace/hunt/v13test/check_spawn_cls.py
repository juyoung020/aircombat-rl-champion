"""판 13 출발 7 칸이 실제 학습 출발과 맞나 (12-02 사용자 "스폰에 따라 맞게 분류하는지 관측 데이터를 봐 줘").

학습과 같은 출발 설정 (train.sh 의 MATCH5 · RAND_START 값) 으로 학습 배선 (`GpuVec(obs_version=13)`) 을 짧은 판 (1 초) 으로 돌려
새 판마다 (1) 정책이 받은 관측의 출발 칸 (학습자 · 상대 좌석) 과 (2) 검증의 출발 글자 (`val_kernel.start_code` -- 학습 출발 생성기 모양
그대로 절대 좌표로 가르는 따로 만든 판정) 를 맞대 혼동표를 낸다.
"""
import os
import sys

os.environ.update(AIRCOMBAT_DAMAGE="aimaspect", AIRCOMBAT_MATCH5_P="0.6", AIRCOMBAT_MATCH5_HEADON_P="0.3333",
                  AIRCOMBAT_MATCH5_EXACT_P="0.3", AIRCOMBAT_START_POS_M="300", AIRCOMBAT_RAND_START_P="0.1",
                  AIRCOMBAT_RAND_DIST_M="400,5000", AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_SPAWN_SPEED_P="0", PYTHONUTF8="1")
sys.path[:0] = ["C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student", "C:/aircombat-rl-private"]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gpu import vec as V  # noqa: E402
from gpu import val_kernel as VK  # noqa: E402

N, STEPS = 4096, 200
KO = ["나란히서", "나란히동", "쫓음", "쫓김", "정면", "그 외"]
CODE = {"a": 0, "b": 1, "c": 2, "d": 3, "h": 4, "r": 5}
v = V.GpuVec(N, device="cuda", opponent="self", t_max=1.0, seed=11, graph="full", log_envs=0, replay_env=None,
             bootstrap=True, obs_version=13)
v.reset(seed=11)
conf = np.zeros((2, 6, 6), dtype=np.int64)            # 좌석, 검증 글자, 관측 칸
bad_side = 0
rng = np.random.default_rng(0)
ex = []
for k in range(STEPS):
    new = (v.eng.n_step == 0).nonzero().flatten().tolist() if k else list(range(N))
    if new:
        S = v.eng.S[new].double().cpu().numpy()
        own = v.stack[new, 108:115].float().cpu().numpy()
        foe = v.foe_stack[new, 108:115].float().cpu().numpy()
        for j in range(len(new)):
            for seat, sp in ((0, own[j]), (1, foe[j])):
                s = S[j] if seat == 0 else S[j][::-1]
                g = CODE[VK.start_code(s)]
                c = int(np.argmax(sp[:6]))
                conf[seat, g, c] += 1
                if g != c and len(ex) < 12:
                    dx, dy = s[1, 0] - s[0, 0], s[1, 1] - s[0, 1]
                    ex.append((seat, KO[g], KO[c], round(float(np.hypot(dx, dy))), round(float(np.degrees(s[0, 5])) % 360),
                               round(float(np.degrees(s[1, 5])) % 360), round(float(s[0, 0])), round(float(s[1, 0]))))
                if c in (0, 1):
                    brg = (np.degrees(np.arctan2(s[1, 0] - s[0, 0], s[1, 1] - s[0, 1]) - s[0, 5]) + 180) % 360 - 180
                    bad_side += int(np.sign(brg) != np.sign(sp[6]))
    v.step(torch.as_tensor(rng.integers(0, 9, N)).to(v.device))
for seat, nm in ((0, "학습자 좌석"), (1, "상대 좌석")):
    M = conf[seat]
    print(f"\n{nm} -- 새 판 {M.sum():,}  (행 = 검증 출발 글자 · 학습 출발 생성기 모양, 열 = 관측 출발 칸)")
    print("            " + "".join(f"{k:>8s}" for k in KO))
    for g in range(6):
        print(f"  {KO[g]:8s}" + "".join(f"{M[g, c]:8d}" for c in range(6)) + f"   맞음 {M[g, g] / max(1, M[g].sum()):.1%}")
    print(f"  출발 비율 (관측): " + " · ".join(f"{KO[c]} {M[:, c].sum() / M.sum():.1%}" for c in range(6)))
print(f"\n나란히 판의 '상대 쪽' 칸이 실제 방위와 다른 판: {bad_side}")
print("갈린 판 예 (좌석, 검증, 관측, 거리 m, 내 기수, 상대 기수, 내 x, 상대 x):")
for e in ex:
    print("  ", e)

"""이산 DQN 학습기 (2026-11-21 사용자 "DQN 으로 한번 학습해 보고 싶다" -> "이산 DQN").

PPO 학습기 (`train_gpu.py`) 와 같은 GPU 환경 · 관측 판 8 · 보상 (`AIRCOMBAT_REWARD_FILE` · `_PLUGIN`) 을 쓴다.
다른 것은 학습 방식뿐이다:

    Q 신경망    x512 와 같은 모양 (관측 정규화 -> Linear-Tanh 512 x 2 -> 9 칸).  저장도 같은 PPO zip 꼴이라
               결정론 행동 (argmax) = 탐욕 Q 행동 -- 평가 (`my_gauntlet`) · 제출 (`my_submit`) 이 그대로 돈다.
               관측 정규화 통계는 같은 관측 판의 x512 것을 얼려 쓴다 (값의 눈금만 -- 상대로 쓰는 것이 아니다).
    갱신        Double DQN, n-스텝 반환 (n, gamma), Huber 손실, 목표망 부드러운 갱신 (tau), Adam.
    탐색        epsilon-탐욕, 처음 1.0 -> EPS_END 로 선형.
    재생 버퍼   GPU 텐서 (관측 fp16 둘), 고리.
    상대        `GpuVec(opponent="self")` 의 상대 칸 -- ace 칸 + 자기 과거 사본 칸 (풀에 쌓아 돌려 꽂는다).

    python gpu/train_dqn.py --run-dir C:/aircombat-ab/hunt/d512 --template <x512 zip>

`<run-dir>/v2obs/last.zip` · `last.json` (`iters` = 갱신 묶음 수) 는 `hunt/eval_iter.sh` 가 그대로 읽는다.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import combat as C            # noqa: E402
import my_network as N        # noqa: E402
from vec import GpuVec        # noqa: E402


def q_values(pol, x):
    """정책 모듈의 actor 경로 = Q (M, 9)."""
    return pol.action_net(pol.mlp_extractor.forward_actor(pol.pi_features_extractor(x.float())))


class QSlot:
    """상대 칸 하나 -- 얼린 Q 사본, epsilon 탐욕 (`GpuVec._foe_actions` 가 부르는 꼴)."""

    def __init__(self, pol, eps: float) -> None:
        self.pol, self.eps = pol, float(eps)

    @torch.no_grad()
    def __call__(self, x, deterministic: bool = False):
        a = q_values(self.pol, x).argmax(-1)
        r = torch.randint(0, 9, a.shape, device=a.device)
        a = torch.where(torch.rand(a.shape, device=a.device) < self.eps, r, a)
        return (a,)


class AceSlot:
    """상대 칸 하나 -- ace 봇 (델타를 가장 가까운 격자 칸으로)."""

    def __init__(self, vec: GpuVec, i: int) -> None:
        self.vec, self.i = vec, int(i)

    @torch.no_grad()
    def __call__(self, x, deterministic: bool = False):
        v = self.vec
        lo, hi = v._bounds[self.i], v._bounds[self.i + 1]
        d = C.ace_deltas(v.eng.S[lo:hi])[:, 1].to(v.dtype)
        return (v._deltas_to_index(d),)


class Replay:
    """GPU 고리 버퍼 -- (관측, 행동, n-스텝 반환, 부트스트랩 배수, 다음 관측)."""

    def __init__(self, cap: int, dim: int, device) -> None:
        self.cap, self.n, self.i = int(cap), 0, 0
        f16 = dict(device=device, dtype=torch.float16)
        self.o = torch.zeros(self.cap, dim, **f16)
        self.o2 = torch.zeros(self.cap, dim, **f16)
        self.a = torch.zeros(self.cap, device=device, dtype=torch.int64)
        self.g = torch.zeros(self.cap, device=device, dtype=torch.float32)
        self.m = torch.zeros(self.cap, device=device, dtype=torch.float32)

    def add(self, o, a, g, m, o2) -> None:
        k = o.shape[0]
        idx = (torch.arange(k, device=o.device) + self.i) % self.cap
        self.o[idx] = o.to(torch.float16)
        self.o2[idx] = o2.to(torch.float16)
        self.a[idx], self.g[idx], self.m[idx] = a, g, m
        self.i = (self.i + k) % self.cap
        self.n = min(self.cap, self.n + k)

    def sample(self, b: int):
        j = torch.randint(0, self.n, (b,), device=self.o.device)
        return self.o[j].float(), self.a[j], self.g[j], self.m[j], self.o2[j].float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--template", required=True, help="같은 관측 판 · 몸통의 이산 PPO zip (모양 · 정규화 통계만 쓴다)")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--ace-slots", type=int, default=2)
    ap.add_argument("--replay", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=2, help="환경 한 스텝마다 경사 스텝 수")
    ap.add_argument("--nstep", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-steps", type=int, default=20_000, help="epsilon 이 끝값에 닿는 환경 스텝")
    ap.add_argument("--learn-start", type=int, default=200_000, help="이만큼 쌓인 뒤 갱신 시작")
    ap.add_argument("--iter-steps", type=int, default=50, help="이터 하나 = 환경 스텝 수 (기록 · 저장 단위)")
    ap.add_argument("--snap-every", type=int, default=20, help="이터마다 자기 사본을 풀에 넣는 간격")
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--foe-eps", type=float, default=0.05)
    ap.add_argument("--t-max", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if N.CONTINUOUS:
        raise SystemExit("DQN 은 이산 전용이다 -- AIRCOMBAT_CONTINUOUS 를 끄고 돌려라")
    torch.manual_seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda")
    run = Path(a.run_dir) / "v2obs"
    run.mkdir(parents=True, exist_ok=True)

    # --- 모델 (모양 · 정규화 통계는 템플릿, 몸통 · 머리는 무작위 또는 이어받기) --------------
    src = run / "last.zip" if a.resume and (run / "last.zip").is_file() else Path(a.template)
    model = N.load(str(src), "cuda")
    ver = int(N.version_of(model))
    if ver != 8 or N.is_continuous(model):
        raise SystemExit(f"템플릿이 관측 판 {ver} / 연속 -- 관측 판 8 이산이어야 한다")
    pol = model.policy
    if not a.resume:
        for mod in list(pol.mlp_extractor.policy_net) + [pol.action_net]:
            if isinstance(mod, torch.nn.Linear):
                torch.nn.init.orthogonal_(mod.weight, gain=math.sqrt(2) if mod is not pol.action_net else 0.01)
                torch.nn.init.zeros_(mod.bias)
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    tgt = copy.deepcopy(pol).eval()
    for p in tgt.parameters():
        p.requires_grad_(False)

    # --- 환경 ----------------------------------------------------------------------------
    vec = GpuVec(a.envs, device="cuda", opponent="self", n_slots=a.slots, t_max=a.t_max, seed=a.seed,
                 obs_version=8, graph=True)
    pool = [copy.deepcopy(pol).eval()]

    def reseat():
        slots = []
        for i in range(a.slots):
            if i < a.ace_slots:
                slots.append(AceSlot(vec, i))
            else:
                # 최근 쪽에 무게 (풀의 뒤 절반에서 2/3)
                k = len(pool)
                j = random.randrange(k // 2, k) if (k > 2 and random.random() < 2 / 3) else random.randrange(k)
                slots.append(QSlot(pool[j], a.foe_eps))
        vec.set_opponents(slots)
    reseat()
    obs = vec.reset(seed=a.seed).clone()

    B, nS = vec.n, a.nstep
    W = obs.shape[1]
    rep = Replay(a.replay, W, dev)
    win_o = torch.zeros(nS, B, W, device=dev, dtype=torch.float16)
    win_a = torch.zeros(nS, B, device=dev, dtype=torch.int64)
    win_r = torch.zeros(nS, B, device=dev)
    win_d = torch.zeros(nS, B, device=dev)
    disc = torch.tensor([a.gamma ** k for k in range(nS)], device=dev)
    meta = json.loads((run / "last.json").read_text()) if a.resume and (run / "last.json").is_file() else {}
    step, it = int(meta.get("env_steps", 0)), int(meta.get("iters", 0))
    prog = open(run / "progress.json", "a", encoding="utf-8")
    z = lambda: torch.zeros((), device=dev)                                   # noqa: E731
    t0 = time.time()
    stats = dict(w=z(), l=z(), d=z(), loss=z(), q=z(), nu=0)   # 디바이스에서 모으고 이터 끝에만 읽는다 (스텝마다 동기화 없음)
    print(f"DQN  환경 {B}  상대 칸 {a.slots} (ace {a.ace_slots})  재생 {a.replay:,}  배치 {a.batch} x {a.updates}  "
          f"n {nS}  gamma {a.gamma}  lr {a.lr}  이어받기 {bool(a.resume)} (env_steps {step:,}, iters {it})", flush=True)

    while True:
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * step / max(1, a.eps_steps))
        with torch.no_grad():
            q = q_values(pol, obs)
            act = q.argmax(-1)
            rnd = torch.randint(0, 9, act.shape, device=dev)
            act = torch.where(torch.rand(B, device=dev) < eps, rnd, act)
        o_prev = obs
        obs2, rew, done, aux = vec.step(act)
        obs2 = obs2.clone()
        k = step % nS
        win_o[k], win_a[k], win_r[k], win_d[k] = o_prev.to(torch.float16), act, rew.float(), done.float()
        step += 1
        if step >= nS:
            # 고리 순서: 가장 오래된 칸 = step % nS
            order = [(step + j) % nS for j in range(nS)]
            r_ = win_r[order]; d_ = win_d[order]
            alive = torch.cumprod(torch.cat((torch.ones(1, B, device=dev), 1.0 - d_[:-1]), 0), 0)
            g = (disc[:, None] * r_ * alive).sum(0)
            m = (a.gamma ** nS) * alive[-1] * (1.0 - d_[-1])
            rep.add(win_o[order[0]].float(), win_a[order[0]], g, m, obs2)
        oc = aux["outcome"]
        stats["w"] += (done & (oc == C.KILL)).sum(); stats["l"] += (done & (oc == C.DIED)).sum()
        stats["d"] += (done & ((oc == C.MUTUAL) | (oc == C.TIMEOUT))).sum()
        obs = obs2

        if rep.n >= a.learn_start:
            for _ in range(a.updates):
                o, ac, g, m, o2 = rep.sample(a.batch)
                with torch.no_grad():
                    a2 = q_values(pol, o2).argmax(-1, keepdim=True)              # Double DQN
                    y = g + m * q_values(tgt, o2).gather(1, a2).squeeze(1)
                qa = q_values(pol, o).gather(1, ac[:, None]).squeeze(1)
                loss = F.smooth_l1_loss(qa, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                with torch.no_grad():
                    for pt, ps in zip(tgt.parameters(), pol.parameters()):
                        pt.lerp_(ps, a.tau)
                stats["loss"] += loss.detach(); stats["q"] += qa.detach().mean(); stats["nu"] += 1

        if step % a.iter_steps == 0:
            it += 1
            st = {k: (float(v) if torch.is_tensor(v) else v) for k, v in stats.items()}
            n_ep = int(st["w"] + st["l"] + st["d"])
            sps = step * B / max(1e-9, time.time() - t0) if it == 1 else (a.iter_steps * B) / max(1e-9, time.time() - t0)
            t0 = time.time()
            rec = {"time/iterations": it, "time/total_timesteps": step * B, "time/fps": sps,
                   "rollout/win_rate": st["w"] / max(1, n_ep), "rollout/loss_rate": st["l"] / max(1, n_ep),
                   "rollout/draw_rate": st["d"] / max(1, n_ep), "rollout/episodes": n_ep,
                   "train/loss": st["loss"] / max(1, st["nu"]), "train/q_mean": st["q"] / max(1, st["nu"]),
                   "train/epsilon": eps, "train/replay": rep.n}
            prog.write(json.dumps(rec) + "\n"); prog.flush()
            print(f"  it {it:>6}  스텝 {step * B:>14,}  {sps:>10,.0f}/s  판 {n_ep:>6}  승 {100 * rec['rollout/win_rate']:5.1f}% "
                  f"패 {100 * rec['rollout/loss_rate']:5.1f}% 무 {100 * rec['rollout/draw_rate']:5.1f}%  "
                  f"eps {eps:.3f}  loss {rec['train/loss']:.4f}  Q {rec['train/q_mean']:+.3f}  재생 {rep.n:,}", flush=True)
            stats = dict(w=z(), l=z(), d=z(), loss=z(), q=z(), nu=0)
            if it % a.snap_every == 0:
                pool.append(copy.deepcopy(pol).eval())
                del pool[:-a.pool]
                reseat()
            # 저장 -- Windows 에서 다른 프로세스 (검증 복사 · 백신) 가 잠깐 잡으면 OSError 22 가 난다 (11-21 d512 it1,002 에서 죽음).
            # 몇 번 다시 하고, 끝내 안 되면 학습은 계속하고 다음 이터에 다시 저장한다.
            tmp = run / "last.tmp.zip"
            for tries in range(5):
                try:
                    model.save(str(tmp))
                    os.replace(tmp, run / "last.zip")
                    (run / "last.json").write_text(json.dumps({"iters": it, "env_steps": step}))
                    break
                except OSError as e:
                    print(f"    저장 실패 ({tries + 1}/5): {e}", flush=True)
                    time.sleep(2.0)
            if (Path(a.run_dir) / "STOP").exists():
                print("STOP", flush=True)
                break


if __name__ == "__main__":
    main()

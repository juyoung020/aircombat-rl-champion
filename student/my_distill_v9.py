"""판 8 정책 (66k) 을 판 9 입력으로 증류해 **새 판 9 실행의 시작 체크포인트** 를 만든다.

    set AIRCOMBAT_ACTION_GRID=q27
    python my_distill_v9.py --teacher C:/aircombat-ab/hunt/x512/snaps/x512_it66010.zip --out C:/aircombat-ab/obs9/init/v9_q27_init.zip

입력 층이 달라 (438 -> 108) 판 8 체크포인트를 그대로 이어받을 수 없다.  대신 교수님 엔진에서 적은 판들
(`tools_obs9/record.py` -> `tools_obs9/collect.py` 의 `obs9_feats.npz`) 위에서 선생 정책의 행동 분포와 가치를
판 9 정책 · 가치망에 맞춘다.  나온 zip 은 `train_gpu.py --bc <zip>` 이 그대로 싣는다 (구조 · 행동 격자가 같아야 한다).

  정책   KL(선생 || 학생).  잘게 자른 격자 (`AIRCOMBAT_ACTION_GRID`) 면 선생의 9 칸 logit 을 `my_to_quant` 와 같은
         규칙으로 넓힌 것이 정답이다 -- 값이 같은 칸은 그대로, 새 칸은 부모 칸 logit `--offset` (기본 -3).
  가치   선생 가치망의 출력에 MSE.  기록에는 특권 칸이 없어 (0) 선생 가치도 특권 0 으로 낸 값이다 -- 시작점일 뿐이고
         학습 첫 구간에서 다시 맞춰진다.
  정규화 관측 94 칸은 이 자료의 평균 · 분산, 가치망 특권 14 칸은 평균 0 · 표준편차 0.5 (자료에 없다).

행동 격자는 이 프로세스의 것 (`my_actions`) 이고, 새 실행도 같은 `AIRCOMBAT_ACTION_GRID` 로 띄운다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE, HERE / "gpu", HERE / "tools_obs9"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import my_actions as ACT  # noqa: E402
import my_network as N  # noqa: E402
import my_observation_v9 as M9  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="판 8 선생 체크포인트 (SB3 zip, 9 칸 이산)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", default=None, help="collect.py 가 모은 특징 (기본: 자료 폴더의 obs9_feats.npz)")
    ap.add_argument("--net-arch", default="512,512")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--offset", type=float, default=-3.0, help="새 칸 logit = 부모 칸 logit + 이 값")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import distill as D
    import train_gpu as T
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    d = D.load(args.npz or D.DEF_NPZ)
    test = torch.as_tensor(D.split(d))
    i9 = {n: i for i, n in enumerate(d["names9"])}
    x9 = torch.as_tensor(d["x9"][:, [i9[n] for n in M9.NAMES]])
    x = torch.cat((x9, torch.zeros(len(x9), M9.PRIV_DIM)), 1).to(dev)
    x8 = torch.as_tensor(d["x8"])

    # --- 선생: 행동 logit 과 가치 (특권 칸은 기록대로 0) ---
    tm = N.load(args.teacher, "cpu")
    tv = int(N.version_of(tm))
    tp = tm.policy.to(dev).eval()
    if tp.action_net.out_features != 9 or int(x8.shape[1]) != int(tm.observation_space.shape[0]):
        raise SystemExit(f"{args.teacher}: 9 칸 이산 · 입력 {x8.shape[1]} 칸 선생이 아니다 "
                         f"(머리 {tp.action_net.out_features}, 입력 {tm.observation_space.shape[0]})")
    tl, tval = [], []
    with torch.no_grad():
        for i in range(0, len(x8), 65536):
            xb = x8[i:i + 65536].to(dev)
            tl.append(tp.action_net(tp.mlp_extractor.forward_actor(tp.pi_features_extractor(xb))))
            tval.append(tp.value_net(tp.mlp_extractor.forward_critic(tp.vf_features_extractor(xb)))[:, 0])
    tl, tval = torch.cat(tl), torch.cat(tval)
    del tp

    # --- 정답 분포: 9 칸 -> 이 프로세스의 격자 ---
    if ACT.QUANT:
        import my_to_quant as Q
        par = torch.as_tensor(Q.parents(), device=dev)
        own = torch.zeros(ACT.N, dtype=torch.bool, device=dev)
        own[torch.as_tensor(ACT.embed(ACT.LEGACY_TABLE), device=dev)] = True
        tgt = tl[:, par] + (~own).float() * float(args.offset)
    else:
        par = torch.arange(9, device=dev)
        tgt = tl
    P, LP = torch.softmax(tgt, -1), torch.log_softmax(tgt, -1)

    # --- 학생: 판 9 정책 (학습이 세우는 것과 같은 `train_gpu.build`) ---
    N.NET_ARCHS[9] = [int(v) for v in args.net_arch.split(",")]
    model = T.build(M9.DIM + M9.PRIV_DIM, ACT.N, str(dev), args.seed, 65536, 10 ** 9, None, version=9)
    pol = model.policy
    N.update_obs_norm(pol, x[~test.to(dev)].unsqueeze(0))
    for fe in (pol.pi_features_extractor, pol.vf_features_extractor):
        fe.mean[M9.DIM:] = 0.0
        fe.var[M9.DIM:] = 0.25
        fe.shift.copy_(fe.mean)
        fe.scale.copy_(torch.rsqrt(fe.var + N.NORM_EPS))

    def forward(xb):
        mx = pol.mlp_extractor
        lg = pol.action_net(mx.policy_net(pol.pi_features_extractor(xb)))
        return lg, pol.value_net(mx.value_net(pol.vf_features_extractor(xb)))[:, 0]

    tr = torch.where(~test)[0].to(dev)
    te = torch.where(test)[0].to(dev)
    v_mu, v_sd = tval[tr].mean(), tval[tr].std().clamp(min=1e-6)
    params = [p for p in pol.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=steps, pct_start=0.1)
    pol.train()
    for ep in range(args.epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(len(tr) // args.batch):
            j = perm[i * args.batch:(i + 1) * args.batch]
            lg, v = forward(x[j])
            kl = (P[j] * (LP[j] - torch.log_softmax(lg, -1))).sum(-1).mean()
            lv = (((v - tval[j]) / v_sd) ** 2).mean()
            loss = kl + args.vf_coef * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            print(f"  에폭 {ep + 1:3d}: 학습 KL {kl.item():.4f}  가치 MSE (표준편차 단위) {lv.item():.4f}", flush=True)
    pol.eval()

    # --- hold-out 판에서: 9 칸으로 접어 선생과 견준다 ---
    with torch.no_grad():
        lg, v = forward(x[te])
        ps = torch.softmax(lg, -1)
        p9 = torch.zeros(len(te), 9, device=dev).index_add_(1, par, ps)
        agree = (p9.argmax(-1) == tl[te].argmax(-1)).float().mean().item() * 100
        kl = (P[te] * (LP[te] - torch.log_softmax(lg, -1))).sum(-1).mean().item()
        r2 = 1.0 - ((v - tval[te]) ** 2).mean().item() / tval[te].var().item()
        ent = -(ps * torch.log(ps.clamp(min=1e-12))).sum(-1).mean().item()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    model.num_timesteps = 0
    model.save(str(out))
    print(f"선생 {Path(args.teacher).name} (관측 v{tv}) -> 판 9 [{args.net_arch}] 행동 {ACT.N} 칸 ({ACT.name()})")
    print(f"자료 {len(x)} 스텝 (학습 {len(tr)}, hold-out {len(te)}).  hold-out: 9 칸으로 접은 행동 일치 {agree:.2f} %, "
          f"KL {kl:.4f}, 가치 R^2 {r2:.3f}, 학생 엔트로피 {ent:.2f} nat")
    print(f"저장 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

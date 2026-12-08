"""이산 실행 폴더 (또는 체크포인트 하나) 의 행동 격자를 이 프로세스의 격자 (`AIRCOMBAT_ACTION_GRID`) 로 바꾼다 -- 11-30
사용자 "촘촘균등으로 메인 모델도 출력층 변경" (27 칸 -> 기수 0.5 도 x 속도 5 kt 1,089 칸).

    set AIRCOMBAT_ACTION_GRID=<새 격자>   [AIRCOMBAT_EXP_HEADS=<착취자 출력층>]
    python tools_v11/regrid.py <실행 폴더>/<실행>          제자리: last.zip · 프로세스 격자 착취자 exp_*.zip · run.json
    python tools_v11/regrid.py <옛.zip> --out <새.zip>    체크포인트 하나

몸통 · 정규화 · 가치망 · aux 는 그대로, 행동 머리만 새 칸의 logit = 옛 칸들 사이 (기수, 속도) 쌍선형 보간
(`gpu/exp_heads.interp_head`, 착취자 촘촘균등이 출발한 규칙과 같다).  머리의 Adam 상태는 0 에서 (모양이 바뀐다).
출력층이 따로 정해진 착취자 (`AIRCOMBAT_EXP_HEADS` 에 있는 이름) 의 zip 은 건드리지 않는다.  리그 스냅샷 (`league/*.pt`)
은 옛 격자 그대로 -- 리그가 실을 때 새 격자로 옮겨 앉힌다 (`gpu/league.StackedActor.to_run_grid`, 값이 같은 칸만 있으면).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gpu"))

import my_actions as ACT  # noqa: E402
import my_network as N  # noqa: E402


def convert_zip(src: Path, dst: Path) -> None:
    from stable_baselines3.common.save_util import load_from_zip_file
    import exp_heads as XH
    import train_gpu as T

    data, params, _ = load_from_zip_file(str(src), device="cpu")
    sd = dict(params["policy"])
    if "log_std" in sd:
        raise SystemExit(f"{src}: 연속 체크포인트 -- 격자가 없다")
    v = int(data.get("obs_version") or 0)
    if not N.normed(v):
        raise SystemExit(f"{src}: 관측 판 {v} -- 판 2 이상만 바꾼다")
    arch = (data.get("policy_kwargs") or {}).get("net_arch")
    if arch:
        N.NET_ARCHS[v] = [int(x) for x in arch]
    old_u = (sd["act_table"].double().numpy() if "act_table" in sd
             else ACT.unit_table(ACT.LEGACY_H, ACT.LEGACY_V).astype(np.float64))
    new_u = np.asarray(ACT.unit_table(), dtype=np.float64)
    if old_u.shape == new_u.shape and np.allclose(old_u, new_u, atol=1e-6):
        print(f"  {src.name}: 이미 이 격자 ({ACT.N} 칸)")
        return
    width = int(sd["mlp_extractor.policy_net.0.weight"].shape[1])
    model = T.build(width, ACT.N, "cpu", 0, int(data.get("batch_size") or 65536), 10 ** 9, None, version=v)
    names = [n for n, _ in model.policy.named_parameters()]
    if ACT.FACTOR:
        Wn, Bn = factor_head(sd["action_net.weight"], sd["action_net.bias"], old_u,
                             sd=sd if FIT["x"] is not None else None)
    else:
        Wn, Bn = XH.interp_head(sd["action_net.weight"], sd["action_net.bias"], old_u, new_u)
    sd["action_net.weight"] = Wn.to(torch.float32)
    sd["action_net.bias"] = Bn.to(torch.float32)
    sd["act_table"] = model.policy.state_dict()["act_table"]
    if ACT.FACTOR:
        sd["act_factor"] = model.policy.state_dict()["act_factor"]
    opt = params["policy.optimizer"]
    st = {}
    for i, s in opt["state"].items():
        s = dict(s)
        if names[int(i)] in ("action_net.weight", "action_net.bias"):
            shp = (int(Wn.shape[0]),) + tuple(s["exp_avg"].shape[1:])
            for key in ("exp_avg", "exp_avg_sq"):
                if key in s:
                    s[key] = torch.zeros(shp, dtype=s[key].dtype)
        st[i] = s
    model.set_parameters({"policy": sd, "policy.optimizer": dict(opt, state=st)}, exact_match=True, device="cpu")
    for key in ("num_timesteps", "_n_updates", "ent_coef", "obs_version"):
        if key in data:
            setattr(model, key, data[key])
    # 같은 관측에서 옛 머리와 새 머리의 결정론 행동 (델타) 이 얼마나 같은가 -- 보간이라 같은 값 칸은 확률 비율 그대로
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4096, width, generator=g) * 1.5
    with torch.no_grad():
        old = N.load(str(src), "cpu")
        a_old = old.policy.get_distribution(x).distribution.probs.argmax(1).numpy()
        a_new = model.policy.get_distribution(x).mode().numpy() if ACT.FACTOR else             model.policy.get_distribution(x).distribution.probs.argmax(1).numpy()
    same = float((np.abs(old_u[a_old] - new_u[a_new]).max(1) < 1e-6).mean())
    if ACT.FACTOR:
        sh = float((np.abs(old_u[a_old, 0] - new_u[a_new, 0]) < 1e-6).mean())
        sv = float((np.abs(old_u[a_old, 1] - new_u[a_new, 1]) < 1e-6).mean())
        print(f"    분리 머리: 결정론 기수가 옛 결합 argmax 와 같은 비율 {sh:.3f}, 속도 {sv:.3f}")
    tmp = dst.with_name(dst.name + ".rgtmp")
    model.save(str(tmp) + ".zip")
    os.replace(str(tmp) + ".zip", dst)
    print(f"  {src.name} -> {dst.name}: {len(old_u)} 칸 -> {ACT.N} 칸 (보간), 결정론 행동이 옛 것과 같은 비율 {same:.3f}")


def _interp1(rows, xs, xq):
    """(len(xs), d) 행 -> xq 자리의 행 (선형 보간, 밖은 끝 행)."""
    xs = np.asarray(xs, dtype=np.float64)
    out = []
    for x in xq:
        k = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        t = float(np.clip((x - xs[k]) / (xs[k + 1] - xs[k]), 0.0, 1.0))
        out.append((1 - t) * rows[k] + t * rows[k + 1])
    return torch.stack(out)


#: `--fit <관측.pt>` (`tools_v11/collect_obs.py`) -- 분리 머리를 실제 관측에서 결합 분포의 주변 분포에 맞춘다
FIT = {"x": None, "mode_w": 1.0, "steps": 600}


def _fit_factor(sd, hs, vs, idx_hv):
    """실제 관측에서 옛 결합 머리의 기수 · 속도 주변 log 확률 (logsumexp) 을 새 선형 머리로 최소제곱 (행마다 평균을 뺀 값).
    돌려주는 것 (기수 W, b, 속도 W, b) -- 옛 격자의 기수 · 속도 단계 그대로."""
    from gpu import league as LG
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = LG.StackedActor(dev)
    a.load([sd])
    x = FIT["x"].to(dev, torch.float32)
    W_last, b_last = a.W[-1], a.b[-1]
    k = int(W_last.shape[1])
    a.W[-1] = torch.eye(k, device=dev)[None]
    a.b[-1] = torch.zeros(1, 1, k, device=dev)
    with torch.no_grad():
        H = torch.cat([a.logits(x[i:i + 65536].unsqueeze(0))[0] for i in range(0, x.shape[0], 65536)]).double()
    a.W[-1], a.b[-1] = W_last, b_last
    Z = H @ W_last[0].double() + b_last[0, 0].double()                     # (n, 옛 칸)
    nh, nv = len(hs), len(vs)
    J = torch.full((Z.shape[0], nh, nv), float("-inf"), dtype=torch.float64, device=Z.device)
    for r, (i, j) in enumerate(idx_hv):
        J[:, i, j] = Z[:, r]
    mh = torch.logsumexp(J, 2)
    mv = torch.logsumexp(J, 1)
    mh, mv = mh - mh.mean(1, keepdim=True), mv - mv.mean(1, keepdim=True)
    n = H.shape[0]
    tr = torch.arange(n, device=H.device) % 10 != 0                         # 10 분의 1 은 맞추기에서 빼고 확인용
    X = torch.cat((H, torch.ones(n, 1, dtype=H.dtype, device=H.device)), 1)
    out = []
    for T_ in (mh, mv):
        sol = torch.linalg.lstsq(X[tr], T_[tr]).solution                   # (k + 1, 칸)
        out.append(sol)
        pred = X[~tr] @ sol
        agree = float((pred.argmax(1) == T_[~tr].argmax(1)).double().mean())
        joint = J[~tr].reshape(int((~tr).sum()), -1).argmax(1)
        jj = (torch.div(joint, nv, rounding_mode="floor") if T_ is mh else joint % nv)
        agree_j = float((pred.argmax(1) == jj).double().mean())
        print(f"    맞추기 ({'기수' if T_ is mh else '속도'} {T_.shape[1]} 칸, 관측 {n:,}): 확인용 argmax 가 주변 분포와 같은 비율 "
              f"{agree:.3f}, 결합 argmax 와 {agree_j:.3f}")
    (sh, sv) = out
    # 다듬기: 주변 분포 (KL) + 옛 결합 argmax 의 기수 · 속도 칸 (교차 엔트로피) -- 결정론 행동 (각각 argmax) 이 옛 정책을 따라가게
    joint = J.reshape(n, -1).argmax(1)
    yh, yv = torch.div(joint, nv, rounding_mode="floor"), joint % nv
    th_ = torch.softmax(mh, 1).float()
    tv_ = torch.softmax(mv, 1).float()
    Xf = X.float()
    Ph = sh.float().clone().requires_grad_(True)
    Pv = sv.float().clone().requires_grad_(True)
    opt = torch.optim.Adam([Ph, Pv], lr=3e-3)
    lam = float(FIT.get("mode_w", 1.0))
    idx_tr = torch.nonzero(tr).flatten()
    for it in range(FIT.get("steps", 600)):
        b = idx_tr[torch.randint(0, idx_tr.numel(), (16384,), device=idx_tr.device)]
        lh = torch.log_softmax(Xf[b] @ Ph, 1)
        lv = torch.log_softmax(Xf[b] @ Pv, 1)
        loss = (-(th_[b] * lh).sum(1).mean() - (tv_[b] * lv).sum(1).mean()
                + lam * (torch.nn.functional.nll_loss(lh, yh[b]) + torch.nn.functional.nll_loss(lv, yv[b])))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ph, pv = (Xf[~tr] @ Ph).argmax(1), (Xf[~tr] @ Pv).argmax(1)
        print(f"    다듬기 (교차 엔트로피 가중 {lam:g}): 확인용 기수 argmax 가 결합 argmax 와 {float((ph == yh[~tr]).float().mean()):.3f} "
              f"(주변 {float((ph == mh[~tr].argmax(1)).float().mean()):.3f}), 속도 {float((pv == yv[~tr]).float().mean()):.3f} "
              f"(주변 {float((pv == mv[~tr].argmax(1)).float().mean()):.3f}), 둘 다 {float(((ph == yh[~tr]) & (pv == yv[~tr])).float().mean()):.3f}")
    sh, sv = Ph.detach().double(), Pv.detach().double()
    return sh[:-1].t().cpu(), sh[-1].cpu(), sv[:-1].t().cpu(), sv[-1].cpu()


def factor_head(w0, b0, old_u, sd=None):
    """결합 격자 머리 (기수 x 속도 칸, 폭) -> 분리 머리 [기수 NH | 속도 NV] (12-01).

    기수 칸의 logit = 그 기수 줄 (속도 전부) 의 평균, 속도 칸의 logit = 그 속도 열 (기수 전부) 의 평균 -- 두 축이 서로 독립이면
    결합 logit 과 상수 차이만 난다.  그다음 이 프로세스의 격자 값으로 축마다 선형 보간 (같은 값 칸은 그 행 그대로)."""
    w0, b0 = torch.as_tensor(w0).double(), torch.as_tensor(b0).double()
    old_u = np.asarray(old_u, dtype=np.float64)
    hs = sorted(set(np.round(old_u[:, 0], 9)))
    vs = sorted(set(np.round(old_u[:, 1], 9)))
    if len(hs) * len(vs) != len(old_u):
        raise SystemExit(f"옛 격자가 기수 {len(hs)} x 속도 {len(vs)} 의 곱이 아니다 ({len(old_u)} 칸)")
    ih = {h: i for i, h in enumerate(hs)}
    iv = {v: j for j, v in enumerate(vs)}
    W = torch.zeros(len(hs), len(vs), w0.shape[1], dtype=torch.float64)
    B = torch.zeros(len(hs), len(vs), dtype=torch.float64)
    for r, (h, v) in enumerate(old_u):
        W[ih[round(h, 9)], iv[round(v, 9)]] = w0[r]
        B[ih[round(h, 9)], iv[round(v, 9)]] = b0[r]
    if sd is not None:
        idx_hv = [(ih[round(h, 9)], iv[round(v, 9)]) for h, v in old_u]
        Wh, Bh, Wv, Bv = _fit_factor(sd, hs, vs, idx_hv)
    else:
        Wh, Bh = W.mean(1), B.mean(1)
        Wv, Bv = W.mean(0), B.mean(0)
    nu = np.asarray(ACT.unit_table(), dtype=np.float64)
    new_h = sorted(set(np.round(nu[:, 0], 9)))
    new_v = sorted(set(np.round(nu[:, 1], 9)))
    Wh2 = _interp1(Wh, hs, new_h)
    Bh2 = _interp1(Bh[:, None], hs, new_h)[:, 0]
    Wv2 = _interp1(Wv, vs, new_v)
    Bv2 = _interp1(Bv[:, None], vs, new_v)[:, 0]
    return torch.cat((Wh2, Wv2)), torch.cat((Bh2, Bv2))


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    out = None
    if "--fit" in args:
        i = args.index("--fit")
        FIT["x"] = torch.load(args[i + 1])["x"]
        del args[i:i + 2]
    if "--mode-w" in args:
        i = args.index("--mode-w")
        FIT["mode_w"] = float(args[i + 1])
        del args[i:i + 2]
    if "--out" in args:
        i = args.index("--out")
        out = Path(args[i + 1])
        del args[i:i + 2]
    if len(args) != 1 or not ACT.QUANT:
        print(__doc__)
        return 2
    import exp_heads as XH
    print(f"행동 격자 {ACT.name()}")
    src = Path(args[0]).resolve()
    if src.is_file():
        convert_zip(src, (out or src.with_name(src.stem + f"_{ACT.N}.zip")).resolve())
        return 0
    meta = json.loads((src / "run.json").read_text(encoding="utf-8"))
    zips = [src / "last.zip"] + [z for z in sorted(src.glob("exp_*.zip")) if not XH.has(z.stem[len("exp_"):])]
    for z in zips:
        convert_zip(z, z)
    meta.update(action_n=ACT.N, action_grid=[list(ACT.NOMINAL_H), list(ACT.NOMINAL_V)],
                action_mode="factor" if ACT.FACTOR else "discrete",
                action_factor=[ACT.NH, ACT.NV] if ACT.FACTOR else None)
    (src / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  run.json action_grid -> {ACT.N} 칸.  리그 스냅샷은 옛 격자 그대로 (실을 때 옮겨 앉는다)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

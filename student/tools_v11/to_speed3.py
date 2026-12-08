"""분리 머리 속도 출력 81 칸 -> 3 칸 (감속 / 유지 / 가속).  12-02 사용자 "속도 출력을 3 칸으로".

    python tools_v11/to_speed3.py <잣대 npz> <src zip> <dst zip>[=<리그 pt>] [<src zip> <dst zip>[=<리그 pt>] ...]

`=<리그 pt>` 를 붙이면 바꾼 정책의 actor state_dict (`league.StackedActor.actor_sd`) 를 그 리그 구성원 파일로도 쓴다 (착취자 본체).

까닭: 속도 명령은 크기와 상관없이 가속 · 유지 · 감속 세 가지로만 동작한다 (오토파일럿이 매 결정 "지금 속도 + 델타" 를 끝까지 민다,
12-01 실측 `docs/꼬리_선회전_실측.md`).  81 칸은 "유지 (0)" 가 1 칸뿐이라 고르기 어렵고 감속이 40 칸에 흩어진다.

바꾸는 것: 행동 공간 121 x 81 = 9,801 -> 121 x 3 = 363, `act_grid` 속도 (-20, 0, 20), `act_factor` (121, 3), 머리 행 121 + 81 -> 121 + 3.
  기수 121 행은 그대로.  속도 3 행은 잣대 입력 (대회 match.py 로 모은 우리 정책 입력) 에서 옛 81 칸 확률을 세 묶음 (v < 0 · v = 0 · v > 0)
  으로 합친 로그 확률에 몸통 마지막 층 출력을 능형 회귀로 맞춘다 (로짓은 더하기 상수에 안 변하므로 줄마다 평균을 뺀 값에 맞춘다).
  옵티마이저 (Adam) 모멘트는 기수 행은 그대로, 새 속도 행은 0.
  세 묶음 확률은 맞추기 전에 칸마다 `HOLD_FLOOR` (3 %) 를 바닥으로 둔다 -- 지금 정책은 "유지" 확률이 0 이라 그대로 옮기면
  유지 칸을 한 번도 안 뽑아 배우지 못한다 (결정론 argmax 는 그대로).
끝에 잣대로 잰다: 기수 argmax 일치, 세 묶음 확률 차 · argmax 일치 · KL.
"""
import os
import sys

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "gpu"))
sys.path.insert(0, S)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gymnasium import spaces  # noqa: E402

import my_network as N  # noqa: E402

V3 = (-20.0, 0.0, 20.0)
HOLD_FLOOR = 0.03


@torch.no_grad()
def _latent_logits(policy, x):
    feats = policy.pi_features_extractor(x)
    lat = policy.mlp_extractor.forward_actor(feats)
    return lat, policy.action_net(lat)


def convert(npz: str, src: str, dst: str, pt: str | None = None, ridge: float = 1e-3, n_fit: int = 81_134) -> None:
    m = N.load(src, "cpu")
    old = m.policy
    kw = dict(m.policy_kwargs)
    nh, nv = (int(v) for v in old.act_factor)
    if nv == 3:
        raise SystemExit(f"{src}: 이미 속도 3 칸")
    hgrid, vgrid = tuple(kw["act_grid"][0]), tuple(kw["act_grid"][1])
    assert len(hgrid) == nh and len(vgrid) == nv, (len(hgrid), nh, len(vgrid), nv)
    vg = np.asarray(vgrid, dtype=np.float64)
    neg, zero, pos = (np.where(vg < 0)[0], np.where(vg == 0)[0], np.where(vg > 0)[0])
    with np.load(npz) as d:
        X = torch.tensor(d["X"][:n_fit], dtype=torch.float32)
    W = int(old.pi_features_extractor.shift.numel()) if hasattr(old.pi_features_extractor, "shift") else X.shape[1]
    if X.shape[1] < W:
        X = torch.cat([X, torch.zeros(X.shape[0], W - X.shape[1])], 1)
    X = X[:, :W]
    lat, lg = _latent_logits(old, X)
    ps = torch.softmax(lg[:, nh:nh + nv].double(), -1)
    P3 = torch.stack([ps[:, neg].sum(1), ps[:, zero].sum(1), ps[:, pos].sum(1)], 1).clamp_min(1e-6)
    P3f = P3.clamp_min(HOLD_FLOOR)
    P3f = P3f / P3f.sum(1, keepdim=True)
    t = torch.log(P3f)
    t = t - t.mean(1, keepdim=True)
    Z = torch.cat([lat.double(), torch.ones(lat.shape[0], 1, dtype=torch.float64)], 1)
    sol = torch.linalg.solve(Z.T @ Z + ridge * torch.eye(Z.shape[1], dtype=torch.float64), Z.T @ t)   # (513, 3)
    sd = old.state_dict()
    w0, b0 = sd["action_net.weight"], sd["action_net.bias"]
    w_new = torch.cat([w0[:nh], sol[:-1].T.to(w0.dtype)], 0)
    b_new = torch.cat([b0[:nh], sol[-1].to(b0.dtype)], 0)
    kw["act_grid"] = (hgrid, V3)
    kw["act_factor"] = (nh, 3)
    space = spaces.Discrete(nh * 3)
    new = type(old)(m.observation_space, space, m.lr_schedule, **kw)
    nsd = new.state_dict()
    for k, v in sd.items():
        if k in ("action_net.weight", "action_net.bias", "act_table", "act_factor"):
            continue
        nsd[k] = v
    nsd["action_net.weight"], nsd["action_net.bias"] = w_new, b_new
    new.load_state_dict(nsd)
    # 옵티마이저 -- 매개변수 순서가 같다.  모양이 다른 칸 (머리 행) 은 앞 nh 행 그대로 + 새 행 0
    ost = old.optimizer.state_dict()
    po, pn = list(old.parameters()), list(new.parameters())
    assert len(po) == len(pn)
    for i, (a, b) in enumerate(zip(po, pn)):
        if a.shape == b.shape:
            continue
        st = ost["state"].get(i)
        if not st:
            continue
        for kk, vv in list(st.items()):
            if torch.is_tensor(vv) and vv.shape == a.shape:
                z = torch.zeros(b.shape, dtype=vv.dtype)
                z[:nh] = vv[:nh]
                st[kk] = z
    new.optimizer.load_state_dict(ost)
    new.set_training_mode(False)
    m.policy = new
    m.action_space = space
    m.policy_kwargs = kw
    m.save(dst)
    if pt:
        from league import StackedActor
        torch.save(StackedActor.actor_sd(new), pt)
    # 재기
    m2 = N.load(dst, "cpu")
    _, lg2 = _latent_logits(m2.policy, X)
    h_agree = float((lg[:, :nh].argmax(1) == lg2[:, :nh].argmax(1)).float().mean())
    q = torch.softmax(lg2[:, nh:nh + 3].double(), -1)
    dP = (q - P3 / P3.sum(1, keepdim=True)).abs().mean(0)
    kl = float((P3 * (torch.log(P3) - torch.log(q.clamp_min(1e-9)))).sum(1).mean())
    g_agree = float((q.argmax(1) == P3.argmax(1)).float().mean())
    Hh = float(-(torch.softmax(lg2[:, :nh].double(), -1) * torch.log_softmax(lg2[:, :nh].double(), -1)).sum(1).mean())
    Hs = float(-(q * torch.log(q.clamp_min(1e-12))).sum(1).mean())
    Hs81 = float(-(ps * torch.log(ps.clamp_min(1e-12))).sum(1).mean())
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)}: 행동 {space.n} 칸 머리 {tuple(m2.policy.action_net.weight.shape)} | "
          f"기수 argmax 일치 {h_agree:.4f} | 속도 세 묶음 (감속 · 유지 · 가속) 평균 옛 {[round(float(x), 3) for x in P3.mean(0)]} "
          f"새 {[round(float(x), 3) for x in q.mean(0)]} 차 {[round(float(x), 3) for x in dP]} argmax 일치 {g_agree:.3f} KL {kl:.4f} | "
          f"엔트로피 기수 {Hh:.3f} + 속도 {Hs:.3f} = {Hh + Hs:.3f} (옛 속도 81 칸 {Hs81:.3f})", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3 or (len(a) - 1) % 2:
        raise SystemExit(__doc__)
    for i in range(1, len(a), 2):
        dst, _, pt = a[i + 1].partition("=")
        convert(a[0], a[i], dst, pt or None)

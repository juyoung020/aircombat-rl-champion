"""착취자 출력층 -- 착취자마다 Main 과 다른 행동 머리 (11-30 사용자: "출력층 바꾼 다섯이 착취자 칸에").

    AIRCOMBAT_EXP_HEADS="h_cont=cont|h_x4=h=-30,30;v=-20,20|..."

`|` 로 착취자를 나누고, `이름=격자` 의 격자는 `AIRCOMBAT_ACTION_GRID` 와 같은 글 (`my_actions.parse`), `cont` 는 연속
(대각 가우시안 2 칸, [-1, 1] x 30 deg · 20 kt).  여기 없는 착취자는 Main 과 같은 출력층 (프로세스 격자) 이다.

이 착취자들이 고른 칸은 **자기 격자로** 풀어 환경에 델타로 넣는다 (`GpuVec._ovr`, `train_gpu._own_head_write`) --
Main 의 행동 칸 번호 체계는 그대로다.  Main 이 이 착취자의 얼린 사본과 붙는 좌석은 리그가 사본마다 따로 돌려
델타로 덮는다 (`league.SideCopy`).
"""
from __future__ import annotations

import os

import numpy as np

import my_actions as ACT


def _parse(text: str) -> dict:
    out: dict = {}
    for part in (text or "").split("|"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"AIRCOMBAT_EXP_HEADS 의 {part!r} -- '이름=격자' 또는 '이름=cont'")
        name, spec = (x.strip() for x in part.split("=", 1))
        if spec.lower() in ("cont", "continuous"):
            out[name] = ("cont", None)
            continue
        g = ACT.parse(spec)
        if g is None:
            raise ValueError(f"AIRCOMBAT_EXP_HEADS 의 {name} 격자 {spec!r} -- 9 칸 그대로면 적지 마라")
        out[name] = ("grid", g)
    return out


#: 이름 -> ("cont", None) | ("grid", (기수 이름값, 속도 이름값))
HEADS: dict = _parse(os.environ.get("AIRCOMBAT_EXP_HEADS", ""))


def has(name: str) -> bool:
    return name in HEADS


def is_cont(name: str) -> bool:
    h = HEADS.get(name)
    return h is not None and h[0] == "cont"


def grid(name: str):
    """이름값 (기수, 속도) -- 정책의 `act_grid`.  연속 · 없는 이름은 None."""
    h = HEADS.get(name)
    return h[1] if h is not None and h[0] == "grid" else None


def n_act(name: str) -> int:
    if is_cont(name):
        return 2
    g = grid(name)
    return len(g[0]) * len(g[1])


def env_table(name: str) -> np.ndarray:
    """(칸 수, 2) float64 델타 [deg, kt] -- 환경이 실제로 받는 값 (`my_actions.env_values`)."""
    h, v = ACT.env_values(*grid(name))
    return ACT.table(h, v)


def ent_target(name: str, base9: float) -> float:
    """착취자 엔트로피 목표 -- 이산은 9 칸 목표 `base9` 를 칸 수로 옮긴 값 (가장 자주 고르는 칸의 확률이 같게),
    연속은 0.4 (칸마다 s 0.30 -- 연속 실행의 착취자 기본값과 같다, `train_gpu` 의 착취자 엔트로피 절)."""
    if is_cont(name):
        return 0.4
    return ACT.ent_target(base9, n_act(name))


def describe(name: str) -> str:
    if is_cont(name):
        return "연속 2 칸 (x30 deg, x20 kt)"
    return ACT.name(*grid(name))


def cont_fit(main_sd: dict, n: int = 100_000, ridge: float = 1e-3):
    """연속 머리 (2 x 몸통 폭) 를 Main 의 기대 행동에 최소제곱으로 맞춘다 (`AIRCOMBAT_CONT_FIT_OBS` = 관측 표본 .pt {"x": (행, 입력)}).
    Main 몸통의 마지막 층 출력 phi(x) 와 Main 의 [E 기수, E 속도] (단위 [-1, 1], 분리 머리면 각 머리의 확률 평균) 사이 능형 회귀.
    표본이 없거나 Main 머리를 못 읽으면 None (평균 머리 0 출발)."""
    import os, torch
    path = os.environ.get("AIRCOMBAT_CONT_FIT_OBS", "").strip()
    if not path or "act_table" not in main_sd:
        return None
    import league as LG
    X = torch.load(path, map_location="cpu", weights_only=False)["x"].float()[:n]
    cpu = torch.device("cpu")
    msd = {k: (v.detach().float().cpu() if hasattr(v, "detach") else v) for k, v in main_sd.items()}
    A = LG.StackedActor(cpu); A.load([msd])
    if X.shape[1] < A.in_dim:               # 표본이 앞 판 관측 (판 11 108 칸) -- 뒤 칸 (판 13 출발 7 칸) 은 0 으로
        X = torch.cat([X, torch.zeros(X.shape[0], A.in_dim - X.shape[1])], 1)
    with torch.no_grad():
        z = A.logits(X[:, :A.in_dim].unsqueeze(0).contiguous())[0].double()
    tab = msd["act_table"].double()
    if "act_factor" in msd:
        nh, nv = (int(x) for x in msd["act_factor"])
        H, V = tab[::nv, 0][:nh], tab[:nv, 1]
        y = torch.stack([(torch.softmax(z[:, :nh], 1) * H).sum(1), (torch.softmax(z[:, nh:nh + nv], 1) * V).sum(1)], 1)
    else:
        y = torch.softmax(z, 1) @ tab
    w = msd["action_net.weight"]
    fsd = dict(msd)
    fsd["action_net.weight"] = torch.eye(w.shape[1])
    fsd["action_net.bias"] = torch.zeros(w.shape[1])
    for k in ("act_table", "act_factor"):
        fsd.pop(k, None)
    F = LG.StackedActor(cpu); F.load([fsd])
    with torch.no_grad():
        phi = F.logits(X[:, :F.in_dim].unsqueeze(0).contiguous())[0].double()
    Z = torch.cat([phi, torch.ones(phi.shape[0], 1, dtype=phi.dtype)], 1)
    sol = torch.linalg.solve(Z.T @ Z + ridge * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ y)
    err = (Z @ sol - y).abs().mean(0)
    print(f"    [exp_heads] 연속 머리 맞춤: 표본 {X.shape[0]:,} 행, 평균 오차 기수 {float(err[0]) * 30:.2f} 도 · 속도 {float(err[1]) * 20:.2f} kt", flush=True)
    return sol[:-1].T.float().contiguous(), sol[-1].float().contiguous()


def transfer(main_sd: dict, dst_sd: dict, name: str, fresh_log_std: float | None = -0.5) -> dict:
    """Main 정책 state_dict -> 이 착취자 정책의 state_dict (몸통 · 가치망 · 정규화 · aux 는 그대로, 행동 머리만 새로).

    `tools_v11/head_variant.py` 의 보간 출발 (`HEAD_INIT=interp`) 과 같은 규칙이다:
      이산  새 칸의 logit = Main 칸들 사이 (기수, 속도) 쌍선형 보간 -- 같은 값 칸은 그 행 그대로
      연속  평균 머리 0 (곧게 · 속도 유지에서 출발), log_std 는 `fresh_log_std` (None 이면 `dst_sd` 것 그대로)
    """
    import torch
    out = dict(dst_sd)
    head_keys = ("action_net.weight", "action_net.bias", "act_table", "log_std")
    for k, t in main_sd.items():
        if k in head_keys or k not in dst_sd or not hasattr(t, "shape"):
            continue
        if tuple(t.shape) != tuple(dst_sd[k].shape):
            raise ValueError(f"착취자 {name} 로 옮기는데 {k} 모양이 다르다 {tuple(t.shape)} -> {tuple(dst_sd[k].shape)}")
        out[k] = t.detach().clone().to(dst_sd[k].device, dst_sd[k].dtype)
    missing = [k for k in dst_sd if k not in head_keys and k not in main_sd]
    if missing:
        raise ValueError(f"착취자 {name} 로 옮길 Main 칸이 없다: {missing[:5]}")
    w0, b0 = main_sd["action_net.weight"].detach().double().cpu(), main_sd["action_net.bias"].detach().double().cpu()
    if "act_factor" in main_sd:
        # Main 이 기수 · 속도 분리 머리 (12-01) -- 결합 logit = 기수 logit + 속도 logit (곱 분포 그대로) 으로 펼쳐서 옮긴다
        nh, nv = (int(x) for x in main_sd["act_factor"])
        w0 = (w0[:nh, None, :] + w0[None, nh:nh + nv, :]).reshape(nh * nv, -1)
        b0 = (b0[:nh, None] + b0[None, nh:nh + nv]).reshape(-1)
    dw, db = dst_sd["action_net.weight"], dst_sd["action_net.bias"]
    if is_cont(name):
        fit = cont_fit(main_sd)
        if fit is not None:
            # 12-01 "찐 컨티뉴어스": 평균 머리를 Main 의 기대 행동 (기수 · 속도 확률 평균, [-1, 1]) 에 맞춘 출발 -- 0 출발은 처음에 곧게만 날아
            # 얼린 Main 상대 0 ~ 1 % 였다 (11-30 h_cont)
            out["action_net.weight"] = fit[0].to(dw.device, dw.dtype)
            out["action_net.bias"] = fit[1].to(db.device, db.dtype)
        else:
            out["action_net.weight"] = torch.zeros_like(dw)
            out["action_net.bias"] = torch.zeros_like(db)
        if fresh_log_std is not None and "log_std" in dst_sd:
            out["log_std"] = torch.full_like(dst_sd["log_std"], float(fresh_log_std))
        return out
    old_u = (main_sd["act_table"].detach().double().cpu().numpy() if "act_table" in main_sd
             else ACT.unit_table(ACT.LEGACY_H, ACT.LEGACY_V).astype(np.float64))
    new_u = np.asarray(ACT.unit_table(*grid(name)), dtype=np.float64)
    Wn, Bn = interp_head(w0, b0, old_u, new_u)
    if tuple(Wn.shape) != tuple(dw.shape):
        raise ValueError(f"착취자 {name} 머리 {tuple(dw.shape)} 와 격자 {len(new_u)} 칸이 다르다")
    out["action_net.weight"] = Wn.to(dw.device, dw.dtype)
    out["action_net.bias"] = Bn.to(db.device, db.dtype)
    return out


def interp_head(w0, b0, old_u, new_u):
    """행동 머리 (칸 수, 폭) 를 다른 격자로 -- 새 칸의 logit = 옛 칸들 사이 (기수, 속도) 쌍선형 보간 (값이 같은 칸은 그 행 그대로).
    `old_u` · `new_u` 는 (칸 수, 2) [-1, 1] 단위 (`my_actions.unit_table`).  돌려주는 것 (W, b) float64."""
    import torch
    w0, b0 = torch.as_tensor(w0).double().cpu(), torch.as_tensor(b0).double().cpu()
    old_u, new_u = np.asarray(old_u, dtype=np.float64), np.asarray(new_u, dtype=np.float64)
    hs = sorted(set(np.round(old_u[:, 0], 9)))
    vs = sorted(set(np.round(old_u[:, 1], 9)))
    idx = {(round(a, 9), round(b, 9)): i for i, (a, b) in enumerate(old_u)}

    def br(g, x):
        k = int(np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2))
        t = (x - g[k]) / (g[k + 1] - g[k])
        return k, float(np.clip(t, 0.0, 1.0))

    Wn = torch.zeros(len(new_u), w0.shape[1], dtype=torch.float64)
    Bn = torch.zeros(len(new_u), dtype=torch.float64)
    for j, u in enumerate(new_u):
        kh, th = br(hs, u[0])
        kv, tv = br(vs, u[1])
        for a, wa in ((hs[kh], 1 - th), (hs[kh + 1], th)):
            for b, wb in ((vs[kv], 1 - tv), (vs[kv + 1], tv)):
                c = wa * wb
                if c:
                    r = idx[(round(a, 9), round(b, 9))]
                    Wn[j] += c * w0[r]
                    Bn[j] += c * b0[r]
    return Wn, Bn

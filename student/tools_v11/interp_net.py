"""정책망 내부 보기 공용 (12-01) -- 체크포인트 zip -> 이름 붙은 층 (`PolicyNet`), 한 프레임의 출력 · 활성 · 입력 기여 (Captum) · SAE 특징.

뷰어 실험 탭 "신경망" 칸 (`viewer/sim_worker.run_nn`) 과 `interp_demo.py` 가 같이 쓴다.
판 11 분리 머리 정책: 관측 122 (108 + 가린 특권 14) -> 정규화 (shift · scale · keep) -> fc1 512 -> tanh -> fc2 512 -> tanh -> head (기수 nh + 속도 nv logits).
결정론 행동 = 기수 argmax + 속도 확률 평균 (`memory: 분리 머리 속도 = 평균 칸`).
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

#: SAE 파일 자리 -- `<모델 이름>_sae.pt` (`interp_sae.py` 가 만든다)
SAE_DIR = Path(os.environ.get("AIRCOMBAT_INTERP_DIR", "C:/aircombat-ab/hunt/interp"))


class PolicyNet(nn.Module):
    """체크포인트 정책망 -- norm -> fc1 -> act1 (tanh) -> fc2 -> act2 (tanh) -> head."""

    def __init__(self, sd: dict):
        super().__init__()
        self.register_buffer("shift", sd["pi_features_extractor.shift"].float())
        self.register_buffer("scale", sd["pi_features_extractor.scale"].float())
        self.register_buffer("keep", sd["pi_features_extractor.keep"].bool())
        self.fc1 = nn.Linear(*sd["mlp_extractor.policy_net.0.weight"].shape[::-1])
        self.fc2 = nn.Linear(*sd["mlp_extractor.policy_net.2.weight"].shape[::-1])
        self.head = nn.Linear(*sd["action_net.weight"].shape[::-1])
        self.act1, self.act2 = nn.Tanh(), nn.Tanh()
        with torch.no_grad():
            for a, b in ((self.fc1, "mlp_extractor.policy_net.0"), (self.fc2, "mlp_extractor.policy_net.2"), (self.head, "action_net")):
                a.weight.copy_(sd[b + ".weight"])
                a.bias.copy_(sd[b + ".bias"])
        fac = sd.get("act_factor")
        tab = sd.get("act_table")
        if fac is None or tab is None:
            raise ValueError("분리 머리 (act_factor · act_table) 정책만 -- 판 11 s68 계열")
        self.nh, self.nv = int(fac[0]), int(fac[1])
        tab = tab.float()                     # 칸 -> (기수, 속도) 델타를 +-1 로 정규화한 표 -- 기수 +-30 도 · 속도 +-20 kt (`gpu/combat` TURN_DEG · DV_KT)
        self.register_buffer("hd_grid", tab[:: self.nv, 0][: self.nh].clone() * 30.0)
        self.register_buffer("sp_grid", tab[: self.nv, 1].clone() * 20.0)
        self.n_obs = int(self.shift.numel())

    def norm(self, obs):
        x = obs
        if x.shape[1] < self.n_obs:
            x = torch.cat([x, torch.zeros(x.shape[0], self.n_obs - x.shape[1], dtype=x.dtype, device=x.device)], 1)
        z = ((x - self.shift) * self.scale).clamp(-10, 10)
        return torch.where(self.keep, z, torch.zeros_like(z))

    def forward(self, obs):
        return self.head(self.act2(self.fc2(self.act1(self.fc1(self.norm(obs))))))

    def inner(self, obs):
        z = self.norm(obs)
        h1 = self.act1(self.fc1(z))
        h2 = self.act2(self.fc2(h1))
        return z, h1, h2, self.head(h2)

    def speed_mean(self, obs):
        lg = self.forward(obs)[:, self.nh:]
        return (torch.softmax(lg, -1) * self.sp_grid).sum(-1)


_NETS: dict = {}


def load_policy(spec: str) -> PolicyNet:
    """zip 경로 -> PolicyNet (수정 시각까지 같으면 캐시)."""
    m = os.path.getmtime(spec)
    hit = _NETS.get(spec)
    if hit and hit[0] == m:
        return hit[1]
    zf = zipfile.ZipFile(spec)
    sd = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=False)
    net = PolicyNet(sd).eval()
    _NETS[spec] = (m, net)
    return net


def load_policy_export(npz_path: str) -> PolicyNet:
    """제출 형식 내보내기 (`my_submit` 의 policy_net.zip -- npz) -> PolicyNet.  CPU 실험 기록은 그때 내보낸 가중치로 돈다
    (`last.zip` 처럼 학습이 덮어쓰는 파일은 지금 가중치가 그때와 다르다)."""
    hit = _NETS.get(npz_path)
    if hit:
        return hit[1]
    with np.load(npz_path, allow_pickle=False) as z:
        t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
    if int(t["n_hidden"]) != 2 or "lnw0" in t:
        raise ValueError("2 층 tanh MLP 내보내기만")
    sd = {"pi_features_extractor.shift": t["shift"], "pi_features_extractor.scale": t["scale"], "pi_features_extractor.keep": t["keep"],
          "mlp_extractor.policy_net.0.weight": t["w0"], "mlp_extractor.policy_net.0.bias": t["b0"],
          "mlp_extractor.policy_net.2.weight": t["w1"], "mlp_extractor.policy_net.2.bias": t["b1"],
          "action_net.weight": t["wa"], "action_net.bias": t["ba"], "act_table": t["act_table"], "act_factor": t["act_factor"]}
    net = PolicyNet(sd).eval()
    _NETS[npz_path] = (0, net)
    return net


_SAES: dict = {}


def load_sae(spec: str):
    """모델 이름의 SAE (`SAE_DIR/<이름>_sae.pt`) -- 없으면 None.  돌려주는 것 (sae, 특징 이름표 목록)."""
    f = SAE_DIR / f"{Path(spec).stem}_sae.pt"
    if not f.is_file():
        return None
    m = f.stat().st_mtime
    hit = _SAES.get(str(f))
    if hit and hit[0] == m:
        return hit[1]
    from sae_lens import TopKTrainingSAE, TopKTrainingSAEConfig
    blob = torch.load(f, map_location="cpu", weights_only=False)
    sae = TopKTrainingSAE(TopKTrainingSAEConfig(**blob["cfg"]))
    sae.load_state_dict(blob["state"])
    sae.eval()
    out = (sae, blob["labels"])
    _SAES[str(f)] = (m, out)
    return out


def frame_report(net: PolicyNet, obs_row: np.ndarray, names: list, sae=None, ig_steps: int = 48) -> dict:
    """프레임 하나 (정책 입력 108 칸 원시값) -> 화면용 dict."""
    from captum.attr import IntegratedGradients
    x = torch.tensor(np.asarray(obs_row, dtype=np.float32)[None, :len(names)])
    with torch.no_grad():
        z, h1, h2, lg = net.inner(x)
    ph = torch.softmax(lg[0, :net.nh], -1)
    pv = torch.softmax(lg[0, net.nh:], -1)
    ch = int(ph.argmax())
    sp_mean = float((pv * net.sp_grid).sum())
    base = net.shift[:x.shape[1]].unsqueeze(0)                    # 정규화 0 = 평균 상태
    ig_h = IntegratedGradients(lambda t: net(t)[:, :net.nh]).attribute(x, baselines=base, target=ch, n_steps=ig_steps)[0]
    ig_v = IntegratedGradients(lambda t: net.speed_mean(t)).attribute(x, baselines=base, n_steps=ig_steps)[0]
    # 둘째 층 뉴런의 고른 기수 logit 기여 = 활성 x 머리 가중치 (이 결정을 민 뉴런 · 막은 뉴런)
    contrib = (h2[0] * net.head.weight[ch]).detach()
    order = torch.argsort(contrib.abs(), descending=True)[:16]
    keep = net.keep[:x.shape[1]].numpy()
    out = dict(names=list(names), obs=[round(float(v), 4) for v in x[0]], obs_z=[round(float(v), 3) for v in z[0, :x.shape[1]]],
               keep=[bool(k) for k in keep],
               ig_h=[round(float(v), 4) for v in ig_h.detach()], ig_v=[round(float(v), 4) for v in ig_v.detach()],
               hd_grid=[round(float(v), 2) for v in net.hd_grid], sp_grid=[round(float(v), 2) for v in net.sp_grid],
               hd_p=[round(float(v), 4) for v in ph], sp_p=[round(float(v), 4) for v in pv],
               hd=float(net.hd_grid[ch]), sp=round(sp_mean, 2), hd_conf=round(float(ph[ch]), 3),
               h1=[round(float(v), 3) for v in h1[0]], h2=[round(float(v), 3) for v in h2[0]],
               top=[dict(n=int(j), act=round(float(h2[0, j]), 3), c=round(float(contrib[j]), 3)) for j in order])
    if sae is not None:
        s, labels = sae
        with torch.no_grad():
            f = s.encode(h2.float())[0]
        idx = torch.nonzero(f > 0).flatten()
        idx = idx[torch.argsort(f[idx], descending=True)][:10]
        out["sae"] = [dict(id=int(j), act=round(float(f[j]), 3), label=labels[int(j)] if int(j) < len(labels) else "") for j in idx]
    return out


def _b64(a: np.ndarray) -> str:
    import base64
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def game_report(net: PolicyNet, X: np.ndarray, names: list, sae=None, ig_steps: int = 24) -> dict:
    """판 전체 (스텝마다 정책 입력 (T, 108)) -> 화면이 재생하며 스텝마다 그릴 압축 배열 (base64).
    h1 · h2 int8 (활성 x 127) · 확률 uint8 (x 255) · 입력 기여 float16 · 결정을 민 2 층 뉴런 상위 8 (번호 int16 · 기여 float16)."""
    from captum.attr import IntegratedGradients
    x = torch.tensor(np.asarray(X, dtype=np.float32)[:, :len(names)])
    T = x.shape[0]
    with torch.no_grad():
        z, h1, h2, lg = net.inner(x)
        a1 = net.fc1(z)                                  # tanh 앞 (포화 전 세기) -- 화면은 /16 x 127 int8
        a2 = net.fc2(h1)
    ph = torch.softmax(lg[:, :net.nh], -1)
    pv = torch.softmax(lg[:, net.nh:], -1)
    ch = ph.argmax(1)
    sp = (pv * net.sp_grid).sum(-1)
    base = net.shift[:x.shape[1]].unsqueeze(0).expand(T, -1)
    ibs = 4096
    ig_h = IntegratedGradients(lambda t: net(t)[:, :net.nh]).attribute(x, baselines=base, target=ch, n_steps=ig_steps,
                                                                      internal_batch_size=ibs).detach()
    ig_v = IntegratedGradients(lambda t: net.speed_mean(t)).attribute(x, baselines=base, n_steps=ig_steps, internal_batch_size=ibs).detach()
    with torch.no_grad():
        contrib = h2 * net.head.weight[ch]                                    # (T, 512) 고른 기수 logit 에 대한 2 층 뉴런 기여
        top = torch.topk(contrib.abs(), 8, dim=1).indices
        topc = torch.gather(contrib, 1, top)
    out = dict(T=T, names=list(names), keep=[bool(k) for k in net.keep[:x.shape[1]]],
               hd_grid=[round(float(v), 2) for v in net.hd_grid], sp_grid=[round(float(v), 2) for v in net.sp_grid],
               nh=net.nh, nv=net.nv, nf=x.shape[1],
               h1=_b64((h1.clamp(-1, 1) * 127).round().to(torch.int8).numpy()),
               h2=_b64((h2.clamp(-1, 1) * 127).round().to(torch.int8).numpy()),
               a1=_b64((a1 / 16.0).clamp(-1, 1).mul(127).round().to(torch.int8).numpy()),
               a2=_b64((a2 / 16.0).clamp(-1, 1).mul(127).round().to(torch.int8).numpy()),
               ph=_b64((ph * 255).round().to(torch.uint8).numpy()), pv=_b64((pv * 255).round().to(torch.uint8).numpy()),
               ch=_b64(ch.to(torch.int16).numpy()), sp=_b64(sp.to(torch.float16).numpy()),
               ig_h=_b64(ig_h.to(torch.float16).numpy()), ig_v=_b64(ig_v.to(torch.float16).numpy()),
               obs=_b64(x.to(torch.float16).numpy()), obs_z=_b64(z[:, :x.shape[1]].to(torch.float16).numpy()),
               top=_b64(top.to(torch.int16).numpy()), topc=_b64(topc.to(torch.float16).numpy()))
    if sae is not None:
        s, labels = sae
        with torch.no_grad():
            f = s.encode(h2.float())
        k = min(6, f.shape[1])
        tv, ti = torch.topk(f, k, dim=1)
        out.update(sae_k=k, sae_i=_b64(ti.to(torch.int16).numpy()), sae_v=_b64(tv.to(torch.float16).numpy()), sae_labels=list(labels))
    return out


# ============================================================================= 출발 칸 참조 (판 13, 12-02)

#: 판 13 출발 7 칸 자리 (`my_observation_v13`) -- 원-핫 6 (108 ~ 113) + 상대 쪽 (114)
SP0, SP_N = 108, 6
SPAWN_KO = ("나란히서", "나란히동", "쫓음", "쫓김", "정면", "그 외")


def _with_spawn(x: torch.Tensor, c: int | None, side: torch.Tensor) -> torch.Tensor:
    """출발 칸만 바꾼 사본 -- `c` None 이면 7 칸 전부 0 (출발 정보 지움)."""
    y = x.clone()
    y[:, SP0:SP0 + SP_N + 1] = 0.0
    if c is not None:
        y[:, SP0 + c] = 1.0
        if c in (0, 1):
            y[:, SP0 + SP_N] = torch.where(side == 0, torch.ones_like(side), side)
    return y


@torch.no_grad()
def spawn_reliance(net: PolicyNet, X: np.ndarray, ig_rows: int = 1500, ig_steps: int = 24, seed: int = 0) -> dict | None:
    """정책망이 출발 7 칸을 얼마나 참조하나 -- 판 13 (입력 129) 정책만, 아니면 None.

    zero    출발 칸을 0 으로 지우면 고른 기수가 바뀌는 스텝 비율 (출발 정보를 아예 안 봤다면 0)
    swap    출발을 다른 다섯 가지로 바꿔 끼우면 기수가 바뀌는 비율 (스텝 x 바꾼 출발 평균), kl = 기수 분포 KL, dhd = 기수 차 [도],
            dv = 속도 (확률 평균) 차 [kt]
    per     진짜 출발별 swap 비율
    ig      고른 기수에 대한 입력 기여 (Integrated Gradients, 평균 상태 기준) 중 출발 7 칸 몫 (가린 칸 빼고)
    w       첫 층 유효 가중치 (가중치 x 정규화 눈금) 열 크기 -- 출발 칸 평균 / 나머지 칸 중앙값
    """
    if int(net.n_obs) < SP0 + SP_N + 1 + 14:
        return None
    x = torch.tensor(np.asarray(X, dtype=np.float32))
    if x.shape[1] < net.n_obs:
        x = torch.cat([x, torch.zeros(x.shape[0], net.n_obs - x.shape[1])], 1)
    x = x[:, :net.n_obs]
    oh = x[:, SP0:SP0 + SP_N]
    ok = (oh.sum(1) - 1.0).abs() < 1e-3
    x = x[ok]
    if x.shape[0] == 0:
        return None
    cls = x[:, SP0:SP0 + SP_N].argmax(1)
    side = x[:, SP0 + SP_N].clone()
    lg0 = net(x)
    lp0 = torch.log_softmax(lg0[:, :net.nh], -1)
    hd0 = lp0.argmax(1)
    pv0 = torch.softmax(lg0[:, net.nh:], -1)
    sp0 = (pv0 * net.sp_grid).sum(-1)

    def diff(xc):
        lg = net(xc)
        lp = torch.log_softmax(lg[:, :net.nh], -1)
        hd = lp.argmax(1)
        sp = (torch.softmax(lg[:, net.nh:], -1) * net.sp_grid).sum(-1)
        return (hd != hd0), (lp0.exp() * (lp0 - lp)).sum(-1), (net.hd_grid[hd] - net.hd_grid[hd0]).abs(), (sp - sp0).abs()

    fz, _, _, _ = diff(_with_spawn(x, None, side))
    flips, kls, dhs, dvs = [], [], [], []
    per = {}
    rowsf = torch.zeros(x.shape[0])                   # 스텝마다 "다른 출발로 바꿨을 때 기수가 바뀐 비율"
    for c in range(SP_N):
        m = cls != c
        f, k, dh, dv = diff(_with_spawn(x, c, side))
        flips.append(f[m]); kls.append(k[m]); dhs.append(dh[m]); dvs.append(dv[m])
        rowsf += (f & m).float()
    allf = torch.cat(flips).float()
    rowsf = rowsf / (SP_N - 1)
    for c in range(SP_N):
        mc = cls == c
        if int(mc.sum()):
            per[SPAWN_KO[c]] = round(float(rowsf[mc].mean()), 4)
    # 첫 층 유효 가중치 열 크기
    w = (net.fc1.weight * net.scale[None, :]).norm(dim=0)
    keep = net.keep.clone()
    sp_cols = torch.arange(SP0, SP0 + SP_N + 1)
    others = torch.tensor([j for j in range(net.n_obs) if bool(keep[j]) and not (SP0 <= j <= SP0 + SP_N)])
    out = dict(n=int(x.shape[0]), zero=round(float(fz.float().mean()), 4), swap=round(float(allf.mean()), 4),
               kl=round(float(torch.cat(kls).mean()), 5), dhd=round(float(torch.cat(dhs).mean()), 3),
               dv=round(float(torch.cat(dvs).mean()), 3), per=per,
               w=round(float(w[sp_cols].mean() / w[others].median()), 4),
               w_cols=[round(float(v), 4) for v in w[sp_cols]], w_med=round(float(w[others].median()), 4),
               cls_n={SPAWN_KO[c]: int((cls == c).sum()) for c in range(SP_N)})
    # 입력 기여 몫 (표본)
    if ig_rows:
        from captum.attr import IntegratedGradients
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(x.shape[0], generator=g)[:ig_rows]
        xs = x[idx]
        base = net.shift.unsqueeze(0).expand(xs.shape[0], -1)
        with torch.enable_grad():
            ig = IntegratedGradients(lambda t: net(t)[:, :net.nh]).attribute(xs, baselines=base, target=hd0[idx], n_steps=ig_steps,
                                                                            internal_batch_size=4096).detach().abs()
        ig = ig * keep[None, :].float()
        out["ig"] = round(float(ig[:, SP0:SP0 + SP_N + 1].sum() / ig.sum().clamp(min=1e-12)), 5)
    return out


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

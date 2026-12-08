"""PPO 미니배치 손실(`train_gpu._Slot._step`)의 순전파·역전파를 커널 하나로.

`_step` 의 손실 사슬은 식은 작은데 커널이 많다: log_softmax · gather · entropy · ratio ·
clip · min · mse · aux 잔차(마스크 펼치기 index_select 포함) · 평균 · 통계 stack, 그리고
그 전부의 역전파.  미니배치 행 65,536 개에 대해 원소별·reduce·cat 커널 수십 개가 돌고
(이터당 약 0.27 s), 버퍼에서 미니배치 행을 모으는 gather 도 따로 돈다.

여기서는 **한 커널**이 미니배치 행 번호 `idx` 로 버퍼(행동·옛 log-prob·어드밴티지·리턴·aux
타깃·마스크)를 직접 읽어, 손실의 부분합과 **머리 출력에 대한 경사**를 같이 낸다.  그 경사를
`torch.autograd.backward((po, vo), (dpo, dvo))` 로 몸통 커널(`fused_mlp._Body`)에 넘긴다 --
손실 쪽 autograd 그래프가 아예 없다.

식은 `_step` 과 **같다** (SB3 `PPO.train` + aux 를 엔트로피에 싣는 `attach_aux` 식):

    a      = (adv - mean) / (std + 1e-8)          (행이 둘 이상일 때)
    r      = exp(lp - old_lp)
    pg     = -mean(min(a r, a clip(r, 1-c, 1+c)))
    vl     = mean((ret - v)^2)
    H      = -sum p log p,  ent = mean(H)
    tot    = sum_{pi,vf} sum (y - t)^2 w / max(sum w, 1)      (w = 마스크를 칸으로 펼친 것)
    loss   = pg - ent_t ent + vf_coef vl  (+ ent_t c_t (tot - tot.detach()))

경사 (M = 행 수):

    d r    = -a / M   if (a r < a clip(r)) or (1-c <= r <= 1+c)   else 0
             (torch.min 은 같으면 반씩 나누고 clamp 는 구간 안에서 1 을 넘긴다 -- 합이 위와 같다)
    d z_j  = d r * r * (1[j = act] - p_j) + ent_t / M * p_j (log p_j + H)
    d v    = vf_coef * 2 (v - ret) / M
    d y    = ent_t c_t * 2 (y - t) w / nrm

    python gpu/fused_loss.py      torch autograd 와 대조 (경사·통계)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

F32 = torch.float32

#: 부분합 칸: 0 ΣH  1 Σpg_i  2 Σ(ret-v)^2  3 Σclip  4 Σkl_i  5 Σaux_pi  6 Σaux_vf  7 NaN 수
NST = 8


@triton.jit
def _loss_kernel(po_ptr, vo_ptr, spo, svo, idx_ptr, act_ptr, old_ptr, adv_ptr, ret_ptr,
                 tgt_ptr, stg, msk_ptr, smk, exp_ptr, sc_ptr,
                 dpo_ptr, dvo_ptr, sdpo, sdvo, part_ptr, M, inv_M, clip, vf_coef,
                 NA: tl.constexpr, NAP: tl.constexpr, NX: tl.constexpr, NXP: tl.constexpr,
                 AUX: tl.constexpr, NORM_ADV: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mm = rm < M
    row = tl.load(idx_ptr + rm, mask=mm, other=0).to(tl.int64)
    ra = tl.arange(0, NAP)
    ma = ra < NA
    m2 = mm[:, None] & ma[None, :]
    # sc: 0 adv 평균, 1 adv 표준편차, 2 nrm, 3 ent_t, 4 c_t
    mu = tl.load(sc_ptr + 0)
    sd = tl.load(sc_ptr + 1)
    nrm = tl.load(sc_ptr + 2)
    ent_t = tl.load(sc_ptr + 3)
    c_t = tl.load(sc_ptr + 4)

    z = tl.load(po_ptr + rm[:, None] * spo + ra[None, :], mask=m2, other=0.0)
    zm = tl.where(ma[None, :], z, -float("inf"))
    zmax = tl.max(zm, axis=1)
    e = tl.where(ma[None, :], tl.exp(z - zmax[:, None]), 0.0)
    s = tl.sum(e, axis=1)
    lse = zmax + tl.log(s)
    logp = z - lse[:, None]
    p = e / s[:, None]
    plogp = tl.where(ma[None, :], p * logp, 0.0)
    H = -tl.sum(plogp, axis=1)
    act = tl.load(act_ptr + row, mask=mm, other=0).to(tl.int32)
    hot = ra[None, :] == act[:, None]
    lp = tl.sum(tl.where(hot, logp, 0.0), axis=1)
    old = tl.load(old_ptr + row, mask=mm, other=0.0)
    adv = tl.load(adv_ptr + row, mask=mm, other=0.0)
    if NORM_ADV:
        a = (adv - mu) / (sd + 1e-8)
    else:
        a = adv
    lr = lp - old
    r = tl.exp(lr)
    rc = tl.minimum(tl.maximum(r, 1.0 - clip), 1.0 + clip)
    x1 = a * r
    x2 = a * rc
    pg = -tl.minimum(x1, x2)
    sel = (x1 < x2) | ((r >= 1.0 - clip) & (r <= 1.0 + clip))
    d_lp = tl.where(sel, -a * inv_M, 0.0) * r
    dz = (d_lp[:, None] * (tl.where(hot, 1.0, 0.0) - p)
          + (ent_t * inv_M) * tl.where(ma[None, :], p * (logp + H[:, None]), 0.0))
    tl.store(dpo_ptr + rm[:, None] * sdpo + ra[None, :], dz, mask=m2)

    v = tl.load(vo_ptr + rm * svo, mask=mm, other=0.0)
    ret = tl.load(ret_ptr + row, mask=mm, other=0.0)
    tl.store(dvo_ptr + rm * sdvo, vf_coef * 2.0 * (v - ret) * inv_M, mask=mm)

    s_aux_p = 0.0
    s_aux_v = 0.0
    if AUX:
        rx = tl.arange(0, NXP)
        mx = rx < NX
        mx2 = mm[:, None] & mx[None, :]
        t = tl.load(tgt_ptr + row[:, None] * stg + rx[None, :], mask=mx2, other=0.0).to(tl.float32)
        g = tl.load(exp_ptr + rx, mask=mx, other=0)
        w = tl.load(msk_ptr + row[:, None] * smk + g[None, :], mask=mx2, other=0.0).to(tl.float32)
        t = tl.where(w > 0, t, 0.0)          # 마스크 0 자리 inf 차단 (`_step` 의 같은 줄)
        yp = tl.load(po_ptr + rm[:, None] * spo + NA + rx[None, :], mask=mx2, other=0.0)
        yv = tl.load(vo_ptr + rm[:, None] * svo + 1 + rx[None, :], mask=mx2, other=0.0)
        ep = yp - t
        ev = yv - t
        k = 2.0 * ent_t * c_t / nrm
        tl.store(dpo_ptr + rm[:, None] * sdpo + NA + rx[None, :], k * ep * w, mask=mx2)
        tl.store(dvo_ptr + rm[:, None] * sdvo + 1 + rx[None, :], k * ev * w, mask=mx2)
        s_aux_p = tl.sum(tl.sum(tl.where(mx2, ep * ep * w, 0.0), axis=1), axis=0)
        s_aux_v = tl.sum(tl.sum(tl.where(mx2, ev * ev * w, 0.0), axis=1), axis=0)

    zero = tl.zeros_like(H)
    dv2 = (ret - v) * (ret - v)
    kl = (r - 1.0) - lr
    clp = tl.where(tl.abs(r - 1.0) > clip, 1.0, 0.0)
    nan = tl.sum(tl.where(m2 & (z != z), 1.0, 0.0), axis=1)
    base = part_ptr + pid * 8
    tl.store(base + 0, tl.sum(tl.where(mm, H, zero), axis=0))
    tl.store(base + 1, tl.sum(tl.where(mm, pg, zero), axis=0))
    tl.store(base + 2, tl.sum(tl.where(mm, dv2, zero), axis=0))
    tl.store(base + 3, tl.sum(tl.where(mm, clp, zero), axis=0))
    tl.store(base + 4, tl.sum(tl.where(mm, kl, zero), axis=0))
    tl.store(base + 5, s_aux_p)
    tl.store(base + 6, s_aux_v)
    tl.store(base + 7, tl.sum(nan, axis=0))


BM = 64


def ppo_loss(po, vo, idx, actions, old_lp, adv, ret, tgt, msk, expand, scal,
             clip: float, vf_coef: float, n_act: int, norm_adv: bool):
    """손실 부분합과 머리 출력 경사.

    po (M, NA + NX) 정책 머리 [logits | aux_pi],  vo (M, 1 + NX) 가치 머리 [v | aux_vf]
    idx (M,) 미니배치 행 번호 -- 버퍼 텐서(actions/old_lp/adv/ret 는 평평한 (n,),
    tgt (n, NX), msk (n, G)) 를 이 번호로 직접 읽는다.  tgt 가 None 이면 aux 없음.
    expand (NX,) int32: aux 칸 -> 마스크 묶음.  scal (5,) fp32 [adv 평균, adv 표준편차,
    nrm, ent_t, c_t] (디바이스 텐서 -- CUDA 그래프에 값이 안 박힌다).

    돌려주는 것: dpo, dvo (po/vo 와 같은 모양), 부분합 (NST,) fp32 (`NST` 머리말 순서).
    """
    M = po.shape[0]
    aux = tgt is not None
    NX = (po.shape[1] - n_act) if aux else 0
    dpo = torch.empty_like(po) if aux else torch.zeros_like(po)
    dvo = torch.empty_like(vo) if aux else torch.zeros_like(vo)
    nb = triton.cdiv(M, BM)
    part = torch.empty(nb, NST, device=po.device, dtype=F32)
    _loss_kernel[(nb,)](
        po, vo, po.stride(0), vo.stride(0), idx, actions, old_lp, adv, ret,
        tgt if aux else po, tgt.stride(0) if aux else 0, msk if aux else po,
        msk.stride(0) if aux else 0, expand if aux else idx, scal,
        dpo, dvo, dpo.stride(0), dvo.stride(0), part, M, 1.0 / M, float(clip), float(vf_coef),
        NA=n_act, NAP=triton.next_power_of_2(n_act), NX=max(NX, 1),
        NXP=triton.next_power_of_2(max(NX, 1)), AUX=aux, NORM_ADV=norm_adv, BM=BM, num_warps=4)
    return dpo, dvo, part.sum(0)


# =============================================================================
# 자체 검사 -- torch autograd (`_step` 의 식 그대로) 와 대조
# =============================================================================

def _reference(po, vo, i, actions, old_lp, adv, ret, tgt, msk, expand, ent_t, c_t, clip, vf_coef, na):
    from torch.distributions import Categorical
    import torch.nn.functional as F
    logits = po[:, :na]
    values = vo[:, :1]
    dist = Categorical(logits=logits, validate_args=False)
    log_prob = dist.log_prob(actions[i].long())
    entropy = dist.entropy()
    tot = None
    if tgt is not None:
        t, m = tgt[i], msk[i]
        w = m.index_select(1, expand.long())
        nrm = w.sum().clamp(min=1.0)
        preds = (po[:, na:], vo[:, 1:])
        tot = sum(((y - t) ** 2 * w).sum() / nrm for y in preds)
        entropy = entropy - c_t * (tot - tot.detach())
    ent_mean = entropy.mean().detach()
    values = values.flatten()
    a = adv[i]
    if len(a) > 1:
        a = (a - a.mean()) / (a.std() + 1e-8)
    ratio = torch.exp(log_prob - old_lp[i])
    pl = -torch.min(a * ratio, a * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
    vl = F.mse_loss(ret[i], values)
    el = -torch.mean(entropy)
    loss = pl + ent_t * el + vf_coef * vl
    lr = log_prob - old_lp[i]
    kl = torch.mean((torch.exp(lr) - 1) - lr)
    cf = ((ratio - 1).abs() > clip).float().mean()
    return loss, dict(ent=ent_mean, pg=pl.detach(), vl=vl.detach(), el=el.detach(), cf=cf,
                      kl=kl.detach(), tot=None if tot is None else tot.detach())


def selftest(na: int = 9) -> int:
    """torch 기준 손실과 대조.  `na` = 행동 칸 수 (잘게 자른 격자는 27 · 33 -- `python fused_loss.py 27`)."""
    torch.manual_seed(0)
    dev = "cuda"
    n, M, NA, NX, G = 200_000, 65_536, int(na), 36, 12
    g = torch.Generator(device=dev).manual_seed(1)
    actions = torch.randint(0, NA, (n,), device=dev, generator=g)
    old_lp = -2.2 + 0.3 * torch.randn(n, device=dev, generator=g)
    adv = torch.randn(n, device=dev, generator=g) * 3 + 0.5
    ret = torch.randn(n, device=dev, generator=g)
    tgt = torch.randn(n, NX, device=dev, generator=g).half()
    msk = (torch.rand(n, G, device=dev, generator=g) < 0.7).float()
    expand = (torch.arange(NX, device=dev) // 3).to(torch.int32)
    i = torch.randperm(n, device=dev, generator=g)[:M]
    po = (torch.randn(M, NA + NX, device=dev, generator=g) * 0.7).requires_grad_(True)
    vo = torch.randn(M, 1 + NX, device=dev, generator=g).requires_grad_(True)
    ent_t, c_t, clip, vf = 0.003, 0.5, 0.2, 0.5
    ok = True
    for aux in (True, False):
        loss, st = _reference(po, vo, i, actions, old_lp, adv, ret, tgt if aux else None, msk, expand,
                              torch.tensor(ent_t, device=dev), torch.tensor(c_t, device=dev), clip, vf, NA)
        gp, gv = torch.autograd.grad(loss, (po, vo))
        a = adv[i]
        w = msk[i].index_select(1, expand.long())
        scal = torch.stack((a.mean(), a.std(), w.sum().clamp(min=1.0),
                            torch.tensor(ent_t, device=dev), torch.tensor(c_t, device=dev))).float()
        dpo, dvo, part = ppo_loss(po.detach(), vo.detach(), i, actions, old_lp, adv, ret,
                                  tgt if aux else None, msk, expand, scal, clip, vf, NA, True)
        ent = part[0] / M
        mine = dict(ent=ent, pg=part[1] / M, vl=part[2] / M, el=-ent, cf=part[3] / M, kl=part[4] / M,
                    tot=(part[5] + part[6]) / scal[2] if aux else None)
        eg = max(float((dpo - gp).abs().max() / gp.abs().max()), float((dvo - gv).abs().max() / gv.abs().max()))
        cos = float(torch.nn.functional.cosine_similarity(
            torch.cat([dpo.flatten(), dvo.flatten()]).double(),
            torch.cat([gp.flatten(), gv.flatten()]).double(), dim=0))
        es = {k: float((mine[k] - st[k]).abs() / st[k].abs().clamp(min=1e-12))
              for k in st if st[k] is not None}
        good = eg < 1e-4 and cos > 1 - 1e-9 and max(es.values()) < 1e-4 and float(part[7]) == 0
        ok &= good
        print(f"aux={aux}: 경사 상대 최대차 {eg:.1e}, cos {cos:.12f}, 통계 상대차 " +
              " ".join(f"{k} {v:.1e}" for k, v in es.items()) + f"  {'통과' if good else '실패'}")
    # 그래프 캡처
    scal = torch.zeros(5, device=dev)
    out = {}

    def f():
        out["x"] = ppo_loss(po.detach(), vo.detach(), i, actions, old_lp, adv, ret, tgt, msk, expand,
                            scal, clip, vf, NA, True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20):
        gr.replay()
    e1.record()
    torch.cuda.synchronize()
    print(f"커널 1 벌 (M {M:,}, 그래프 재생) {e0.elapsed_time(e1) / 20 * 1e3:.0f} us")
    print("=== " + ("통과" if ok else "실패") + " ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest(*(int(a) for a in __import__("sys").argv[1:2])))

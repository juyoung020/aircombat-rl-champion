"""v2 · v3 정책(`my_network.V2Policy` / `V3Policy`)의 순전파·갱신을 `fused_mlp` 커널로 돌린다.

    fz = fused_policy.bind(model.policy, aux)     # aux = train_gpu._Aux (없으면 None)
    a, v, lp = model.policy(obs)                  # 롤아웃 -- 커널
    v = model.policy.predict_values(obs)          # 부트스트랩 -- 커널
    logits, values, ap, vp = fz.outputs(obs)      # 갱신 (`_Slot._step`) -- 커널 + autograd

`precision_v2` (bf16 autocast + 스텝 `torch.compile`) 를 **대신한다** -- 둘을 같이 켜지
않는다.  롤아웃과 갱신이 같은 커널·같은 타일을 타므로 같은 행의 logits 가 배치 크기와
무관하게 비트까지 같다 (PPO 첫 미니배치 ratio = 1 정확히 -- `train_gpu --selftest`).

몸통은 층 목록 + 잔차 여부로 옮긴다 (`_layers`): v2 = Linear-Tanh x 2, v3 = `ResTanhMLP` (1024 x 4 +
잔차).  머리 커널은 몸통마다 하나다: 정책 몸통은 (행동 9 + aux 36), 가치 몸통은 (가치 1 + aux 36).
롤아웃에서도 aux 칸을 같이 계산한다 -- 타일 모양을 갱신과 똑같이 둬야 logits 가 같다.

파라미터·버퍼는 SB3 정책과 `_Aux` 의 것을 **그대로** 읽는다 (복사 없음) -- 옵티마이저·
저장·스냅샷(`train_gpu._snapshot` 은 state_dict 로 새 정책을 세운다)·관측 정규화 갱신
(`my_network.update_obs_norm`) 이 손대지 않고 그대로 돈다.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.distributions import Categorical

import fused_mlp as FM

#: 잘린 판의 부트스트랩 V 를 **시간초과 행에서만** 낸다 (`predict_values_where`).  값은 전 행
#: 판과 비트까지 같다 -- 끄는 것은 의심스러울 때의 손잡이다.  `AIRCOMBAT_BOOT_WHERE=0`.
BOOT_WHERE = os.environ.get("AIRCOMBAT_BOOT_WHERE", "1") != "0"


def _layers(net) -> tuple:
    """몸통 하나 -> (nn.Linear 목록, 잔차).  v3 `ResTanhMLP` (`lins`) 또는 Linear-Tanh 반복."""
    if hasattr(net, "lins"):
        return list(net.lins), True
    mods = list(net)
    if (len(mods) < 2 or len(mods) % 2
            or not all(isinstance(m, nn.Linear) for m in mods[0::2])
            or not all(isinstance(m, nn.Tanh) for m in mods[1::2])):
        raise ValueError(f"fused_policy 는 Linear-Tanh 반복 몸통 (또는 v3 잔차 몸통) 만 옮겼다: {net}")
    return mods[0::2], False


class FusedV2:
    def __init__(self, policy, aux=None) -> None:
        if getattr(policy, "obs_version", 1) < 2:
            raise ValueError("fused_policy 는 v2 계열 (v2, v3) 정책 전용이다")
        if policy.share_features_extractor:
            raise ValueError("fused_policy 는 비공유 추출기만 옮겼다")
        self.pol, self.aux = policy, aux
        mx = policy.mlp_extractor
        self.pls, self.res = _layers(mx.policy_net)
        self.vls, vres = _layers(mx.value_net)
        if vres != self.res or len(self.vls) != len(self.pls):
            raise ValueError("정책·가치 몸통의 층 구조가 다르다")
        self.fp, self.fv = policy.pi_features_extractor, policy.vf_features_extractor
        import my_network as N
        self.clip = float(N.NORM_CLIP)
        self.n_act = policy.action_net.out_features
        #: 롤아웃 동안의 가중치 변환 (몸통별 `fused_mlp.prep_body`).  `prepare()` 가 고정 버퍼에
        #: 제자리로 채우고, `release()` 까지 경사 없는 순전파가 쓴다 (`train_gpu` 롤아웃 그래프).
        self._prep: dict = {}
        self._prep_on = False
        #: 이산 표본의 앞 · 뒤 생성 커널 (`gpu/kgen.apply_policy` 가 단다, 없으면 torch `Categorical`)
        self._dist = None

    def prepare(self) -> None:
        """롤아웃 첫머리에 한 번 -- 가중치 변환을 고정 버퍼에.  값은 스텝마다 하던 것과 같다."""
        wp, bp, wv, bv = self._heads()
        kp = FM.padded(self.pls[0].weight.shape[1])
        for key, lins, ws, bs in (("p", self.pls, wp, bp), ("v", self.vls, wv, bv)):
            new = FM.prep_body(lins, ws, bs, kp)
            new["kp"] = kp
            old = self._prep.get(key)
            ts = {k: v for k, v in new.items() if torch.is_tensor(v)}
            if (old is None or set(old) != set(new)
                    or any(old[k].shape != v.shape or old[k].dtype != v.dtype for k, v in ts.items())):
                self._prep[key] = new
            else:
                for k, v in ts.items():
                    old[k].copy_(v)
                for k, v in new.items():         # 모드 표시 (`q`) 같은 텐서 아닌 칸
                    if not torch.is_tensor(v):
                        old[k] = v
        # 정규화 가림 칸 (bool) 의 uint8 사본 -- `normalize2` 가 스텝마다 하던 변환 (정책 · 가치 둘) 을 롤아웃에 한 번.
        # 같은 값을 고정 버퍼에 제자리로 (가중치 · 버퍼를 제자리로 덮어도 다음 롤아웃 첫머리에 다시 담긴다)
        k8 = self._prep.get("k8")
        if k8 is None or k8["p"].shape != self.fp.keep.shape or k8["v"].shape != self.fv.keep.shape:
            self._prep["k8"] = {"p": self.fp.keep.to(torch.uint8), "v": self.fv.keep.to(torch.uint8)}
        else:
            k8["p"].copy_(self.fp.keep)
            k8["v"].copy_(self.fv.keep)
        self._prep_on = True

    def release(self) -> None:
        """롤아웃이 끝나면 (가중치가 곧 바뀐다) 준비된 변환을 안 쓴다."""
        self._prep_on = False

    def prep_tensors(self) -> list:
        return [t for d in self._prep.values() for t in d.values() if torch.is_tensor(t)]

    def _pp(self, key):
        return self._prep.get(key) if self._prep_on and not torch.is_grad_enabled() else None

    def _heads(self):
        p, a = self.pol, self.aux
        wp = [p.action_net.weight] + ([a.pi.weight] if a is not None else [])
        bp = [p.action_net.bias] + ([a.pi.bias] if a is not None else [])
        wv = [p.value_net.weight] + ([a.vf.weight] if a is not None else [])
        bv = [p.value_net.bias] + ([a.vf.bias] if a is not None else [])
        return wp, bp, wv, bv

    def raw(self, obs, rows=None):
        """(정책 머리 (M, 9 [+A]), 가치 머리 (M, 1 [+A])) 를 자르지 않고.  경사가 흐른다.

        `rows` 가 있으면 `obs` 는 버퍼 전체 (N, D) 이고 그 행만 모은다 (갱신 미니배치 --
        `fused_mlp.normalize2`).  정규화 둘을 한 커널로 돈다 (값은 따로 돌 때와 비트까지 같다).
        """
        wp, bp, wv, bv = self._heads()
        # 갱신(경사 있음) + FP8 wgrad 면 dW1 의 전치 e4m3 사본을 정규화 커널이 같이 쓴다
        xt = FM.FP8["wgrad"] and torch.is_grad_enabled()
        k8 = self._pp("k8")
        kp, kv = (k8["p"], k8["v"]) if k8 is not None and self.fp.keep.dtype == torch.bool             and self.fv.keep.dtype == torch.bool else (self.fp.keep, self.fv.keep)
        nz = FM.normalize2(obs, rows, (self.fp.shift, self.fp.scale, kp),
                           (self.fv.shift, self.fv.scale, kv), self.clip, xt=xt)
        xp, xv, tp, tv = nz if xt else (*nz, None, None)
        return (FM.body_raw(xp, self.pls, wp, bp, xt=tp, prep=self._pp("p"), res=self.res),
                FM.body_raw(xv, self.vls, wv, bv, xt=tv, prep=self._pp("v"), res=self.res))

    def outputs(self, obs):
        """(logits (M,9), values (M,1), aux_pi (M,A) | None, aux_vf (M,A) | None).  경사가 흐른다."""
        po, vo = self.raw(obs)
        n = self.n_act
        aux = self.aux is not None
        return (po[:, :n], vo[:, :1], po[:, n:] if aux else None, vo[:, 1:] if aux else None)

    @torch.no_grad()
    def forward(self, obs, deterministic: bool = False):
        """SB3 `ActorCriticPolicy.forward` 와 같은 계약: (actions, values, log_prob)."""
        logits, values, _, _ = self.outputs(obs)
        if getattr(self.pol, "log_std", None) is not None:
            # 연속 (대각 가우시안, SB3 `DiagGaussianDistribution` 과 같은 식) -- 평균 = 행동 머리, 표준편차 = exp(log_std)
            std = self.pol.log_std.exp().expand_as(logits)
            dist = torch.distributions.Normal(logits, std, validate_args=False)
            # `Normal.sample` (`torch.normal`) 는 CUDA 그래프 캡처를 깬다 -- 같은 분포를 randn_like 로
            actions = logits if deterministic else logits + std * torch.randn_like(logits)
            return actions, values, dist.log_prob(actions).sum(-1)
        if not deterministic and self._dist is not None:
            # 표본 = argmax(probs / Exp(1)) -- `torch.multinomial` 의 한 표본 길 그대로 (같은 난수 오프셋, 같은 값).
            # 난수 커널만 torch, 앞 (정규화 logits · probs) · 뒤 (표본 · log_prob) 는 생성 커널 (`gpu/kgen`)
            nl, probs = self._dist[0](logits)
            q = torch.empty_like(probs).exponential_(1)
            # `_act_out` (롤아웃 스텝 그래프가 건 행동 칸 보기) 가 있으면 표본을 거기에 쓴다.  생성 커널 밖에서 복사한다 --
            # 생성 커널 인자로 넘기면 좌석 재배치 (`train_gpu._replan`) 뒤 행동이 갈린다 (`_check_replan` 불일치 338 / 424, 11-26)
            out, self._act_out = getattr(self, "_act_out", None), None
            actions, lp = self._dist[1](nl, probs, q)
            if out is not None:
                out.copy_(actions.reshape(out.shape))
            return actions, values, lp
        dist = Categorical(logits=logits, validate_args=False)
        actions = torch.argmax(dist.probs, dim=1) if deterministic else dist.sample()
        return actions.reshape(-1), values, dist.log_prob(actions)

    @torch.no_grad()
    def predict_values(self, obs):
        _, _, wv, bv = self._heads()
        xv = FM.normalize(obs, self.fv.shift, self.fv.scale, self.fv.keep, self.clip)
        return FM.body_heads(xv, self.vls, wv, bv, prep=self._pp("v"), res=self.res)[0]

    @torch.no_grad()
    def predict_values_where(self, obs, mask):
        """`mask` 행만 V, 나머지 0 -> (M,) fp32.  `predict_values(obs)[mask]` 와 비트까지 같다.

        잘린 판의 부트스트랩 전용 (`train_gpu.collect_multi`).  행 수는 디바이스에만 있다 --
        동기화 없음, CUDA 그래프에 그대로 잡힌다 (`fused_mlp.body_heads_where`).
        """
        _, _, wv, bv = self._heads()
        return FM.body_heads_where(obs, mask, self.fv.shift, self.fv.scale, self.fv.keep,
                                   self.clip, self.vls, wv, bv, prep=self._pp("v"), res=self.res)


def dist_pre(logits):
    """`Categorical(logits=...)` 의 정규화 logits · probs (원본 식 그대로 -- 생성 커널의 원본)."""
    d = Categorical(logits=logits, validate_args=False)
    return d.logits, d.probs


def dist_post(nl, probs, q):
    """표본 `argmax(probs / q)` (`torch.multinomial` 한 표본 길) 과 그 log_prob (`Categorical.log_prob` 와 같은 고르기)."""
    a = torch.argmax(probs / q, dim=-1)
    return a.reshape(-1), nl.gather(-1, a.unsqueeze(-1)).squeeze(-1)


def bind(policy, aux=None) -> FusedV2:
    """`policy.forward` · `predict_values` 를 커널로 바꿔 끼운다 (인스턴스 속성).

    `unbind(policy)` 로 되돌린다.  `_Slot._step` 은 `policy._fused_v2` 가 있으면 그것의
    `outputs` 를 쓴다.
    """
    f = FusedV2(policy, aux)
    policy.forward = f.forward
    policy.predict_values = f.predict_values
    if BOOT_WHERE:
        policy.predict_values_where = f.predict_values_where
    policy._fused_v2 = f
    return f


def unbind(policy) -> None:
    for k in ("forward", "predict_values", "predict_values_where", "_fused_v2"):
        if k in vars(policy):
            delattr(policy, k)

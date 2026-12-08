"""제출 정책 -- 관측 판 11, MLP tanh, 행동 continuous (`student/my_submit.py` 가 만든다).

가중치 (`policy_net.zip`, npz) 를 읽어 actor 만 돈다.  SB3 `predict(deterministic=True)` 와 같은 순서:
정규화 where(keep, clip((x - shift) x scale, +-10), 0) -> (Linear · tanh) x 층 -> 행동 머리 ->
이산이면 argmax, 연속이면 평균을 [-1, 1] 로 자른 두 칸 (기수 · 속도 -- 환경이 x30 deg · x20 kt).
가중치에 `act_table` (칸 수, 2) 이 있으면 잘게 자른 격자다: argmax 로 고른 칸의 [-1, 1] 두 값을 낸다.
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import State


class Policy:

    ACTION_MODE = "continuous"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.shift, self.scale, self.keep = t["shift"], t["scale"], t["keep"].bool()
        self.clip = float(t["clip"])
        self.layers = [(t[f"w{i}"], t[f"b{i}"]) for i in range(int(t["n_hidden"]))]
        #: 판 12 -- 층마다 LayerNorm (weight, bias), 몸통 h = silu(LN(Wx + b)) + 층 사이 잔차.  없으면 tanh MLP
        self.ln = ([(t[f"lnw{i}"], t[f"lnb{i}"]) for i in range(int(t["n_hidden"]))] if "lnw0" in t else None)
        self.head = (t["wa"], t["ba"])
        self.table = t["act_table"].numpy().astype(np.float32) if "act_table" in t else None
        #: 기수 · 속도 분리 머리 (12-01) 면 (기수 칸, 속도 칸) -- 기수 argmax · 속도 확률 평균 칸 -> `기수 x 속도칸수 + 속도` 칸
        self.fact = tuple(int(v) for v in t["act_factor"]) if "act_factor" in t else None
        #: 출발별 머리 (12-02) 면 갈래 수 -- 머리 행이 갈래 x 칸.  판 13 관측 110 쫓음 · 111 쫓김 · 112 정면 (나머지 나란히)
        self.route = int(t["route_k"].reshape(-1)[0]) if "route_k" in t else 0
        self.state = State()

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(self.state(obs), dtype=torch.float32).reshape(1, -1)
        z = ((x - self.shift) * self.scale).clamp(-self.clip, self.clip)
        h = torch.where(self.keep, z, torch.zeros_like(z))
        if self.ln is None:
            for w, b in self.layers:
                h = torch.tanh(torch.nn.functional.linear(h, w, b))
        else:
            for k, ((w, b), (g, be)) in enumerate(zip(self.layers, self.ln)):
                y = torch.nn.functional.linear(h, w, b)
                y = torch.nn.functional.silu(torch.nn.functional.layer_norm(y, (y.shape[-1],), g, be, 1e-5))
                h = y if k == 0 else h + y
        z = torch.nn.functional.linear(h, *self.head)
        if self.route:
            k = 1 if float(x[0, 110]) > 0.5 else 2 if float(x[0, 111]) > 0.5 else 3 if float(x[0, 112]) > 0.5 else 0
            na = z.shape[-1] // self.route
            z = z[:, k * na:(k + 1) * na]
        if self.table is not None and self.fact is not None and self.fact[1] <= 3:
            # 12-02 속도 3 칸 (감속 · 유지 · 가속) -- 기수 argmax + 속도 argmax
            nh, nv = self.fact
            a = self.table[int(z[0, :nh].argmax()) * nv + int(z[0, nh:nh + nv].argmax())].copy()
        elif self.table is not None and self.fact is not None:
            # 기수 argmax + 속도는 확률 평균에 가장 가까운 칸 (12-01 사용자 "속도 argmax 쓰면 안 돼")
            nh, nv = self.fact
            V = self.table[:nv, 1]
            pv = torch.softmax(z[0, nh:nh + nv], -1).numpy()
            jv = int(np.abs(V - float((pv * V).sum())).argmin())
            a = self.table[int(z[0, :nh].argmax()) * nv + jv].copy()
        elif self.table is not None:
            a = self.table[int(z.argmax(-1))].copy()
        elif self.ACTION_MODE == "continuous":
            a = z[0].clamp(-1.0, 1.0).numpy().astype(np.float32)
        else:
            a = int(z.argmax(-1))
        self.state.note_action(a)
        return a

    def __str__(self) -> str:
        return f"v11 {self.state.dim}->{[w.shape[0] for w, _ in self.layers]}->{self.head[0].shape[0]} {self.ACTION_MODE}"

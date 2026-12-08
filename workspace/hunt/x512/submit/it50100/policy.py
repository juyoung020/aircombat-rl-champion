"""제출 정책 -- 관측 판 8, MLP 512 x 2 tanh, 이산 9 (`student/my_submit.py` 가 만든다).

가중치 (`policy_net.zip`, npz) 를 읽어 actor 만 돈다.  SB3 `predict(deterministic=True)` 와 같은 순서:
정규화 where(keep, clip((x - shift) x scale, +-10), 0) -> (Linear · tanh) x 2 -> 행동 머리 -> argmax.
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import State


class Policy:

    ACTION_MODE = "discrete"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.shift, self.scale, self.keep = t["shift"], t["scale"], t["keep"].bool()
        self.clip = float(t["clip"])
        self.layers = [(t[f"w{i}"], t[f"b{i}"]) for i in range(int(t["n_hidden"]))]
        self.head = (t["wa"], t["ba"])
        self.state = State()

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(self.state(obs), dtype=torch.float32).reshape(1, -1)
        z = ((x - self.shift) * self.scale).clamp(-self.clip, self.clip)
        h = torch.where(self.keep, z, torch.zeros_like(z))
        for w, b in self.layers:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        a = int(torch.nn.functional.linear(h, *self.head).argmax(-1))
        self.state.note_action(a)
        return a

    def __str__(self) -> str:
        return f"v8 {self.state.dim}->{[w.shape[0] for w, _ in self.layers]}->9"

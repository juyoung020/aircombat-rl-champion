"""제출 정책 -- 관측 판 9, MLP tanh 여러 벌 + 좌우 대칭, 행동 continuous (`student/my_submit.py` 가 만든다).

11-30 계획 T0-1 · T0-2.  가중치 파일 (`policy_net.zip`, npz) 에 모델 `n_models` 벌 (`m<k>_` 접두사) 이 있다.
모델마다 SB3 `predict` 와 같은 순서로 logit 을 내고 log-softmax 로 바꿔 더한다 (같은 가중이면 logit 합과 argmax 가 같다).
`tta` 가 1 이면 좌우 반전 관측 (`obs_sign` 을 곱한 것) 으로도 한 번 더 돌려, 그 logit 을 반전 칸 (`act_perm`) 으로 되돌려 더한다.
argmax 로 고른 칸의 [-1, 1] 두 값 (`act_table`) 을 낸다.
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
        self.models = []
        for k in range(int(t["n_models"])):
            p = f"m{k}_"
            self.models.append(dict(
                shift=t[p + "shift"], scale=t[p + "scale"], keep=t[p + "keep"].bool(), clip=float(t[p + "clip"]),
                layers=[(t[p + f"w{i}"], t[p + f"b{i}"]) for i in range(int(t[p + "n_hidden"]))],
                head=(t[p + "wa"], t[p + "ba"])))
        self.tta = bool(int(t["tta"]))
        self.sign = t["obs_sign"].float()
        self.perm = t["act_perm"].long()
        self.table = t["act_table"].numpy().astype(np.float32)
        self.state = State()

    @staticmethod
    def _logp(m, x):
        z = ((x - m["shift"]) * m["scale"]).clamp(-m["clip"], m["clip"])
        h = torch.where(m["keep"], z, torch.zeros_like(z))
        for w, b in m["layers"]:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        return torch.log_softmax(torch.nn.functional.linear(h, *m["head"]), -1)

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(self.state(obs), dtype=torch.float32).reshape(1, -1)
        xs = torch.cat((x, x * self.sign)) if self.tta else x
        tot = torch.zeros(self.table.shape[0])
        for m in self.models:
            lp = self._logp(m, xs)
            tot += lp[0]
            if self.tta:
                tot += lp[1][self.perm]
        a = self.table[int(tot.argmax())].copy()
        self.state.note_action(a)
        return a

    def __str__(self) -> str:
        return f"v9 {self.state.dim} x {len(self.models)} 벌{' + 좌우 대칭' if self.tta else ''} continuous"

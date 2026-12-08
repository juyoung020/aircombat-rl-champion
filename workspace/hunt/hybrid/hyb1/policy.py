"""제출 정책 -- 출발별 하이브리드 (`student/my_submit_hybrid.py` 가 만든다, 손으로 고치지 말 것).

판 첫 관측에서 출발을 가리고 (나란히 · 추격 쫓음 · 추격 쫓김 · 정면) 그 판 내내 담당 모델 하나만 돈다.
모델마다 SB3 `predict(deterministic=True)` 와 같은 순서: 그 모델 판의 관측 -> 정규화 where(keep, clip((x - shift) x scale, +-10), 0)
-> (Linear · tanh) x 층 -> 머리 -> argmax.  격자 모델은 고른 칸의 [-1, 1] 두 값 (`act_table`), 9 칸 이산 모델은 고른 칸 i 를
(i // 3 - 1, i % 3 - 1) 로 -- 교수님 환경에서 이산 칸 i 와 같은 명령 (기수 x30 deg, 속도 x20 kt).
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import Route, make_state


class Policy:

    ACTION_MODE = "continuous"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.models = []
        for j in range(int(t["n_models"])):
            p = f"m{j}_"
            self.models.append(dict(
                version=int(t[p + "version"]),
                shift=t[p + "shift"], scale=t[p + "scale"], keep=t[p + "keep"].bool(), clip=float(t[p + "clip"]),
                layers=[(t[p + f"w{i}"], t[p + f"b{i}"]) for i in range(int(t[p + "n_hidden"]))],
                head=(t[p + "wa"], t[p + "ba"]),
                table=t[p + "act_table"].numpy().astype(np.float32) if p + "act_table" in t else None,
                state=make_state(int(t[p + "version"]))))
        self.route_model = [int(v) for v in t["route_model"]]
        self.route = Route()

    @torch.no_grad()
    def act(self, obs):
        m = self.models[self.route_model[self.route(obs)]]
        x = torch.as_tensor(m["state"](obs), dtype=torch.float32).reshape(1, -1)
        z = ((x - m["shift"]) * m["scale"]).clamp(-m["clip"], m["clip"])
        h = torch.where(m["keep"], z, torch.zeros_like(z))
        for w, b in m["layers"]:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        i = int(torch.nn.functional.linear(h, *m["head"]).argmax(-1))
        if m["table"] is not None:
            a = m["table"][i].copy()
            m["state"].note_action(a)
            return a
        m["state"].note_action(i)
        return np.array([i // 3 - 1, i % 3 - 1], dtype=np.float32)

    def __str__(self) -> str:
        return "출발별 하이브리드 " + " | ".join(f"v{m['version']} {m['head'][0].shape[0]}칸" for m in self.models)

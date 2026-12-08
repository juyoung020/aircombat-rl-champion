"""teamC 에너지형 플러그인 (2 회차): 교전 중(거리 4 km 안)에만 속도 보상 clamp((v - 450 kt)/200, -1, 1).
멀리서 도망만 다녀서는 못 받는다 -- 싸우면서 속도를 지켜야 받는다.  판 첫 스텝은 0.  텐서 연산만."""
import torch


def terms(ctx):
    v_kt = torch.sqrt((ctx.S[:, 0, 6:9] ** 2).sum(-1)) / 0.514444
    near = ctx.eng["r"][:, 0] <= 4000.0
    return torch.where(ctx.hp & near, ((v_kt - 450.0) / 200.0).clamp(-1.0, 1.0), ctx.zero)

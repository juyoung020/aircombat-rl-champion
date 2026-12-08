"""판 11 모델 (입력 122 = 관측 108 + 특권 14) -> 판 13 (입력 129 = 관측 108 + 출발 7 + 특권 14).  12-02 사용자.

    python tools_v11/to_v13.py <판 11 zip> <판 13 zip> [<판 11 zip> <판 13 zip> ...]

정책 클래스 · 행동 공간 · 머리 (분리 머리 · 격자 · 연속) 는 그대로 두고 입력만 넓힌다.  새 7 칸 자리의 첫 층 가중치는 0,
정규화 통계는 평균 0 · 분산 1 (shift 0 · scale 1), 정책망도 본다 (keep 1).  옵티마이저 (Adam) 모멘트도 같은 자리에 0 을 끼워
이어 간다.  그래서 변환 직후 행동 · 가치가 옛 모델과 같다 -- 끝에서 무작위 입력 4,096 줄로 잰다.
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

D11, X, P = 108, 7, 14
W11, W13 = D11 + P, D11 + X + P


def widen(k: str, v: torch.Tensor) -> torch.Tensor:
    """입력 폭 122 자리 텐서 -> 129 (108 뒤에 7 칸)."""
    if v.dim() == 1 and v.shape[0] == W11:
        if k.endswith("keep"):
            fill = torch.ones(X, dtype=v.dtype)
        elif k.endswith(("var", "scale")):
            fill = torch.ones(X, dtype=v.dtype)
        else:                               # mean · shift · (모멘트)
            fill = torch.zeros(X, dtype=v.dtype)
        return torch.cat((v[:D11], fill, v[D11:]))
    if v.dim() == 2 and v.shape[1] == W11:
        z = torch.zeros(v.shape[0], W13, dtype=v.dtype)
        z[:, :D11] = v[:, :D11]
        z[:, D11 + X:] = v[:, D11:]
        return z
    return v


def convert(src: str, dst: str) -> None:
    m = N.load(src, "cpu")
    if N.version_of(m) != 11:
        raise SystemExit(f"{src}: 관측 판 {N.version_of(m)} -- 판 11 전용")
    old = m.policy
    sd = {k: widen(k, v) if hasattr(v, "shape") else v for k, v in old.state_dict().items()}
    ost = old.optimizer.state_dict()
    for st in ost["state"].values():
        for kk, vv in list(st.items()):
            if torch.is_tensor(vv) and vv.dim() == 2 and vv.shape[1] == W11:
                st[kk] = widen("", vv)
    osp = m.observation_space
    space = spaces.Box(low=float(np.min(osp.low)), high=float(np.max(osp.high)), shape=(W13,), dtype=osp.dtype)
    new = N.V13Policy(space, m.action_space, m.lr_schedule, **m.policy_kwargs)
    new.load_state_dict(sd)
    new.optimizer.load_state_dict(ost)
    new.set_training_mode(False)
    m.policy = new
    m.policy_class = N.V13Policy
    m.observation_space = space
    m.obs_version = 13
    m.save(dst)

    # 같은가 -- 무작위 입력 (fp16 반올림), 새 7 칸은 아무 값
    g = torch.Generator().manual_seed(0)
    x11 = (torch.randn(4096, W11, generator=g) * 2).half().float()
    xn = torch.randint(0, 2, (4096, X), generator=g).float()
    x13 = torch.cat((x11[:, :D11], xn, x11[:, D11:]), 1)
    m2 = N.load(dst, "cpu")
    with torch.no_grad():
        d11, d13 = old.get_distribution(x11).distribution, m2.policy.get_distribution(x13).distribution
        if hasattr(d11, "logits"):
            a11, a13 = d11.logits, d13.logits
        else:
            a11, a13 = d11.mean, d13.mean
        v11, v13 = old.predict_values(x11), m2.policy.predict_values(x13)
    am = float((a11.argmax(-1) == a13.argmax(-1)).float().mean())
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)}: 판 {N.version_of(m2)} 폭 {m2.observation_space.shape} "
          f"{type(m2.policy).__name__}  출력 최대 차 {float((a11 - a13).abs().max()):.2e}  argmax 일치 {am:.4f}  "
          f"가치 최대 차 {float((v11 - v13).abs().max()):.2e}  옵티마이저 칸 {len(ost['state'])}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or len(a) % 2:
        raise SystemExit(__doc__)
    for i in range(0, len(a), 2):
        convert(a[i], a[i + 1])

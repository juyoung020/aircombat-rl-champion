"""판 9 모델 (입력 108 = 관측 94 + 특권 14) -> 판 11 (입력 122 = 관측 94 + 새 14 + 특권 14).  11-30 계획 T4-2 · T4-3 · T5-2.

    python tools_v11/to_v11.py <판 9 zip> <판 11 zip>

새 14 칸 자리의 첫 층 가중치는 0, 정규화 통계는 평균 0 · 분산 1 (shift 0 · scale 1), 정책망도 본다 (keep 1).
그래서 변환 직후 행동 · 가치가 옛 모델과 같다 -- 끝에서 무작위 입력 4,096 줄로 잰다 (logit · 가치 최대 차, argmax 일치).
"""
import io
import os
import sys
import zipfile

os.environ.setdefault("AIRCOMBAT_ACTION_GRID", "q27")
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "gpu"))
sys.path.insert(0, S)
import torch  # noqa: E402

import my_network as N  # noqa: E402
import train_gpu as TG  # noqa: E402

D9, X, P = 94, 14, 14
W9, W11 = D9 + P, D9 + X + P


def widen_1d(k: str, v: torch.Tensor) -> torch.Tensor:
    if k.endswith("keep"):
        fill = torch.ones(X, dtype=v.dtype)
    elif k.endswith(("var", "scale")):
        fill = torch.ones(X, dtype=v.dtype)
    else:                                   # mean · shift
        fill = torch.zeros(X, dtype=v.dtype)
    return torch.cat((v[:D9], fill, v[D9:]))


def main(src: str, dst: str) -> None:
    d = torch.load(io.BytesIO(zipfile.ZipFile(src).read("policy.pth")), map_location="cpu", weights_only=False)
    old = N.load(src, "cpu")
    if N.version_of(old) != 9:
        raise SystemExit(f"{src}: 관측 판 {N.version_of(old)} -- 판 9 전용")
    m = TG.build(W11, int(old.action_space.n), "cpu", 0, 65536, 10 ** 12, None, version=11)
    sd = m.policy.state_dict()
    for k, v in d.items():
        if not hasattr(v, "shape") or k not in sd:
            continue
        t = sd[k]
        if tuple(v.shape) == tuple(t.shape):
            sd[k] = v.clone()
        elif v.dim() == 1 and v.shape[0] == W9:
            sd[k] = widen_1d(k, v)
        elif v.dim() == 2 and v.shape[1] == W9:
            z = torch.zeros(v.shape[0], W11, dtype=v.dtype)
            z[:, :D9] = v[:, :D9]
            z[:, D9 + X:] = v[:, D9:]
            sd[k] = z
        else:
            raise SystemExit(f"모양 못 맞춤 {k} {tuple(v.shape)} -> {tuple(t.shape)}")
    miss = [k for k in sd if k not in d]
    print("옛 파일에 없는 키", miss)
    m.policy.load_state_dict(sd)
    m.ent_coef = float(old.ent_coef)
    m.obs_version = 11
    m.save(dst)
    g = torch.Generator().manual_seed(0)
    x9 = (torch.randn(4096, W9, generator=g) * 2).half().float()
    xn = (torch.randn(4096, X, generator=g) * 2).half().float()
    x11 = torch.cat((x9[:, :D9], xn, x9[:, D9:]), 1)
    m2 = N.load(dst, "cpu")
    with torch.no_grad():
        a9 = old.policy.get_distribution(x9).distribution.logits
        a11 = m2.policy.get_distribution(x11).distribution.logits
        v9 = old.policy.predict_values(x9)
        v11 = m2.policy.predict_values(x11)
    print("판", N.version_of(m2), "폭", m2.observation_space.shape, " logits 최대 차", float((a9 - a11).abs().max()),
          " argmax 일치", float((a9.argmax(-1) == a11.argmax(-1)).float().mean()), " 가치 최대 차", float((v9 - v11).abs().max()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

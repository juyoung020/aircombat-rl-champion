"""판 13 모델 (머리 하나) -> 출발별 머리 모델 (`my_network.RoutedLinear`, 갈래 4: 나란히 · 쫓음 · 쫓김 · 정면).  12-02 사용자 "B 번".

    python tools_v11/to_routed.py <판 13 zip> <출발별 zip>

몸통 · 정규화 통계는 그대로, 행동 머리 · 가치 머리를 갈래 수만큼 **똑같이 복사**해 시작한다 -- 바꾼 직후 행동 · 가치가 옛
모델과 같다 (출발 칸 7 개는 정책 몸통 입력에서 가린다: 판 13 변환 (`to_v13.py`) 직후라면 그 열의 첫 층 가중치가 0 이라 같다).
옵티마이저 (Adam) 는 새로 시작한다.  끝에 무작위 입력 4,096 줄로 옛 모델과 logits · 가치를 잰다.
판 11 모델이면 먼저 `tools_v11/to_v13.py` 로 판 13 을 만든다.
"""
import os
import sys

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "gpu"))
sys.path.insert(0, S)
import torch  # noqa: E402

import my_network as N  # noqa: E402


def convert(src: str, dst: str) -> None:
    m = N.load(src, "cpu")
    old = m.policy
    if int(N.version_of(m)) != 13:
        raise SystemExit(f"{src}: 판 {N.version_of(m)} -- 판 13 만 (판 11 이면 to_v13.py 먼저)")
    if getattr(old, "_route", 0):
        raise SystemExit(f"{src}: 이미 출발별 머리")
    if getattr(old, "_fact", None):
        raise SystemExit(f"{src}: 분리 머리 (기수 · 속도) 는 아직 안 된다")
    kw = dict(m.policy_kwargs)
    kw["route_heads"] = N.ROUTE_K
    new = type(old)(m.observation_space, m.action_space, m.lr_schedule, **kw)
    sd = old.state_dict()
    nsd = new.state_dict()
    for k, v in sd.items():
        if k in ("action_net.weight", "action_net.bias", "value_net.weight", "value_net.bias"):
            continue
        if k in nsd and nsd[k].shape == v.shape:
            nsd[k] = v
    K = N.ROUTE_K
    nsd["action_net.weight"] = sd["action_net.weight"].repeat(K, 1)
    nsd["action_net.bias"] = sd["action_net.bias"].repeat(K)
    nsd["value_net.weight"] = sd["value_net.weight"].repeat(K, 1)
    nsd["value_net.bias"] = sd["value_net.bias"].repeat(K)
    new.load_state_dict(nsd)
    with torch.no_grad():
        new.pi_features_extractor.keep[list(N.ROUTE_COLS)] = False      # 옛 keep 을 실었으니 다시 가린다
    new.set_training_mode(False)
    m.policy = new
    m.policy_kwargs = kw
    m.save(dst)
    # 재기 -- 저장한 것을 다시 읽어 옛 모델과
    m2 = N.load(dst, "cpu")
    torch.manual_seed(0)
    x = torch.randn(4096, int(m.observation_space.shape[0]))
    x[:, 108:115] = 0.0
    cls = torch.randint(0, 6, (4096,))
    x[torch.arange(4096), 108 + cls] = 1.0
    with torch.no_grad():
        lo = old.get_distribution(x).distribution.logits
        ln = m2.policy.get_distribution(x).distribution.logits
        vo, vn = old.predict_values(x), m2.policy.predict_values(x)
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)}: 머리 {tuple(m2.policy.action_net.weight.shape)} 가치 "
          f"{tuple(m2.policy.value_net.weight.shape)} | logits 최대 차 {float((lo - ln).abs().max()):.2e} argmax 일치 "
          f"{float((lo.argmax(-1) == ln.argmax(-1)).float().mean()):.4f} | 가치 최대 차 {float((vo - vn).abs().max()):.2e}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 2:
        raise SystemExit(__doc__)
    convert(a[0], a[1])

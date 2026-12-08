"""새 몸통 폭으로 **처음부터** 시작하는 출발별 머리 모델 (판 13, `my_network.RoutedLinear` 갈래 4).  12-02 사용자 "한 겹 2048 로 밀고 다시".

    python tools_v11/fresh_routed.py <판 13 zip (출발별 머리든 아니든)> <새 zip> <몸통 폭, 예: 2048 또는 1024,1024>

가중치는 전부 새로 (SB3 기본 직교 초기화, 머리는 `RoutedLinear` 초기화).  **정규화 통계 (mean · var · count · shift · scale)
만** 원본에서 옮긴다 -- 학습이 `AIRCOMBAT_NORM_FREEZE=1` 이라 통계를 안 쌓으므로, 비워 두면 입력 눈금이 0 / 1 로 굳는다.
출발 칸 7 개는 정책 몸통 입력에서 가린다 (`V2Policy`).  끝에 저장한 파일을 다시 읽어 리그 상대 묶음 (`league.StackedActor`)
으로 같은 logits 가 나오는지 잰다 (제출 · 검증 · 리그가 모두 이 묶음을 탄다).
"""
import os
import sys

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "gpu"))
sys.path.insert(0, S)
import torch  # noqa: E402

import my_network as N  # noqa: E402

NORM = ("mean", "var", "count", "shift", "scale")


def make(src: str, dst: str, arch: list[int]) -> None:
    m = N.load(src, "cpu")
    old = m.policy
    if int(N.version_of(m)) != 13:
        raise SystemExit(f"{src}: 판 {N.version_of(m)} -- 판 13 만 (판 11 이면 to_v13.py 먼저)")
    if getattr(old, "_fact", None):
        raise SystemExit(f"{src}: 분리 머리 (기수 · 속도) 는 아직 안 된다")
    kw = dict(m.policy_kwargs)
    kw["net_arch"] = list(arch)
    kw["route_heads"] = N.ROUTE_K
    torch.manual_seed(0)
    new = type(old)(m.observation_space, m.action_space, m.lr_schedule, **kw)
    osd, nsd = old.state_dict(), new.state_dict()
    moved = 0
    for fe in ("pi_features_extractor", "vf_features_extractor"):
        for k in NORM:
            key = f"{fe}.{k}"
            if key in osd and key in nsd:
                nsd[key] = osd[key].clone()
                moved += 1
    new.load_state_dict(nsd)
    new.set_training_mode(False)
    m.policy = new
    m.policy_kwargs = kw
    m.save(dst)
    # 재기 -- 다시 읽어 정책 logits 와 리그 묶음 logits
    import league as LG
    m2 = N.load(dst, "cpu")
    p = m2.policy
    torch.manual_seed(1)
    n = 4096
    x = torch.randn(n, int(m.observation_space.shape[0]))
    x[:, 108:115] = 0.0
    cls = torch.randint(0, 6, (n,))
    x[torch.arange(n), 108 + cls] = 1.0
    sa = LG.StackedActor("cpu")
    sa.load([LG.StackedActor.actor_sd(p)])
    with torch.no_grad():
        lp = p.get_distribution(x).distribution.logits
        ls = sa.logits(x[:, sa.cols].unsqueeze(0)).reshape(n, -1)     # 리그 묶음 입력 = 특권 칸을 뗀 열
        ls = torch.log_softmax(ls, -1)                                  # 분포 logits (Categorical) 는 정규화된 값
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)}: 몸통 {arch} 머리 {tuple(p.action_net.weight.shape)} 가치 "
          f"{tuple(p.value_net.weight.shape)} | 정규화 버퍼 {moved} 개 옮김 | 리그 묶음 층 {len(sa.W) - 1} logits 최대 차 "
          f"{float((lp - ls).abs().max()):.2e} argmax 일치 {float((lp.argmax(-1) == ls.argmax(-1)).float().mean()):.4f} | "
          f"파라미터 {N.n_params(m2):,}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 3:
        raise SystemExit(__doc__)
    make(a[0], a[1], [int(v) for v in a[2].split(",")])

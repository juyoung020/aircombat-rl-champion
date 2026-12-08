"""출력층 (행동 머리) 만 바꾼 모델 -- 11-30 착취자 출력층 실험.

    AIRCOMBAT_ACTION_GRID=<격자> [AIRCOMBAT_CONTINUOUS=1] python tools_v11/head_variant.py <판 11 q27 zip> <출력 zip>

몸통 · 가치망 · 정규화 버퍼는 그대로 옮기고, 행동 머리만 이 프로세스의 격자 (`my_actions`) 또는 연속 2 칸으로 새로 만든다.
- 이산: 새 칸마다 옛 27 칸 중 **값이 같은 칸**의 행을 그대로 (분포가 같은 칸끼리 그대로), 같은 값이 없으면 가장 가까운
  칸의 행을 쓰고 bias 를 -3 (새 칸은 처음엔 드물게 -- `my_to_quant` 와 같은 규칙).
- 연속: 평균 머리 0 (곧게 · 속도 유지에서 출발), log_std 는 연속 기본값 -0.5.
끝에서 무작위 정규화 관측 4,096 줄로 옛 머리와 새 머리가 같은 값 칸에 주는 확률을 잰다.
"""
import io
import os
import sys
import zipfile

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "gpu"))
sys.path.insert(0, S)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import my_actions as ACT  # noqa: E402
import my_network as N  # noqa: E402
import train_gpu as TG  # noqa: E402


def main(src: str, dst: str) -> None:
    d = torch.load(io.BytesIO(zipfile.ZipFile(src).read("policy.pth")), map_location="cpu", weights_only=False)
    old = N.load(src, "cpu")
    v = N.version_of(old)
    W = int(old.observation_space.shape[0])
    old_u = d["act_table"].double().numpy()                       # (27, 2) [-1, 1] 단위
    n_new = 2 if N.CONTINUOUS else ACT.N
    m = TG.build(W, n_new, "cpu", 0, 65536, 10 ** 12, None, version=v)
    sd = m.policy.state_dict()
    for k, t in d.items():
        if k.startswith("action_net.") or k == "act_table" or k not in sd or not hasattr(t, "shape"):
            continue
        if tuple(t.shape) != tuple(sd[k].shape):
            raise SystemExit(f"모양 다름 {k} {tuple(t.shape)} -> {tuple(sd[k].shape)}")
        sd[k] = t.clone()
    w0, b0 = d["action_net.weight"], d["action_net.bias"]
    if N.CONTINUOUS:
        sd["action_net.weight"] = torch.zeros_like(sd["action_net.weight"])
        sd["action_net.bias"] = torch.zeros_like(sd["action_net.bias"])
        how = "연속 2 칸 (평균 0, log_std 기본)"
    else:
        new_u = np.asarray(ACT.unit_table(), dtype=np.float64)    # (N, 2)
        Wn, Bn = torch.empty(ACT.N, w0.shape[1]), torch.empty(ACT.N)
        same = 0
        interp = os.environ.get("HEAD_INIT", "") == "interp"
        if interp:
            # 11-30 사용자 "골고루 = 각도 일정하게": 옛 칸을 특별 대우하지 않는다 -- 새 칸의 logit 을 옛 27 칸 (기수 9 x 속도 3)
            # 사이에서 (기수, 속도) 쌍선형 보간 (가중치 행이 선형이라 logit 도 그대로 보간된다).  -3 깎기 없음
            hs = sorted(set(np.round(old_u[:, 0], 9)))
            vs = sorted(set(np.round(old_u[:, 1], 9)))
            idx = {(round(a, 9), round(b, 9)): i for i, (a, b) in enumerate(old_u)}

            def br(g, x):
                k = int(np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2))
                t = (x - g[k]) / (g[k + 1] - g[k])
                return k, float(np.clip(t, 0.0, 1.0))
        for j, u in enumerate(new_u):
            dist = np.abs(old_u - u).sum(1)
            i = int(dist.argmin())
            same += int(dist[i] < 1e-6)
            if interp:
                kh, th = br(hs, u[0])
                kv, tv = br(vs, u[1])
                acc_w, acc_b = 0.0, 0.0
                for a, wa in ((hs[kh], 1 - th), (hs[kh + 1], th)):
                    for b, wb in ((vs[kv], 1 - tv), (vs[kv + 1], tv)):
                        c = wa * wb
                        if c:
                            r = idx[(round(a, 9), round(b, 9))]
                            acc_w = acc_w + c * w0[r]
                            acc_b = acc_b + c * b0[r]
                Wn[j], Bn[j] = acc_w, acc_b
            else:
                Wn[j], Bn[j] = w0[i], b0[i] - (0.0 if dist[i] < 1e-6 else 3.0)
        sd["action_net.weight"], sd["action_net.bias"] = Wn, Bn
        how = f"{ACT.NH} x {ACT.NV} = {ACT.N} 칸 ({'보간 출발' if interp else '-3 출발'}) -- 옛 칸과 값이 같은 칸 {same} / {ACT.N}"
    m.policy.load_state_dict(sd)
    m.ent_coef = float(old.ent_coef)
    m.obs_version = v
    m.save(dst)
    m2 = N.load(dst, "cpu")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4096, W, generator=g) * 1.5
    with torch.no_grad():
        p_old = old.policy.get_distribution(x).distribution.probs
        if N.CONTINUOUS:
            mu = m2.policy.get_distribution(x).distribution.mean
            print(f"판 {v} -> {how}  평균 행동 최대 |{float(mu.abs().max()):.3g}|  가치 최대 차 "
                  f"{float((old.policy.predict_values(x) - m2.policy.predict_values(x)).abs().max()):.2e}")
            return
        p_new = m2.policy.get_distribution(x).distribution.probs
    new_u = np.asarray(ACT.unit_table(), dtype=np.float64)
    shared = [(i, j) for j, u in enumerate(new_u) for i in range(len(old_u)) if np.abs(old_u[i] - u).sum() < 1e-6]
    if shared:
        io_, jo = zip(*shared)
        po, pn = p_old[:, list(io_)], p_new[:, list(jo)]
        # 같은 값 칸끼리의 확률 비율이 그대로인가 (공통 칸 안에서 다시 정규화해 비교)
        po, pn = po / po.sum(1, keepdim=True), pn / pn.sum(1, keepdim=True)
        print(f"판 {v} -> {how}  공통 칸 안 분포 최대 차 {float((po - pn).abs().max()):.2e}  "
              f"새 머리 argmax 가 옛 argmax 와 같은 값 {float((new_u[p_new.argmax(1)] == old_u[p_old.argmax(1)]).all(1).mean()):.3f}")
    else:
        print(f"판 {v} -> {how}  (공통 칸 없음)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

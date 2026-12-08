"""v2 실행 폴더를 관측 판 4 · 5 · 6 으로 바꾼다 (제자리).  바꾼 직후 행동은 v2 와 같다.

    python my_to_v4.py <실행 폴더> [--to 4|5|6]        예: C:/aircombat-ab/v6/v2obs --to 6

새 입력 칸 구성은 `layout(TO)` -- 판 6 은 v2 343 뒤에 관측 v3 추가 46 칸이 끼고, 그다음 특권 18, 그다음 가공 31.

판 5 = v2 343 + 특권 18 (가치망만) + 39 채널 가공 25 (정책망도) -- 아래 판 4 설명에서 "원시 22" 를 "가공 25" 로,
정책 쪽 특권 열은 계속 가린다 (keep False).

판 4 = v2 관측 343 + 뒤 40 칸 (특권 18 + 원시 22, `my_network` 의 v4 머리말).  정책망도 뒤 칸을
본다.  v2 체크포인트의 입력은 361 (343 + 특권 18, 정책망은 특권을 0 으로 가림) 이다.

    정책 첫 층   [343, 361) 특권 열 -> 0 (가려져 있어 한 번도 배우지 않은 무작위 값이다),
                 [361, 383) 원시 열 -> 0
    가치 첫 층   특권 열은 그대로 (가치망은 늘 봤다), 원시 열 -> 0
    Adam 상태    같은 자리를 0
    정규화       원시 열의 mean / var 는 물리 범위로 잡은 초기값 (`RAW_PRIOR`).  누적 count 는 그대로라
                 이후 갱신으로는 거의 안 움직인다 -- 첫 층 가중치가 0 에서 출발하므로 눈금만 맞으면 된다.
    keep         정책 쪽도 전부 True

모델 zip (`last.zip`, `exp_*.zip`) 과 리그 스냅샷 (`league/*.pt`), `run.json` 을 바꾼다.  파일은 **새로 써서
바꿔치기**한다 -- 스크래치 사본의 리그 스냅샷이 원본 실행과 하드링크로 묶여 있어도 원본은 그대로다.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gpu"))

import my_network as N  # noqa: E402

OLD = N.policy_width(2)              # 361
TO = 4
NEW = N.policy_width(4)              # 383 (판 5 면 386 -- `main` 이 바꾼다)
BASE = N.obs_dim(2)                  # 343
PRIV = N.PRIV_DIM                    # 18

#: 원시 22 칸의 (평균, 표준편차) -- `gpu/vec.GpuVec._priv_fill` 의 눈금 그대로.
#: [나 | 상대] x (x, y, h [km], phi, theta, psi [rad], vx, vy, vz [100 m/s]) + 연료 x 2 [1,000 lb]
#: + 무게 x 2 [10,000 lb]
_ONE = [(0.0, 3.0), (0.0, 3.0), (6.1, 0.3), (0.0, 0.8), (0.0, 0.15), (0.0, 1.8),
        (0.0, 1.7), (0.0, 1.7), (0.0, 0.3)]
RAW_PRIOR = _ONE + _ONE + [(3.0, 0.5)] * 2 + [(2.06, 0.05)] * 2
assert len(RAW_PRIOR) == N.RAW_DIM
#: 판 5 가공 25 칸의 (평균, 표준편차) -- `gpu/vec.GpuVec._fill_v5` 의 눈금
_AC = [(0.0, 0.3)] * 3 + [(0.2, 0.15), (0.0, 0.1), (0.6, 0.3)]
CH39_PRIOR = (_AC + _AC + [(0.9, 0.2), (0.9, 0.2), (0.0, 0.3)] + [(0.1, 0.3)] * 2 + [(0.05, 0.2)] * 2
              + [(0.85, 0.1)] * 2 + [(0.0, 0.7)] * 2 + [(0.5, 0.3), (0.85, 0.1)])
assert len(CH39_PRIOR) == N.CH39_DIM


#: 판 6 의 관측 v3 추가 46 칸 (결판 · 고도 · 상대 행동 추정 · 판 시작) 과 양력 예산 6 칸
V3_PRIOR = [(0.0, 0.5)] * (N.obs_dim(3) - BASE)
ENV_PRIOR = [(0.6, 0.15)] * 2 + [(0.5, 0.4)] * 2 + [(0.6, 0.3)] * 2
assert len(ENV_PRIOR) == N.ENV_DIM
#: 판 7 참값 가공 8 칸 (선회율 x5, Ps tanh, 가속도 tanh, 곡률 tanh -- 나 · 상대)
DYN_PRIOR = [(0.0, 0.3)] * 2 + [(0.0, 0.4)] * 2 + [(0.0, 0.3)] * 2 + [(0.0, 0.5)] * 2
assert len(DYN_PRIOR) == N.DYN_DIM


def layout(to: int) -> list:
    """새 입력 칸의 구성 -- ("copy", 옛 a, 옛 b) 또는 ("new", 사전값 목록).  v2 옛 입력 = [관측 343 | 특권 18]."""
    if to == 4:
        return [("copy", 0, OLD), ("new", RAW_PRIOR)]
    if to == 5:
        return [("copy", 0, OLD), ("new", CH39_PRIOR)]
    if to == 6:
        return [("copy", 0, BASE), ("new", V3_PRIOR), ("copy", BASE, OLD), ("new", CH39_PRIOR + ENV_PRIOR)]
    if to == 7:
        return [("copy", 0, BASE), ("new", V3_PRIOR), ("copy", BASE, OLD),
                ("new", CH39_PRIOR + ENV_PRIOR + DYN_PRIOR)]
    raise ValueError(to)


def priv_cols(to: int) -> slice:
    """새 입력에서 옛 특권 18 칸이 앉는 자리."""
    b = N.obs_dim(to) if to in (6, 7) else BASE
    return slice(b, b + PRIV)


def _remap(t: torch.Tensor, fill: float = 0.0, prior=None) -> torch.Tensor:
    """마지막 축을 `layout(TO)` 대로 OLD -> NEW.  새 칸은 `prior(목록)` 가 주면 그 값, 아니면 `fill`."""
    parts = []
    for seg in layout(TO):
        if seg[0] == "copy":
            parts.append(t[..., seg[1]:seg[2]])
        else:
            n = len(seg[1])
            if prior is not None:
                v = torch.tensor(prior(seg[1]), dtype=t.dtype).expand(*t.shape[:-1], n)
            else:
                v = torch.full((*t.shape[:-1], n), fill, dtype=t.dtype)
            parts.append(v)
    out = torch.cat(parts, -1)
    assert out.shape[-1] == NEW, (out.shape, NEW)
    return out


def _norm(sd: dict, pre: str, pi_side: bool) -> None:
    """정규화 버퍼 (mean, var, shift, scale, keep) 를 넓힌다 -- 있는 것만.  새 칸은 물리 범위 사전값."""
    eps = N.NORM_EPS
    if pre + "mean" in sd:
        sd[pre + "mean"] = _remap(sd[pre + "mean"], prior=lambda pr: [m for m, _ in pr])
    if pre + "var" in sd:
        sd[pre + "var"] = _remap(sd[pre + "var"], prior=lambda pr: [s_ * s_ for _, s_ in pr])
    if pre + "shift" in sd:
        sd[pre + "shift"] = _remap(sd[pre + "shift"], prior=lambda pr: [m for m, _ in pr])
    if pre + "scale" in sd:
        sd[pre + "scale"] = _remap(sd[pre + "scale"],
                                   prior=lambda pr: [1.0 / (s_ * s_ + eps) ** 0.5 for _, s_ in pr])
    if pre + "keep" in sd:
        k = torch.ones(NEW, dtype=torch.bool)
        if TO in (5, 6, 7) and pi_side:
            k[priv_cols(TO)] = False         # 판 5 · 6 · 7 정책망은 특권 18 을 계속 가린다
        if TO == 7:
            k[list(N.MASK7)] = False         # 판 7 은 근사 재구성 칸을 정책 · 가치망 둘 다 가린다
        sd[pre + "keep"] = k


def _first_layer(w: torch.Tensor, pi_side: bool) -> torch.Tensor:
    """첫 층 가중치 (1024, OLD) -> (1024, NEW).  새 칸 0, 정책 쪽 옛 특권 열 0 (가려져 배운 적 없는 무작위)."""
    out = _remap(w)
    if pi_side:
        out[:, priv_cols(TO)] = 0.0
    return out


def convert_sd(sd: dict) -> dict:
    """정책 state_dict (또는 리그 actor sd) 를 판 TO 로."""
    sd = dict(sd)
    for pre, pi in (("features_extractor.", True), ("pi_features_extractor.", True),
                    ("vf_features_extractor.", False)):
        _norm(sd, pre, pi)
    k = "mlp_extractor.policy_net.0.weight"
    if k in sd:
        sd[k] = _first_layer(sd[k], True)
    k = "mlp_extractor.value_net.0.weight"
    if k in sd:
        sd[k] = _first_layer(sd[k], False)
    return sd


def _save_replace(obj_save, path: Path) -> None:
    tmp = path.with_name(path.name + ".v4tmp")
    obj_save(tmp)
    os.replace(tmp, path)                     # 새 inode -- 하드링크 원본은 그대로


def convert_zip(path: Path) -> None:
    from stable_baselines3.common.save_util import load_from_zip_file
    import train_gpu as T

    data, params, _ = load_from_zip_file(str(path), device="cpu")
    if int(data.get("obs_version") or 0) == TO:
        print(f"  {path.name}: 이미 v{TO}")
        return
    old_sd = params["policy"]
    if tuple(old_sd["mlp_extractor.policy_net.0.weight"].shape) != (1024, OLD):
        raise SystemExit(f"{path}: v2 (입력 {OLD}) 체크포인트가 아니다")
    model = T.build(NEW, 9, "cpu", 0, int(data.get("batch_size") or 65536),
                    10 ** 9, None, version=TO)
    new_sd = convert_sd(old_sd)
    names = [n for n, _ in model.policy.named_parameters()]
    opt = params["policy.optimizer"]
    st = {}
    for i, s in opt["state"].items():
        nm = names[int(i)]
        s = dict(s)
        if nm in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            for key in ("exp_avg", "exp_avg_sq"):
                if key in s:
                    s[key] = _first_layer(s[key], nm.startswith("mlp_extractor.policy_net"))
        st[i] = s
    opt = dict(opt, state=st)
    model.set_parameters({"policy": new_sd, "policy.optimizer": opt}, exact_match=True,
                         device="cpu")
    for key in ("num_timesteps", "_n_updates", "ent_coef"):
        if key in data:
            setattr(model, key, data[key])
    _save_replace(lambda p: model.save(str(p) + ".zip") or os.replace(str(p) + ".zip", p), path)
    print(f"  {path.name}: v2 -> v{TO}")


def convert_pt(path: Path) -> bool:
    sd = torch.load(str(path), map_location="cpu")
    w = sd.get("mlp_extractor.policy_net.0.weight")
    if w is None or w.shape[1] != OLD:
        return False
    _save_replace(lambda p: torch.save(convert_sd(sd), str(p)), path)
    return True


def main(argv=None) -> int:
    global TO, NEW
    args = list(argv if argv is not None else sys.argv[1:])
    if "--to" in args:
        i = args.index("--to")
        TO = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 1 or TO not in (4, 5, 6, 7):
        print(__doc__)
        return 2
    NEW = N.policy_width(TO)
    run = Path(args[0]).resolve()
    if (HERE / "runs").resolve() in run.parents:
        raise SystemExit("본학습 폴더(student/runs) 는 바꾸지 않는다 -- 스크래치 사본에 써라")
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if int(meta.get("obs_version") or 1) not in (2, TO):
        raise SystemExit(f"v2 실행이 아니다 (obs_version {meta.get('obs_version')})")
    for z in [run / "last.zip", *sorted(run.glob("exp_*.zip"))]:
        convert_zip(z)
    n = sum(convert_pt(p) for p in sorted((run / "league").glob("*.pt")))
    print(f"  리그 스냅샷 {n} 개 v2 -> v{TO}")
    meta.update(obs_version=TO, priv_dim=N.priv_dim(TO), policy_obs_dim=NEW)
    (run / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  run.json obs_version {TO}, 정책 입력 {NEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

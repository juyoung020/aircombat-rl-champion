"""9 칸 실행 폴더 (또는 체크포인트 하나) 를 잘게 자른 행동 격자로 바꾼다.  바꾼 직후 결정론 행동은 9 칸 때와 같다.

    set AIRCOMBAT_ACTION_GRID=q27
    python my_to_quant.py <실행 폴더>                 제자리 (last.zip · exp_*.zip · run.json) -- 스크래치 사본에만
    python my_to_quant.py <9 칸.zip> --out <새.zip>   체크포인트 하나

격자는 이 프로세스의 것 (`my_actions`, `AIRCOMBAT_ACTION_GRID`) 이다.  몸통 · 정규화 · 가치망은 그대로 두고 행동
머리만 넓힌다:

    9 칸과 값이 같은 칸      옛 머리의 행 그대로 (가중치 · bias · Adam 상태)
    새 칸                   **부모 칸**의 행을 베끼고 bias 에 `--offset` (기본 -3.0) 을 더한다.  부모 = 속도는 같고
                            기수는 |값| >= 2 도면 같은 쪽 +-30, 아니면 0 (뱅크 40 도 넘게 꺾는 칸은 최대 선회에서,
                            살짝 기우는 칸은 유지에서 갈라져 나온다).  새 칸의 logit 은 늘 부모보다 3 낮아 argmax 는
                            안 바뀌고, 부모를 고르던 상태에서만 부모 확률의 5 % 쯤으로 새 칸을 시도한다.

리그 스냅샷 (`league/*.pt`) 은 9 칸 그대로 둔다 -- 리그가 실을 때 머리를 이 격자로 옮겨 앉힌다
(`gpu/league.StackedActor.to_run_grid`, 행동 분포는 그대로).  이어받을 때도 `AIRCOMBAT_ACTION_GRID` 를 같게 둔다.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gpu"))

import my_actions as ACT  # noqa: E402
import my_network as N  # noqa: E402

#: 새 칸이 어느 9 칸에서 갈라져 나오는가의 기수 경계 [deg] -- 2 도 = 뱅크 목표 40 도
PARENT_SPLIT_DEG = 2.0


def parents() -> list:
    """새 격자의 칸마다 부모 9 칸 번호 (값이 같은 칸은 자기 자신)."""
    out = []
    for h in ACT.NOMINAL_H:
        ph = 0.0 if abs(h) < PARENT_SPLIT_DEG else (30.0 if h > 0 else -30.0)
        for v in ACT.NOMINAL_V:
            out.append(ACT.LEGACY_H.index(ph) * len(ACT.LEGACY_V) + ACT.LEGACY_V.index(v))
    return out


def widen(t: torch.Tensor, offset: float | None) -> torch.Tensor:
    """머리의 첫 축 9 -> 칸 수.  `offset` 이 None 이면 새 칸은 0 (Adam 상태), 숫자면 부모 행 (+ bias 면 offset)."""
    par = torch.as_tensor(parents(), dtype=torch.long)
    own = torch.zeros(ACT.N, dtype=torch.bool)
    own[torch.as_tensor(ACT.embed(ACT.LEGACY_TABLE), dtype=torch.long)] = True
    out = t[par].clone()
    if offset is None:
        out[~own] = 0.0
    elif t.dim() == 1:
        out[~own] += float(offset)
    return out


def convert_zip(src: Path, dst: Path, offset: float) -> None:
    from stable_baselines3.common.save_util import load_from_zip_file
    import train_gpu as T

    data, params, _ = load_from_zip_file(str(src), device="cpu")
    sd = dict(params["policy"])
    if "act_table" in sd or int(sd["action_net.weight"].shape[0]) != 9 or "log_std" in sd:
        raise SystemExit(f"{src}: 9 칸 이산 체크포인트가 아니다 (머리 {tuple(sd['action_net.weight'].shape)})")
    v = int(data.get("obs_version") or 0)
    if not N.normed(v):
        raise SystemExit(f"{src}: 관측 판 {v} -- 판 2 이상만 바꾼다")
    arch = (data.get("policy_kwargs") or {}).get("net_arch")
    if arch:
        N.NET_ARCHS[v] = [int(x) for x in arch]            # `--v2-net-arch` 로 세운 실행의 몸통 폭
    width = int(sd["mlp_extractor.policy_net.0.weight"].shape[1])
    model = T.build(width, ACT.N, "cpu", 0, int(data.get("batch_size") or 65536), 10 ** 9, None, version=v)
    names = [n for n, _ in model.policy.named_parameters()]
    for k in ("action_net.weight", "action_net.bias"):
        sd[k] = widen(sd[k], offset)
    sd["act_table"] = model.policy.state_dict()["act_table"]
    opt = params["policy.optimizer"]
    st = {}
    for i, s in opt["state"].items():
        s = dict(s)
        if names[int(i)] in ("action_net.weight", "action_net.bias"):
            for key in ("exp_avg", "exp_avg_sq"):
                if key in s:
                    s[key] = widen(s[key], None)
        st[i] = s
    model.set_parameters({"policy": sd, "policy.optimizer": dict(opt, state=st)}, exact_match=True, device="cpu")
    for key in ("num_timesteps", "_n_updates", "ent_coef"):
        if key in data:
            setattr(model, key, data[key])
    tmp = dst.with_name(dst.name + ".qtmp")
    model.save(str(tmp) + ".zip")
    os.replace(str(tmp) + ".zip", dst)                     # 새 inode -- 하드링크로 묶인 원본은 그대로
    print(f"  {src.name} -> {dst.name}: 9 칸 -> {ACT.N} 칸 (새 칸 bias {offset:+g})")


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    out, offset = None, -3.0
    for flag in ("--out", "--offset"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1]
            del args[i:i + 2]
            if flag == "--out":
                out = Path(val)
            else:
                offset = float(val)
    if len(args) != 1 or not ACT.QUANT:
        print(__doc__)
        if not ACT.QUANT:
            print("AIRCOMBAT_ACTION_GRID 가 없다 -- 바꿀 격자를 환경 변수로 줘라 (예: q27)")
        return 2
    print(f"행동 격자 {ACT.SPEC}: {ACT.name()}")
    src = Path(args[0]).resolve()
    if src.is_file():
        convert_zip(src, (out or src.with_name(src.stem + f"_{ACT.SPEC}.zip")).resolve(), offset)
        return 0
    if (HERE / "runs").resolve() in [src, *src.parents]:
        raise SystemExit("본학습 폴더(student/runs) 는 바꾸지 않는다 -- 스크래치 사본에 써라")
    meta = json.loads((src / "run.json").read_text(encoding="utf-8"))
    if meta.get("action_grid") not in (None, [list(ACT.LEGACY_H), list(ACT.LEGACY_V)]):
        raise SystemExit(f"{src.name} 은 이미 9 칸 실행이 아니다 (action_grid {meta.get('action_grid')})")
    for z in [src / "last.zip", *sorted(src.glob("exp_*.zip"))]:
        convert_zip(z, z, offset)
    meta.update(action_n=ACT.N, action_grid=[list(ACT.NOMINAL_H), list(ACT.NOMINAL_V)])
    (src / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  run.json action_grid {ACT.SPEC} ({ACT.N} 칸).  리그 스냅샷은 9 칸 그대로 -- 실을 때 옮겨 앉는다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

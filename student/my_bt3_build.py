"""룰베이스 BT v3 (`my_bt3.py`) 의 상대 지문 표를 만든다 -- `my_bt3_table.npz`.

    python my_bt3_build.py [--procs 20] [--out my_bt3_table.npz] [--check]

상대 (아래 `opponents()`) 하나하나와 봇을 짧게 붙여, **봇이 판 안에서 적는 것과 같은 값** (`my_bt3.Opening`) 을 모은다.

    1 단계 표   전술을 "dive" 로 박고 8 초까지.  상대 전부.  부류 (`my_bt3.PROFILES` 의 번호):
                0 강하 접근 · 1 x512 계열 꼴 (`FAMILY`) · 2 h1_2147 꼴 (`H_LIKE`) · 3 압박돌격 꼴 (`P_LIKE`) ·
                4 energy 꼴 (`E_LIKE`) · 5 h1_final / 첫교차회피 꼴 (`B_LIKE`)
                거리는 희게 한 뒤 잰다 (`W1`: 같은 상대 안에서 흩어지는 방향을 줄인다)
    2 단계 표   전술을 "level" 로 박고 20 초까지.  `FAMILY` 와 `P_LIKE`.  부류: 1 수평 접근으로 이길 수 있는 쪽 (`WINNABLE`) · 0 피할 쪽

서두 8 초는 어느 전술이든 같고, 8 ~ 20 초의 수평 접근 길은 "level" 과 같다 -- 그래서 표의 값은
"auto" 로 날 때 봇이 보는 값과 같다.  배치 · 좌석은 `my_h2h` (모델은 빨강, 봇은 파랑) · 교수님 `match.py` (봇 · 팀 상대면
봇이 빨강) 와 같다.  `--check` 는 표를 다시 만들어 지금 파일과 견준다 (같은 시드라 같아야 한다).

상대나 봇의 서두 (`my_bt3.OPEN_*`, 수평 접근 값) 를 바꿨으면 표를 다시 만든다.
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

TEAMS = "C:/aircombat-rl-private/templates/project_wvr/players"
#: 1 단계에서 "x512 계열 꼴" 로 적는 상대 -- 수평 접근으로 가서 20 초에 한 번 더 가른다
FAMILY = {"past_x512_it66010", "past_x512_it50100", "exp_늦게덤빔_it71700", "exp_선회전_it71700", "exp_정면저격_it71700",
          "exp_반격거북이_it38409"}
#: 1 단계에서 "h1_2147 꼴" 로 적는 상대
H_LIKE = {"past_h1_2147"}
#: 1 단계에서 "압박돌격 꼴" 로 적는 상대 (전용 강하 접근이 통한다).  잘못 알아봐 수평 접근으로 갔을 때를 위해 2 단계 표에도 넣는다
P_LIKE = {"exp_압박돌격_it71700"}
#: 1 단계에서 "energy 꼴" 로 적는 상대
E_LIKE = {"teamC_energy"}
B_LIKE = {"exp_첫교차회피_it35977"}
F_LIKE = {"past_h1_final"}
#: 1 단계에서 바로 "수평 접근으로 이긴다" 고 적는 상대 (20 초에 다시 견주지 않는다)
SURE = {"past_x512_it50100", "exp_반격거북이_it38409"}
#: 2 단계에서 "수평 접근으로 이길 수 있는 쪽" 으로 적는 상대 (나머지는 피한다)
WINNABLE = {"past_x512_it66010", "past_x512_it50100", "exp_반격거북이_it38409"}
#: 희게 할 때 공분산의 대각 쪽으로 줄이는 비율
SHRINK = 0.05
#: 시드 (판은 시드마다 출발을 맞바꿔 두 번).  두 번에 나눠 모은 자리 그대로다
SEEDS_FIRST = list(range(64000, 64030)) + list(range(64100, 64190))
SEEDS_SECOND = list(range(64000, 64030)) + list(range(64100, 64210))

_LOADED: dict = {}


def opponents() -> dict[str, str]:
    """이름 -> 스펙 (스크립트 봇 이름 · `team:<폴더>` · 가중치 zip)."""
    opp = {"ace": "ace", "연습1": f"team:{TEAMS}/policy_01_share", "연습2": f"team:{TEAMS}/policy_02_share"}
    for z in sorted(glob.glob("C:/aircombat-ab/comp/results/round3.zips/*.zip")) + sorted(glob.glob("C:/aircombat-ab/hunt/val_past/*.zip")):
        opp[Path(z).stem] = z.replace("\\", "/")
    return opp


def _opponent(spec: str):
    if spec not in _LOADED:
        _LOADED.clear()                                        # 작업 프로세스마다 상대 하나만 들고 있는다
        import my_h2h
        import my_network
        if spec.startswith("team:"):
            _, act, decode = my_h2h._team(spec[5:])
            _LOADED[spec] = ("team", act, decode)
        elif spec.endswith(".zip"):
            pol = my_network.load(spec, "cpu").policy
            pol.set_training_mode(False)
            _LOADED[spec] = ("zip", pol)
        else:
            _LOADED[spec] = ("bot", spec)
    return _LOADED[spec]


def _fly(job):
    """(시드, 상대 스펙, 출발 맞바꿈, 전술, 초) -> 그 초까지의 지문 (`Opening.vector`) 또는 None."""
    seed, spec, swapped, tactic, seconds = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed * 2 + int(not swapped))
    import my_h2h
    import my_network
    import my_selfplay
    import my_weird_bots  # noqa: F401  -- `bt3` 를 이름표에 올린다
    from aircombat_gym.wvr.baselines import BY_NAME
    from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task

    opp = _opponent(spec)
    bot_red = opp[0] != "zip"                                  # 봇 · 팀 상대면 우리 봇이 빨강 (연속 환경)

    def bot():
        cls = BY_NAME["bt3"]
        cls.tactic = tactic                                    # 지문 표 없이, 서두 뒤 전술을 박는다
        return cls()

    class Match(Task):
        swap_seats = False

        def _arena(self, rng, s):
            ic, foe = super()._arena(rng, s)
            if swapped:
                sw = lambda pair: (pair[1], pair[0])           # noqa: E731
                ic = type(ic)(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
                self.swapped = True
            return ic, foe

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)
            rng.random()
            if not bot_red:
                return bot()
            if opp[0] == "bot":
                return BY_NAME[opp[1]]()
            return my_h2h._TeamPilot(opp[1], opp[2])

    cont = bot_red or my_network.is_continuous(opp[1]) or (hasattr(my_network, "is_quant") and my_network.is_quant(opp[1]))
    env = Match(action_mode="continuous" if cont else "discrete", seed=seed, spawn=TRAIN_SPAWN, selfplay=True, t_max=TRAIN_T_MAX)
    red = bot() if bot_red else my_selfplay.Driver(my_selfplay._Slot("red", opp[1]), env, deterministic=True)
    obs, _ = env.reset(seed=seed)
    red.reset()
    while env._combat.t < seconds + 0.02:
        if bot_red:
            a = env.encode_action(red.act(env._last["red"], obs))
        else:
            red.act(None, obs)
            a = red.last[0]
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    ours = red if bot_red else env._foe
    return ours.bt.opening.vector(seconds)


def collect(pool, names: list[str], opp: dict[str, str], tactic: str, seconds: int, seeds: list[int]) -> dict[str, np.ndarray]:
    out = {}
    for name in names:                                         # 상대별로 차례로 -- 작업 프로세스가 가중치를 하나씩만 들게
        rows = pool.map(_fly, [(s, opp[name], sw, tactic, seconds) for s in seeds for sw in (False, True)], chunksize=1)
        out[name] = np.array([r for r in rows if r is not None])
        print(f"  {tactic} {seconds:2d} 초  {name:26s} {len(out[name])} 판", flush=True)
    return out


def whitener(groups: list[np.ndarray]) -> np.ndarray:
    """같은 상대 안의 공분산 (상대들의 평균) 을 희게 하는 행렬 W -- 거리는 ||(a - b) @ W|| 로 잰다."""
    cov = sum(np.cov((g - g.mean(0)).T) for g in groups) / len(groups)
    cov = (1.0 - SHRINK) * cov + SHRINK * np.diag(np.diag(cov))
    return np.linalg.cholesky(np.linalg.inv(cov))


def _holdout(name: str, data: dict[str, np.ndarray], label, k: int, decide, white: bool) -> None:
    """네 판에 한 판을 빼 두고 맞히기."""
    X = np.concatenate(list(data.values())).astype(np.float64)
    y = np.concatenate([np.full(len(v), label(o)) for o, v in data.items()])
    who = np.concatenate([np.full(len(v), o, dtype=object) for o, v in data.items()])
    idx = np.concatenate([np.arange(len(v)) for v in data.values()])
    te = idx % 4 == 0
    if white:
        W = whitener([X[(who == o) & ~te] for o in data])
        A, B = X[te] @ W, X[~te] @ W
    else:
        sd = X[~te].std(0) + 1e-6
        A, B = X[te] / sd, X[~te] / sd
    d = np.concatenate([((A[i:i + 200, None, :] - B[None, :, :]) ** 2).sum(axis=2) for i in range(0, len(A), 200)])
    near = y[~te][np.argsort(d, axis=1)[:, :k]]
    pred = np.array([decide(n) for n in near])
    wrong = {}
    for o in who[te][pred != y[te]]:
        wrong[o] = wrong.get(o, 0) + 1
    print(f"{name}: 맞힘 {np.mean(pred == y[te]):.1%} ({int(te.sum())} 판 가운데) | 틀린 판 "
          + (", ".join(f"{o} {n}" for o, n in sorted(wrong.items(), key=lambda kv: -kv[1])) or "없음"))


def build(procs: int) -> dict[str, np.ndarray]:
    import my_bt3 as B

    opp = opponents()
    first_label = lambda o: 7 if o in SURE else 1 if o in FAMILY else 2 if o in H_LIKE else 3 if o in P_LIKE else 4 if o in E_LIKE else 5 if o in B_LIKE else 6 if o in F_LIKE else 0   # noqa: E731
    second_label = lambda o: 1 if o in WINNABLE else 0                             # noqa: E731
    with mp.get_context("spawn").Pool(procs) as pool:
        d1 = collect(pool, list(opp), opp, "dive", int(B.T_CLASSIFY_S), SEEDS_FIRST)
        d2 = collect(pool, [o for o in opp if o in FAMILY | P_LIKE], opp, "level", int(B.T_RECHECK_S), SEEDS_SECOND)
    _holdout("1 단계 (8 초)", d1, first_label, B.K_FIRST, lambda n: int(np.bincount(n.astype(int)).argmax()), white=True)
    _holdout("2 단계 (20 초)", d2, second_label, B.K_SECOND, lambda n: int(n.mean() > B.WIN_SHARE), white=False)
    X1 = np.concatenate(list(d1.values()))
    X2 = np.concatenate(list(d2.values()))
    return dict(X1=X1.astype(np.float32), y1=np.concatenate([np.full(len(v), first_label(o)) for o, v in d1.items()]).astype(np.int8),
                W1=whitener([v.astype(np.float64) for v in d1.values()]),
                X2=X2.astype(np.float32), y2=np.concatenate([np.full(len(v), second_label(o)) for o, v in d2.items()]).astype(np.int8),
                sd2=X2.std(0) + 1e-6, T2=np.array([20]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--out", default=str(HERE / "my_bt3_table.npz"))
    ap.add_argument("--check", action="store_true", help="다시 만든 표를 지금 파일과 견주기만 한다 (쓰지 않는다)")
    a = ap.parse_args(argv)
    tab = build(a.procs)
    print(f"1 단계 {tab['X1'].shape}, 2 단계 {tab['X2'].shape}")
    if a.check:
        with np.load(a.out) as old:
            for key in ("X1", "y1", "X2", "y2"):
                if key not in old.files:
                    print(f"  {key}: 없다")
                    continue
                same = old[key].shape == tab[key].shape and float(np.abs(np.sort(old[key].astype(np.float64), axis=0)
                                                                          - np.sort(tab[key].astype(np.float64), axis=0)).max()) < 1e-3
                print(f"  {key}: {'같다' if same else '다르다'}")
        return 0
    np.savez_compressed(a.out, **tab)
    print(f"저장: {a.out}  ({Path(a.out).stat().st_size:,} 바이트)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

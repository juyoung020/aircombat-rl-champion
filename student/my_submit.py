"""제출 폴더 만들기 -- 교수님 채점 형식 (policy.py · wrappers.py · policy_net.zip 세 파일만).

    python my_submit.py <체크포인트.zip> <출력 폴더>

교수님 채점기 (`tools/policies.load`) 는 제출 폴더만 `sys.path` 에 넣고 `policy.py` 를 부른다 -- 폴더에 없는
모듈을 쓰면 그 자리에서 탈락이다.  그래서:

  wrappers.py     관측 판 8 계산.  학습이 쓰는 모듈 소스 (`my_env_config` · `my_observation` · `_v2` · `_v3` · `_v8`)
                  를 **그대로** 싣고 임포트할 때 `sys.modules` 에 올린다 -- 손으로 옮겨 적지 않으니 학습과 갈라질
                  수 없다.  뒤 칸 (39 채널 가공 25 · 양력 예산 6) 은 `my_selfplay.ExtraV5` 소스를 그대로 싣는다.
  policy.py       가중치를 npz 로 읽어 actor 만 torch 로 돈다 (stable_baselines3 없이).  순서는 SB3 `predict` 와 같다:
                  fp16 반올림 -> 정규화 where(keep, clip((x - shift) x scale, +-10), 0) -> (Linear · tanh) x 2 -> 행동 머리 -> argmax.
                  잘게 자른 행동 격자 (`my_actions`) 로 배운 정책이면 `ACTION_MODE = "continuous"` 로 내고, argmax 로 고른
                  칸의 [-1, 1] 두 값 (가중치 파일의 `act_table`) 을 돌려준다 -- 교수님 환경이 x30 deg · x20 kt 로 푼다.
  policy_net.zip  위 가중치 (npz -- zip 형식이다).

필요한 외부 패키지는 교수님 환경에 있는 것뿐이다: numpy · torch · aircombat_gym.
검증: `my_submit_check.py` (원본 `policy.Policy` 와 판마다 행동 비교 + 교수님 `match.py` 로 실제 판).
"""
from __future__ import annotations

import inspect
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import my_network as N          # noqa: E402
import my_selfplay              # noqa: E402

#: 관측 판 8 이 실제로 부르는 우리 모듈 (임포트 순서대로).  `policy.Policy` 를 v8 체크포인트로 띄우고
#: `sys.modules` 에서 학생 폴더 모듈을 뽑아 확인한 목록에서 학습 · 저장 전용 (`my_network` · `my_selfplay` ·
#: `my_resume` · `my_runlog`) 을 뺀 것.
OBS_MODULES = ("my_env_config", "my_observation", "my_observation_v2", "my_observation_v3", "my_observation_v8")

WRAPPERS_HEAD = '''"""관측 판 8 -- 학습과 같은 코드를 그대로 싣는다 (`student/my_submit.py` 가 만든다, 손으로 고치지 말 것).

`State()(obs)` -> 정책 입력 438 칸 = 관측 389 | 특권 18 (0, 정책망이 가린다) | 39 채널 가공 25 | 양력 예산 6, fp16 반올림.
고른 행동은 `note_action(a)` 로 알려 준다 (관측에 직전 명령 칸이 있다).
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np

'''

WRAPPERS_TAIL = '''

def _install():
    """실은 소스를 원래 모듈 이름으로 `sys.modules` 에 올린다 (서로 `import my_observation_v2 as V2` 처럼 부른다)."""
    for name, src in _SOURCES:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "_SUBMISSION", False):
            continue
        mod = types.ModuleType(name)
        mod.__file__ = __file__
        mod._SUBMISSION = True
        sys.modules[name] = mod
        exec(compile(src, f"<submission {name}>", "exec"), mod.__dict__)


_install()

import my_observation_v8 as _V8   # noqa: E402

VERSION = 8


class State:
    """관측 판 8 + 뒤 칸.  `policy.Policy` 가 판마다 이것 하나를 든다."""

    def __init__(self):
        self.obs = _V8.State()
        self.extra = ExtraV5(VERSION)
        self.dim = self.obs.dim + _NET.PRIV_DIM + _NET.EXTRA_DIMS[VERSION]

    def reset(self) -> None:
        self.obs.reset()
        self.extra.reset()

    def __call__(self, obs) -> np.ndarray:
        x = self.obs(obs)
        x = np.concatenate((np.asarray(x, dtype=np.float32), self.extra(obs, self.obs.new_episode)))
        return x.astype(np.float16).astype(np.float32)

    def note_action(self, a) -> None:
        self.obs.note_action(a)
'''

#: 관측 판 9 (`my_observation_v9`, 합성 관측 94 칸) -- 판 8 모듈을 안에서 돌리므로 그 목록에 하나를 더 싣는다.
OBS_MODULES_V9 = OBS_MODULES + ("my_observation_v9",)

WRAPPERS_HEAD_V9 = '''"""관측 판 9 -- 학습과 같은 코드를 그대로 싣는다 (`student/my_submit.py` 가 만든다, 손으로 고치지 말 것).

`State()(obs)` -> 정책 입력 108 칸 = 합성 관측 94 (fp16 반올림) | 가치망 특권 14 (0, 정책망이 가린다).
고른 행동은 `note_action(a)` 로 알려 준다 (관측에 직전 명령 칸이 있다).
"""
from __future__ import annotations

import sys
import types

import numpy as np

'''

WRAPPERS_TAIL_V9 = '''

def _install():
    """실은 소스를 원래 모듈 이름으로 `sys.modules` 에 올린다 (서로 `import my_observation_v2 as V2` 처럼 부른다)."""
    for name, src in _SOURCES:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "_SUBMISSION", False):
            continue
        mod = types.ModuleType(name)
        mod.__file__ = __file__
        mod._SUBMISSION = True
        sys.modules[name] = mod
        exec(compile(src, f"<submission {name}>", "exec"), mod.__dict__)


_install()

import my_observation_v9 as _V9   # noqa: E402

VERSION = 9


class State:
    """관측 판 9 + 가린 특권 칸 (0).  `policy.Policy` 가 판마다 이것 하나를 든다."""

    def __init__(self):
        self.obs = _V9.State()
        self.dim = _V9.DIM + _V9.PRIV_DIM
        self._pad = np.zeros(_V9.PRIV_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.obs.reset()

    def __call__(self, obs) -> np.ndarray:
        return np.concatenate((self.obs(obs), self._pad))

    def note_action(self, a) -> None:
        self.obs.note_action(a)
'''

#: 관측 판 11 (11-30) -- 판 9 틀 그대로, 관측 모듈만 `my_observation_v11` (판 9 94 칸 + 14 칸)
OBS_MODULES_V11 = OBS_MODULES_V9 + ("my_observation_v11",)
WRAPPERS_HEAD_V11 = WRAPPERS_HEAD_V9.replace("관측 판 9 --", "관측 판 11 --").replace(
    "정책 입력 108 칸 = 합성 관측 94", "정책 입력 122 칸 = 합성 관측 108")
WRAPPERS_TAIL_V11 = (WRAPPERS_TAIL_V9.replace("import my_observation_v9 as _V9", "import my_observation_v11 as _V9")
                     .replace("VERSION = 9", "VERSION = 11").replace("관측 판 9 + 가린", "관측 판 11 + 가린"))


#: 관측 판 13 (12-02) -- 판 11 + 대회 출발 7 칸 (`my_observation_v13`)
OBS_MODULES_V13 = OBS_MODULES_V11 + ("my_observation_v13",)
WRAPPERS_HEAD_V13 = WRAPPERS_HEAD_V9.replace("관측 판 9 --", "관측 판 13 --").replace(
    "정책 입력 108 칸 = 합성 관측 94", "정책 입력 129 칸 = 합성 관측 115")
WRAPPERS_TAIL_V13 = (WRAPPERS_TAIL_V9.replace("import my_observation_v9 as _V9", "import my_observation_v13 as _V9")
                     .replace("VERSION = 9", "VERSION = 13").replace("관측 판 9 + 가린", "관측 판 13 + 가린"))


def wrappers_for(version: int) -> str:
    """관측 판 9 · 11 · 13 의 제출 `wrappers.py` 소스."""
    if int(version) == 13:
        return WRAPPERS_HEAD_V13 + sources(OBS_MODULES_V13) + WRAPPERS_TAIL_V13
    if int(version) == 11:
        return WRAPPERS_HEAD_V11 + sources(OBS_MODULES_V11) + WRAPPERS_TAIL_V11
    return WRAPPERS_HEAD_V9 + sources(OBS_MODULES_V9) + WRAPPERS_TAIL_V9


POLICY = '''"""제출 정책 -- 관측 판 __VER__, MLP tanh, 행동 __MODE__ (`student/my_submit.py` 가 만든다).

가중치 (`policy_net.zip`, npz) 를 읽어 actor 만 돈다.  SB3 `predict(deterministic=True)` 와 같은 순서:
정규화 where(keep, clip((x - shift) x scale, +-10), 0) -> (Linear · tanh) x 층 -> 행동 머리 ->
이산이면 argmax, 연속이면 평균을 [-1, 1] 로 자른 두 칸 (기수 · 속도 -- 환경이 x30 deg · x20 kt).
가중치에 `act_table` (칸 수, 2) 이 있으면 잘게 자른 격자다: argmax 로 고른 칸의 [-1, 1] 두 값을 낸다.
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import State


class Policy:

    ACTION_MODE = "__MODE__"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.shift, self.scale, self.keep = t["shift"], t["scale"], t["keep"].bool()
        self.clip = float(t["clip"])
        self.layers = [(t[f"w{i}"], t[f"b{i}"]) for i in range(int(t["n_hidden"]))]
        #: 판 12 -- 층마다 LayerNorm (weight, bias), 몸통 h = silu(LN(Wx + b)) + 층 사이 잔차.  없으면 tanh MLP
        self.ln = ([(t[f"lnw{i}"], t[f"lnb{i}"]) for i in range(int(t["n_hidden"]))] if "lnw0" in t else None)
        self.head = (t["wa"], t["ba"])
        self.table = t["act_table"].numpy().astype(np.float32) if "act_table" in t else None
        #: 기수 · 속도 분리 머리 (12-01) 면 (기수 칸, 속도 칸) -- 기수 argmax · 속도 확률 평균 칸 -> `기수 x 속도칸수 + 속도` 칸
        self.fact = tuple(int(v) for v in t["act_factor"]) if "act_factor" in t else None
        #: 출발별 머리 (12-02) 면 갈래 수 -- 머리 행이 갈래 x 칸.  판 13 관측 110 쫓음 · 111 쫓김 · 112 정면 (나머지 나란히)
        self.route = int(t["route_k"].reshape(-1)[0]) if "route_k" in t else 0
        self.state = State()

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(self.state(obs), dtype=torch.float32).reshape(1, -1)
        z = ((x - self.shift) * self.scale).clamp(-self.clip, self.clip)
        h = torch.where(self.keep, z, torch.zeros_like(z))
        if self.ln is None:
            for w, b in self.layers:
                h = torch.tanh(torch.nn.functional.linear(h, w, b))
        else:
            for k, ((w, b), (g, be)) in enumerate(zip(self.layers, self.ln)):
                y = torch.nn.functional.linear(h, w, b)
                y = torch.nn.functional.silu(torch.nn.functional.layer_norm(y, (y.shape[-1],), g, be, 1e-5))
                h = y if k == 0 else h + y
        z = torch.nn.functional.linear(h, *self.head)
        if self.route:
            k = 1 if float(x[0, 110]) > 0.5 else 2 if float(x[0, 111]) > 0.5 else 3 if float(x[0, 112]) > 0.5 else 0
            na = z.shape[-1] // self.route
            z = z[:, k * na:(k + 1) * na]
        if self.table is not None and self.fact is not None and self.fact[1] <= 3:
            # 12-02 속도 3 칸 (감속 · 유지 · 가속) -- 기수 argmax + 속도 argmax
            nh, nv = self.fact
            a = self.table[int(z[0, :nh].argmax()) * nv + int(z[0, nh:nh + nv].argmax())].copy()
        elif self.table is not None and self.fact is not None:
            # 기수 argmax + 속도는 확률 평균에 가장 가까운 칸 (12-01 사용자 "속도 argmax 쓰면 안 돼")
            nh, nv = self.fact
            V = self.table[:nv, 1]
            pv = torch.softmax(z[0, nh:nh + nv], -1).numpy()
            jv = int(np.abs(V - float((pv * V).sum())).argmin())
            a = self.table[int(z[0, :nh].argmax()) * nv + jv].copy()
        elif self.table is not None:
            a = self.table[int(z.argmax(-1))].copy()
        elif self.ACTION_MODE == "continuous":
            a = z[0].clamp(-1.0, 1.0).numpy().astype(np.float32)
        else:
            a = int(z.argmax(-1))
        self.state.note_action(a)
        return a

    def __str__(self) -> str:
        return f"v__VER__ {self.state.dim}->{[w.shape[0] for w, _ in self.layers]}->{self.head[0].shape[0]} {self.ACTION_MODE}"
'''


POLICY_MULTI = '''"""제출 정책 -- 관측 판 9, MLP tanh 여러 벌 + 좌우 대칭, 행동 continuous (`student/my_submit.py` 가 만든다).

11-30 계획 T0-1 · T0-2.  가중치 파일 (`policy_net.zip`, npz) 에 모델 `n_models` 벌 (`m<k>_` 접두사) 이 있다.
모델마다 SB3 `predict` 와 같은 순서로 logit 을 내고 log-softmax 로 바꿔 더한다 (같은 가중이면 logit 합과 argmax 가 같다).
`tta` 가 1 이면 좌우 반전 관측 (`obs_sign` 을 곱한 것) 으로도 한 번 더 돌려, 그 logit 을 반전 칸 (`act_perm`) 으로 되돌려 더한다.
argmax 로 고른 칸의 [-1, 1] 두 값 (`act_table`) 을 낸다.
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import State


class Policy:

    ACTION_MODE = "continuous"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.models = []
        for k in range(int(t["n_models"])):
            p = f"m{k}_"
            self.models.append(dict(
                shift=t[p + "shift"], scale=t[p + "scale"], keep=t[p + "keep"].bool(), clip=float(t[p + "clip"]),
                layers=[(t[p + f"w{i}"], t[p + f"b{i}"]) for i in range(int(t[p + "n_hidden"]))],
                head=(t[p + "wa"], t[p + "ba"])))
        self.tta = bool(int(t["tta"]))
        self.sign = t["obs_sign"].float()
        self.perm = t["act_perm"].long()
        self.table = t["act_table"].numpy().astype(np.float32)
        self.state = State()

    @staticmethod
    def _logp(m, x):
        z = ((x - m["shift"]) * m["scale"]).clamp(-m["clip"], m["clip"])
        h = torch.where(m["keep"], z, torch.zeros_like(z))
        for w, b in m["layers"]:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        return torch.log_softmax(torch.nn.functional.linear(h, *m["head"]), -1)

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(self.state(obs), dtype=torch.float32).reshape(1, -1)
        xs = torch.cat((x, x * self.sign)) if self.tta else x
        tot = torch.zeros(self.table.shape[0])
        for m in self.models:
            lp = self._logp(m, xs)
            tot += lp[0]
            if self.tta:
                tot += lp[1][self.perm]
        a = self.table[int(tot.argmax())].copy()
        self.state.note_action(a)
        return a

    def __str__(self) -> str:
        return f"v9 {self.state.dim} x {len(self.models)} 벌{' + 좌우 대칭' if self.tta else ''} continuous"
'''


def export_multi(ckpts, path: Path, tta: bool) -> dict:
    """모델 여러 벌 (같은 관측 판 9 · 같은 행동 격자) + 좌우 대칭 표를 npz 하나로."""
    import tempfile
    import my_actions
    import my_observation_v9 as V9
    import my_symmetry as SYM
    out, table, info, first_v = {}, None, None, None
    for k, ck in enumerate(ckpts):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "w.npz"
            info = export_weights(ck, f)
            with np.load(f) as _z:
                if "act_factor" in _z.files:
                    raise SystemExit(f"{ck}: 기수 · 속도 분리 머리는 앙상블 묶음이 아직 없다 -- 모델 하나로 낸다")
            if info["version"] not in (9, 11, 13) or info["cells"] is None:
                raise SystemExit(f"{ck}: 관측 판 9 · 11 · 잘게 자른 격자 전용 (판 {info['version']}, 칸 {info['cells']})")
            if k and info["version"] != first_v:
                raise SystemExit(f"{ck}: 관측 판 {info['version']} -- 첫 모델 (판 {first_v}) 과 같아야 한다")
            first_v = info["version"]
            with np.load(f, allow_pickle=False) as z:
                w = {n: np.array(z[n]) for n in z.files}
        if table is None:
            table = w["act_table"]
        elif not np.array_equal(table, w["act_table"]):
            raise SystemExit(f"{ck}: 행동 격자가 첫 모델과 다르다")
        for n, v in w.items():
            if n != "act_table":
                out[f"m{k}_{n}"] = v
    grid = my_actions.parse(os.environ.get("AIRCOMBAT_ACTION_GRID", "q27"))
    nh, nv = len(grid[0]), len(grid[1])
    if nh * nv != table.shape[0]:
        raise SystemExit(f"행동 격자 {nh} x {nv} 와 가중치 칸 {table.shape[0]} 이 다르다")
    perm = SYM.action_perm(nh, nv)
    if not np.allclose(table[perm][:, 0], -table[:, 0]) or not np.allclose(table[perm][:, 1], table[:, 1]):
        raise SystemExit("행동 격자가 좌우 대칭이 아니다")
    out.update(n_models=np.int64(len(ckpts)), tta=np.int64(int(tta)), act_table=table.astype(np.float32),
               obs_sign=SYM.obs_sign(first_v), act_perm=perm)
    with open(path, "wb") as f:
        np.savez(f, **out)
    return dict(info, models=len(ckpts), tta=tta)


def net_module() -> str:
    """ExtraV5 가 `import my_network as N` 으로 읽는 값만 (상수 · `mass_ratio`)."""
    vals = dict(PRIV_DIM=N.PRIV_DIM, EXTRA_DIMS=dict(N.EXTRA_DIMS), ARENA_R_M=N.ARENA_R_M, T_REF_S=N.T_REF_S,
                FUEL0_LBS=N.FUEL0_LBS, FUEL_RATE_LBS=N.FUEL_RATE_LBS, FUEL_MAX_LBS=N.FUEL_MAX_LBS,
                EMPTY_LBS=N.EMPTY_LBS)
    body = "".join(f"_NET.{k} = {v!r}\n" for k, v in vals.items())
    mr = inspect.getsource(N.mass_ratio).replace("def mass_ratio", "def _mass_ratio")
    mr = mr.replace("FUEL0_LBS", "_NET.FUEL0_LBS").replace("FUEL_RATE_LBS", "_NET.FUEL_RATE_LBS") \
           .replace("FUEL_MAX_LBS", "_NET.FUEL_MAX_LBS").replace("EMPTY_LBS", "_NET.EMPTY_LBS")
    return ("# --- my_network 에서 ExtraV5 가 읽는 값 ---\n_NET = types.SimpleNamespace()\n" + body
            + "\n\n" + mr + "\n\n_NET.mass_ratio = _mass_ratio\n")


def extra_source() -> str:
    src = inspect.getsource(my_selfplay.ExtraV5)
    assert src.count("import my_network as N") == 1, "ExtraV5 의 my_network 임포트 꼴이 바뀌었다"
    return "# --- my_selfplay.ExtraV5 그대로 ---\n" + src.replace("import my_network as N", "N = _NET")


def sources(modules=OBS_MODULES) -> str:
    out = ["_SOURCES = ["]
    for name in modules:
        src = (HERE / f"{name}.py").read_text(encoding="utf-8")
        assert "'''" not in src and not src.rstrip().endswith("\\"), f"{name}.py 를 r''' ''' 로 못 싣는다"
        out.append(f"    ({name!r}, r'''{src}'''),")
    out.append("]\n")
    return "\n".join(out)


def export_weights(ckpt: str, path: Path, allow=(8, 9, 11, 12, 13)) -> dict:
    """`allow` -- 받는 관측 판.  출발별 하이브리드 (`my_submit_hybrid.py`) 는 판 2 (e2) 도 받는다 (wrappers 를 따로 싣는다)."""
    m = N.load(ckpt, "cpu")
    v = int(N.version_of(m))
    if v not in allow:
        raise SystemExit(f"관측 판 {v} -- 이 도구는 판 {' · '.join(map(str, allow))} 전용이다")
    p = m.policy
    if v != 12 and p.activation_fn.__name__ != "Tanh":
        raise SystemExit(f"활성 함수 {p.activation_fn} -- tanh 전용")
    sd = {k: t.detach().cpu() for k, t in p.state_dict().items()}
    fe = "pi_features_extractor."
    if v == 12:                                  # LayerNorm · SiLU 잔차 몸통 (11-30 T5-3) -- 층 lins.{i} + norms.{i}
        n = 0
        while f"mlp_extractor.policy_net.lins.{n}.weight" in sd:
            n += 1
        out = dict(shift=sd[fe + "shift"].numpy().astype(np.float32), scale=sd[fe + "scale"].numpy().astype(np.float32),
                   keep=sd[fe + "keep"].numpy().astype(np.bool_), clip=np.float32(N.NORM_CLIP), n_hidden=np.int64(n),
                   wa=sd["action_net.weight"].numpy(), ba=sd["action_net.bias"].numpy())
        for i in range(n):
            out[f"w{i}"] = sd[f"mlp_extractor.policy_net.lins.{i}.weight"].numpy()
            out[f"b{i}"] = sd[f"mlp_extractor.policy_net.lins.{i}.bias"].numpy()
            out[f"lnw{i}"] = sd[f"mlp_extractor.policy_net.norms.{i}.weight"].numpy()
            out[f"lnb{i}"] = sd[f"mlp_extractor.policy_net.norms.{i}.bias"].numpy()
        unit = N.act_unit(m)
        if unit is not None:
            out["act_table"] = unit.astype(np.float32)
            if "act_factor" in sd:
                out["act_factor"] = sd["act_factor"].numpy().astype(np.int64)
        with open(path, "wb") as f:
            np.savez(f, **out)
        return dict(version=v, hidden=[out[f"w{i}"].shape[0] for i in range(n)], dim=out["w0"].shape[1],
                    mode="continuous" if unit is not None else "discrete",
                    cells=None if unit is None else int(unit.shape[0]))
    lins = sorted({int(k.split(".")[2]) for k in sd if k.startswith("mlp_extractor.policy_net.")})
    out = dict(shift=sd[fe + "shift"].numpy().astype(np.float32), scale=sd[fe + "scale"].numpy().astype(np.float32),
               keep=sd[fe + "keep"].numpy().astype(np.bool_), clip=np.float32(N.NORM_CLIP),
               n_hidden=np.int64(len(lins)),
               wa=sd["action_net.weight"].numpy(), ba=sd["action_net.bias"].numpy())
    unit = N.act_unit(m)                         # 잘게 자른 행동 격자 -- 칸마다 [-1, 1] 두 값
    if unit is not None:
        out["act_table"] = unit.astype(np.float32)
        if "act_factor" in sd:
            out["act_factor"] = sd["act_factor"].numpy().astype(np.int64)
    if "route_k" in sd:                          # 출발별 머리 (12-02) -- 머리 행 = 갈래 x 칸
        out["route_k"] = sd["route_k"].numpy().astype(np.int64)
    for i, j in enumerate(lins):
        out[f"w{i}"] = sd[f"mlp_extractor.policy_net.{j}.weight"].numpy()
        out[f"b{i}"] = sd[f"mlp_extractor.policy_net.{j}.bias"].numpy()
    with open(path, "wb") as f:                  # 파일 손잡이로 -- 경로로 주면 numpy 가 .npz 를 붙인다
        np.savez(f, **out)
    return dict(version=v, hidden=[out[f"w{i}"].shape[0] for i in range(len(lins))], dim=out["w0"].shape[1],
                mode="continuous" if (N.is_continuous(m) or unit is not None) else "discrete",
                cells=None if unit is None else int(unit.shape[0]))


def main() -> None:
    """`my_submit.py <체크포인트.zip>[,<체크포인트2.zip>...] <출력 폴더> [--tta]`.
    쉼표로 여러 개를 주면 logit 앙상블, `--tta` 면 좌우 대칭 평균 (판 9 · 잘게 자른 격자 전용, `POLICY_MULTI`)."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tta = "--tta" in sys.argv[1:]
    ckpts, dst = args[0].split(","), Path(args[1])
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    if len(ckpts) > 1 or tta:
        info = export_multi(ckpts, dst / "policy_net.zip", tta)
        (dst / "wrappers.py").write_text(wrappers_for(info["version"]), encoding="utf-8")
        (dst / "policy.py").write_text(POLICY_MULTI.replace("관측 판 9, MLP", f"관측 판 {info['version']}, MLP"), encoding="utf-8")
        print(f"{dst}  (모델 {info['models']} 벌, 좌우 대칭 {'켬' if tta else '끔'}, 관측 v9, 입력 {info['dim']}, "
              f"몸통 {info['hidden']}, 격자 {info['cells']} 칸)")
        for f in sorted(dst.iterdir()):
            print(f"  {f.name:16s} {f.stat().st_size:>9,} B")
        return
    ckpt = ckpts[0]
    info = export_weights(ckpt, dst / "policy_net.zip")
    if info["version"] in (9, 11, 12, 13):
        wrappers = wrappers_for(11 if info["version"] == 12 else info["version"])
    else:
        wrappers = WRAPPERS_HEAD + net_module() + "\n\n" + extra_source() + "\n\n" + sources() + WRAPPERS_TAIL
    (dst / "wrappers.py").write_text(wrappers, encoding="utf-8")
    (dst / "policy.py").write_text(POLICY.replace("__MODE__", info["mode"]).replace("__VER__", str(info["version"])),
                                   encoding="utf-8")
    cells = "" if info["cells"] is None else f" (격자 {info['cells']} 칸 중 하나를 골라 [-1, 1] 두 값으로)"
    print(f"{dst}  ({ckpt}, 관측 v{info['version']}, 입력 {info['dim']}, 몸통 {info['hidden']}, 행동 {info['mode']}{cells})")
    for f in sorted(dst.iterdir()):
        print(f"  {f.name:16s} {f.stat().st_size:>9,} B")


if __name__ == "__main__":
    main()

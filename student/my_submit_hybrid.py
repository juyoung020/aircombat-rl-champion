"""출발별 하이브리드 제출 폴더 -- 출발 (나란히 · 추격 쫓음 · 추격 쫓김 · 정면) 마다 다른 모델 (12-03 사용자 "1 등 계열 다 합쳐서").

    python my_submit_hybrid.py <나란히.zip> <쫓음.zip> <쫓김.zip> <정면.zip> <출력 폴더>

판 첫 관측에서 출발을 가리고 (`my_observation_v13.spawn_cells` -- 판 13 출발별 머리와 같은 분류, 그 밖 출발은 나란히),
그 판 내내 담당 모델 하나만 돈다.  새 판은 내 위치가 한 스텝에 크게 튀는 것으로 안다 (관측 `State` 들과 같은 문턱).
모델마다 단독 제출 (`my_submit.py`) 과 같은 순서 -- 그 모델 판의 관측 `State` -> 정규화 -> (Linear · tanh) x 층 -> 머리 -> argmax.
받는 모델: 관측 판 2 · 8 (9 칸 이산) · 9 · 11 · 13 (잘게 자른 격자, `act_table`).  판 13 출발별 머리 모델은 아직 안 받는다.

행동은 교수님 continuous 모드 하나로 낸다.  9 칸 이산 모델이 고른 칸 i 는 (기수 i // 3, 속도 i % 3) 칸 =
기수 {-30, 0, +30} deg x 속도 {-20, 0, +20} kt 이고, 교수님 환경 (`wvr/envs/base.py decode`) 의 continuous 해석
(값 x 30 deg, x 20 kt) 으로 같은 명령이 되는 [-1, 1] 두 값 (i // 3 - 1, i % 3 - 1) 로 바꿔 낸다.  관측 `State` 에는
그 모델이 단독일 때처럼 칸 번호를 알린다.

검증: `my_submit_hybrid_check.py` (교수님 `match.py` 로 실제 판 + 판마다 담당 모델의 원본 `policy.Policy` 와 행동 비교).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import my_submit as S          # noqa: E402

ROUTES = ("나란히", "추격 쫓음", "추격 쫓김", "정면")
VERSIONS = (2, 8, 9, 11, 13)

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

from aircombat_gym.core.aircraft import DECISION_HZ   # noqa: E402
from aircombat_gym.wvr import obs as _O               # noqa: E402

import my_observation as _V1      # noqa: E402
import my_observation_v2 as _V2   # noqa: E402
import my_observation_v8 as _V8   # noqa: E402
import my_observation_v9 as _V9   # noqa: E402
import my_observation_v11 as _V11  # noqa: E402
import my_observation_v13 as _V13  # noqa: E402


class StateV2:
    """관측 판 2 (343 칸) + 가치망 특권 18 칸 (0), fp16 반올림 -- `my_network.policy_input` 과 같다."""

    def __init__(self):
        self.obs = _V2.State()
        self._pad = np.zeros(_NET.PRIV_DIM, dtype=np.float32)

    def __call__(self, obs) -> np.ndarray:
        x = np.concatenate((np.asarray(self.obs(obs), dtype=np.float32), self._pad))
        return x.astype(np.float16).astype(np.float32)

    def note_action(self, a) -> None:
        self.obs.note_action(a)


class StateV8:
    """관측 판 8 + 뒤 칸 (특권 18 · 39 채널 가공 25 · 양력 예산 6), fp16 반올림 -- 단독 판 8 제출과 같다."""

    def __init__(self):
        self.obs = _V8.State()
        self.extra = ExtraV5(8)

    def __call__(self, obs) -> np.ndarray:
        x = self.obs(obs)
        x = np.concatenate((np.asarray(x, dtype=np.float32), self.extra(obs, self.obs.new_episode)))
        return x.astype(np.float16).astype(np.float32)

    def note_action(self, a) -> None:
        self.obs.note_action(a)


class StateV9:
    """관측 판 9 · 11 · 13 + 가린 특권 칸 (0) -- 단독 판 9 · 11 · 13 제출과 같다."""

    def __init__(self, mod):
        self.obs = mod.State()
        self._pad = np.zeros(_V9.PRIV_DIM, dtype=np.float32)

    def __call__(self, obs) -> np.ndarray:
        return np.concatenate((self.obs(obs), self._pad))

    def note_action(self, a) -> None:
        self.obs.note_action(a)


def make_state(version: int):
    v = int(version)
    if v == 2:
        return StateV2()
    if v == 8:
        return StateV8()
    return StateV9({9: _V9, 11: _V11, 13: _V13}[v])


class Route:
    """판 첫 관측의 출발 갈래 -- 0 나란히 (그 밖 출발 포함) · 1 추격 쫓음 · 2 추격 쫓김 · 3 정면.

    분류는 판 13 관측의 출발 칸 (`spawn_cells`, 판 13 출발별 머리와 같은 칸 2 · 3 · 4).  새 판은 내 위치가
    한 스텝에 5 x V_REF x dt 보다 크게 튈 때 (관측 `State` 들의 새 판 문턱과 같은 식)."""

    def __init__(self):
        self.lim = 5.0 * _V1.V_REF_MS * (1.0 / DECISION_HZ)
        self.prev = None
        self.k = 0
        self.cells = None

    def __call__(self, obs) -> int:
        d = _O.unpack(obs)
        p = _V2.State._plane(d, "own")[0]
        if self.prev is None or float(np.linalg.norm(p - self.prev)) > self.lim:
            self.cells = _V13.spawn_cells(d)
            c = self.cells
            self.k = 1 if c[2] > 0.5 else 2 if c[3] > 0.5 else 3 if c[4] > 0.5 else 0
        self.prev = p
        return self.k
'''

POLICY = '''"""제출 정책 -- 출발별 하이브리드 (`student/my_submit_hybrid.py` 가 만든다, 손으로 고치지 말 것).

판 첫 관측에서 출발을 가리고 (나란히 · 추격 쫓음 · 추격 쫓김 · 정면) 그 판 내내 담당 모델 하나만 돈다.
모델마다 SB3 `predict(deterministic=True)` 와 같은 순서: 그 모델 판의 관측 -> 정규화 where(keep, clip((x - shift) x scale, +-10), 0)
-> (Linear · tanh) x 층 -> 머리 -> argmax.  격자 모델은 고른 칸의 [-1, 1] 두 값 (`act_table`), 9 칸 이산 모델은 고른 칸 i 를
(i // 3 - 1, i % 3 - 1) 로 -- 교수님 환경에서 이산 칸 i 와 같은 명령 (기수 x30 deg, 속도 x20 kt).
"""
from __future__ import annotations

import numpy as np
import torch

from wrappers import Route, make_state


class Policy:

    ACTION_MODE = "continuous"

    def __init__(self, weights, device: str = "cpu"):
        with np.load(weights, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.models = []
        for j in range(int(t["n_models"])):
            p = f"m{j}_"
            self.models.append(dict(
                version=int(t[p + "version"]),
                shift=t[p + "shift"], scale=t[p + "scale"], keep=t[p + "keep"].bool(), clip=float(t[p + "clip"]),
                layers=[(t[p + f"w{i}"], t[p + f"b{i}"]) for i in range(int(t[p + "n_hidden"]))],
                head=(t[p + "wa"], t[p + "ba"]),
                table=t[p + "act_table"].numpy().astype(np.float32) if p + "act_table" in t else None,
                fact=tuple(int(v) for v in t[p + "act_factor"]) if p + "act_factor" in t else None,
                state=make_state(int(t[p + "version"]))))
        self.route_model = [int(v) for v in t["route_model"]]
        self.route = Route()

    @torch.no_grad()
    def act(self, obs):
        m = self.models[self.route_model[self.route(obs)]]
        x = torch.as_tensor(m["state"](obs), dtype=torch.float32).reshape(1, -1)
        z = ((x - m["shift"]) * m["scale"]).clamp(-m["clip"], m["clip"])
        h = torch.where(m["keep"], z, torch.zeros_like(z))
        for w, b in m["layers"]:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        z = torch.nn.functional.linear(h, *m["head"])
        tb, fact = m["table"], m["fact"]
        if tb is not None and fact is not None and fact[1] <= 3:
            # 기수 · 속도 분리 머리, 속도 3 칸 -- 기수 argmax + 속도 argmax (단독 제출과 같다)
            nh, nv = fact
            a = tb[int(z[0, :nh].argmax()) * nv + int(z[0, nh:nh + nv].argmax())].copy()
        elif tb is not None and fact is not None:
            # 기수 · 속도 분리 머리 -- 기수 argmax + 속도는 확률 평균에 가장 가까운 칸 (단독 제출과 같다)
            nh, nv = fact
            V = tb[:nv, 1]
            pv = torch.softmax(z[0, nh:nh + nv], -1).numpy()
            jv = int(np.abs(V - float((pv * V).sum())).argmin())
            a = tb[int(z[0, :nh].argmax()) * nv + jv].copy()
        elif tb is not None:
            a = tb[int(z.argmax(-1))].copy()
        else:
            a = None
        if a is not None:
            m["state"].note_action(a)
            return a
        i = int(z.argmax(-1))
        m["state"].note_action(i)
        return np.array([i // 3 - 1, i % 3 - 1], dtype=np.float32)

    def __str__(self) -> str:
        return "출발별 하이브리드 " + " | ".join(f"v{m['version']} {m['head'][0].shape[0]}칸" for m in self.models)
'''


def ckpt_grid(ck: str) -> tuple[str, str] | None:
    """체크포인트 안의 행동 격자 표 (`act_table` 버퍼, 칸마다 [기수/30, 속도/20]) -> (`AIRCOMBAT_ACTION_GRID`, `AIRCOMBAT_ACTION_FACTOR`).
    9 칸 이산 (표 없음) 이면 None.  12-03: 출발마다 다른 곳에서 학습한 모델을 섞어도 각자 자기 격자로 내보내게."""
    import io
    import zipfile
    import torch
    with zipfile.ZipFile(ck) as z:
        sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False)
    t = next((v for k, v in sd.items() if k.endswith("act_table")), None)
    if t is None:
        return None
    t = t.float().numpy()
    fmt = lambda x: f"{round(float(x), 4):g}"   # noqa: E731
    h = sorted({round(float(x) * 30.0, 4) for x in t[:, 0]})
    v = sorted({round(float(x) * 20.0, 4) for x in t[:, 1]})
    return "h=" + ",".join(map(fmt, h)) + ";v=" + ",".join(map(fmt, v)), ("1" if "act_factor" in sd else "0")


def build(ckpts: list[str], dst: Path) -> dict:
    """출발 넷의 체크포인트 (같은 파일은 한 벌만 싣는다) -> 제출 폴더."""
    if len(ckpts) != len(ROUTES):
        raise SystemExit(f"체크포인트 {len(ROUTES)} 개 (나란히 · 쫓음 · 쫓김 · 정면) 가 필요하다")
    uniq = list(dict.fromkeys(str(Path(c).resolve()) for c in ckpts))
    route_model = [uniq.index(str(Path(c).resolve())) for c in ckpts]
    out, infos = {}, []
    for j, ck in enumerate(uniq):
        g = ckpt_grid(ck)                            # 모델마다 자기 격자 (12-03) -- 환경 변수 하나로 넷을 맞추지 않는다
        if g is not None:
            os.environ["AIRCOMBAT_ACTION_GRID"], os.environ["AIRCOMBAT_ACTION_FACTOR"] = g
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "w.npz"
            info = S.export_weights(ck, f, allow=VERSIONS)
            with np.load(f, allow_pickle=False) as z:
                w = {n: np.array(z[n]) for n in z.files}
        if "route_k" in w or "lnw0" in w:
            raise SystemExit(f"{ck}: 출발별 머리 · 잔차 몸통은 아직 안 받는다")
        if "act_table" not in w and w["wa"].shape[0] != 9:
            raise SystemExit(f"{ck}: 격자 없는 모델은 교수님 9 칸 이산만 받는다 (머리 {w['wa'].shape[0]} 칸)")
        for n, v in w.items():
            out[f"m{j}_{n}"] = v
        out[f"m{j}_version"] = np.int64(info["version"])
        infos.append(dict(info, ckpt=ck))
    out.update(n_models=np.int64(len(uniq)), route_model=np.array(route_model, dtype=np.int64))
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    with open(dst / "policy_net.zip", "wb") as f:
        np.savez(f, **out)
    wrappers = (S.WRAPPERS_HEAD.replace("관측 판 8 --", "출발별 하이브리드 관측 (판 2 · 8 · 9 · 11 · 13) --")
                + S.net_module() + "\n\n" + S.extra_source() + "\n\n" + S.sources(S.OBS_MODULES_V13) + WRAPPERS_TAIL)
    (dst / "wrappers.py").write_text(wrappers, encoding="utf-8")
    (dst / "policy.py").write_text(POLICY, encoding="utf-8")
    meta = dict(routes={r: ckpts[i] for i, r in enumerate(ROUTES)},
                models=[dict(ckpt=i["ckpt"], version=i["version"], hidden=i["hidden"], dim=i["dim"],
                             cells=i["cells"] or 9) for i in infos])
    (dst.parent / f"{dst.name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    a = sys.argv[1:]
    if len(a) != 5:
        raise SystemExit(__doc__)
    dst = Path(a[4])
    meta = build(a[:4], dst)
    print(f"{dst}  (출발별 하이브리드, 모델 {len(meta['models'])} 벌)")
    for r, c in meta["routes"].items():
        print(f"  {r:8s} {c}")
    for m in meta["models"]:
        print(f"  판 {m['version']:2d} 입력 {m['dim']} 몸통 {m['hidden']} 머리 {m['cells']} 칸  {Path(m['ckpt']).name}")
    for f in sorted(dst.iterdir()):
        print(f"  {f.name:16s} {f.stat().st_size:>9,} B")


if __name__ == "__main__":
    main()

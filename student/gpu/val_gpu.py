"""GPU 갠틀릿 -- 정책 여러 개를 검증 상대 전부와 **우리 CUDA 시뮬**에서 한 번에 맞대결한다 (2026-11-26).

    python -m gpu.val_gpu <정책 zip> [<정책 zip> ...] --opp 이름=스펙 ... [--games 512]

`my_gauntlet.py` (JSBSim, CPU) 와 같은 일을 GPU 에서 한다 -- 검증 루프 (`hunt/tools/val_loop.sh`) 용.
스펙: 정책 zip · `team:<팀 폴더>` (교수님 공유 정책 policy_0X_share) · 규칙 봇 `ace` `bt` `bt2` `bt3` `bt4`.

## 판 놓기

환경 = 상대 x 정책 x 판 (`--games`).  상대마다 연속 구간 하나 (그 안을 정책별로 다시 가름) -- 상대 쪽은
리그와 같은 장치로 구간 한 번에 돈다 (`league.StackedActor` · `rival_obs.RivalObs` · `share_rival` ·
`script_bots`, ace 는 `GpuVec` 그래프 안).  우리 쪽 정책은 행 번호 모음으로 한 번씩.
**양쪽 다 결정론 (argmax)**, 스폰은 학습과 같은 교수님 스폰 (꼬리 배치 끔, 좌석 반반, `train_gpu` 기본 환경 변수).
환경마다 **첫 판만** 센다 -- 모든 환경의 첫 판이 끝나면 멈춘다 (상대마다 판 수가 정확히 같다).

## 채점 -- 교수님 채점

승 = 격추 · 실격 · 체력 차 0.02 초과 판정승 (도주 판정승 빼고), 무 = 동시 · 동점 시간초과 · 0.02 이하 판정 ·
도주 판정승 (보상 플러그인 `flee_win`), 패 = 그 밖의 진 판.

## 출력 -- `my_gauntlet.py` 와 같은 꼴

    == <zip>  (상대마다 N 판, 결정론)
      상대   결판 승률   승   패   무   (k : d)
      최악 <상대> x%   평균 y%

`(k : d)` 의 k = 승, d = 패, 나머지 = 무 (`val_loop.sh` 가 이렇게 읽는다).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_STUDENT = Path(__file__).resolve().parent.parent
for _k, _v in {
    "AIRCOMBAT_ACTION_GRID": "q27",
    "AIRCOMBAT_SWAP_P": "0.5",
    "AIRCOMBAT_FOE_NOTE_DELTAS": "1",
    "AIRCOMBAT_TAIL_START_P": "0",
    "AIRCOMBAT_TAIL_CHASED_P": "0.67",
    "AIRCOMBAT_TAIL_DIST_M": "1200,3500",
    "AIRCOMBAT_REWARD_FILE": str(_STUDENT / "reward" / "v10" / "reward.yaml"),
    "AIRCOMBAT_REWARD_PLUGIN": str(_STUDENT / "reward" / "v10" / "plugin_v10.py"),
    "AIRCOMBAT_EXP_REWARD_FILE": str(_STUDENT / "reward" / "v10" / "exploiters.yaml"),
}.items():
    os.environ.setdefault(_k, _v)

for _p in (str(_STUDENT), str(_STUDENT / "gpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import my_network as N  # noqa: E402
from my_env_config import TRAIN_T_MAX  # noqa: E402
from gpu import combat as C  # noqa: E402
from gpu import league as LG  # noqa: E402
from gpu.vec import GpuVec  # noqa: E402

BOTS = ("ace", "bt", "bt2", "bt3", "bt4", "bt5")


class _Plan:
    def __init__(self, seats: int, block: int, n: int):
        self.seats, self.block, self.n = seats, block, n

    def env_seat(self):
        return torch.arange(self.n) // self.block


def _load_sd(path: str):
    """정책 zip -> (actor state_dict, 관측 판).  `.pt` 면 미리 뽑아 둔 {"sd", "v"} (12-02 스위스 -- zip 을 매번 안 연다)."""
    if str(path).endswith(".pt"):
        d = torch.load(str(path), map_location="cpu", weights_only=False)
        return d["sd"], int(d["v"])
    mod = N.load(str(path), device="cpu")
    return LG.StackedActor.actor_sd(mod.policy), int(N.version_of(mod))


def _sig(sd: dict, v: int) -> tuple:
    """한 묶음 (bmm 한 번) 에 같이 들어갈 수 있는 구조 -- 관측 판 · 층 모양 · 잔차 · 연속 · 정규화."""
    keys, res = LG.StackedActor.body_keys(sd)
    return (v, tuple(tuple(sd[k].shape) for k in keys), bool(res), "log_std" in sd,
            LG.StackedActor.NORM_KEYS[0] in sd)


class _Group:
    """같은 구조의 정책 k 개 -- 환경 `[lo, hi)` 를 정책마다 `m` 행씩 연속으로 맡는다 (`StackedActor` bmm 한 번).

    `own` -- 우리 좌석 (입력 = 학습자 스택, 가치망 특권 칸 포함).  상대 좌석 입력에는 특권 칸이 없어 앞 `in_dim` 칸을
    그대로 읽지만, 우리 스택은 특권 18 칸이 가운데 (판 5 ~ 8: [관측 | 특권 18 | 가공]) 라 정책이 받는 칸 (`cols`) 을
    골라 모은다 (판 2 · 3 · 9 는 특권이 맨 뒤라 앞 칸 그대로)."""

    def __init__(self, sds: list, lo: int, m: int, device, own: bool = False):
        self.lo, self.m, self.k = int(lo), int(m), len(sds)
        self.hi = self.lo + self.k * self.m
        self.cont = "log_std" in sds[0]
        self.actor = LG.StackedActor(device)
        self.actor.load(sds)
        self.d = self.actor.in_dim
        #: 이 프로세스 격자로 안 옮겨 앉은 이산 머리 (12-01 기수 · 속도 분리 프로세스의 옛 격자 상대 등) -- 고른 칸을 자기 격자
        #: (`tab` (칸, 2) 델타) 로 풀고, 관측 기록용 칸 번호는 프로세스 격자의 가장 가까운 칸 (`near`)
        self.tab = self.near = None
        if not self.cont:
            import my_actions as ACT
            sd0 = sds[0]
            src = LG.StackedActor.head_table(sd0)
            native = (LG.StackedActor.to_run_grid(sd0) is not sd0
                      or (src is not None and ACT.same(src, ACT.TABLE)
                          and N.head_factor(sd0) == ((ACT.NH, ACT.NV) if ACT.FACTOR else None)))
            if src is not None and not native:
                if any(not ACT.same(LG.StackedActor.head_table(x), src) for x in sds[1:]):
                    raise ValueError("격자가 다른 상대가 한 묶음에 섞였다")
                self.tab = torch.as_tensor(np.asarray(src, dtype=np.float32), device=device)
                self.near = torch.as_tensor(ACT.nearest(src), dtype=torch.int64, device=device)
        c = self.actor.cols if own else None
        #: 우리 스택에서 골라 모을 열 (앞 칸 그대로면 None)
        self.cols = (None if c is None or torch.equal(c, torch.arange(c.numel(), device=c.device))
                     else c.to(torch.device(device)))

    def decode(self, out):
        """고른 칸 -> (기수 델타, 속도 델타, 관측 기록용 프로세스 격자 칸 번호)."""
        if self.tab is not None:
            t = self.tab.index_select(0, out.reshape(-1).long())
            return t[:, 0], t[:, 1], self.near.index_select(0, out.reshape(-1).long())
        dpsi, dv = C.decode_action(out)
        return dpsi, dv, out

    def act(self, x):
        """x (k * m, >= in_dim) -> 이산 칸 (k m,) long 또는 연속 (k m, 2)."""
        xs = x[:, :self.d] if self.cols is None else x.index_select(1, self.cols)
        if not xs.is_contiguous():
            xs = xs.contiguous()
        return self.actor.act(xs, self.m, deterministic=True)


class ValLeague:
    """`GpuVec(league=...)` 에 무는 평가 전용 리그 -- 상대 구간의 행동 · 첫 판 결과만 맡는다.

    상대는 **묶어서** 돈다 (2026-11-26, 한 회차 1 ~ 2 초 목표): 정책 상대는 관측 판별로 연속 구간에 모아 관측 만들기
    (`rival_obs.RivalObs`) 를 판마다 한 번, 그 안에서 같은 구조끼리 bmm 한 번 (`_Group`).  환경 순서는 이 묶음 순서다
    (`order` -- 입력 상대 번호), 결과는 이름으로 되돌린다."""

    def __init__(self, opps: list, block: int, device, run_version: int):
        self.device = torch.device(device)
        self._run_version = int(run_version)
        self.block = int(block)
        self._vec = None
        self.exp_names = []
        meta = []
        for j, (name, spec) in enumerate(opps):
            if spec in BOTS:
                meta.append((2 if spec != "ace" else 3, (), j, None))
            elif spec.startswith("team:"):
                meta.append((1, (), j, None))
            else:
                sd, v = _load_sd(spec)
                why = LG.rival_accepts(v, self._run_version)
                if why is not None:
                    raise ValueError(f"{spec}: {why}")
                # 이 실행 격자로 못 옮기는 이산 상대는 자기 격자로 푼다 (`_Group.tab`, 12-01)
                meta.append((0, _sig(sd, v), j, sd))
        meta.sort(key=lambda t: (t[0], t[1], t[2]))
        self.order = [t[2] for t in meta]               # 환경 구간 번호 -> 입력 상대 번호
        self.opps = [opps[j] for j in self.order]
        self.seats = len(self.opps)
        self.n = self.seats * block
        self.plan = _Plan(self.seats, block, self.n)
        self._meta = meta
        self._ace_seats = tuple(s for s, (_n, sp) in enumerate(self.opps) if sp == "ace")

    def ace_mask(self, device):
        m = torch.zeros(self.n, 2, dtype=torch.bool, device=device)
        for s in self._ace_seats:
            m[s * self.block:(s + 1) * self.block, 1] = True
        return m

    def attach_vec(self, vec) -> None:
        from gpu import rival_obs as RO
        from gpu import script_bots as SB
        from gpu import share_rival as SR
        self._vec = vec
        B = self.block
        #: 정책 상대 -- [(lo, hi, 관측 만들기 | None, [_Group])]  관측 판마다 하나
        self.qspans = []
        #: 그 밖 -- [(kind, lo, hi, actor, builder)]
        self.spans = []
        s = 0
        while s < self.seats:
            kind, sig, _j, sd = self._meta[s]
            if kind != 0:
                name, spec = self.opps[s]
                lo, hi = s * B, (s + 1) * B
                if kind == 2:
                    self.spans.append(("bot", lo, hi, SB.make(spec, B, self.device), None))
                elif kind == 1:
                    sdd = SR.load_sd(Path(spec[5:]))
                    self.spans.append(("share", lo, hi, SR.ShareActor(sdd, self.device),
                                       SR.obs_for(sdd, vec, self._run_version, lo, hi)))
                s += 1
                continue
            q = sig[0]
            e = s
            while e < self.seats and self._meta[e][0] == 0 and self._meta[e][1][0] == q:
                e += 1
            lo, hi = s * B, e * B
            b = None if RO.plan(q, self._run_version) == "prefix" else RO.RivalObs(vec, q, self._run_version, lo, hi)
            groups = []
            a = s
            while a < e:
                c = a
                while c < e and self._meta[c][1] == self._meta[a][1]:
                    c += 1
                if self._meta[a][1][3]:
                    # 연속 정책은 하나씩 -- 출력이 그대로 연속 명령이라 bmm 묶음 크기에 따른 부동소수 차이가 판을 바꾼다
                    # (이산은 argmax 라 안 바뀐다)
                    for t in range(a, c):
                        groups.append(_Group([self._meta[t][3]], t * B, B, self.device))
                else:
                    groups.append(_Group([self._meta[t][3] for t in range(a, c)], a * B, B, self.device))
                a = c
            self.qspans.append((lo, hi, b, groups))
            s = e
        n = vec.n
        self.res = torch.zeros(n, dtype=torch.int8, device=self.device)      # 0 아직 / 1 승 / 2 무 / 3 패
        self.fin = torch.zeros(n, dtype=torch.bool, device=self.device)
        #: 첫 판이 끝날 때 둘 다 살아 있었나 (격추 없이 시간초과 판정 · 무승부 -- 도망형 상대 찾기, 11-26)
        self.alive = torch.zeros(n, dtype=torch.bool, device=self.device)
        #: 첫 판이 끝나기 직전 스텝의 두 기체 거리 [m] (도망형 판별: 끝에 멀리 떨어져 있었나)
        self.rlast = torch.zeros(n, device=self.device)
        self._noop = {}

    def _noop_idx(self, m: int):
        t = self._noop.get(m)
        if t is None:
            t = self._noop[m] = torch.full((m,), int(N.ACT.NOOP), dtype=torch.int64, device=self.device)
        return t

    @torch.no_grad()
    def foe_deltas(self, S, foe_stack, ace: bool = True):
        d = torch.zeros(S.shape[0], 3, device=S.device, dtype=S.dtype)
        for lo, hi, b, groups in self.qspans:
            x = foe_stack[lo:hi] if b is None else b(S, foe_stack[lo:hi])
            idx = []
            for g in groups:
                out = g.act(x[g.lo - lo:g.hi - lo])
                if g.cont:
                    d[g.lo:g.hi, 0] = (out[:, 0] * N.CONT_SCALE[0]).to(S.dtype)
                    d[g.lo:g.hi, 1] = (out[:, 1] * N.CONT_SCALE[1]).to(S.dtype)
                    idx.append(self._noop_idx(g.hi - g.lo))
                else:
                    dpsi, dv, ix = g.decode(out)
                    d[g.lo:g.hi, 0] = dpsi.to(S.dtype)
                    d[g.lo:g.hi, 1] = dv.to(S.dtype)
                    idx.append(ix)
            if b is not None:
                b.note_action(idx[0] if len(idx) == 1 else torch.cat(idx))
        ns = self._vec.eng.n_step
        for kind, lo, hi, a, b in self.spans:
            if kind == "bot":
                out = a.act(S[lo:hi, 1], S[lo:hi, 0], ns[lo:hi].to(torch.int64) + 1)
                d[lo:hi, 0:2] = out.to(d.dtype)
                continue
            ar = a.act_rows(b(S, foe_stack[lo:hi]))
            if getattr(a, "continuous", False) and a.last_d is not None:
                d[lo:hi] = a.last_d.to(S.dtype)
            else:
                dpsi, dv = C.decode_action(ar)
                d[lo:hi, 0] = dpsi.to(S.dtype)
                d[lo:hi, 1] = dv.to(S.dtype)
        if ace:
            for s in self._ace_seats:
                lo, hi = s * self.block, (s + 1) * self.block
                d[lo:hi] = C.ace_deltas(S[lo:hi])[:, 1].to(S.dtype)
        return d

    @torch.no_grad()
    def report(self, outcome, done, tainted=None, health=None) -> None:
        rw = self._vec.rw
        pc = getattr(rw, "judge", None)
        kill, died = outcome == 1, outcome == 2
        if pc is not None:
            small, flee = pc["small"], pc["flee_win"]
        else:
            alive = (health[:, 0] > 0) & (health[:, 1] > 0)
            small = alive & ((health[:, 0] - health[:, 1]).abs() <= LG.DECISION_EDGE) & (kill | died)
            flee = torch.zeros_like(small)
        win = kill & ~small & ~flee
        loss = died & ~small
        code = torch.where(win, 1, torch.where(loss, 3, 2)).to(torch.int8)
        first = done & ~self.fin
        self.res.copy_(torch.where(first, code, self.res))        # 제자리 -- 스텝 전체를 CUDA 그래프로 뜬다
        if health is not None:
            both = (health[:, 0] > 0) & (health[:, 1] > 0)
            self.alive.copy_(torch.where(first, both, self.alive))
        self.fin.logical_or_(done)


PROFILE = os.environ.get("VAL_PROFILE", "0") != "0"


def _profile(g, step, actors, rows, act, vec, lg) -> None:
    """시간이 어디서 드나 -- 그래프 재생 한 스텝 (벽시계 · 커널 수 · 커널 시간 합), 그리고 eager 구성 요소별 (동기화)."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    print(f"[prof] 그래프 재생 {1e3 * (time.perf_counter() - t) / 20:.2f} ms/스텝", flush=True)
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
    ev = [e for e in pr.events() if e.device_type.name == "CUDA"]
    tot = sum(e.device_time for e in ev) / 5
    print(f"[prof] 커널 {len(ev) / 5:.0f} 개/스텝, 커널 시간 합 {tot / 1e3:.2f} ms/스텝", flush=True)
    by = {}
    for e in ev:
        by.setdefault(e.name[:60], [0, 0.0])
        by[e.name[:60]][0] += 1
        by[e.name[:60]][1] += e.device_time
    for nm, (c, us) in sorted(by.items(), key=lambda x: -x[1][1])[:15]:
        print(f"[prof]   {us / 5 / 1e3:7.3f} ms  {c / 5:5.0f} 개  {nm}", flush=True)

    def tm(f, n=5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0) / n
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as pr2:
        step()
        torch.cuda.synchronize()
    print(pr2.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=40, max_shapes_column_width=60), flush=True)
    print(f"[prof] eager 한 스텝 {tm(step, 3):.1f} ms  (정책 묶음 {sum(len(q[3]) for q in lg.qspans)}, "
          f"관측 만들기 {sum(1 for q in lg.qspans if q[2] is not None)}, 그 밖 구간 {len(lg.spans)})", flush=True)


def run(mes: list[str], opps: list[tuple[str, str]], games: int, device="cuda", seed: int = 0,
        t_max: float = TRAIN_T_MAX, graph: bool = True) -> dict:
    """정책 `mes` x 상대 `opps` 를 상대마다 `games` 판.  돌려주는 것 {정책: {상대: (승, 무, 패)}}."""
    dev = torch.device(device)
    M, G = len(mes), int(games)
    block = M * G
    loaded = [_load_sd(z) for z in mes]
    run_v = loaded[0][1]
    if any(v != run_v for _s, v in loaded):
        raise ValueError(f"평가할 정책의 관측 판이 다르다: {[v for _s, v in loaded]}")
    if len({_sig(sd, v) for sd, v in loaded}) != 1:
        raise ValueError("평가할 정책의 구조가 다르다 -- 한 묶음으로 못 돈다")
    _bv = N.base_version(run_v)
    lg = ValLeague(opps, block, dev, _bv)
    vec = GpuVec(lg.n, device=device, t_max=t_max, seed=seed, league=lg, log_envs=0, bootstrap=False,
                 replay_env=None, obs_version=_bv, obs_stack=N.frame_stack(run_v) if run_v == 10 else 1, obs_gap=N.frame_gap(run_v))
    nopp = lg.seats
    # 우리 쪽 -- 정책 M 개를 한 묶음 (bmm 한 번).  환경은 상대 순서라, 정책 순서로 모았다가 (index_select) 되돌린다
    me = _Group([sd for sd, _v in loaded], 0, nopp * G, dev, own=True)
    perm = torch.cat([torch.arange(j * block + i * G, j * block + (i + 1) * G)
                      for i in range(M) for j in range(nopp)]).to(dev)
    t_ready = time.perf_counter()
    # 출발 자리: my_gauntlet 과 같이 **출발 G/2 가지 x 좌석 2** -- 모든 상대 · 모든 정책이 같은 출발을 받는다
    # (환경 e 의 판 번호 g = e % G -> 출발 g // 2, g 가 홀수면 두 기체를 맞바꾼 좌석).  첫 리셋에서만 (첫 판만 센다).
    if G % 2:
        raise ValueError(f"--games 는 짝수 (출발 x 좌석 2) -- {G}")
    eng = vec.eng
    orig_spawn = eng._spawn
    gidx = torch.arange(lg.n, device=dev) % G

    def paired_spawn(k):
        S0 = orig_spawn(k)
        if k != lg.n:
            return S0
        base = S0[gidx // 2]
        out = torch.where((gidx % 2 == 1).view(-1, 1, 1), base.flip(1), base)
        # 판 번호마다 첫 상태 -- 출발 글자는 판이 다 끝난 뒤 센다 (아래).  `gpu.val_kernel` 을 여기서 불러오면 그 머리가
        # 봇 torch.compile · Triton FMA 합치기를 꺼서 이 기준판의 반올림이 바뀐다 (12-03 실측: 제출본 점수 67.5 -> 72.0)
        run.start_states = out[:G].detach().clone()
        return out

    eng._spawn = paired_spawn
    vec.reset(seed=seed)
    eng._spawn = orig_spawn
    act = torch.zeros(lg.n, dtype=torch.int64, device=dev)

    def step():
        # 한 스텝 전부 (우리 정책 -> 상대 -> 엔진 · 관측 · 보상 -> 첫 판 장부) -- 고정 주소만 읽고 쓴다
        act.index_copy_(0, perm, me.act(vec.pstack.index_select(0, perm)))
        vec._act_in.copy_(act)
        vec._acts = vec._act_in
        vec._step_foe()
        out = vec._body()
        vec._step_post(out)
        _S = vec.eng.S
        _r = torch.sqrt((_S[:, 0, 0] - _S[:, 1, 0]) ** 2 + (_S[:, 0, 1] - _S[:, 1, 1]) ** 2)
        lg.rlast.copy_(torch.where(lg.fin, lg.rlast, _r.to(lg.rlast.dtype)))

    steps = 0
    max_steps = int(t_max / C.DT) + 10
    use_graph = graph and dev.type == "cuda"
    g = None
    # 높은 우선순위 스트림 (VAL_HIPRI=1) -- 학습과 다른 프로세스라 효과 없었다 (11-26 실측 41.3 초 vs 끔 20.0 초), 기본 끔
    hs = (torch.cuda.Stream(device=dev, priority=-1)
          if dev.type == "cuda" and os.environ.get("VAL_HIPRI", "0") != "0" else None)
    if hs is not None:
        hs.wait_stream(torch.cuda.current_stream())
    import contextlib
    with torch.no_grad(), (torch.cuda.stream(hs) if hs is not None else contextlib.nullcontext()):
        while True:
            if g is not None:
                g.replay()
            else:
                step()
                if use_graph and steps >= 2:
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=hs):
                        step()          # 녹화는 실행하지 않는다 -- 상태는 위 eager 한 번만 바뀌었다
            steps += 1
            if PROFILE and g is not None and steps == 20:
                _profile(g, step, None, None, act, vec, lg)
            if steps % 50 == 0 and bool(lg.fin.all()):
                break
            if steps > max_steps:
                break
    torch.cuda.synchronize()
    run.stats = dict(steps=steps, loop_s=time.perf_counter() - t_ready, envs=lg.n)
    # 판 번호마다 출발 글자 (우리 = 좌석 0 기준, `val_kernel.start_code`) -- 12-03 출발별 하이브리드 조합용 (--dump 의 "starts").
    # 판이 다 끝난 뒤라 `gpu.val_kernel` 머리의 설정 변경이 이번 결과에 닿지 않는다
    from gpu.val_kernel import start_code as _sc
    st0 = run.start_states.cpu()
    run.starts = "".join(_sc(st0[e]) for e in range(G))
    res = lg.res.view(nopp, M, G).cpu()
    run.raw = {opps[oj][0]: res[s_].clone() for s_, oj in enumerate(lg.order)}   # 상대 -> (정책, 판): 1 승 / 2 무 / 3 패
    run.raw = {opps[oj][0]: res[s_].clone() for s_, oj in enumerate(lg.order)}   # 상대 -> (정책, 판) 0/1 승/2 무/3 패
    alv = lg.alive.view(nopp, M, G).cpu()
    rl = lg.rlast.view(nopp, M, G).cpu()
    run.rend = {}
    run.alive = {}
    at = {oj: s_ for s_, oj in enumerate(lg.order)}         # 입력 상대 번호 -> 환경 구간
    out = {}
    for i, z in enumerate(mes):
        out[z] = {}
        for j, (name, _s) in enumerate(opps):
            r = res[at[j], i]
            out[z][name] = (int((r == 1).sum()), int((r == 2).sum()), int((r == 3).sum()))
            run.alive[(z, name)] = int(alv[at[j], i].sum())
            a_ = alv[at[j], i]
            run.rend[(z, name)] = float(rl[at[j], i][a_].mean()) if bool(a_.any()) else float("nan")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("me", nargs="+")
    ap.add_argument("--opp", nargs="+", required=True, help="이름=스펙")
    ap.add_argument("--games", type=int, default=6, help="상대마다 판 수 (기본 6 = 출발 3 x 좌석 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-graph", action="store_true", help="CUDA 그래프 없이 (eager, 대조용)")
    ap.add_argument("--alive", action="store_true", help="상대마다 '끝까지 둘 다 생존' 판 수도 찍는다 (도망형 상대 찾기)")
    ap.add_argument("--dump", help="판 단위 결과 (상대 -> (정책, 판)) 를 torch.save 로 -- 새 경로 대조 기준")
    a = ap.parse_args(argv)
    opps = [tuple(o.split("=", 1)) for o in a.opp]
    t0 = time.perf_counter()
    out = run(a.me, opps, a.games, a.device, a.seed, graph=not a.no_graph)
    if a.dump:
        torch.save(dict(raw=run.raw, me=a.me, opps=opps, games=a.games, seed=a.seed, starts=getattr(run, "starts", "")), a.dump)
    for z, rows in out.items():
        print(f"\n== {z}  (상대마다 {a.games} 판, 결정론)", flush=True)
        print(f"  {'상대':<14} {'결판 승률':>9} {'승':>6} {'패':>6} {'무':>6}", flush=True)
        decs = []
        for name, (w, d, l) in rows.items():
            n = w + d + l
            dec = w / (w + l) if w + l else float("nan")
            decs.append((dec if dec == dec else 0.5, name))
            al = getattr(run, "alive", {}).get((z, name))
            print(f"  {name:<14} {dec:>8.1%} {w / n:>6.1%} {l / n:>6.1%} {d / n:>6.1%}   ({w} : {l})"
                  + (f"   끝까지 둘 다 생존 {al}/{n} · 그 판 끝 거리 {getattr(run, 'rend', {}).get((z, name), float('nan')) / 1000:.1f} km"
                     if a.alive and al is not None else ""), flush=True)
        worst = min(decs)
        print(f"  최악 {worst[1]} {worst[0]:.1%}   평균 {sum(x for x, _ in decs) / len(decs):.1%}", flush=True)
    st = getattr(run, "stats", {})
    print(f"\n  GPU {time.perf_counter() - t0:.1f} 초 (환경 {st.get('envs')}, 스텝 {st.get('steps')}, "
          f"판 진행 {st.get('loop_s', 0):.1f} 초)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""GPU 갠틀릿 상주판 -- 검증 루프 (`tools/val_loop.sh`) 기본 경로 (2026-11-26).

    python -m gpu.val_kernel <정책 zip> ... --opp 이름=스펙 ... [--games 64] [--seed S] [--dump f.pt]   # 한 번
    python -m gpu.val_kernel serve <큐 폴더>                                                          # 상주

판 놓기 · 채점 · 출력은 `val_gpu.py` 와 같다 (그쪽이 대조 기준).  다른 점은 **한 번만 하는 일을 한 번만** 하는 것:

* 상대 적재 · 봇 컴파일 · `GpuVec` · CUDA 그래프를 (상대 목록, 개체 수, 판 수) 마다 한 번 만들고, 회차마다
  개체 무게만 제자리로 바꿔 싣는다 (`_reload`).  64 판 한 회차에서 준비가 약 48 초 -> 0 초.
* 그래프 하나에 `CHUNK` 스텝 -- 재생 한 번이 64 판 기준 수백 ms 안 (윈도우 TDR 2 초 아래), 판 확인 동기화도 그만큼 준다.
* 회차 사이 상태는 **처음 리셋 직후 찍은 상태 전부** (`GpuVec` · 리그 · 관측 만들기 · 봇 · 장부의 CUDA 텐서) 로
  되돌린 뒤 그 회차 시드로 리셋한다 -- 첫 회차와 다음 회차가 새 프로세스와 비트 같다 (`--check` 로 확인).

## 상주 큐

`<큐>/req_<이름>.json` = {"zips": [...], "opps": [[이름, 스펙], ...], "games": 64, "seed": S, "out": 출력 txt}
-> 출력 txt (`val_gpu` 와 같은 꼴) + `<out>.games.json` (개체 -> 상대 -> 판별 결과 문자열 "W/D/L", 짝 비교용) +
`<out>.done`.  요청 파일은 지운다.  `<큐>/STOP` 이 생기면 끝낸다.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")   # 컴파일한 원소 연산도 곱 · 합을 따로 (torch 낱 커널과 비트 같게)
from gpu import val_gpu as VG  # 환경 변수 · 경로를 먼저 맞춘다 (val_gpu 머리)

import torch  # noqa: E402
import fused_obs as _FO  # noqa: E402

# 관측 커널 역할 워프 1 개 (판 하나 = 워프 하나의 레인) -- 검증은 관측 6 개 · 봇 · 공유가 같이 돌아 GPU 가 일에 묶인다.  역할마다
# 상태 갱신을 다시 하는 몫이 없어 (라이벌 2,304 · 1,024 · 1,024 · 4,096 판이 4 · 4 · 4 · 2 -> 1) 재생 최소 785 -> 772 µs/스텝.
# 이 프로세스만 (학습은 `roles_for` 기본 그대로).
_FO.ROLE_ENVS = 1

from gpu import script_bots as _SB  # noqa: E402

_SB.COMPILE = False                                       # 봇은 커널 (`val_bots`) -- torch.compile 판을 만들지 않는다

#: 대조용 (`VAL_MLP=torch`) -- 신경망을 `val_mlp` 대신 `val_gpu` 와 같은 fp32 `StackedActor` (TF32 끔) 로.  그 밖 (관측 · 몸통 ·
#: 봇 · 라이벌) 이 느린 경로 `val_gpu` 와 판 단위로 같은지 본다 (`val_mlp` fp16 mma 는 반올림이 달라 판이 갈린다 -- 문서)
TORCH_MLP = os.environ.get("VAL_MLP", "") == "torch"
torch.backends.cuda.matmul.allow_tf32 = not TORCH_MLP   # 신경망은 텐서 코어 (판 단위는 갈려도 개체 점수는 같다 -- 문서)
import torch._inductor.config as _IC  # noqa: E402
_IC.emulate_precision_casts = True                        # fp16 반올림 왕복 (`.to(float16).to(float32)`) 을 지우지 않는다

from my_env_config import TRAIN_T_MAX  # noqa: E402
from gpu import combat as C  # noqa: E402
from gpu import league as LG  # noqa: E402
from gpu.vec import GpuVec  # noqa: E402

#: 그래프 하나에 녹화하는 스텝 수 (64 판 x 개체 4 x 상대 39 ≈ 1 만 환경에서 스텝 약 20 ms -> 재생 약 0.5 초)
CHUNK = int(os.environ.get("VAL_CHUNK", "25"))
CODE = ".WDL"
#: 12-02 스위스 토너먼트: 짝 대결에서 판마다 대회 판정 재료를 기록한다 (`AIRCOMBAT_MATCH_RECORD=1`) -- 첫 판이 끝난 시각 · 그때 체력 · 고도,
#: 좌석마다 도주 시계 (교수님 `arena._flee_step` = `combat._flee` 와 같은 식) 가 처음 30 초를 채운 시각.  도주로 판을 끝내지 않고
#: 기록만 한다 -- 대진 (5 판) 안에서 첫 도주는 봐주고 둘째부터 그 순간 패라는 공식 규칙 (`fleeing.judge`) 은 대진 순서대로 밖에서 적용
#: (봐준 판은 끝까지 날고, 벌받는 판은 채운 순간 끝 -- 그때까지 궤적은 기록 판과 같다)
MATCH_RECORD = os.environ.get("AIRCOMBAT_MATCH_RECORD", "0") == "1"
#: 도망 판정 (스위스 지표, 11-28): 끝 TRACK_K 묶음 (CHUNK 스텝 = 1.25 초씩) 동안 기수 변화 합이 FLEE_DEG 도 안이면 "일직선"
TRACK_K = int(os.environ.get("VAL_TRACK_K", "9"))
FLEE_DEG = float(os.environ.get("VAL_FLEE_DEG", "20"))                                                                       # res 0 아직 / 1 승 / 2 무 / 3 패


def _ours(o) -> bool:
    """저장소 `student/` 안 모듈의 객체인가 (그 안만 따라간다 -- torch 컴파일 객체 · nn.Module 속은 안 본다)."""
    if not hasattr(o, "__dict__") or isinstance(o, (type, torch.nn.Module)):
        return False
    try:
        f = inspect.getfile(type(o))
    except (TypeError, OSError):
        return False
    return Path(f).resolve().is_relative_to(VG._STUDENT)


def _tensors(root) -> dict:
    """`root` 에서 닿는 CUDA 텐서 전부 {경로: 텐서} (같은 저장소는 한 번).  모듈 · 함수는 따라가지 않는다."""
    out, seen_obj, seen_ptr = {}, set(), set()
    stack = [("", root)]
    while stack:
        path, o = stack.pop()
        if isinstance(o, torch.Tensor):
            if o.is_cuda and o.numel():
                key = (o.untyped_storage().data_ptr(), o.storage_offset(), tuple(o.shape), tuple(o.stride()))
                if key not in seen_ptr:
                    seen_ptr.add(key)
                    out[path] = o
            continue
        if o is None or isinstance(o, (int, float, str, bool, bytes)) or id(o) in seen_obj:
            continue
        seen_obj.add(id(o))
        if isinstance(o, dict):
            stack.extend((f"{path}[{k!r}]", v) for k, v in o.items())
        elif isinstance(o, (list, tuple)):
            stack.extend((f"{path}[{i}]", v) for i, v in enumerate(o))
        elif o is root or _ours(o):           # 뿌리 (갠틀릿) 는 늘 -- `-m gpu.val_kernel` 로 돌면 그 클래스가 __main__ 이다
            stack.extend((f"{path}.{k}", v) for k, v in vars(o).items())
    return out


class _Proxy:
    """`FusedObs` 대신 -- 부르기만 `call` 로, 나머지 (note_action 등) 는 원래 것."""

    def __init__(self, inner, call):
        self._inner, self._call = inner, call

    def __call__(self, *a, **k):
        return self._call(*a, **k)

    def __getattr__(self, k):
        return getattr(self._inner, k)


class Gauntlet:
    """상대 목록 · 개체 수 · 판 수가 정해진 갠틀릿 한 벌.  `run(zips, seed)` 를 여러 번 부른다."""

    def __init__(self, mes: list[str], opps: list[tuple[str, str]], games: int, device="cuda",
                 t_max: float = TRAIN_T_MAX, pair: bool = False):
        dev = self.device = torch.device(device)
        M, G = len(mes), int(games)
        if G % 2:
            raise ValueError(f"--games 는 짝수 (출발 x 좌석 2) -- {G}")
        self.M, self.G, self.opps = M, G, list(opps)
        #: 짝 대결 (11-28 스위스): 개체 i 는 상대 i 하고만 G 판 -- 환경 = 상대 수 x G (곱 전부가 아니라 대각선만)
        self.pair = bool(pair)
        if self.pair and M != len(opps):
            raise ValueError("짝 대결은 개체 수 = 상대 수")
        loaded = [VG._load_sd(z) for z in mes]
        self.run_v = loaded[0][1]
        self.sig = VG._sig(*loaded[0])
        self._check(loaded)
        block = G if self.pair else M * G
        import my_network as _N
        _bv = _N.base_version(self.run_v)          # 판 10 = 판 9 관측 x 4 겹 (우리 개체 입력만 `pstack`)
        lg = self.lg = VG.ValLeague(opps, block, dev, _bv)
        vec = self.vec = GpuVec(lg.n, device=device, t_max=t_max, seed=0, league=lg, log_envs=0, bootstrap=False,
                                replay_env=None, obs_version=_bv,
                                obs_stack=_N.frame_stack(self.run_v) if self.run_v == 10 else 1,
                                obs_gap=_N.frame_gap(self.run_v))
        nopp = self.nopp = lg.seats
        self.me = VG._Group([sd for sd, _v in loaded], 0, nopp * G, dev, own=True)
        if self.pair:
            at = {oj: s for s, oj in enumerate(lg.order)}
            self.perm = torch.cat([torch.arange(at[i] * G, (at[i] + 1) * G) for i in range(M)]).to(dev)
        else:
            self.perm = torch.cat([torch.arange(j * block + i * G, j * block + (i + 1) * G)
                                   for i in range(M) for j in range(nopp)]).to(dev)
        self.Mrow = G if self.pair else nopp * G
        self.gidx = torch.arange(lg.n, device=dev) % G
        self.act = torch.zeros(lg.n, dtype=torch.int64, device=dev)
        self.max_steps = int(t_max / C.DT) + 10
        self.side_head: list = []                 # 곁 스트림 -- 스텝 머리 라이벌 칸 복사 (`_step`)
        self.side_note: list = []                 # 라이벌 note_action (신경망 뒤)
        self.side_early: list = []                # 물리 뒤 상대 쪽 일 (`_early`)
        self._in_step = False
        self._obs_need()
        # ace 좌석 델타는 스텝 머리 (`_step`) 가 d 에 쓴다 -- 몸통의 그래프 안 ace 덮기 (`_ace_graph`) 와 같은 값.
        # ace 상대가 없으면 전 판 ace 델타 (torch 연산 약 150 개) 를 안 낸다.
        vec._ace_graph = False
        from gpu import val_cuda as VC
        self.kernels = VC.install(vec, lg)        # torch 낱 연산 묶음 -> CUDA 커널 (비트 같음, `python -m gpu.val_cuda`)
        self._mlp_setup()                         # 공유 관측 버퍼는 커널 판 것을 읽는다 (install 뒤)
        self._foe_fork()
        self._split_rivals()
        from gpu import val_bots as VB
        self.bots = {lo: (VB.TorchBot(a) if getattr(a, "name", "") == "bt5" else VB.BotKernel(a)) for kind, lo, hi, a, b in lg.spans if kind == "bot"}   # 봇 한 스텝 = 커널 하나
        vec._accumulate = lambda *a, **k: None    # 판 장부 (학습 기록용) -- 검증은 `lg.res` · `alive` · `rlast` 만 읽는다
        self.rec = None
        if MATCH_RECORD and self.pair:
            n_ = lg.n
            self.rec = dict(finp=torch.zeros(n_, dtype=torch.bool, device=dev),
                            run=torch.zeros(n_, 2, device=dev), gap=torch.zeros(n_, 2, device=dev),
                            fill=torch.full((n_, 2), -1.0, device=dev), et=torch.full((n_,), -1.0, device=dev),
                            eh=torch.zeros(n_, 2, device=dev), ea=torch.zeros(n_, 2, device=dev))
        with torch.no_grad():
            self._reset(0)
            # 검증은 첫 판만 센다 (`lg.fin` 뒤 결과는 안 바뀐다) -- 끝난 판을 새 판으로 다시 놓지 않는다.  스텝마다 도는
            # branchless 리셋 (출발 난수 · where 약 70 연산) 중 살아 있는 판에 닿는 것은 리셋 커널이 모든 기체의 n2norm 을
            # n2 에서 다시 쓰는 줄 하나뿐이라 (`fused_reset`, 빼면 스텝 28 에 판이 갈린다) 빈 마스크로 그 커널만 부른다.
            # 처음 리셋 (`_reset`) 은 `vec.reset` 이라 그대로.
            eng, nomask = vec.eng, torch.zeros(lg.n, dtype=torch.bool, device=dev)
            eng._reset_where = lambda mask, eng=eng, nomask=nomask: eng.dyn.reset(eng.S, nomask)
            # 처음 상태 -- 회차마다 여기로 되돌린다 (무게는 되돌린 뒤 싣는다)
            self.state = _tensors(self)
            self.snap = {k: t.clone() for k, t in self.state.items()}
            for _ in range(3):              # 예열 (컴파일 · cuBLAS 작업 공간) -- 상태는 아래 되돌리기로 지운다
                self._step()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                for _ in range(CHUNK):
                    self._step()
        self.mem = torch.cuda.max_memory_allocated(dev)

    def _check(self, loaded) -> None:
        if any(v != self.run_v for _s, v in loaded):
            raise ValueError(f"평가할 정책의 관측 판이 다르다: {[v for _s, v in loaded]}")
        if any(VG._sig(sd, v) != self.sig for sd, v in loaded):
            raise ValueError("평가할 정책의 구조가 다르다 -- 한 묶음으로 못 돈다")

    def _reset(self, seed: int) -> None:
        eng, n, G, gidx = self.vec.eng, self.lg.n, self.G, self.gidx
        orig = eng._spawn

        # 12-03 (linux-port 에서 가져옴) `VAL_PAIR_SWAP=0` 이면 좌석을 맞바꾸지 않고 출발 G 가지를 그대로 (좌석 0 = 우리가 늘 그 역할).
        # 맞바꾸면 쫓음 출발의 절반이 쫓김이 된다 -- 쫓음 · 쫓김 전용 모델은 이것으로 잰다
        no_swap = os.environ.get("VAL_PAIR_SWAP", "1") == "0"

        def paired_spawn(k):                # val_gpu 와 같다 -- 출발 G/2 가지 x 좌석 2, 모든 상대 · 개체가 같은 출발
            S0 = orig(k)
            if k != n:
                return S0
            if no_swap:
                return S0[gidx]
            base = S0[gidx // 2]
            return torch.where((gidx % 2 == 1).view(-1, 1, 1), base.flip(1), base)
        eng._spawn = paired_spawn
        try:
            self.vec.reset(seed=seed)
        finally:
            eng._spawn = orig
        # 판마다 출발 종류 (12-02 사용자 "검증도 스폰별로 승률") -- 판 번호 = 환경 번호 % G, 좌석 0 (우리) 기준
        S0 = self.vec.eng.S[:G].double().cpu().numpy()
        self.start_codes = "".join(start_code(S0[i]) for i in range(min(G, S0.shape[0])))
        self._early(self.vec.eng.S)               # 첫 스텝 머리가 읽는 상대 쪽 일 (스텝 안에서는 `_body` 가 띄운다)
        for st in self.side_early:
            torch.cuda.current_stream().wait_stream(st)

    def _obs_need(self) -> None:
        """판 9 실행: 우리 · 상대 좌석 관측 커널은 판 9 가 모으는 칸만 낸다 (`obs_v9` 의 옮기는 칸 · 명령 오차 · 행동
        이력).  나머지 판 8 칸은 계산째 빠진다 -- 쓰는 칸 · 관측 상태는 비트 그대로."""
        vec = self.vec
        if not getattr(vec, "v9", False):
            return
        from gpu import obs_v9 as GO9
        import fused_obs as _FO
        need = sorted(set(vec.obs._src.tolist()) | {GO9._I8["cmd_heading_err"]}
                      | set(range(GO9._HIST0, GO9._HIST0 + 2 * GO9.M9.V2.HIST_LEN)))
        vec._fo = _FO.FusedObs(vec.obs, need=need)
        if vec._ffo is not None:
            vec._ffo = _FO.FusedObs(vec.foe_obs, need=need)

    def _mlp_setup(self) -> None:
        """신경망 전부 (우리 개체 M + 정책 상대 전부) 를 `val_mlp.MLPBatch` 하나로 -- 층마다 커널 한 번."""
        from gpu import val_mlp as VM
        import my_network as N
        vec, lg, dev = self.vec, self.lg, self.device
        n = lg.n
        tab = torch.stack([t.to(torch.float32) for t in C.decode_action(torch.arange(N.ACT.N, device=dev))], -1)
        self.d = torch.zeros(n, 3, device=dev)
        self.fidx = torch.full((n,), int(N.ACT.NOOP), dtype=torch.int64, device=dev)
        #: 격자가 묶음 커널 마지막 층 타일 (`val_mlp.BN_O`) 보다 넓으면 (11-30 촘촘균등 1,089 칸) 신경망은 torch 경로
        #: (`VAL_MLP=torch` 와 같은 `_torch_nets`) -- 상대도 이 격자로 옮겨 앉아 같은 폭이다
        self.torch_mlp = TORCH_MLP or int(N.ACT.N) > int(VM.BN_O)
        if self.torch_mlp:
            self.me_nets, self.me_x, self.mlp, self.opp_nets = [], None, None, []
            # 공유 정책 상대의 관측 버퍼 (스텝 머리 `_early` 가 채운다) 만 -- 신경망은 `_torch_nets`
            self.share_obs = [(b, lo, hi, b(vec.eng.S, vec.foe_stack[lo:hi]))
                              for kind, lo, hi, a, b in lg.spans if kind == "share"]
            return
        mb = self.mlp = VM.MLPBatch(dev, tab, int(N.ACT.NOOP), N.CONT_SCALE)
        if self.me.cont:
            raise ValueError("연속 정책 개체는 아직 없다")
        Mrow = self.Mrow
        if vec.stack.dtype != torch.float32 or vec.foe_stack.dtype != torch.float32:
            raise TypeError("관측 스택은 fp32")
        self.me_nets = [VM.Net(self.me.actor, i, dev) for i in range(self.M)]
        # 우리 스택의 특권 칸이 가운데 (판 5 ~ 8) 면 정책이 받는 칸을 스텝 머리에서 골라 모은다 (`val_gpu._Group.cols`)
        cols = self.me.cols
        self.me_x = None if cols is None else torch.zeros(n, cols.numel(), device=dev)
        xs = vec.pstack if self.me_x is None else self.me_x
        for i, net in enumerate(self.me_nets):
            sl = self.perm[i * Mrow:(i + 1) * Mrow]
            mb.add(net, xs, xs.shape[1], Mrow, xmap=sl, mode=0, oidx=self.act, omap=sl)
        fs = vec.foe_stack
        self.opp_nets = []                        # (묶음, 그 안 번호, Net) -- 상대 무게 갈아 끼우기 (`reload_opps`)
        for lo, hi, b, groups in lg.qspans:
            for g in groups:
                for t in range(g.k):
                    r0 = g.lo + t * g.m
                    if b is None:
                        x, ld = fs[r0:], fs.shape[1]
                    else:
                        x, ld = b.out[r0 - lo:], b.out.shape[1]
                    net = VM.Net(g.actor, t, dev)
                    self.opp_nets.append((g, t, net))
                    mb.add(net, x, ld, g.m, mode=1, oidx=self.fidx[r0:], od=self.d[r0:])
        # 공유 정책 상대 (linear · relu) 도 같은 층 커널에 -- 입력은 공유 관측 버퍼 (스텝 머리에서 채운다)
        self.share_obs = []
        for kind, lo, hi, a, b in lg.spans:
            if kind != "share":
                continue
            x = b(vec.eng.S, vec.foe_stack[lo:hi])
            self.share_obs.append((b, lo, hi, x))
            mb.add(VM.ShareNet(a, dev, tab), x, x.shape[1], hi - lo, mode=1, oidx=self.fidx[lo:], od=self.d[lo:])
        mb.build()

    def _step(self) -> None:
        vec, lg = self.vec, self.lg
        S, fs = vec.eng.S, vec.foe_stack
        # 상대 쪽 (`ValLeague.foe_deltas` 와 같은 값) -- 관측 만들기 -> 신경망 전부 한 번 -> 행동 기록
        if vec._ace_graph:
            vec._refresh_ace()
        # 라이벌 관측 · 공유 관측은 서로 안 닿는다 -- 곁 스트림에 하나씩 (관측 커널은 판 수가 적어도 한 번 ~0.1 ms 라
        # 차례로 돌면 그 합이 든다, 그래프에선 갈래가 같이 돈다).  쓰는 버퍼 · 순서가 같아 값은 그대로.
        # 라이벌 관측 커널 · 공유 관측 · 봇은 지난 스텝 `_body` 안 (우리 관측 자리, `_early`) 에서 곁 스트림으로 이미
        # 돌았다.  여기서는 실행 상대 관측 칸 복사 · 판 4 이상 특권 칸 (`_fill_ext`) 만 -- 쓰는 열이 관측 커널과 겹치지
        # 않는다 (`_split_rivals` 확인).
        cur = torch.cuda.current_stream()
        jobs = [(lambda b=b, lo=lo, hi=hi: self._rival_head(b, S, fs[lo:hi])) for lo, hi, b, _g in lg.qspans
                if b is not None]
        self._fork(jobs, self.side_head)
        if self.torch_mlp:
            self._torch_nets()
        else:
            if self.me_x is not None:
                torch.index_select(vec.pstack, 1, self.me.cols, out=self.me_x)
            self.mlp.run()
        # 라이벌 관측 상태의 행동 기록 -- 읽는 것은 다음 라이벌 관측 (`_early` 가 이 곁 스트림을 기다린다) 뿐이라 여기서 안 합친다
        self._fork([(lambda b=b, lo=lo, hi=hi: b.note_action(self.fidx[lo:hi])) for lo, hi, b, _g in lg.qspans
                    if b is not None], self.side_note, join=False)
        d = self.d
        for kind, lo, hi, a, b in lg.spans:
            if kind not in ("bot", "share"):
                raise ValueError(f"모르는 좌석 종류 {kind}")
        if not vec._ace_graph:
            for s in lg._ace_seats:
                lo, hi = s * lg.block, (s + 1) * lg.block
                d[lo:hi] = C.ace_deltas(S[lo:hi])[:, 1].to(S.dtype)
        pre = vec.__dict__.get("_val_pre")
        if pre is not None:                         # 복사 셋 · 칸 번호 · 엔진 입력 쌓기를 커널 하나로 (`val_cuda.val_pre`)
            pre(self.act, d)
        else:                                       # ace 좌석 -- `_body` 머리가 `_foe_del_in` 을 고친 뒤 쌓는다
            vec._foe_del_in.copy_(d)
            vec._foe_act_in.copy_(vec._deltas_to_index(d))
            vec._act_in.copy_(self.act)
        vec._facts = vec._foe_act_in if vec.foe_obs is not None else vec._minus1
        vec._acts = vec._act_in
        self._in_step = True
        try:
            out = vec._body()
            vec._step_post(out)
            if self.rec is not None:
                self._record(out)
        finally:
            self._in_step = False
        for st in self.side_early:                  # 곁 스트림은 스텝마다 다시 합친다 (그래프 캡처 규약)
            cur.wait_stream(st)

    def _record(self, out) -> None:
        """`MATCH_RECORD` -- 이번 스텝 뒤 (그래프 안, 제자리만).  첫 판이 이번에 끝났으면 시각 · 체력 · 고도를, 아직 날던 판은
        좌석마다 도주 시계를 한 스텝 (`combat._flee` 와 같은 식 · 순서) 굴리고 처음 30 초를 채운 시각을 남긴다."""
        r, lg = self.rec, self.lg
        if isinstance(out, dict) and "info" in out:          # torch 몸통 -- 리셋 전 값
            info = out["info"]
            S, h, t = info["S_final"], info["health"], info["t"]
        else:                                                # 커널 몸통 -- 끝난 판도 리셋하지 않는다
            eng = self.vec.eng
            S, h, t = eng.S, eng.health, eng.t
        live0 = ~r["finp"]
        now = lg.fin
        first = now & live0
        f32 = torch.float32
        dx = (S[:, 1, C.IX] - S[:, 0, C.IX]).to(f32)
        dy = (S[:, 1, C.IY] - S[:, 0, C.IY]).to(f32)
        dz = (S[:, 1, C.IH] - S[:, 0, C.IH]).to(f32)
        rr = torch.sqrt(dx * dx + dy * dy + dz * dz)
        rdot = (dx * (S[:, 1, C.IVX] - S[:, 0, C.IVX]).to(f32) + dy * (S[:, 1, C.IVY] - S[:, 0, C.IVY]).to(f32)
                + dz * (S[:, 1, C.IVZ] - S[:, 0, C.IVZ]).to(f32)) / rr.clamp_min(1e-6)
        c0 = (dx * torch.sin(S[:, 0, C.IPSI]).to(f32) + dy * torch.cos(S[:, 0, C.IPSI]).to(f32)
              + dz * torch.sin(S[:, 0, C.ITHETA]).to(f32))
        c1 = -(dx * torch.sin(S[:, 1, C.IPSI]).to(f32) + dy * torch.cos(S[:, 1, C.IPSI]).to(f32)
               + dz * torch.sin(S[:, 1, C.ITHETA]).to(f32))
        far = (rr > C.FLEE_RANGE_M) & (rdot > 0.0)
        on = torch.stack([far & (c0 < 0.0) & (c1 > 0.0), far & (c1 < 0.0) & (c0 > 0.0)], 1)
        run, gap = r["run"], r["gap"]
        was = run > 0.0
        nrun = torch.where(on, run + gap + C.DT, run)
        ngap = torch.where(on, torch.zeros_like(gap), torch.where(was, gap + C.DT, torch.zeros_like(gap)))
        broke = (~on) & (ngap > C.FLEE_GRACE_S)
        nrun = torch.where(broke, torch.zeros_like(nrun), nrun)
        ngap = torch.where(broke, torch.zeros_like(ngap), ngap)
        lv = live0.view(-1, 1)
        run.copy_(torch.where(lv, nrun, run))
        gap.copy_(torch.where(lv, ngap, gap))
        tt = t.to(f32).view(-1, 1).expand(-1, 2)
        filled = (run >= C.FLEE_TIME_S - 1e-4) & lv & (~now).view(-1, 1) & (r["fill"] < 0.0)
        r["fill"].copy_(torch.where(filled, tt, r["fill"]))
        r["et"].copy_(torch.where(first, t.to(f32), r["et"]))
        r["eh"].copy_(torch.where(first.view(-1, 1), h.to(f32), r["eh"]))
        r["ea"].copy_(torch.where(first.view(-1, 1), (S[:, :, C.IH] / 0.3048).to(f32), r["ea"]))
        r["finp"].copy_(now)

    def _torch_nets(self) -> None:
        """`VAL_MLP=torch` -- `val_gpu.run` 의 `me.act` · `ValLeague.foe_deltas` 신경망 줄 그대로 (입력은 이미 만든 버퍼)."""
        import my_network as N
        vec, lg, d = self.vec, self.lg, self.d
        S = vec.eng.S
        self.act.index_copy_(0, self.perm, self.me.act(vec.pstack.index_select(0, self.perm)))
        fs = vec.foe_stack
        for lo, hi, b, groups in lg.qspans:
            x = fs[lo:hi] if b is None else b.out
            for g in groups:
                out = g.act(x[g.lo - lo:g.hi - lo])
                if g.cont:
                    d[g.lo:g.hi, 0] = (out[:, 0] * N.CONT_SCALE[0]).to(S.dtype)
                    d[g.lo:g.hi, 1] = (out[:, 1] * N.CONT_SCALE[1]).to(S.dtype)
                    self.fidx[g.lo:g.hi] = int(N.ACT.NOOP)
                else:
                    dpsi, dv, ix = g.decode(out)
                    d[g.lo:g.hi, 0] = dpsi.to(S.dtype)
                    d[g.lo:g.hi, 1] = dv.to(S.dtype)
                    self.fidx[g.lo:g.hi] = ix
        for (b, lo, hi, x), (kind, lo2, hi2, a, _b) in zip(self.share_obs, [s for s in lg.spans if s[0] == "share"]):
            ar = a.act_rows(x)
            if getattr(a, "continuous", False) and a.last_d is not None:
                d[lo:hi] = a.last_d.to(S.dtype)
            else:
                dpsi, dv = C.decode_action(ar)
                d[lo:hi, 0] = dpsi.to(S.dtype)
                d[lo:hi, 1] = dv.to(S.dtype)

    def _fork(self, jobs: list, pool: list, join: bool = True) -> None:
        """일 하나 = 곁 스트림 하나 (지금 스트림 뒤에 시작, `join` 이면 끝에 지금 스트림이 기다린다)."""
        cur = torch.cuda.current_stream()
        while len(pool) < len(jobs):
            pool.append(torch.cuda.Stream(self.device))
        for job, st in zip(jobs, pool):
            st.wait_stream(cur)
            with torch.cuda.stream(st):
                job()
        if join:
            for st in pool[:len(jobs)]:
                cur.wait_stream(st)

    def _early(self, S) -> None:
        """물리 뒤 상태 `S` 만 읽는 상대 쪽 일 -- 라이벌 관측 커널 (`rival_obs` 의 `fo` 부분), 공유 관측, 봇 -- 을
        곁 스트림에서 띄운다 (다음 스텝 머리에서 쓰는 값).  우리 관측 사슬 (관측 -> 판 9 조립 -> 상대 좌석) 과 같이 돈다.
        각 일이 읽고 쓰는 것: 라이벌 관측 상태 · 그 출력 열 / 공유 관측 버퍼 / 봇 상태 · d 의 봇 행 -- 우리 사슬과 안 닿는다.
        라이벌 관측 상태는 이번 스텝 `note_action` (곁 스트림 `side_note`) 뒤라 같은 스트림에서 이어 간다."""
        vec, lg = self.vec, self.lg
        cur = torch.cuda.current_stream()
        fs, ns, d = vec.foe_stack, vec.eng.n_step, self.d
        jobs = [(lambda b=b, lo=lo, hi=hi: self._rival_obs(b, S, lo, hi)) for lo, hi, b, _g in lg.qspans
                if b is not None and b.fo is not None]
        jobs += [(lambda b=b, lo=lo, hi=hi, x=x: self._share(b, S, fs[lo:hi], x)) for b, lo, hi, x in self.share_obs]
        jobs += [(lambda lo=lo, hi=hi: self.bots[lo].step(S[lo:hi], ns[lo:hi], d[lo:hi]))
                 for kind, lo, hi, a, b in lg.spans if kind == "bot"]
        while len(self.side_early) < len(jobs):
            self.side_early.append(torch.cuda.Stream(self.device))
        for st in self.side_note:
            cur.wait_stream(st)
        for job, st in zip(jobs, self.side_early):
            st.wait_stream(cur)
            with torch.cuda.stream(st):
                job()

    def _rival_obs(self, b, S, lo, hi) -> None:
        """`RivalObs.__call__` 의 관측 커널 부분 (같은 입력 · 같은 출력 열).  스텝 안에서는 뒤집은 S · 새 판 표시를
        물리 뒤 커널 (`val_cuda.val_step`) 이 낸 것으로 읽는다 (`S.flip(1)` · `t == 0` 과 같은 값)."""
        flip = self.vec.__dict__.get("_val_flip") if self._in_step else None
        if flip is not None:
            Sf, newm = flip()
            Sx, new = (Sf if b.side else S)[lo:hi], newm[lo:hi]
        else:
            Sx, new = S[lo:hi], self.vec.eng.t[lo:hi] == 0
            Sx = Sx.flip(1) if b.side else Sx
        b.fo(Sx, done=new, out=b.out, round16=b.round16)

    def _rival_head(self, b, S, foe_stack):
        """`RivalObs.__call__` 의 나머지 -- 실행 상대 관측 칸 복사 (+ 관측 커널이 없으면 관측 전부) · 특권 칸."""
        if b.fo is None:
            return b(S, foe_stack)
        out = b.out
        for a, e, c in b.copy:
            out[:, c:c + (e - a)].copy_(foe_stack[:, a:e])
        if b.fb is not None:
            lo, hi = b.lo, b.hi
            ext = b._fill_ext
            b._fill_ext(S[lo:hi], None if getattr(ext, "no_new", False) else self.vec.eng.t[lo:hi] == 0)
        return out

    def _split_rivals(self) -> None:
        """라이벌 관측을 둘로 나눠도 (`_early` · `_rival_head`) 값이 같은지 -- 관측 커널이 쓰는 열과 복사 · 특권 열이
        안 겹쳐야 한다."""
        for lo, hi, b, _g in self.lg.qspans:
            if b is None or b.fo is None:
                continue
            kern = set(range(int(b.fo.dim)))
            other = set()
            for a, e, c in b.copy:
                other |= set(range(c, c + (e - a)))
            if b.fb is not None:
                from gpu import rival_obs as RO
                N, q = b._N, b.q
                b0 = RO.foe_width(q) - (N.priv_dim(q) if q == 4 else N.EXTRA_DIMS[q])
                other |= set(range(b0, int(b.out.shape[1])))
            if kern & other:
                raise ValueError(f"라이벌 관측 열이 겹친다 ({lo}:{hi})")

    def _foe_fork(self) -> None:
        """우리 관측 커널 앞에 `_early` (라이벌 관측 · 공유 관측 · 봇을 곁 스트림에) 를 끼운다 -- 스텝 안에서만.
        상대 좌석 관측 · 조립을 곁 스트림에서 같이 돌리는 것은 검증 스텝 몸통 (`val_cuda._install_body`) 이 한다."""
        vec = self.vec
        if vec._fo is None:
            raise ValueError("검증은 융합 관측 (`fused_obs`) 경로만")
        fo0 = vec._fo

        def own0(S, done=None, **kw):
            if self._in_step:
                self._early(S)
            return fo0(S, done=done, **kw)
        vec._fo = _Proxy(fo0, own0)

    @staticmethod
    def _share(b, S, f, x) -> None:
        if b(S, f).data_ptr() != x.data_ptr():
            raise RuntimeError("공유 관측 버퍼가 움직였다")

    def reload_opps(self, opps: list) -> None:
        """`run` 이 처음 상태 되돌리기 (무게 포함) 뒤에 건다."""
        self._pending_opps = [tuple(o) for o in opps]
        self.opps = list(self._pending_opps)
        self.lg.opps = [self.opps[j] for j in self.lg.order]

    def _apply_opps(self, opps: list) -> None:
        """상대 무게를 그래프가 읽는 텐서에 제자리로 (11-28 스위스: 같은 구조면 갠틀릿을 다시 뜨지 않는다).
        좌석 s 의 새 상대 = opps[lg.order[s]] -- 구조 (관측 판 · 망 모양) 가 좌석마다 같아야 한다."""
        lg = self.lg
        B = lg.block
        seat_sd = {}
        for s, j in enumerate(lg.order):
            sd, v = VG._load_sd(opps[j][1])
            if VG._sig(sd, v) != lg._meta[s][1]:
                raise ValueError("상대 구조가 그래프를 뜬 상대와 다르다")
            seat_sd[s] = sd
        done = set()
        for g, t, net in self.opp_nets:
            if id(g) not in done:
                s0 = g.lo // B
                new = LG.StackedActor(self.device)
                new.load([seat_sd[s0 + k] for k in range(g.k)])
                a = g.actor
                for dst, src in zip([*a.W, *a.b, a.shift, a.scale, a.log_std], [*new.W, *new.b, new.shift, new.scale, new.log_std]):
                    if dst is not None:
                        dst.copy_(src)
                g._new = new
                done.add(id(g))
            net.load_from(g._new, t)

    def _reload(self, sds: list) -> None:
        """개체 무게를 그래프가 읽는 텐서에 제자리로."""
        new = LG.StackedActor(self.device)
        new.load(sds)
        a = self.me.actor
        for dst, src in zip([*a.W, *a.b, a.shift, a.scale, a.log_std], [*new.W, *new.b, new.shift, new.scale, new.log_std]):
            if (dst is None) != (src is None) or dst is not None and dst.shape != src.shape:
                raise ValueError("개체 무게 모양이 그래프를 뜬 개체와 다르다")
            if dst is not None:
                dst.copy_(src)
        for i, net in enumerate(self.me_nets):
            net.load_from(new, i)

    @torch.no_grad()
    def run(self, mes: list[str], seed: int) -> dict:
        """돌려주는 것 {zip: {상대: (승, 무, 패)}},  `self.raw` = {상대: (개체, 판) int8}."""
        loaded = [VG._load_sd(z) for z in mes]
        if len(loaded) != self.M:
            raise ValueError("개체 수가 다르다")
        self._check(loaded)
        t0 = time.perf_counter()
        for k, t in self.state.items():
            t.copy_(self.snap[k])
        self._reload([sd for sd, _v in loaded])
        if getattr(self, "_pending_opps", None) is not None:
            self._apply_opps(self._pending_opps)
        self._reset(seed)
        steps = 0
        # 판 끝 궤적 기록 (11-28 스위스 지표: 교수님 도망 판정 "끝부분이 일직선으로 쭉 가다 끝나면 도망") --
        # 회차 묶음 (CHUNK 스텝) 마다 아직 안 끝난 판의 두 기체 기수 · 고도 · 체력을 고리 버퍼에.  끝난 판은 마지막 값이 남는다
        S = self.vec.eng.S
        KR = TRACK_K
        ring = torch.zeros((KR,) + S.shape[:2], device=S.device, dtype=S.dtype) if self.pair else None
        kr = 0
        if ring is not None:
            hp_end = self.vec.eng.health.clone(); alt_end = S[:, :, 2].clone()
            # 12-02 판이 끝난 스텝 (묶음 단위) -- 시간 전에 둘 다 살아서 끝난 판 = 도주 실격 (`AIRCOMBAT_FLEE_LOSS` · `_FOE_FLEE_WIN`)
            t_end = torch.full((self.lg.n,), 1 << 30, dtype=torch.int64, device=S.device)
        while steps <= self.max_steps:
            self.graph.replay()
            steps += CHUNK
            if ring is not None:
                live = ~self.lg.fin
                ring[kr % KR] = torch.where(live.view(-1, 1), S[:, :, 5], ring[(kr - 1) % KR])
                kr += 1
                # 끝난 판은 끝나기 전 마지막 묶음 값 (끝난 뒤에도 기체는 계속 난다)
                upd = live
                hp_end = torch.where(upd.view(-1, 1), self.vec.eng.health, hp_end)
                alt_end = torch.where(upd.view(-1, 1), S[:, :, 2], alt_end)
                self._prev_live = live.clone()
                t_end = torch.where(self.lg.fin & (t_end == (1 << 30)), torch.full_like(t_end, steps), t_end)
            if steps % 50 < CHUNK and bool(self.lg.fin.all()):
                break
        torch.cuda.synchronize()
        self.stats = dict(steps=steps, loop_s=time.perf_counter() - t0, envs=self.lg.n)
        lg = self.lg
        if self.pair:
            res = lg.res.view(self.nopp, self.G).cpu()
            at = {oj: s for s, oj in enumerate(lg.order)}
            self.raw = {}; self.alive = {}
            out = {}
            self.pair_games = {}
            # 판마다: 결과 (W/D/L) + 끝 종류 (K 격추 · T 시간초과 · Q 고도 실격 · F 도주 실격 (시간 전에 둘 다 살아서 끝남)) + 도망 (우리 · 상대 0/1: 끝 TRACK_K 묶음 동안
            # 기수 변화가 FLEE_DEG 도 안) + 체력 (우리 · 상대 두 자리 0~99)
            dpsi = torch.remainder(ring - ring.roll(1, 0) + math.pi, 2 * math.pi) - math.pi
            turn = dpsi[1:].abs().sum(0) if kr >= KR else torch.full(S.shape[:2], 9.0, device=S.device)   # (n, 2) rad
            straight = (turn < math.radians(FLEE_DEG)).cpu()
            self._prev_live = None
            alt_ft = (alt_end / 0.3048).cpu()
            hp = hp_end.cpu()
            alive = lg.alive.cpu()
            band = (alt_ft - C.ALT_REF_FT).abs() > C.ALT_BAND_FT - 150.0   # 마지막 기록이 끝 1.25 초 전이라 띠 근처면 실격으로
            early = (t_end < self.max_steps - 10 - 2 * CHUNK).cpu()
            for i, z in enumerate(mes):
                s0 = at[i]; r = res[s0]; name = self.opps[i][0]
                out[z] = {name: (int((r == 1).sum()), int((r == 2).sum()), int((r == 3).sum()))}
                gs = []
                for g in range(self.G):
                    e = s0 * self.G + g
                    kind = "Q" if bool(band[e].any()) else (("F" if bool(early[e]) else "T") if bool(alive[e]) else "K")
                    gs.append(CODE[int(r[g])] + kind + str(int(straight[e, 0])) + str(int(straight[e, 1]))
                              + f"{min(99, int(hp[e, 0] * 100)):02d}{min(99, int(hp[e, 1] * 100)):02d}")
                self.pair_games[f"{i}"] = gs
            if self.rec is not None:
                # 판마다 [끝 까닭 K 격추 · Q 고도 · T 시간, 결과 (좌석 0 기준 W/L/D), 끝 시각, 체력 0 · 1, 도주 채운 시각 0 · 1 (-1 없음)]
                et, eh, ea, fl = (self.rec[k].cpu() for k in ("et", "eh", "ea", "fill"))
                tol, tmax = C.MUTUAL_HEALTH_TOL, self.max_steps - 10
                self.pair_rec = {}
                for i, z in enumerate(mes):
                    s0 = at[i]; rows = []
                    for g in range(self.G):
                        e = s0 * self.G + g
                        h0, h1 = float(eh[e, 0]), float(eh[e, 1])
                        d0, d1 = h0 <= 0.0, h1 <= 0.0
                        o0 = abs(float(ea[e, 0]) - C.ALT_REF_FT) > C.ALT_BAND_FT if C.ALT_BAND_FT else False
                        o1 = abs(float(ea[e, 1]) - C.ALT_REF_FT) > C.ALT_BAND_FT if C.ALT_BAND_FT else False
                        if float(et[e]) < 0:
                            why, res_ = "?", "D"
                        elif d0 or d1:
                            why = "K"
                            res_ = ("D" if (d0 and d1) or (d0 and h1 <= tol) or (d1 and h0 <= tol) else ("L" if d0 else "W"))
                        elif o0 or o1:
                            why, res_ = "Q", ("D" if o0 and o1 else ("L" if o0 else "W"))
                        else:
                            why = "T"
                            res_ = "W" if h0 > h1 else ("L" if h0 < h1 else "D")
                        rows.append([why, res_, round(float(et[e]), 2), round(h0, 4), round(h1, 4),
                                     round(float(fl[e, 0]), 2), round(float(fl[e, 1]), 2)])
                    self.pair_rec[f"{i}"] = rows
            return out
        res = lg.res.view(self.nopp, self.M, self.G).cpu()
        at = {oj: s for s, oj in enumerate(lg.order)}
        self.raw = {self.opps[oj][0]: res[s].clone() for s, oj in enumerate(lg.order)}
        alv = lg.alive.view(self.nopp, self.M, self.G).cpu()
        self.alive = {}
        #: 판별 끝 종류 (12-03, `ends_json`) -- K = 누군가 격추 (판 끝에 둘 중 하나 체력 0), J = 둘 다 살아서 끝 (체력 판정 · 도주 · 고도 실격 · 시간 무)
        self.ends = {}
        out = {}
        for i, z in enumerate(mes):
            out[z] = {}
            for j, (name, _s) in enumerate(self.opps):
                r = res[at[j], i]
                out[z][name] = (int((r == 1).sum()), int((r == 2).sum()), int((r == 3).sum()))
                self.alive[(z, name)] = int(alv[at[j], i].sum())
                self.ends.setdefault(z, {})[name] = "".join("J" if bool(a) else "K" for a in alv[at[j], i])
        return out


def table(out: dict, games: int) -> str:
    """`val_gpu.main` 과 같은 표 (`val_loop.sh` 파서가 읽는 꼴)."""
    L = []
    for z, rows in out.items():
        L.append(f"\n== {z}  (상대마다 {games} 판, 결정론)")
        L.append(f"  {'상대':<14} {'결판 승률':>9} {'승':>6} {'패':>6} {'무':>6}")
        decs = []
        for name, (w, d, l) in rows.items():
            n = w + d + l
            dec = w / (w + l) if w + l else float("nan")
            decs.append((dec if dec == dec else 0.5, name))
            L.append(f"  {name:<14} {dec:>8.1%} {w / n:>6.1%} {l / n:>6.1%} {d / n:>6.1%}   ({w} : {l})")
        worst = min(decs)
        L.append(f"  최악 {worst[1]} {worst[0]:.1%}   평균 {sum(x for x, _ in decs) / len(decs):.1%}")
    return "\n".join(L)


#: 출발 종류 글자 (12-02) -- 우리 (좌석 0) 기준.  대회 한 대진의 다섯 판과 같은 뜻 (나란히 = 우리가 서쪽 = 교수님 red 자리)
START_CODES = {"a": "나란히", "b": "나란히 바꿈", "c": "추격 · 우리가 쫓음", "d": "추격 · 우리가 쫓김", "h": "정면", "r": "바둑판"}


def start_code(s) -> str:
    """첫 상태 (2, 9) [x, y, h, phi, theta, psi, vx, vy, vz] -> 출발 글자.  학습 · 검증 출발 (`combat._spawn_from`) 모양으로 가른다."""
    import math as _m
    ox, oy, px, py = float(s[0, 0]), float(s[0, 1]), float(s[1, 0]), float(s[1, 1])
    oh, ph = _m.degrees(float(s[0, 5])) % 360.0, _m.degrees(float(s[1, 5])) % 360.0

    def near(a, b, tol):
        return abs((a - b + 180.0) % 360.0 - 180.0) <= tol
    if abs(oy) < 450 and abs(py) < 450 and ox * px < 0:
        if 550 <= abs(ox) <= 1450 and 550 <= abs(px) <= 1450 and near(oh, 90, 16) and near(ph, 90, 16):
            return "c" if ox < px else "d"
        if 4550 <= abs(ox) <= 5450 and 4550 <= abs(px) <= 5450:
            wh, eh = (oh, ph) if ox < px else (ph, oh)
            if near(wh, 90, 6) and near(eh, 270, 6):
                return "h"
            if near(wh, 0, 16) and near(eh, 180, 16):
                return "a" if ox < px else "b"
    return "r"


def games_json(g: Gauntlet, mes: list[str]) -> dict:
    """개체 번호 순 -> 상대 -> 판별 결과 문자열 (판 번호 = 출발 x 2 + 좌석).  모든 개체가 같은 (상대, 출발, 좌석)."""
    return {z: {name: "".join(CODE[int(c)] for c in r[i]) for name, r in g.raw.items()} for i, z in enumerate(mes)}


#: 상주 서버 GPU 메모리 상한 (MiB) -- 본학습과 GPU 를 나눠 쓴다 (11-26 상주 서버가 회차가 쌓이며 5.4 GB 까지 붙잡아 OOM 직전)
MEM_CAP_MB = int(os.environ.get("VAL_MEM_CAP_MB", "2048"))
CACHE_N = int(os.environ.get("VAL_CACHE_N", "2"))    # 들고 있는 갠틀릿 수 (스위스는 크게)


class Server:
    """갠틀릿을 (상대, 개체 수, 판 수, 구조) 마다 들고 있는다 (둘까지).
    프로세스 상한 `MEM_CAP_MB` (`set_per_process_memory_fraction`), 회차마다 임시 텐서를 놓고 캐싱 할당기 예약을 돌려준다.
    새 갠틀릿을 올릴 때 예약이 상한의 60 % 를 넘으면 들고 있던 것을 먼저 버린다 (개체 4 짜리 하나가 약 1.1 GB)."""

    def __init__(self, device="cuda"):
        self.device = device
        self.cache = {}
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(idx).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, MEM_CAP_MB * 2**20 / total), idx)
        print(f"[val_kernel] GPU 메모리 상한 {MEM_CAP_MB} MiB (전체 {total / 2**20:.0f} MiB, VAL_MEM_CAP_MB)", flush=True)

    def _free(self) -> None:
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _reserved(self) -> float:
        return torch.cuda.memory_reserved(self.device) / 2**20

    def get(self, mes, opps, games, pair=False) -> Gauntlet:
        sd, v = VG._load_sd(mes[0])
        key = (tuple(map(tuple, opps)), len(mes), int(games), VG._sig(sd, v), bool(pair))
        g = self.cache.get(key)
        if g is None and pair and all(not str(o[1]) in VG.BOTS and not str(o[1]).startswith("team:") for o in opps):
            # 짝 대결은 구조 (개체 구조 · 상대마다 구조) 가 같으면 갠틀릿을 다시 쓰고 상대 무게만 갈아 끼운다
            skey = ("구조", tuple(VG._sig(*VG._load_sd(o[1])) for o in opps), len(mes), int(games), VG._sig(sd, v))
            g = self.cache.get(skey)
            if g is not None:
                g.reload_opps(opps)
                return g
            key = skey
        if g is None:
            while self.cache and (len(self.cache) >= CACHE_N or self._reserved() > 0.6 * MEM_CAP_MB):
                self.cache.pop(next(iter(self.cache)))       # 오래된 것부터 버린다
                self._free()
            t = time.perf_counter()
            g = self.cache[key] = Gauntlet(mes, [tuple(o) for o in opps], games, self.device, pair=pair)
            self._free()
            print(f"[val_kernel] 새 갠틀릿 (상대 {len(opps)}, 개체 {len(mes)}, 판 {games}, 환경 {g.lg.n}) "
                  f"{time.perf_counter() - t:.1f} 초, 최대 메모리 {g.mem / 2**20:.0f} MiB, 예약 {self._reserved():.0f} MiB, "
                  f"들고 있는 갠틀릿 {len(self.cache)}", flush=True)
        return g

    def serve(self, q: Path) -> None:
        q.mkdir(parents=True, exist_ok=True)
        (q / "server.pid").write_text(str(os.getpid()))
        print(f"[val_kernel] 상주 {q}", flush=True)
        while not (q / "STOP").exists():
            reqs = sorted(q.glob("req_*.json"), key=lambda p: p.stat().st_mtime)
            if not reqs:
                time.sleep(1.0)
                continue
            rq = reqs[0]
            try:
                r = json.loads(rq.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(0.5)                 # 쓰는 중
                continue
            rq.unlink()
            out = Path(r["out"])
            try:
                t = time.perf_counter()
                g = self.get(r["zips"], r["opps"], r["games"], bool(r.get("pair")))
                res = g.run(r["zips"], int(r["seed"]))
                tmp = out.with_suffix(".tmp")
                tmp.write_text(table(res, r["games"]) + f"\n\n  GPU {time.perf_counter() - t:.1f} 초 "
                               f"(환경 {g.stats['envs']}, 스텝 {g.stats['steps']}, 판 진행 {g.stats['loop_s']:.1f} 초)\n",
                               encoding="utf-8")
                Path(str(out) + ".games.json").write_text(json.dumps(g.pair_games if g.pair else games_json(g, r["zips"]), ensure_ascii=False),
                                                          encoding="utf-8")
                if getattr(g, "pair_rec", None) is not None and g.pair:
                    Path(str(out) + ".rec.json").write_text(json.dumps(g.pair_rec, ensure_ascii=False), encoding="utf-8")
                Path(str(out) + ".starts.json").write_text(json.dumps(dict(starts=getattr(g, "start_codes", ""), codes=START_CODES),
                                                                      ensure_ascii=False), encoding="utf-8")
                if not g.pair and getattr(g, "ends", None):
                    # 12-03 사용자 "잘못 평가하는 부분 근원적으로 없게": 승패만이 아니라 끝 방식 (격추 K / 둘 다 살아 끝 J) 도 판마다
                    Path(str(out) + ".ends.json").write_text(json.dumps(g.ends, ensure_ascii=False), encoding="utf-8")
                tmp.replace(out)
                del res, g
                self._free()                    # 회차 임시 텐서 (무게 적재 · 리셋 · 결과) 예약을 돌려준다
                print(f"[val_kernel] {out.name} {time.perf_counter() - t:.1f} 초, 예약 {self._reserved():.0f} MiB",
                      flush=True)
            except Exception as e:  # noqa: BLE001 -- 요청 하나가 틀려도 상주는 산다
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    self.cache.clear()          # 상한에 걸렸으면 들고 있던 갠틀릿을 다 놓는다 (다음 요청이 새로 만든다)
                g = res = None
                self._free()
                out.write_text(f"오류 {type(e).__name__}: {e}\n", encoding="utf-8")
                print(f"[val_kernel] 오류 {e!r}", flush=True)
            Path(str(out) + ".done").write_text("1")


def compare(raw: dict, ref: dict, mes: list[str], opps: list, games: int) -> str:
    """판 단위 대조 -- 기준과 다른 판 수 / 전체 판 수, 개체 점수 ((승 + 무/2) / 판) 둘."""
    if [Path(z).name for z in ref["me"]] != [Path(z).name for z in mes] or ref["games"] != games:
        raise ValueError("기준의 개체 · 판 수가 다르다")
    names = [o[0] for o in opps]
    if sorted(ref["raw"]) != sorted(names):
        raise ValueError("기준의 상대 목록이 다르다")
    bad = sum(int((raw[k] != ref["raw"][k]).sum()) for k in names)
    tot = sum(raw[k].numel() for k in names)

    def score(rw):
        r = torch.stack([rw[k] for k in names], 1).to(torch.float64)       # (개체, 상대, 판)
        return [100.0 * float(((x == 1).sum() + 0.5 * (x == 2).sum()) / x.numel()) for x in r]
    now, old = score(raw), score(ref["raw"])
    return (f"대조: 다른 판 {bad} / {tot}   점수 지금 {' / '.join(f'{x:.1f}' for x in now)}"
            f"   기준 {' / '.join(f'{x:.1f}' for x in old)}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        Server().serve(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("me", nargs="+")
    ap.add_argument("--opp", nargs="+", required=True, help="이름=스펙")
    ap.add_argument("--games", type=int, default=64, help="상대마다 판 수 (기본 64 = 출발 32 x 좌석 2)")
    ap.add_argument("--seed", type=int, nargs="+", default=[0], help="여러 개면 같은 갠틀릿으로 차례로 (재사용 확인)")
    ap.add_argument("--dump", nargs="*", help="시드마다 판 단위 결과 (val_gpu --dump 와 같은 꼴)")
    ap.add_argument("--ref", nargs="*", help="시드마다 대조 기준 (--dump 꼴, `val_ref/ref64_*.pt`) -- 다른 판 수를 센다")
    a = ap.parse_args(argv)
    opps = [tuple(o.split("=", 1)) for o in a.opp]
    t0 = time.perf_counter()
    g = Gauntlet(a.me, opps, a.games)
    print(f"  준비 {time.perf_counter() - t0:.1f} 초, 최대 메모리 {g.mem / 2**20:.0f} MiB", flush=True)
    for i, s in enumerate(a.seed):
        out = g.run(a.me, s)
        if a.dump:
            torch.save(dict(raw=g.raw, me=a.me, opps=opps, games=a.games, seed=s), a.dump[i])
        print(table(out, a.games), flush=True)
        if a.ref:
            print("  " + compare(g.raw, torch.load(a.ref[i]), a.me, opps, a.games), flush=True)
        print(f"\n  시드 {s}: 판 진행 {g.stats['loop_s']:.1f} 초 (환경 {g.stats['envs']}, 스텝 {g.stats['steps']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

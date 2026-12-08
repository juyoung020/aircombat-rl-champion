"""라이벌 좌석의 관측 -- 어떤 판 실행에서든 어떤 판 라이벌이든 (`league` 1a'' 절, 2026-11-17).

라이벌(판 q)은 **판 q 실행의 상대 좌석이 보던 값**(`gpu/vec.GpuVec.foe_stack`, 폭 `foe_width(q)`)을
먹는다.  실행(판 r)의 상대 관측에 그 칸이 다 있으면 잘라 쓰고, 없는 칸은 이 파일이 **그 라이벌 좌석
구간만** 따로 만든다 -- 고정 상대 v1 (`league` 1a' 절, `League._v1_step`) 과 같은 방식이다.

## 상대 관측의 칸 묶음 (판마다)

    O1    196  관측 v1 49 채널 x 4 프레임 (`gpu/obs`)
    O2    343  관측 v2 (`gpu/obs_v2`) -- 관측 v3 의 앞 343 칸과 비트로 같다
    O3     46  관측 v3 의 뒤 46 칸 (`gpu/obs_v3`)
    PRIV   18  상대 시점의 특권 (학습자 직전 5 수 명령 + 학습자 오토파일럿 목표 오차) -- 판 4 만 정책이 본다
    RAW    22  원시 (나 · 상대 서버 9 값 + 연료 + 무게)
    CH     25  39 채널 가공 (`GpuVec._fill_v5`)
    ENV     6  양력 예산 (`GpuVec._fill_env`)
    DYN     8  참값 가공 (`GpuVec._fill_dyn`)

    판 1 [O1]   2 [O2]   3 [O2 O3]   4 [O2 PRIV RAW]   5 [O2 CH]   6 [O2 O3 CH ENV]   7 [O2 O3 CH ENV DYN]

## 자르기 / 만들기

  * 라이벌 칸 묶음이 실행 칸 묶음의 **앞부분**이면 (q = r, 판 2 라이벌, v3 · v6 실행의 판 3 라이벌, v7 실행의
    판 6 라이벌) 아무것도 안 만든다 -- `StackedActor.rows_logits` 가 앞 `in_dim` 칸을 그대로 읽는다
    (`plan` 이 "prefix").
  * 아니면 `RivalObs` 가 라이벌 좌석 구간 `[lo, hi)` 의 입력 `(m, foe_width(q))` 를 매 스텝 채운다:
      관측 본체 (O1 / O2 / O3)   실행 상대 관측에 다 있으면 복사, 아니면 **판 q 관측 상태를 따로 든다**
                                (판 q 의 `BatchState`, 쿠다면 `GpuVec` 과 같은 융합 커널, 자기 행동으로
                                `note_action`, 프레임 스택 · 판 경계 규약 그대로)
      뒤 칸 (PRIV RAW / CH ENV DYN)  실행 상대 관측에 다 있으면 복사, 아니면 `GpuVec` 의 그 함수를
                                라이벌 구간에 대고 상대 시점(`side=1`)으로 부른다 -- 식을 옮겨 적지 않는다
    값은 판 q 실행과 같이 fp16 으로 반올림한다 (판 1 은 반올림 없음 -- `GpuVec._push_foe`).

## 시점 -- `GpuVec._body` 와 같은 순서를 한 스텝 늦춰 앞에서

`League.foe_actions` 첫머리(다음 스텝의 `_body` 전)에 부른다.  그때 엔진 상태는 `_body` 끝(auto-reset
뒤)과 같으므로, `_body` 가 상대 관측에 하는 것(행동 기록 -> 물리 -> `reset(done)` -> 관측)과 같은 값이다.
판 경계는 **엔진 판 시계 `t == 0`** 으로 안다 -- auto-reset 이 끝난 판의 `t` 를 0 으로 두고, 도는 판은
`t >= dt` 다.  그래서 `GpuVec.reset()` 같은 통째 리셋도 따로 알릴 필요가 없다.

  * 사거리 안 (`_v5_wez`) 은 `GpuVec` 이 `in_wez x (~done)` 으로 든다.  조준 시간 `track` 이
    `in_wez ? track + dt : 0` 이고 리셋에서 0 이므로 `track > 0` 과 같다 -- 그것으로 다시 낸다.
  * 판 4 의 PRIV 는 학습자 명령 이력이 필요하다 -- `League.report` (스텝 끝, `_act_in` 이 이번 스텝
    학습자 행동) 가 `push_learner` 로 민다 (`GpuVec._push_hist` 와 같은 순서: 밀고 -> 끝난 판 비우기).

검증: `gpu/rival_obs_verify.py` -- 판 r 실행과 판 q 실행 두 벌을 같은 씨앗 · 같은 행동으로 돌려
라이벌 입력이 판 q 실행의 상대 관측과 비트로 같은지 잰다 (판 1 ~ 7 의 모든 짝).
"""
from __future__ import annotations

import os

import torch

#: 칸 묶음 폭
SEG = {"O1": 196, "O2": 343, "O3": 46, "PRIV": 18, "RAW": 22, "CH": 25, "ENV": 6, "DYN": 8, "O9": 94, "X11": 14, "X13": 7}
#: 판 -> 상대 관측 칸 묶음 (순서 그대로)
LAYOUT = {1: ("O1",), 2: ("O2",), 3: ("O2", "O3"), 4: ("O2", "PRIV", "RAW"), 5: ("O2", "CH"),
          6: ("O2", "O3", "CH", "ENV"), 7: ("O2", "O3", "CH", "ENV", "DYN"), 8: ("O2", "O3", "CH", "ENV"),
          9: ("O9",), 11: ("O9", "X11"), 12: ("O9", "X11"), 13: ("O9", "X11", "X13")}       # 판 11 (11-30) = 판 9 94 칸 + 14 칸 -- 판 9 라이벌은 앞 94 칸 그대로 (prefix)
#: 판 9 (`gpu/obs_v9`, 합성 관측 94 칸) 실행의 상대 관측에는 옛 판의 칸 묶음이 없다 -- 옛 판 라이벌은 전부 "build" 다
#: (관측 본체 · 뒤 칸을 라이벌 구간에서 따로 만든다).  판 9 아닌 실행의 판 9 라이벌도 "build" -- 판 9 관측 상태를 구간에서
#: 따로 들고 판 9 상대 좌석 줄 (snap -> 판 8 관측 -> post -> 94 칸 조립) 을 그대로 한다 (`RivalObs._call9`).
BASE = ("O1", "O2", "O3", "O9")


def layout(v: int) -> dict[str, tuple[int, int]]:
    """판 v 상대 관측의 칸 묶음 -> `(lo, hi)`."""
    out, c = {}, 0
    for s in LAYOUT[int(v)]:
        out[s] = (c, c + SEG[s])
        c += SEG[s]
    return out


def foe_width(v: int) -> int:
    """판 v 상대 관측 폭 (= `GpuVec(obs_version=v).foe_dim`)."""
    return sum(SEG[s] for s in LAYOUT[int(v)])


def plan(q: int, r: int) -> str:
    """판 q 라이벌이 판 r 실행에서 입력을 얻는 방식.  "prefix" (앞 칸 그대로) / "build" (`RivalObs`)."""
    lq, lr = LAYOUT[int(q)], LAYOUT[int(r)]
    return "prefix" if lr[:len(lq)] == lq else "build"


def describe(q: int, r: int) -> str:
    """한 줄 설명 (로그용)."""
    if plan(q, r) == "prefix":
        return f"상대 관측 앞 {foe_width(q)} 칸"
    lr = set(LAYOUT[int(r)])
    own = [s for s in LAYOUT[int(q)] if s not in lr]
    if not own:
        return f"상대 관측에서 {' '.join(LAYOUT[int(q)])} 를 골라 붙인다"
    if any(s in own for s in BASE):
        own = sorted(set(own) | {s for s in LAYOUT[int(q)] if s in BASE}, key=list(SEG).index)
    return f"리그가 만든다 ({' '.join(own)})" + (
        f" + 상대 관측에서 {' '.join(s for s in LAYOUT[int(q)] if s not in own)}"
        if len(own) < len(LAYOUT[int(q)]) else "")


class _SpanEng:
    """`GpuVec._fill_*` 가 읽는 `self.eng` 의 구간판 -- 부를 때마다 잘라 낸다 (엔진이 제자리로 갱신)."""

    def __init__(self, eng, lo: int, hi: int) -> None:
        self._e, self._lo, self._hi = eng, lo, hi
        self.t_max = eng.t_max

    @property
    def health(self):
        return self._e.health[self._lo:self._hi]

    @property
    def track(self):
        return self._e.track[self._lo:self._hi]

    @property
    def t(self):
        return self._e.t[self._lo:self._hi]


class RivalObs:
    """판 q 라이벌의 입력을 판 r 실행의 라이벌 좌석 구간 `[lo, hi)` 에서 만든다 (머리말)."""

    def __init__(self, vec, q: int, r: int, lo: int, hi: int, side: int = 1) -> None:
        from gpu import vec as V
        import my_network as N
        self.vec, self.q, self.r = vec, int(q), int(r)
        #: 시점 -- 1 = 상대 좌석 (라이벌), 0 = 학습자 좌석 (흡수 선생 `gpu/absorb.py`: 학습자가 겪는 상태를 판 q 관측으로).
        #: 0 이면 실행 상대 관측에서 아무것도 복사하지 않고 (그건 상대 시점이다) 칸 묶음을 전부 따로 만든다.
        self.side = int(side)
        if self.side == 0 and self.q == 4:
            raise ValueError("판 4 선생의 학습자 시점 특권 칸 (상대 명령 이력) 은 아직 못 만든다")
        self.lo, self.hi = int(lo), int(hi)
        self.m = m = self.hi - self.lo
        eng = vec.eng
        dev = vec.device
        dt = vec.dtype
        f = dict(device=dev, dtype=dt)
        self._V, self._N = V, N
        lq, lr = layout(self.q), layout(self.r)
        self.width = foe_width(self.q)
        if foe_width(self.r) != int(vec.foe_dim):
            raise ValueError(f"실행 상대 관측 폭 {vec.foe_dim} 이 판 {self.r} 칸 묶음 {foe_width(self.r)} 과 "
                             f"다르다 -- rival_obs.LAYOUT 을 고쳐라")
        # 11-29: 판 2 이상은 들어가는 값이 이미 fp16 반올림이라 fp16 으로 담아도 값이 같다 -- 읽고 쓰는 양 절반
        # (기본 끔 -- 융합 관측 커널 `fused_obs` 는 fp32 행 연속 출력만 받는다, 11-29 확인)
        _f16 = self.q >= 2 and os.environ.get("AIRCOMBAT_RIVAL_OBS_F16", "0") != "0"
        self.out = torch.zeros(m, self.width, device=dev, dtype=torch.float16 if _f16 else torch.float32)
        #: 실행 상대 관측에서 복사할 구간 `[(src_lo, src_hi, dst_lo)]`
        self.copy: list[tuple[int, int, int]] = []
        base_q = [s for s in LAYOUT[self.q] if s in BASE]
        ext_q = [s for s in LAYOUT[self.q] if s not in BASE]
        own_base = any(s not in lr for s in base_q) or (self.side == 0 and bool(base_q))
        own_ext = any(s not in lr for s in ext_q) or (self.side == 0 and bool(ext_q))
        if self.q in (11, 12, 13) and (own_base or own_ext):
            # 판 11 · 12 · 13 라이벌을 다른 판 실행에서 (12-03, 판 2 e2 검증에서 폭 108 대 389 · KeyError 13) -- 뒤 칸 X11 · X13 은
            # 판 9 관측 상태의 상대 명령 이력 · 판 첫 호출 출발로 만드는 칸이라 따로 못 만든다.  판 11 · 13 배치 관측 (`gpu/obs_v11` ·
            # `obs_v13` `BatchState`, 학습자 쪽과 같은 모듈) 으로 94 + 14 (+ 7) 칸을 한 번에 조립한다 (`_call9`)
            own_base, own_ext = True, False
        built_ext = self.q in (11, 12, 13) and own_base     # 뒤 칸도 조립이 낸다 -- 실행 상대 관측에서 복사하지 않는다
        for grp, own in ((base_q, own_base), (ext_q, own_ext or built_ext)):
            if own or not grp:
                continue
            for s in grp:                                   # 이웃한 것은 합친다
                a, b = lr[s]
                d = lq[s][0]
                if self.copy and self.copy[-1][1] == a and self.copy[-1][2] + (a - self.copy[-1][0]) == d:
                    self.copy[-1] = (self.copy[-1][0], b, self.copy[-1][2])
                else:
                    self.copy.append((a, b, d))
        self.own_base, self.own_ext = own_base, own_ext
        self.round16 = self.q >= 2
        # --- 관측 본체 (판 q 의 관측 상태, 상대 시점) -------------------------------------------
        self.bs = self.fo = None
        self.stack = self.tmp = None
        #: 판 9 라이벌 (판 9 아닌 실행) -- 판 9 관측 상태 (`obs_v9.BatchState`, 안의 판 8 은 융합 커널) 를 구간에서 따로
        #: 들고, `GpuVec._body` 의 판 9 상대 좌석 줄 (snap -> 판 8 관측 -> post -> 94 칸 조립) 을 그대로 한다 (`_call9`)
        self.v9 = self.q in (9, 11, 12, 13)
        self.fo9 = None
        if own_base and self.v9:
            if self.side != 1:
                raise ValueError("판 9 라이벌은 상대 시점만")
            # 판 11 · 12 = 판 9 94 칸 + 14 칸 (`obs_v11`), 판 13 = 그 뒤 출발 7 칸 (`obs_v13`) -- `GpuVec` 의 OM 고르기와 같다
            OM = {9: V.GO9, 11: V.GO11, 12: V.GO11, 13: V.GO13}[self.q]
            self.bs = OM.BatchState(m, dt=V.C.DT, t_max=float(eng.t_max), device=dev, dtype=dt)
            self.bdim = int(OM.DIM)
            if os.environ.get("AIRCOMBAT_FUSED_OBS", "1") != "0" and torch.device(dev).type == "cuda":
                import fused_obs as _FO
                G9 = V.GO9
                need = sorted(set(self.bs._src.tolist()) | {G9._I8["cmd_heading_err"]}
                              | set(range(G9._HIST0, G9._HIST0 + 2 * G9.M9.V2.HIST_LEN)))   # `GpuVec` 과 같은 칸
                self.fo9 = _FO.FusedObs(self.bs, need=need)
            n = vec.n
            dyn = eng.dyn
            npl = getattr(dyn, "n_pilot", None)
            rb = getattr(dyn, "rb", None)
            pq = getattr(rb, "pqr", None) if rb is not None else None
            f32 = dict(device=dev, dtype=torch.float32)
            # `GpuVec._priv_setup` 판 9 와 같은 엔진 view 의 구간
            self._v9_npl = (npl.view(n, 2, 3)[self.lo:self.hi] if npl is not None and npl.dim() == 2
                            else torch.zeros(m, 2, 3, **f32))
            self._v9_pqr = (pq.view(n, 2, 3)[self.lo:self.hi] if pq is not None and pq.dim() == 2
                            else torch.zeros(m, 2, 3, **f32))
        elif own_base:
            OM = V._obs_module(self.q)
            self.bs = OM.BatchState(m, dt=V.C.DT, t_max=float(eng.t_max), device=dev, dtype=dt)
            self.bdim = int(OM.DIM) * N.frame_stack(self.q)
            if N.frame_stack(self.q) > 1:
                self.stack = torch.zeros(m, self.bdim, **f)
                self.tmp = torch.zeros(m, self.bdim - int(OM.DIM), **f)
            elif (os.environ.get("AIRCOMBAT_FUSED_OBS", "1") != "0" and OM in (V.GO2, V.GO3, V.GO8)
                  and torch.device(dev).type == "cuda"):
                import fused_obs as _FO
                self.fo = _FO.FusedObs(self.bs)
        # --- 뒤 칸 (상대 시점) -------------------------------------------------------------------
        self.fb = self.hist = None
        if own_ext:
            self._setup_ext(f)

    # ------------------------------------------------------------------ 뒤 칸 준비

    def _setup_ext(self, f) -> None:
        """`GpuVec._priv_setup` 의 엔진 view 를 라이벌 구간으로 (같은 출처 · 같은 모양)."""
        V, N = self._V, self._N
        eng, lo, hi, m, n = self.vec.eng, self.lo, self.hi, self.m, self.vec.n
        self.n = m                                    # `GpuVec._fill_*` 가 읽는 행 수
        self.eng = _SpanEng(eng, lo, hi)
        self.fb = torch.zeros(m, N.priv_dim(self.q), **f)
        self._cmd_scale = torch.tensor((30.0, 20.0, 1000.0), **f)
        self._raw_scale = torch.tensor((1e-3, 1e-3, 1e-3, 1.0, 1.0, 1.0, 1e-2, 1e-2, 1e-2), **f)
        dyn = eng.dyn
        f32 = dict(device=f["device"], dtype=f["dtype"])
        npl = getattr(dyn, "n_pilot", None)
        rb = getattr(dyn, "rb", None)
        self._v5_npl = (npl.view(n, 2, 3)[lo:hi] if npl is not None and npl.dim() == 2
                        else torch.zeros(m, 2, 3, **f32))
        pq = getattr(rb, "pqr", None) if rb is not None else None
        self._v5_pqr = (pq.view(n, 2, 3)[lo:hi] if pq is not None and pq.dim() == 2
                        else torch.zeros(m, 2, 3, **f32))
        ap = getattr(dyn, "ap", None)
        self._v6_nmax = getattr(ap, "n_max", None) if ap is not None else None
        if self._v6_nmax is None:
            import autopilot as _AP
            self._v6_nmax = _AP.NMaxTable(f["device"], f["dtype"])
        self._v5_wez = torch.zeros(m, 2, **f32)
        fuel = getattr(dyn, "fuel", None)
        empty = getattr(getattr(dyn, "mass", None), "EMPTY_LBS", None)
        self._fuel_full = fuel.view(n, 2) if fuel is not None and fuel.dim() == 1 else None
        self._fuel_const = torch.full((m, 2), 3000.0, **f)
        self._empty_lbs = float(empty) if empty is not None else 17630.0
        # 판 4 PRIV -- 학습자 명령 이력 (상대 시점의 "상대 명령") 과 학습자 오토파일럿 목표
        self.hist = self._hist_tmp = None
        self._tgt_own = None
        if self.q == 4:
            self.hist = torch.zeros(m, 5, 3, **f)
            self._hist_tmp = torch.zeros(m, 4, 3, **f)
            self._zeros_m = torch.zeros(m, **f)
            tg = getattr(dyn, "tg", None)
            if tg is not None and hasattr(tg, "alt_cmd_ft"):
                w = lambda t: t.view(n, 2)[:, 0][lo:hi]           # noqa: E731
                self._tgt_own = (w(tg.psi_cmd), w(tg.v_cmd_kt), w(tg.alt_cmd_ft), 1.0, 1.0)
            elif hasattr(dyn, "psi_cmd") and hasattr(dyn, "alt_cmd"):
                self._tgt_own = (dyn.psi_cmd[lo:hi, 0], dyn.v_cmd[lo:hi, 0], dyn.alt_cmd[lo:hi, 0],
                                 1.0 / 0.514444, 1.0 / 0.3048)
            else:
                raise ValueError(f"{type(dyn).__name__} 에 오토파일럿 목표가 없다 -- 판 4 라이벌의 "
                                 "특권 칸을 못 만든다")

    @property
    def _fuel(self):
        return self._fuel_full[self.lo:self.hi] if self._fuel_full is not None else self._fuel_const

    # ------------------------------------------------------------------ 매 스텝

    @torch.no_grad()
    def __call__(self, S, foe_stack):
        """지금 엔진 상태 `S` (B, 2, 9) 와 실행 상대 관측 구간 `foe_stack` (m, foe_dim(r)) -> 라이벌
        입력 `(m, foe_width(q))` (고정 버퍼).  **그래프 안에서 돈다** (제자리 · 동기화 없음)."""
        lo, hi = self.lo, self.hi
        out = self.out
        for a, b, d in self.copy:
            out[:, d:d + (b - a)].copy_(foe_stack[:, a:b])
        if self.bs is None and self.fb is None:
            return out
        Sx = S[lo:hi]
        new = self.vec.eng.t[lo:hi] == 0
        if self.v9:
            self._call9(Sx, new)
        elif self.bs is not None:
            Sf = Sx.flip(1) if self.side else Sx
            if self.fo is not None:
                self.fo(Sf, done=new, out=out, round16=self.round16)
            else:
                self.bs.reset(new)
                o = self.bs(Sf)
                if self.stack is not None:            # 판 1 -- `GpuVec._roll_into` 규약
                    d = int(self.bs.dim)
                    self.tmp.copy_(self.stack[:, d:])
                    self.tmp.mul_((~new).to(self.tmp.dtype).unsqueeze(1))
                    self.stack[:, :-d].copy_(self.tmp)
                    self.stack[:, -d:].copy_(o)
                    o = self.stack
                out[:, :self.bdim].copy_(o.to(torch.float16) if self.round16 else o)
        if self.fb is not None:
            self._fill_ext(Sx, new)
        return out

    def _call9(self, Sx, new) -> None:
        """판 9 상대 좌석 관측 (`GpuVec._body` 의 판 9 줄, 상대 시점) -> `out[:, :bdim]` fp16 반올림 (`_push_foe`).
        판 11 · 13 라이벌은 같은 줄에 그 판 `BatchState` 를 써서 94 칸 뒤 14 칸 (+ 출발 7 칸) 까지 (`obs_v11.compose` · `obs_v13`)."""
        bs, eng, lo, hi = self.bs, self.vec.eng, self.lo, self.hi
        Sf = Sx.flip(1)
        bs.snap()
        if self.fo9 is not None:
            x = self.fo9(Sf, done=new)
        else:
            bs.reset(new)
            x = bs(Sf)
        bs.post(Sf)
        npl = self._v9_npl
        nv = torch.stack((npl[..., 0], npl[..., 1], -npl[..., 2]), -1).flip(1)     # `GpuVec._v9_compose` side 1
        o = bs.compose(Sf, x, self._v9_pqr.flip(1), nv, eng.health[lo:hi].flip(1), eng.track[lo:hi].flip(1),
                       eng.t_max - eng.t[lo:hi])
        self.out[:, :self.bdim].copy_(o.to(torch.float16))

    def _fill_ext(self, Sx, new) -> None:
        V, N = self._V, self._N
        G = V.GpuVec
        fb, q = self.fb, self.q
        b0 = foe_width(q) - (N.priv_dim(q) if q == 4 else N.EXTRA_DIMS[q])
        if q == 4:
            # `GpuVec._priv_fill` 의 상대 시점 줄 (`fb`) 그대로
            self.hist.mul_((~new).to(self.hist.dtype)[:, None, None])     # 통째 리셋 (`vec.reset`)
            raw = Sx[:, :, :9] * self._raw_scale
            fuel = self._fuel
            fb[:, :15].copy_(self.hist.reshape(self.m, 15))
            fb[:, 15:18].copy_(G._target_err(self, Sx, side=0))
            fb[:, 18:27].copy_(raw[:, 1])
            fb[:, 27:36].copy_(raw[:, 0])
            fb[:, 36:38].copy_(fuel.flip(1) * 1e-3)
            fb[:, 38:40].copy_((fuel.flip(1) + self._empty_lbs) * 1e-4)
            self.out[:, b0:].copy_(fb.to(torch.float16))
            return
        self._v5_wez.copy_((self.eng.track > 0).to(self._v5_wez.dtype))
        G._fill_v5(self, fb, Sx, self.side)
        if q in (6, 7, 8):
            G._fill_env(self, fb, Sx, self.side)
        if q == 7:
            G._fill_dyn(self, fb, Sx, self.side)
        self.out[:, b0:].copy_(fb[:, 18:].to(torch.float16))

    def note_action(self, a) -> None:
        """라이벌이 이번 스텝에 고른 행동 (m,) -- 판 q 관측 상태의 오토파일럿 목표가 따라간다."""
        if self.fo is not None:
            self.fo.note_action(a)
        elif self.fo9 is not None:
            self.fo9.note_action(a)
        elif self.bs is not None:
            self.bs.note_action(a)

    def push_learner(self, act, done) -> None:
        """스텝 끝 (`League.report`) -- 학습자 행동 `act` (m,) 으로 판 4 PRIV 이력을 민다 (`GpuVec._push_hist`)."""
        if self.hist is None:
            return
        dpsi, dv = self.vec._decode(act)
        own = torch.stack((dpsi.to(self.hist.dtype), dv.to(self.hist.dtype), self._zeros_m), -1)
        self._hist_tmp.copy_(self.hist[:, :-1])
        self.hist[:, 1:].copy_(self._hist_tmp)
        self.hist[:, 0].copy_(own / self._cmd_scale)
        self.hist.mul_((~done).to(self.hist.dtype)[:, None, None])

    def tensors(self) -> list:
        """그래프가 읽고 쓰는 텐서 (주소 서명 -- `train_gpu._league_tensors`)."""
        ts = [self.out]
        if self.bs is not None:
            ts += [getattr(self.bs, k) for k in self.bs.STATE if hasattr(self.bs, k)]
            if self.v9:
                ts += [self.bs._s_phi, self.bs._s_p, self.bs._s_s, self.bs._s_steps, self.bs._o9]
        ts += [t for t in (self.stack, self.tmp, self.fb, getattr(self, "hist", None),
                           getattr(self, "_v5_wez", None)) if t is not None]
        return ts

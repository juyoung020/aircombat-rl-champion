"""흡수 (`--absorb`) -- 킥스타팅 (Schmitt et al. 2018, "Kickstarting Deep Reinforcement Learning", arXiv 1803.03835).

학습 중 **선생 정책의 행동 분포를 잠깐 흡수했다가 사라지는** 항.  Main 의 PPO 손실에

    lambda_k * H(pi_선생(.|x), pi_학생(.|x))      (교차 엔트로피 = KL(선생 || 학생) + 학생과 무관한 상수)

를 더한다 (논문 식 2 -- 2.1 절).  기울기는 KL 과 같으므로 손실에는 KL 을 더하고 기록도 KL 로 한다.

  * 상태 x 는 **학생(Main)이 자기 롤아웃에서 겪은 상태**다 (on-policy 증류, 논문 2.1 절: 학생이 만든 궤적 위에서
    선생에게 묻는다 -- DAgger 와 같은 이유로 학생이 가는 곳의 분포가 맞는다).
  * 가치망은 증류하지 않는다 (논문 2.2 절 -- 비평가는 자기 RL 가치 손실만).  RL 손실 · 엔트로피 보너스는 그대로다
    (논문도 둘 다 쓰고, 증류만 하면 더 나쁘다).
  * lambda 는 시작 값에서 0 까지 **이터 단위로 선형** 감쇠 (논문 표 2: lambda 고정 1 · 2 는 선생 점수 근처에서 멈췄고,
    1 -> 0 선형 감쇠를 학습 초반에 빨리 끝낸 것이 제일 좋았다).  0 이 되면 선생 순전파 · 버퍼를 놓아 비용이 0 이다.
  * 착취자는 받지 않는다 (Main 만).

## 선생 입력 -- 선생의 관측 판으로, 학습자 시점에서

선생의 관측 판 q 가 실행 판 r 과 같으면 학습자 관측에서 정책이 쓰는 칸만 골라 (`StackedActor.load` 가 특권 칸을 떼는
것과 같은 열) 그대로 먹인다.  다르면 `rival_obs.RivalObs(..., side=0)` 가 Main 구간의 판 q 관측을 **학습자 시점**으로
따로 만든다 (판 q 관측 상태를 따로 들고, 학습자 행동으로 오토파일럿 목표를 따라간다).  라이벌 좌석이 상대 시점으로 하는
것과 같은 코드다.

## 선생 행동 칸 -> 실행 격자

같은 격자면 그대로.  9 칸 선생을 잘게 자른 격자 (`AIRCOMBAT_ACTION_GRID`, 예 q27) 실행에 쓰면 `my_to_quant` 의 규칙
그대로 넓힌다: 값이 같은 칸은 그 logit, 새 칸은 **부모 칸 logit + offset** (기본 -3, `my_distill_v9` 와 같다).

## 언제 계산하나 -- 롤아웃 중에 선생 log 확률을 버퍼에

선생 입력을 업데이트 때 다시 만들 수는 없다 (판 q 관측 상태가 시간으로 이어진다).  그래서 롤아웃 스텝마다 Main 이 행동을
고른 그 자리에서 선생 log 확률 (실행 격자, fp16) 을 `(T, Main 환경, 칸 수)` 버퍼에 담고, 업데이트 미니배치가 같은 행
번호로 읽는다.  스텝 그래프 (`train_gpu._StepGraph`) 안에서 고정 주소로 돈다 -- 켜고 끌 때 서명이 바뀌어 다시 녹화된다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

#: 시작 lambda 기본값.  논문 표 2 의 최고 일정 (1 -> 0 선형, 짧게) 의 시작 값.
DEFAULT_COEF = 1.0
#: 기본 이터 수 (lambda 가 0 이 되는 데 걸리는 이터).  논문 표 2: 감쇠를 학습 초반에 빨리 끝낸 것이 제일 좋았다
#: (10 B 프레임 중 1 B 안).  v10 의 Main 롤아웃 252 만 스텝 x 400 = 10 억 스텝.
DEFAULT_ITERS = 400
#: 9 칸 선생 -> 잘게 자른 격자의 새 칸 logit = 부모 칸 + 이 값 (`my_to_quant`, `my_distill_v9` 와 같다)
DEFAULT_OFFSET = -3.0
#: 일찍 떼기 (고도): Main `rollout/min_alt_ft_mean` 의 최근 이만큼 이터 평균이 목표 이하면 끝
ALT_WINDOW = 20
#: 선생 학습 기록에서 목표 고도를 잴 때 선생 이터 앞뒤 창
ALT_TEACHER_WINDOW = 2000
#: 일찍 떼기 (승률): 선생과 같은 파일의 라이벌 상대 최근 점수율이 이 이상이고 판수가 이만큼 이상이면 끝
WIN_STOP, WIN_GAMES = 0.5, 2000


#: 출발별 선생 (12-02 사용자 "B 번 -- 몸통 하나 + 출발마다 머리, 출발마다 그 출발 1 등을 킥스타팅") --
#: `--absorb route:<나란히>|<쫓음>|<쫓김>|<정면>[:이터[:lambda]]`.  갈래는 학습자 관측 (판 13) 출발 칸 (`my_network.route_onehot`)
ROUTE_PREFIX = "route:"
ROUTE_K = 4


@dataclass
class Spec:
    teacher: str
    iters: int = DEFAULT_ITERS
    coef: float = DEFAULT_COEF
    start_it: int | None = None
    #: 일찍 떼기 목표 고도 [ft] (None 이면 고도 조건 없음) 과 그 출처
    alt: float | None = None
    alt_src: str = ""
    #: 끝난 이터 · 이유 ("일정" / "고도" / "승률" / "off").  끝나면 이어받기에서도 다시 안 켠다
    ended_it: int | None = None
    ended_why: str | None = None

    def as_meta(self) -> dict:
        return dict(teacher=self.teacher, iters=self.iters, coef=self.coef, start_it=self.start_it,
                    offset=DEFAULT_OFFSET, alt=self.alt, alt_src=self.alt_src,
                    ended_it=self.ended_it, ended_why=self.ended_why)

    @classmethod
    def from_meta(cls, d: dict) -> "Spec":
        if str(d["teacher"]).startswith(ROUTE_PREFIX) and cls is Spec:
            return RouteSpec.from_meta(d)
        return cls(str(d["teacher"]), int(d["iters"]), float(d["coef"]),
                   None if d.get("start_it") is None else int(d["start_it"]),
                   None if d.get("alt") is None else float(d["alt"]), str(d.get("alt_src") or ""),
                   None if d.get("ended_it") is None else int(d["ended_it"]), d.get("ended_why"))

    def same(self, other: dict | None) -> bool:
        return bool(other) and str(other.get("teacher")) == self.teacher and int(other.get("iters", -1)) == self.iters             and float(other.get("coef", -1)) == self.coef

    def coef_at(self, it: int) -> float:
        """이터 `it` 의 업데이트가 쓰는 lambda.  [start, start + iters) 에서 coef -> coef / iters, 그 뒤 · 끝난 뒤 0."""
        if self.start_it is None or self.ended_it is not None:
            return 0.0
        k = int(it) - int(self.start_it)
        if k < 0 or k >= self.iters:
            return 0.0
        return float(self.coef) * (1.0 - k / float(self.iters))

    def end_it(self) -> int:
        return int(self.start_it or 0) + self.iters

    def finished(self, it: int) -> bool:
        return self.ended_it is not None or (self.start_it is not None and int(it) >= self.end_it())


def parse(text: str) -> Spec | None:
    """`<선생 zip>[:<이터 수, 기본 400>[:<시작 lambda, 기본 1>]]`.  `off` 면 None.  윈도 경로의 `C:` 를 견딘다."""
    if text is None or str(text).strip().lower() in ("", "off", "none", "0"):
        return None
    route = str(text).startswith(ROUTE_PREFIX)
    if route:
        text = str(text)[len(ROUTE_PREFIX):]
    parts = str(text).rsplit(":", 2)
    # 뒤 조각부터 숫자인지 본다 -- `C:/x.zip:400` 이면 ["C", "/x.zip", "400"] 이 되므로 남은 것을 다시 붙인다
    nums = []
    while len(parts) > 1 and len(nums) < 2:
        try:
            nums.insert(0, float(parts[-1]))
            parts.pop()
        except ValueError:
            break
    path = ":".join(parts)
    iters = int(nums[0]) if nums else DEFAULT_ITERS
    coef = float(nums[1]) if len(nums) > 1 else DEFAULT_COEF
    if iters <= 0 or coef <= 0:
        raise ValueError(f"--absorb {text!r}: 이터 수 · lambda 는 양수")
    if route:
        ts = [str(Path(t).resolve()).replace("\\", "/") for t in path.split("|")]
        if len(ts) != ROUTE_K:
            raise ValueError(f"--absorb route: 선생은 출발 갈래 {ROUTE_K} 개 (나란히 | 쫓음 | 쫓김 | 정면) -- {len(ts)} 개")
        for t in ts:
            if not Path(t).is_file():
                raise FileNotFoundError(f"--absorb 선생 {t} 가 없다")
        return RouteSpec(ROUTE_PREFIX + "|".join(ts), iters, coef)
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"--absorb 선생 {p} 가 없다")
    return Spec(str(p).replace("\\", "/"), iters, coef)


def teacher_alt(teacher: str, window: int = ALT_TEACHER_WINDOW) -> tuple[float | None, str]:
    """선생이 학습될 때의 `rollout/min_alt_ft_mean` 평균 -- `<실행>/snaps/<이름>_it<N>.zip` 이면 `<실행>/*/progress.json`
    (또는 `<실행>/progress.json`) 에서 이터 N +- window 구간.  못 찾으면 (None, 이유)."""
    import json
    import re
    if str(teacher).startswith(ROUTE_PREFIX):
        return None, "출발별 선생 (고도 조건 없음)"
    p = Path(teacher)
    mt = re.search(r"_it(\d+)$", p.stem)
    if not mt:
        return None, "선생 파일 이름에 이터 번호가 없다"
    n = int(mt.group(1))
    root = p.parent.parent if p.parent.name == "snaps" else p.parent
    for prog in [root / "progress.json", *sorted(root.glob("*/progress.json"))]:
        if not prog.is_file():
            continue
        v = []
        with open(prog, encoding="utf-8") as fh:
            for line in fh:
                if '"rollout/min_alt_ft_mean"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                it = d.get("time/iterations")
                if it is not None and abs(int(it) - n) <= window:
                    v.append(float(d["rollout/min_alt_ft_mean"]))
        if v:
            return sum(v) / len(v), f"{prog} 이터 {n - window:,}~{n + window:,} 평균 ({len(v)} 줄)"
    return None, f"{root} 아래 progress.json 에 이터 {n:,} 근처 기록이 없다"


def _teacher_actor_cls():
    from league import StackedActor

    class TeacherActor(StackedActor):
        """머리를 실행 격자로 옮기지 않는 묶음 (옮기면 새 칸이 -1e4 가 된다 -- 흡수는 부모 + offset 으로 넓힌다)."""
        to_run_grid = staticmethod(lambda sd: sd)
    return TeacherActor


class Absorb:
    """Main 구간 `[lo, hi)` 에 선생 하나.  `open` 으로 켜고 `close` 로 끈다 (선생 여럿이면 이것을 여럿 -- 각자 lambda).
    출발별 선생 (`RouteSpec`) 이면 `RoutedAbsorb` 가 만들어진다 (같은 쓰는 법)."""

    def __new__(cls, spec: Spec):
        if cls is Absorb and isinstance(spec, RouteSpec):
            return super().__new__(RoutedAbsorb)
        return super().__new__(cls)

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.on = False
        #: 이번 이터의 lambda (학습 루프가 이터마다 `spec.coef_at(it)` 로 싣는다)
        self.coef_now = 0.0
        self.model_id = None
        self.buf = None
        self.pos = None
        #: 마지막 업데이트의 기록 (화면 줄)
        self.last = dict(kl=float("nan"), agree=float("nan"), coef=0.0, grad=float("nan"))
        from collections import deque
        self.alt_hist = deque(maxlen=ALT_WINDOW)
        self._sha = None
        self._rival_seen = False

    # ------------------------------------------------------------------ 켜기 / 끄기

    def open(self, vec, model, lo: int, hi: int, T: int) -> str:
        import my_actions as ACT
        import my_network as N
        from gpu import rival_obs as RO
        dev = vec.device
        tm = N.load(self.spec.teacher, "cpu")
        q, r = int(N.version_of(tm)), int(vec.obs_version)
        cls = _teacher_actor_cls()
        sd = cls.actor_sd(tm.policy)
        if "log_std" in sd:
            raise ValueError("연속 행동 선생은 아직 못 흡수한다 (이산 정책만)")
        del tm
        self.actor = cls(dev)
        self.actor.load([sd])
        self.actor.exact = True                       # fp32 그대로 (선생 = 학생 사본이면 KL 이 거의 0)
        self.lo, self.hi, self.m, self.T = int(lo), int(hi), int(hi - lo), int(T)
        # --- 입력 ---
        self.gather = self.obs = None
        if q == r:
            keep = sd[cls.NORM_KEYS[2]].to(torch.bool) if cls.NORM_KEYS[2] in sd else None
            w = int(vec.obs_dim)
            absent = torch.zeros(w, dtype=torch.bool)
            if keep is not None:
                if int(keep.numel()) != w:
                    raise ValueError(f"선생 입력 {int(keep.numel())} 칸 != 학습자 관측 {w} 칸")
                if q != 4 and N.priv_dim(q):
                    b0 = N.obs_dim(q) * N.frame_stack(q)
                    absent[b0:b0 + (N.priv_dim(q) if q == 9 else N.PRIV_DIM)] = True
            self.gather = torch.nonzero(~absent).flatten().to(dev)
            self.x = torch.zeros(self.m, int(self.gather.numel()), device=dev)
            how = f"학습자 관측 그대로 ({int(self.gather.numel())} 칸)"
        else:
            if q == 9:
                raise ValueError("판 9 선생은 판 9 실행에서만 흡수한다")
            self.obs = RO.RivalObs(vec, q, r, self.lo, self.hi, side=0)
            how = f"판 {q} 관측을 학습자 시점으로 따로 만든다 ({RO.foe_width(q)} 칸)"
        if self.actor.in_dim != (self.x.shape[1] if self.gather is not None else self.obs.width):
            raise ValueError(f"선생 첫 층 {self.actor.in_dim} 칸이 입력 폭과 다르다")
        # --- 행동 칸 ---
        src = cls.head_table(sd)
        k = int(sd["action_net.weight"].shape[0])
        if ACT.same(src, ACT.TABLE):
            par = list(range(ACT.N))
            off = torch.zeros(ACT.N)
            grid = "같은 격자"
        elif k == 9 and ACT.same(src, ACT.LEGACY_TABLE) and ACT.QUANT:
            import my_to_quant as Q
            par = Q.parents()
            own = torch.zeros(ACT.N, dtype=torch.bool)
            own[torch.as_tensor(ACT.embed(ACT.LEGACY_TABLE), dtype=torch.long)] = True
            off = (~own).float() * DEFAULT_OFFSET
            grid = f"9 칸 -> {ACT.N} 칸 (새 칸 = 부모 {DEFAULT_OFFSET:+g})"
        else:
            raise ValueError(f"선생 행동 {k} 칸을 이 실행 격자 {ACT.N} 칸으로 옮기는 규칙이 없다")
        self.par = torch.as_tensor(par, dtype=torch.long, device=dev)
        self.off = off.to(dev)
        self.n_act = int(ACT.N)
        # --- 버퍼 (T, m, A) fp16 log 확률 ---
        self.buf = torch.zeros(self.T, self.m, self.n_act, device=dev, dtype=torch.float16)
        self.pos = torch.zeros(1, device=dev, dtype=torch.int64)
        self.vec = vec
        self.model_id = id(model)
        self.on = True
        mb = self.buf.numel() * 2 / 2 ** 20
        return f"선생 {Path(self.spec.teacher).name} (판 {q}, {k} 칸): {how}, {grid}, 버퍼 {mb:.0f} MB"

    # ------------------------------------------------------------------ 일찍 떼기

    def note_alt(self, alt_mean: float) -> None:
        """이번 이터 Main 판들의 평균 최저 고도 (`rollout/min_alt_ft_mean`).  켜져 있을 때만 쌓는다."""
        if self.on:
            self.alt_hist.append(float(alt_mean))

    def check(self, lg) -> str | None:
        """끝낼 이유 ("고도" / "승률") 와 근거 -- 없으면 None.  이터 끝 (그래프 밖) 에서 부른다."""
        sp = self.spec
        if sp.alt is not None and len(self.alt_hist) >= ALT_WINDOW:
            m = sum(self.alt_hist) / len(self.alt_hist)
            if m <= sp.alt:
                return "고도", f"최근 {ALT_WINDOW} 이터 평균 최저 고도 {m:,.0f} ft <= 목표 {sp.alt:,.0f} ft"
        if lg is not None:
            mid = self._rival_mid(lg)
            if mid is not None:
                sc, n = lg.form_stat(mid)
                if not self._rival_seen:
                    self._rival_seen = True
                    print(f"    흡수: 선생과 같은 파일의 라이벌 {lg.members[mid].tag} -- 최근 {n:,.0f} 판 점수율 "
                          f"{(sc / n if n else float('nan')):.3f} (승률 떼기 조건 감시)", flush=True)
                if n >= WIN_GAMES and sc / n >= WIN_STOP:
                    return "승률", f"라이벌 {lg.members[mid].tag} 상대 최근 {n:,.0f} 판 점수율 {sc / n:.3f} >= {WIN_STOP}"
        return None

    def _rival_mid(self, lg):
        """리그에 선생과 같은 파일 (sha1) 의 라이벌이 앉아 있으면 그 구성원 번호."""
        if self._sha is None:
            import league as L
            self._sha = L._sha1(Path(self.spec.teacher))
        meta = getattr(lg, "rival_meta", {}) or {}
        for m in lg.members:
            if m.is_rival and not m.retired and (meta.get(m.tag) or {}).get("sha1") == self._sha:
                return m.mid
        return None

    def close(self) -> None:
        self.on = False
        self.buf = self.pos = self.obs = self.actor = self.gather = self.x = None
        self.vec = None

    # ------------------------------------------------------------------ 롤아웃

    def begin(self) -> None:
        """롤아웃 첫머리 (그래프 밖)."""
        self.pos.fill_(0)

    @torch.no_grad()
    def record(self, S, obs_rows, a) -> None:
        """롤아웃 한 스텝: Main 이 행동 `a` (m,) 를 고른 지금 상태 `S` (B,2,9) · 학습자 관측 `obs_rows` (m, D) 에서
        선생 log 확률을 버퍼 `pos` 자리에 쓰고, 판 q 관측 상태에 학생 행동을 기록한다.  그래프 안에서 돈다."""
        lp = self.teacher_lp(S, obs_rows, a)
        self.buf.index_copy_(0, self.pos, lp.unsqueeze(0).to(self.buf.dtype))
        self.pos.add_(1)

    @torch.no_grad()
    def teacher_lp(self, S, obs_rows, a):
        """선생 log 확률 (m, 실행 격자 칸) -- 판 q 관측 상태에는 학생 행동을 기록한다 (그래프 안)."""
        if self.gather is not None:
            torch.index_select(obs_rows, 1, self.gather, out=self.x)
            x = self.x
        else:
            x = self.obs(S, None)
        z = self.actor.rows_logits(x).index_select(1, self.par) + self.off
        lp = torch.log_softmax(z, -1)
        if self.obs is not None:
            dh, dv = self.vec._decode(a.reshape(-1))
            if self.obs.fo is not None:
                self.obs.fo.note_deltas(dh, dv)
            elif self.obs.bs is not None:
                self.obs.bs.note_deltas(dh, dv)
        return lp

    def tensors(self) -> list:
        if not self.on:
            return []
        ts = [self.buf, self.pos, *self.actor.W, *self.actor.b, self.actor.shift, self.actor.scale, self.par, self.off]
        ts += [self.x] if self.gather is not None else self.obs.tensors()
        return [t for t in ts if t is not None]

    def sig(self) -> tuple:
        return (id(self), self.on, id(self.buf))


class RouteSpec(Spec):
    """출발별 선생 넷 (`teacher` = "route:<나란히>|<쫓음>|<쫓김>|<정면>") -- lambda 일정은 하나 (넷이 같이 줄어든다)."""

    @property
    def teachers(self) -> list:
        return self.teacher[len(ROUTE_PREFIX):].split("|")

    @classmethod
    def from_meta(cls, d: dict) -> "RouteSpec":
        return cls(str(d["teacher"]), int(d["iters"]), float(d["coef"]),
                   None if d.get("start_it") is None else int(d["start_it"]),
                   None if d.get("alt") is None else float(d["alt"]), str(d.get("alt_src") or ""),
                   None if d.get("ended_it") is None else int(d["ended_it"]), d.get("ended_why"))


class RoutedAbsorb(Absorb):
    """출발 갈래마다 선생 하나 (`RouteSpec`) -- 스텝마다 넷의 log 확률을 다 구해 (판 q 관측 상태가 시간으로 이어지므로 쉬는
    선생도 따라간다) 학습자 관측의 출발 칸 (판 13: 110 쫓음 · 111 쫓김 · 112 정면, 나머지 나란히) 에 맞는 것만 버퍼 하나에
    쓴다.  학습 루프 (`train_gpu`) 가 보는 것 (`buf` · `pos` · `spec` · `record` · `tensors` ...) 은 `Absorb` 와 같다."""

    ROUTE_COLS = (110, 111, 112)

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.subs = [Absorb(Spec(t, spec.iters, spec.coef, spec.start_it)) for t in spec.teachers]

    def open(self, vec, model, lo: int, hi: int, T: int) -> str:
        lines = []
        for k, sub in enumerate(self.subs):
            lines.append(f"[{('나란히', '쫓음', '쫓김', '정면')[k]}] " + sub.open(vec, model, lo, hi, T))
            sub.buf = None                       # 버퍼는 하나만 (아래) -- 선생마다 따로 들면 4 배
        s0 = self.subs[0]
        self.lo, self.hi, self.m, self.T = s0.lo, s0.hi, s0.m, s0.T
        self.n_act = s0.n_act
        if any(sb.n_act != self.n_act for sb in self.subs):
            raise ValueError("출발별 선생의 실행 격자 칸 수가 다르다")
        if int(vec.obs_dim) <= max(self.ROUTE_COLS):
            raise ValueError("출발별 흡수는 판 13 학습자 관측 (출발 칸) 에서만")
        dev = vec.device
        self.buf = torch.zeros(self.T, self.m, self.n_act, device=dev, dtype=torch.float16)
        self.pos = torch.zeros(1, device=dev, dtype=torch.int64)
        self.rcols = torch.as_tensor(self.ROUTE_COLS, dtype=torch.long, device=dev)
        self.vec = vec
        self.model_id = id(model)
        self.on = True
        mb = self.buf.numel() * 2 / 2 ** 20
        return f"출발별 선생 넷, 버퍼 {mb:.0f} MB\n      " + "\n      ".join(lines)

    def check(self, lg):
        """고도 조건만 (선생이 넷이라 '선생과 같은 라이벌 상대 승률' 떼기는 없다)."""
        sp = self.spec
        if sp.alt is not None and len(self.alt_hist) >= ALT_WINDOW:
            m = sum(self.alt_hist) / len(self.alt_hist)
            if m <= sp.alt:
                return "고도", f"최근 {ALT_WINDOW} 이터 평균 최저 고도 {m:,.0f} ft <= 목표 {sp.alt:,.0f} ft"
        return None

    def close(self) -> None:
        for sub in self.subs:
            sub.close()
        super().close()

    @torch.no_grad()
    def record(self, S, obs_rows, a) -> None:
        lps = [sub.teacher_lp(S, obs_rows, a) for sub in self.subs]
        r = obs_rows.index_select(1, self.rcols).float()          # (m, 3) 쫓음 · 쫓김 · 정면 (원-핫, 나머지는 나란히)
        lp = lps[0]
        for k in range(3):
            lp = torch.where(r[:, k:k + 1] > 0.5, lps[k + 1], lp)
        self.buf.index_copy_(0, self.pos, lp.unsqueeze(0).to(self.buf.dtype))
        self.pos.add_(1)

    def tensors(self) -> list:
        if not self.on:
            return []
        ts = [self.buf, self.pos, self.rcols]
        for sub in self.subs:
            ts += [t for t in sub.tensors() if t is not None and t is not sub.buf]
        return ts

    def sig(self) -> tuple:
        return (id(self), self.on, id(self.buf), tuple(sub.sig() for sub in self.subs))

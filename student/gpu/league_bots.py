"""스크립트 봇 넷의 배치판 -- `circler` · `pursuit` · `lead` · `evader`.

`gpu/combat.py` 에는 `ace_deltas` **하나뿐**이다.  리그 부트스트랩은 봇 다섯을
한 배치에 같이 태우는 것이 전제라(`league.py` 의 4b 절), 나머지 넷이 배치로
돌아야 한다.  `combat.py` 는 다른 담당의 파일이라 여기에 따로 쓴다.

**이 파일 자체는 끝났고 원본과 대조까지 됐다** (`--verify`: pursuit/lead/ace/
circler 최대 오차 0.0, evader 위협 판정 2,048 개 전부 일치).  다만 이것을 쓰는
쪽 -- 초기 구간을 무엇으로 채울지 -- 이 미완이다 (`league.py` 머리말의 "미완"
절).  단계식으로 가든 한 배치에 다 태우든 봇을 배치로 돌려야 하는 것은 같으므로
버리지 말 것.  지금 학습 경로는 이 파일을 아직 부르지 않는다.

## 원본과 어떻게 맞추나

원본(`aircombat_gym/wvr/baselines.py`)은 `info` 딕셔너리 하나를 받는 순수
파이썬이다.  읽는 키는 일곱 개뿐이고 전부 `combat.look_batch` 가 이미 내주거나
`S` 에서 바로 나온다.

    ata_signed   look_batch    pursuit 의 조준
    ata_lead     look_batch    lead 의 조준 (부호 없음 -- 부호는 ata_signed 에서)
    lead_signed  look_batch    ace (이미 `combat.ace_deltas`)
    aa           look_batch    evader 의 위협 판정
    range        look_batch    evader 의 위협 판정, ace 의 접근 제어
    own_speed    S             v_kt.  |v| / KT_TO_MS  (바람이 없어 대지속도 = 진대기속도)
    alt_diff     S             상대 고도 - 내 고도 [ft]  (`base.py:199`)

`look_batch` 가 환경의 `Engagement` 와 같다는 것은 이미 `gpu/combat_verify.py`
가 확인했다 (ata/ata_signed/ata_lead/aa/r/r_dot/lead_signed).  그래서 여기서
확인할 것은 **그 위에 얹은 봇 로직뿐**이고, `--verify` 가 무작위 기하 수천 개에
대해 원본 파이썬 봇과 세 델타를 통째로 대조한다.

## 상태가 있는 봇 둘

    circler   `_carry` 누산기와 판마다 뽑는 선회율.  `Task._foe_for` 가
              U(1,5) deg/s 에 무작위 부호를 붙인다 (`my_env_config.py:177`).
    evader    `breaking` / `cooldown` / `side` 3 상태 기계.  판마다 난수를
              두 번 쓴다 (어느 쪽으로, 몇 초나).

둘 다 판이 끝나면 초기화해야 한다 -- `BotBank.reset(mask)` 가 그 자리다.
`GpuVec` 의 auto-reset 과 **같은 스텝에** 불러야 한다.  안 부르면 circler 가
지난 판의 선회 방향을 이어 가고, evader 가 새 판을 브레이크 중간부터 시작한다.

## 쓰는 법

    bank = BotBank(B, device="cuda")
    bank.reset()                       # 전부 새 판
    d = bank.deltas(S, seat=1)         # (B,3) -- 좌석 1 의 봇들이 내는 델타
    ...
    bank.reset(done)                   # 끝난 판만

어느 판이 어느 봇인지는 `bank.assign(idx)` 로 준다 -- `(B,)` long, `BOTS` 의
인덱스다.  리그 좌석표에서 그대로 만들어진다 (`league.League.bot_assign`).

    python gpu/league_bots.py --verify     원본 파이썬 봇과 대조
    python gpu/league_bots.py --bench      배치 비용
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combat as C                                        # noqa: E402

#: `wvr/baselines.LADDER` 와 **같은 순서**.  인덱스가 곧 봇 번호다.
BOTS = ("circler", "pursuit", "lead", "ace", "evader")

TURN = C.TURN_DEG          # 30 deg
DV = C.DV_KT               # 20 kt
DALT = C.DALT_FT           # 1000 ft
CORNER_KT = 500.0
DEG = 180.0 / math.pi

# circler -- `my_env_config.Spawn.foe_turn_deg_s`
CIRCLER_RATE = (1.0, 5.0)
# evader -- `wvr/baselines.Evader`
EV_THREAT_R = 2500.0
EV_THREAT_AA = math.radians(120.0)
EV_BREAK_LO_S, EV_BREAK_HI_S = 4.0, 8.0
EV_RECOVER_S = 1.0


def speed_kt(S: torch.Tensor) -> torch.Tensor:
    """`(B,2)` 속도 [kt].  환경의 `info["own_speed"]` = JSBSim 진대기속도다.

    이 시뮬에는 바람이 없어 대지속도와 같다 (`student/CLAUDE.md` 의 vx/vy 절).
    """
    v = S[..., C.IVX] ** 2 + S[..., C.IVY] ** 2 + S[..., C.IVZ] ** 2
    return torch.sqrt(v.clamp_min(0.0)) / C.KT_TO_MS


def alt_diff_ft(S: torch.Tensor) -> torch.Tensor:
    """`(B,2)` 상대 고도 - 내 고도 [ft].  `base.py:199` 와 같다."""
    h = S[..., C.IH] / C.FT
    return h.flip(1) - h


def _turn(ata_signed_rad: torch.Tensor, gain: float = 4.0) -> torch.Tensor:
    """`baselines.Bot._turn`.  라디안을 도로 바꿔 gain 을 곱하고 격자에 스냅."""
    return C._snap(ata_signed_rad * DEG * gain, TURN)


def pursuit_deltas(S, eng=None) -> torch.Tensor:
    """`(B,2,3)`.  기수를 상대에 맞추고, 코너 속도까지 가속, 고도를 맞춘다."""
    if eng is None:
        eng = C.look_batch(S)
    turn = _turn(eng["ata_signed"])
    dv = torch.where(speed_kt(S) < CORNER_KT,
                     torch.full_like(turn, DV), torch.zeros_like(turn))
    dalt = C._snap(alt_diff_ft(S) * 1.0, DALT)
    return torch.stack((turn, dv, dalt), dim=-1)


def lead_deltas(S, eng=None) -> torch.Tensor:
    """`(B,2,3)`.  `pursuit` 과 노력이 같고 **조준점만** 다르다.

    `ata_lead` 는 부호가 없어서 `ata_signed` 의 부호를 빌린다 -- 원본
    (`baselines.Lead.act`) 이 정확히 그렇게 한다.  `ace` 가 쓰는 `lead_signed`
    와 다른 점이 여기이고, "피퍼가 기수를 넘어가는 순간" 에 둘이 갈린다.
    """
    if eng is None:
        eng = C.look_batch(S)
    sgn = torch.sign(eng["ata_signed"])
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)   # copysign(1, 0) = +1
    turn = _turn(eng["ata_lead"] * sgn)
    dv = torch.where(speed_kt(S) < CORNER_KT,
                     torch.full_like(turn, DV), torch.zeros_like(turn))
    dalt = C._snap(alt_diff_ft(S) * 1.0, DALT)
    return torch.stack((turn, dv, dalt), dim=-1)


class BotBank:
    """봇 다섯을 배치로 몬다.  상태가 있는 둘(circler·evader)을 여기서 들고 있다.

    `assign` `(B,)` 가 판마다 어느 봇인지 정한다.  좌석 블록이 연속이므로
    리그 좌석표에서 바로 만들어지고, 사이클 경계에서만 바뀐다.
    """

    def __init__(self, n: int, device="cuda", dtype=torch.float32,
                 seed: int = 0) -> None:
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = dtype
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        f = dict(device=self.device, dtype=dtype)
        self.who = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        # circler
        self.carry = torch.zeros(self.n, **f)
        self.rate = torch.zeros(self.n, **f)
        # evader
        self.breaking = torch.zeros(self.n, device=self.device, dtype=torch.int32)
        self.cooldown = torch.zeros(self.n, device=self.device, dtype=torch.int32)
        self.side = torch.ones(self.n, **f)
        self.reset()

    def assign(self, who: torch.Tensor) -> None:
        """`(B,)` long -- `BOTS` 인덱스.  판마다 어느 봇이 앉는가."""
        self.who.copy_(who.to(self.device))

    def _u(self, lo: float, hi: float) -> torch.Tensor:
        return torch.rand(self.n, generator=self.gen, device=self.device,
                          dtype=self.dtype) * (hi - lo) + lo

    def reset(self, mask: torch.Tensor | None = None) -> None:
        """판이 새로 시작된 자리의 봇 상태를 초기화한다.

        `mask=None` 이면 전부.  **`GpuVec` 의 auto-reset 과 같은 스텝에** 불러야
        한다 -- 안 부르면 circler 가 지난 판의 선회를 이어 간다.
        분기가 없다 (`torch.where` 뿐) -- CUDA 그래프 안에서도 돌 수 있게.
        """
        rate = self._u(*CIRCLER_RATE)
        flip = torch.rand(self.n, generator=self.gen, device=self.device) < 0.5
        rate = torch.where(flip, -rate, rate)
        z = torch.zeros_like(self.carry)
        zi = torch.zeros_like(self.breaking)
        if mask is None:
            self.carry.copy_(z)
            self.rate.copy_(rate)
            self.breaking.copy_(zi)
            self.cooldown.copy_(zi)
            self.side.fill_(1.0)
            return
        m = mask.to(self.device)
        self.carry.copy_(torch.where(m, z, self.carry))
        self.rate.copy_(torch.where(m, rate, self.rate))
        self.breaking.copy_(torch.where(m, zi, self.breaking))
        self.cooldown.copy_(torch.where(m, zi, self.cooldown))
        self.side.copy_(torch.where(m, torch.ones_like(self.side), self.side))

    # -- 상태가 있는 둘 ------------------------------------------------------

    def _circler(self) -> torch.Tensor:
        """`(B,3)`.  선회율을 **누산**해 격자 한 칸이 찰 때마다 한 번 꺾는다.

        원본이 듀티 사이클이 아니라 누산인 이유가 주석에 있다 -- `period` 마다
        한 번 명령하면 600/period deg/s 를 요구하게 되어 기체(12 deg/s)가 늘
        포화하고, 어떤 주기를 넣어도 같은 6.9 deg/s 가 나왔다.
        """
        self.carry.add_(self.rate / C.DECISION_HZ)
        fire = self.carry.abs() >= abs(TURN)
        step = torch.sign(self.rate) * TURN
        self.carry.copy_(torch.where(fire, self.carry - step, self.carry))
        turn = torch.where(fire, step, torch.zeros_like(step))
        z = torch.zeros_like(turn)
        return torch.stack((turn, z, z), dim=-1)

    def _evader(self, eng, seat: int) -> torch.Tensor:
        """`(B,3)`.  순항하다가 위협받으면 무작위 방향으로 4~8 초 하드 브레이크.

        원본과 같은 3 상태다.  `aa` 는 **시선과 상대 기수의 각**이라 상대가
        나를 겨눌 때 pi 에 가깝다 -- 원본 주석이 "출시된 판은 이 부등호가
        반대였고 그래서 한 판에 3 번이 아니라 0.1 번 브레이크했다" 고 적어 둔
        바로 그 자리다.  부등호를 그대로 옮긴다.
        """
        r = eng["r"][:, seat]
        aa = eng["aa"][:, seat]
        threatened = (r < EV_THREAT_R) & (aa > EV_THREAT_AA)

        brk = self.breaking > 0
        cool = self.cooldown > 0
        start = (~brk) & (~cool) & threatened

        # 새로 브레이크 -- 난수 둘을 **매 스텝** 뽑는다 (분기 없이 쓰려고).
        # 원본은 시작하는 순간에만 뽑지만, 안 쓰는 값은 버려지므로 결과가 같다.
        dur = (C.DECISION_HZ * self._u(EV_BREAK_LO_S, EV_BREAK_HI_S)).to(torch.int32)
        newside = torch.where(
            torch.rand(self.n, generator=self.gen, device=self.device) < 0.5,
            torch.ones_like(self.side), -torch.ones_like(self.side))

        self.side.copy_(torch.where(start, newside, self.side))
        one = torch.ones_like(self.breaking)
        self.breaking.copy_(torch.where(
            brk, self.breaking - one,
            torch.where(start, dur, self.breaking)))
        self.cooldown.copy_(torch.where(
            brk, self.cooldown,
            torch.where(start, torch.full_like(self.cooldown,
                                               int(C.DECISION_HZ * EV_RECOVER_S)),
                        torch.where(cool, self.cooldown - one, self.cooldown))))

        turning = brk | start
        turn = torch.where(turning, self.side * TURN, torch.zeros_like(self.side))
        run = torch.where(speed_kt_seat(eng, self, turn) < CORNER_KT,
                          torch.full_like(turn, DV), torch.zeros_like(turn))
        dv = torch.where(turning, torch.zeros_like(turn), run)
        z = torch.zeros_like(turn)
        return torch.stack((turn, dv, z), dim=-1)

    # -- 한 스텝 ------------------------------------------------------------

    def deltas(self, S: torch.Tensor, seat: int = 1,
               eng: dict | None = None) -> torch.Tensor:
        """`(B,3)` -- 좌석 `seat` 에 앉은 봇들이 내는 델타.

        **다섯을 전부 계산하고 `who` 로 고른다.**  낭비처럼 보이지만 이 엔진의
        비용은 원소 수가 아니라 커널 개수라, 판을 갈라 부르면 커널이 다섯 배가
        된다 (`combat.py` 의 branchless 리셋과 같은 이유).  상태가 있는 둘은
        어차피 매 스텝 갱신해야 하므로 고르는 것이 의미도 없다.
        """
        if eng is None:
            eng = C.look_batch(S)
        self._spd = speed_kt(S)[:, seat]
        d = torch.stack((
            self._circler(),
            pursuit_deltas(S, eng)[:, seat],
            lead_deltas(S, eng)[:, seat],
            C.ace_deltas(S, eng)[:, seat],
            self._evader(eng, seat),
        ), dim=0)                                   # (5, B, 3)
        idx = self.who.view(1, -1, 1).expand(1, self.n, 3)
        return d.gather(0, idx).squeeze(0)


def speed_kt_seat(eng, bank, like) -> torch.Tensor:
    """`deltas` 가 재 둔 좌석 속도.  evader 가 순항 중 가속을 결정하는 데 쓴다."""
    return bank._spd


# ===========================================================================
# 대조 -- 원본 파이썬 봇과 세 델타를 통째로 비교한다
# ===========================================================================


def _info_rows(S: torch.Tensor, eng: dict, seat: int) -> list[dict]:
    """배치 기하 -> 원본 봇이 읽는 `info` 딕셔너리들.

    원본 봇이 읽는 키는 일곱 개뿐이다.  나머지는 안 넣는다 -- 넣으면
    "원본이 무엇을 읽는지" 가 흐려진다.
    """
    spd = speed_kt(S)[:, seat].tolist()
    adf = alt_diff_ft(S)[:, seat].tolist()
    out = []
    for i in range(S.shape[0]):
        out.append(dict(
            ata_signed=float(eng["ata_signed"][i, seat]),
            ata_lead=float(eng["ata_lead"][i, seat]),
            lead_signed=float(eng["lead_signed"][i, seat]),
            aa=float(eng["aa"][i, seat]),
            range=float(eng["r"][i, seat]),
            range_rate=float(eng["r_dot"][i, seat]),
            own_speed=spd[i], alt_diff=adf[i]))
    return out


def verify(n: int = 2048, seed: int = 0, device="cpu") -> int:
    """무작위 기하에서 원본과 대조.  다르면 0 이 아닌 값을 돌려준다."""
    from aircombat_gym.wvr.baselines import Ace, Lead, Pursuit

    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    S = torch.zeros(n, 2, 9, device=device)
    for s in range(2):
        S[:, s, C.IX] = (torch.rand(n, generator=g, device=device) - 0.5) * 8000
        S[:, s, C.IY] = (torch.rand(n, generator=g, device=device) - 0.5) * 8000
        S[:, s, C.IH] = 6096.0 + (torch.rand(n, generator=g, device=device) - 0.5) * 1200
        S[:, s, C.IPSI] = (torch.rand(n, generator=g, device=device) - 0.5) * 2 * math.pi
        S[:, s, C.ITHETA] = (torch.rand(n, generator=g, device=device) - 0.5) * 0.6
        v = (300 + torch.rand(n, generator=g, device=device) * 350) * C.KT_TO_MS
        S[:, s, C.IVX] = torch.sin(S[:, s, C.IPSI]) * v
        S[:, s, C.IVY] = torch.cos(S[:, s, C.IPSI]) * v
        S[:, s, C.IVZ] = (torch.rand(n, generator=g, device=device) - 0.5) * 40

    eng = C.look_batch(S)
    seat = 1
    rows = _info_rows(S, eng, seat)
    bad = 0
    print(f"{'봇':>9}  {'판':>6}  {'최대 오차 (turn, dv, dalt)':>34}   결과")
    for name, bot, fn in (("pursuit", Pursuit(), pursuit_deltas),
                          ("lead", Lead(), lead_deltas),
                          ("ace", Ace(), C.ace_deltas)):
        mine = fn(S, eng)[:, seat]
        ref = torch.tensor([bot.act(r) for r in rows], dtype=mine.dtype)
        err = (mine - ref).abs().max(0).values.tolist()
        ok = max(err) == 0.0
        bad += 0 if ok else 1
        print(f"{name:>9}  {n:6d}  {err[0]:10.1f} {err[1]:10.1f} {err[2]:10.1f}   "
              f"{'일치' if ok else '** 다르다 **'}")

    # circler -- 상태가 있으므로 시간을 따라 돌린다
    from aircombat_gym.wvr.baselines import Circler
    k = 64
    bank = BotBank(k, device=device, seed=7)
    bank.assign(torch.zeros(k, dtype=torch.int64))
    refs = [Circler(float(r)) for r in bank.rate.tolist()]
    for b in refs:
        b.reset()
    err = 0.0
    for _ in range(400):
        mine = bank._circler()[:, 0]
        ref = torch.tensor([b.act(None)[0] for b in refs], dtype=mine.dtype)
        err = max(err, float((mine - ref).abs().max()))
    ok = err == 0.0
    bad += 0 if ok else 1
    print(f"{'circler':>9}  {k*400:6d}  {err:10.1f} {0.0:10.1f} {0.0:10.1f}   "
          f"{'일치' if ok else '** 다르다 **'}  (400 스텝 x {k} 판, 선회율 각각)")

    # evader -- 난수가 얽혀 있어 델타를 직접 대조할 수 없다.  **분포**를 본다.
    print(f"\n[evader]  난수를 쓰므로 값이 아니라 분포를 본다 "
          f"(원본도 판마다 다르게 돈다)")
    print(f"  위협 판정: r < {EV_THREAT_R:.0f} m **그리고** aa > "
          f"{math.degrees(EV_THREAT_AA):.0f} deg -- 부등호 방향이 원본과 같다")
    thr = ((eng["r"][:, seat] < EV_THREAT_R)
           & (eng["aa"][:, seat] > EV_THREAT_AA))
    ref_thr = torch.tensor([(r["range"] < EV_THREAT_R) and (r["aa"] > EV_THREAT_AA)
                            for r in rows])
    same = bool((thr.cpu() == ref_thr).all())
    bad += 0 if same else 1
    print(f"  무작위 기하 {n} 개에서 위협 판정이 원본과 "
          f"{'전부 같다' if same else '** 다르다 **'}  "
          f"(위협 {int(thr.sum())} / {n})")
    bnk = BotBank(4096, device=device, seed=3)
    bnk.assign(torch.full((4096,), BOTS.index("evader"), dtype=torch.int64))
    bnk._spd = torch.full((4096,), 400.0)
    e2 = {k2: v[:4096] if v.shape[0] >= 4096 else v.repeat(4096 // v.shape[0] + 1, 1)[:4096]
          for k2, v in eng.items()}
    lens = []
    for _ in range(200):
        bnk._evader(e2, seat)
    for _ in range(2000):
        bnk._evader(e2, seat)
        lens.append(float((bnk.breaking > 0).float().mean()))
    print(f"  브레이크 지속 {EV_BREAK_LO_S}~{EV_BREAK_HI_S} s, 회복 "
          f"{EV_RECOVER_S} s -- 브레이크 중인 비율 {sum(lens)/len(lens):.3f}")
    return bad


def bench(B: int = 16_368, device="cuda") -> None:
    """봇 다섯을 배치로 모는 값.  `look_batch` 를 한 번만 부르는 것이 요점이다."""
    import time
    if not torch.cuda.is_available():
        print("cuda 가 없다 -- 건너뛴다")
        return
    S = torch.randn(B, 2, 9, device=device)
    S[..., C.IH] = 6096.0
    S[..., C.IVX] = 200.0
    S[..., C.IVY] = 100.0
    bank = BotBank(B, device=device)
    bank.assign(torch.randint(0, 5, (B,), device=device))

    def t(fn, k=40):
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / k * 1e3

    t_look = t(lambda: C.look_batch(S))
    eng = C.look_batch(S)
    t_ace = t(lambda: C.ace_deltas(S, eng))
    t_all = t(lambda: bank.deltas(S, 1, eng))
    t_full = t(lambda: bank.deltas(S, 1))
    print(f"[봇 다섯, 배치 {B:,}]  [ms]")
    print(f"  look_batch 한 번            {t_look:7.3f}")
    print(f"  ace 만 (eng 재사용)         {t_ace:7.3f}")
    print(f"  다섯 전부 (eng 재사용)      {t_all:7.3f}")
    print(f"  다섯 전부 (look_batch 포함) {t_full:7.3f}")
    print(f"\n  그래프 스텝이 11~13 ms 이므로 부트스트랩 구간에 "
          f"+{t_full/12.0*100:.0f} % 다.")
    print(f"  성숙 단계에서는 ace 만 남고 그것은 `mix_ace` 로 그래프 안이라 "
          f"+1.8 % 로 돌아간다.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--n", type=int, default=2048)
    a = ap.parse_args(argv)
    if not (a.verify or a.bench):
        a.verify = True
    rc = 0
    if a.verify:
        rc = verify(a.n)
        print(f"\n{'전부 일치' if rc == 0 else f'{rc} 개가 다르다'}")
    if a.bench:
        bench()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

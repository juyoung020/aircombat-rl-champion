"""물리 -> 시계 -> 교전 판정을 **CUDA 커널 하나**로 (`docs/목표_구조_생성_커널.md` 의 시뮬 메가 커널 앞 단계).

원본은 그대로다 -- 손 커널 셋 (`fused_fdm` 결정 한 스텝 · `fused_combat` 기하 · 장부 · 판정 · `fused_reset` 판 리셋) 이
커널 몸통을 장치 함수 (`fdm_step_row` · `engage_row` · `fdm_reset_row`) 로 내고, 각자의 커널은 그 함수를 부르는 얇은
껍데기다.  여기서는 같은 장치 함수를 소스째 이어 붙여 (교전 쪽은 이름이 겹치는 도우미가 있어 `namespace cbt`) 한 커널이
차례로 부른다:

    기체 i (스레드 i, 판 e = i/2 의 두 기체는 같은 워프의 이웃 레인)
      fdm_step_row(i)                -> S_out (= 물리 뒤 상태 S2) 행 i, 엔진 상태 `eng.S` 행 i 에 복사
      __syncwarp()                    두 기체가 다 움직인 뒤
      짝수 레인만: n_step + 1, t = n_step x DT, engage_row(e)

`BatchEngine.step` 의 `dyn.step` (행동 쌓기 + `fdm_step`) -> `_clock` -> `fused_combat.engage` 세 커널과 같은 연산 ·
같은 순서라 비트가 같다 (`--fmad=false`, `python -m gpu.fused_phys` 가 옛 사슬과 댄다).  판 리셋 (`fdm_reset_row`) 은 교전
판정 뒤의 생성 커널 (`_post_engage` -- 고도 띠 · 난수 출발 배치) 이 끝난 뒤라 아직 따로 돈다.

끄기 `AIRCOMBAT_FUSED_PHYS=0`.
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fused_core as FC                                             # noqa: E402

ENABLED = os.environ.get("AIRCOMBAT_FUSED_PHYS", "1") != "0"

_PHYS = r"""
// 물리 (기체마다) -> 엔진 상태 복사 -> 시계 · 교전 판정 (판마다, 짝수 레인)
extern "C" __global__ void __launch_bounds__(128)
phys_step(FDM_ARGS, REAL* S_eng, int* nstep_w, REAL* t_b, int timeout_steps, double cone_d, double lock_d,
          int flat, double flat_d, REAL* track, REAL* health,
          REAL* o_ata, REAL* o_ats, REAL* o_atl, REAL* o_lds, REAL* o_aa, REAL* o_r, REAL* o_rdot,
          unsigned char* o_wez, REAL* o_dmg, REAL* o_ax, REAL* o_ay, REAL* o_dealt, long long* o_outcome,
          unsigned char* o_done, REAL* o_health, REAL* o_track)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool act = i < N;
    if (act) {
        fdm_step_row(i, FDM_NAMES);
        const REAL* so = S_out + 9 * (size_t)i;
        REAL* se = S_eng + 9 * (size_t)i;
        #pragma unroll
        for (int k = 0; k < 9; ++k) se[k] = so[k];
    }
    __syncwarp();                       // 판 e 의 두 기체 (레인 2e, 2e+1) 가 다 움직였다
    if (act && !(i & 1)) {
        const int e = i >> 1;
        const int ns = nstep_w[e] + 1;  // `BatchEngine._clock`: n_step + 1, t = float(n_step) x DT
        nstep_w[e] = ns;
        t_b[e] = (REAL)ns * cbt_DT;
        cbt::engage_row(e, N >> 1, S_eng, track, health, nstep_w, timeout_steps, cone_d, lock_d, flat, flat_d,
                        o_ata, o_ats, o_atl, o_lds, o_aa, o_r, o_rdot, o_wez, o_dmg, o_ax, o_ay, o_dealt, o_outcome,
                        o_done, o_health, o_track);
    }
}
"""


def make_source(dyn, dbl: bool) -> str:
    import fused_fdm as FF
    import fused_combat as FCB
    cb = FCB._source(dbl)
    # 교전 소스: 머리 (매크로) 는 밖에, 도우미 · 커널은 `namespace cbt` 안에 (코어의 `cl` · `wrap_pi` 와 이름이 겹친다)
    head, body = cb.split("typedef REAL R;", 1)
    return (FF.dev_source(dyn, dbl) + head + "#define cbt_DT DT_\nnamespace cbt {\ntypedef REAL R;" + body
            + "\n}\n" + _PHYS)


def supported(eng) -> bool:
    import fused_combat as FCB
    d = eng.dyn
    return (ENABLED and getattr(eng, "_fused_combat", False) and FCB.supported(eng)
            and getattr(d, "_fused", None) is not None and getattr(d, "N", None) == 2 * eng.n)


_K: dict = {}


def _kern(dyn, dbl: bool):
    f = dyn._fused
    key = ("phys", dbl, f._nz_lag, FC._mass_key(dyn.mass), torch.cuda.current_device())
    return FC._load(key, lambda: make_source(dyn, dbl), "phys_step")


def step(eng, actions):
    """`BatchEngine.step` 의 물리 · 시계 · 교전 판정.  `actions` = `(n, 2, 3)` 엔진 델타 (엔진 dtype, 연속).
    `(S2, eng dict, done, outcome, health 사본, track 사본, dealt)` -- `dyn.step` + `_clock` + `fused_combat.engage` 와 같다."""
    d = eng.dyn
    f = d._fused
    if bool(d.ap.nz_lag) != f._nz_lag:
        raise RuntimeError("fused_phys: 붙인 뒤 ap.nz_lag 가 바뀌었다")
    n, dt, dev = eng.n, eng.dtype, eng.device
    acts = actions.reshape(d.N, 3)
    if acts.dtype != d.dtype or not acts.is_contiguous():
        acts = acts.to(d.dtype).contiguous()
    S2 = torch.empty((n, 2, 9), device=dev, dtype=dt)
    fk = dict(device=dev, dtype=dt)
    keys = ("ata", "ata_signed", "ata_lead", "lead_signed", "aa", "r", "r_dot")
    out = {k: torch.empty(n, 2, **fk) for k in keys}
    in_wez = torch.empty(n, 2, device=dev, dtype=torch.bool)
    dmg, ax, ay, dealt = (torch.empty(n, 2, **fk) for _ in range(4))
    outcome = torch.empty(n, device=dev, dtype=torch.int64)
    done = torch.empty(n, device=dev, dtype=torch.bool)
    hc, tc = torch.empty(n, 2, **fk), torch.empty(n, 2, **fk)
    flat = eng.flat_damage is not None
    null = f._null
    args = [d.N, 6, 1, 1, *FC.core_state(d), f.env,
            d.ap._state, d.ap.n_max._nan, d.tg.psi_cmd, d.tg.v_cmd_kt, d.tg.alt_cmd_ft, d._engine_trim, d.ap_cmd,
            acts, S2, null, null,
            eng.S, eng.n_step, eng.t, int(eng._timeout_steps), float(eng.cone_deg), float(eng.track_lock),
            (2 if getattr(eng, 'aim_aspect', False) else (1 if eng.flat_damage is not None else 0)), float(eng.flat_damage) if flat else 0.0, eng.track, eng.health,
            *[out[k] for k in keys], in_wez, dmg, ax, ay, dealt, outcome, done, hc, tc]
    _kern(d, dt == torch.float64)(grid=((d.N + 127) // 128, 1, 1), block=(128, 1, 1), args=args)
    eng_d = dict(ata=out["ata"], ata_signed=out["ata_signed"], ata_lead=out["ata_lead"],
                 lead_signed=out["lead_signed"], aa=out["aa"], r=out["r"], r_dot=out["r_dot"],
                 in_wez=in_wez, damage_rate=dmg, aim_dx=ax, aim_dy=ay)
    return S2, eng_d, done, outcome, hc, tc, dealt


# =============================================================================
# 자체 검사 -- 옛 사슬 (dyn.step -> _clock -> fused_combat.engage) 과 비트로
# =============================================================================

def selftest(n: int = 4096, steps: int = 400, seed: int = 0) -> int:
    import combat as C
    import fused_combat as FCB
    torch.manual_seed(seed)
    engs = [C.BatchEngine(n, device="cuda", seed=seed) for _ in range(2)]
    for e in engs:
        e.reset(seed=seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + 1)
    h = torch.tensor(C.DELTA_HEADING_DEG, device="cuda")
    v = torch.tensor(C.DELTA_SPEED_KT, device="cuda")
    bad = 0
    names = ("S2", "done", "outcome", "hc", "tc", "dealt")
    for t in range(steps):
        ih = torch.randint(0, len(h), (n, 2), generator=gen, device="cuda")
        iv = torch.randint(0, len(v), (n, 2), generator=gen, device="cuda")
        acts = torch.stack((h[ih], v[iv], torch.zeros_like(h[ih])), -1).to(engs[0].dtype).contiguous()
        a, b = engs
        # 옛 사슬
        S2a = a.dyn.step(a.S, acts[..., 0], acts[..., 1], acts[..., 2])
        a._clock(S2a)
        ea, da, oa, ha, ta, xa = FCB.engage(a)
        # 묶음
        S2b, eb, db, ob, hb, tb, xb = step(b, acts)
        res = [(x, y) for x, y in zip((S2a, da, oa, ha, ta, xa), (S2b, db, ob, hb, tb, xb))]
        res += [(ea[k], eb[k]) for k in ea]
        res += [(a.S, b.S), (a.t, b.t), (a.n_step, b.n_step), (a.track, b.track), (a.health, b.health)]
        res += [(x, y) for x, y in zip(FC.core_state(a.dyn), FC.core_state(b.dyn))]
        for j, (x, y) in enumerate(res):
            if not torch.equal(x.view(torch.uint8) if x.dtype != torch.bool else x,
                               y.view(torch.uint8) if y.dtype != torch.bool else y):
                bad += 1
                if bad <= 5:
                    print(f"  스텝 {t}: 갈림 {names[j] if j < len(names) else j} {tuple(x.shape)}")
        # 끝난 판은 두 엔진 다 같은 난수로 다시 뽑는다 (같은 생성기 씨앗 -- 비트 같은 상태가 이어진다)
        for e, dd in ((a, da), (b, db)):
            e._reset_where(dd)
    torch.cuda.synchronize()
    print(f"=== fused_phys 대 옛 사슬 (dyn.step -> _clock -> engage): 판 {n} x {steps} 스텝, "
          f"끝난 판 {int(engs[0].episodes)} / {int(engs[1].episodes)}, 갈린 것 {bad} -- {'통과' if bad == 0 else '실패'}")
    return int(bad > 0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    sys.exit(selftest(a.n, a.steps))

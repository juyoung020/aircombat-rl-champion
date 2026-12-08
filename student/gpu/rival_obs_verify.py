"""`gpu/rival_obs.py` 검증 -- 판 r 실행에서 만든 라이벌(판 q) 입력이 판 q 실행의 상대 관측과 비트로 같은가.

판 1 ~ 7 실행 일곱 벌(`GpuVec`, 같은 씨앗)을 **같은 행동**(학습자 · 상대 둘 다 무작위)으로 나란히
돌린다.  물리는 관측 판과 무관하므로 일곱 엔진의 상태가 매 스텝 같아야 하고 (확인한다), 그 위에서
판 r 실행에 판 q 라이벌 구간을 대고 만든 입력을 판 q 실행의 `foe_stack` 같은 구간과 댄다 (49 짝).
판 시계를 판마다 흩어 두고 시작해 (`--no-stagger` 로 끈다) 시간초과가 매 스텝 몇 판씩 따로 끝나게
하고, 중간에 `reset()` 통째 리셋도 지난다.

통째 리셋 직후 몇 스텝(`--window`)은 따로 센다 -- `GpuVec.reset()` 은 상대 첫 관측을 **torch 판**
`BatchState` 로 내고 그 뒤로는 융합 커널을 쓴다 (판 q 실행 자신의 두 경로).  라이벌 입력은 늘 융합
커널이라 그 창에서 fp16 한 눈금 다를 수 있다 (관측 본체를 따로 드는 짝만).  첫 창은 판 시계를 흩은
값(남은 시간 · 무게 칸)도 판 q 실행이 리셋 때 이미 낸 것과 다르므로 세지 않는다.  창 밖(보통 판 경계
전부)은 비트로 같아야 한다.

    python gpu/rival_obs_verify.py                 # 기본 n 1,024, 스텝 700, t_max 15 s
    python gpu/rival_obs_verify.py --steps 300 --n 256
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch                                                     # noqa: E402

from gpu.vec import GpuVec                                       # noqa: E402
from gpu import rival_obs as RO                                  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--t-max", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reset-at", type=int, default=450, help="이 스텝에서 통째 리셋 (vec.reset)")
    ap.add_argument("--window", type=int, default=8, help="통째 리셋 뒤 따로 세는 스텝 수")
    ap.add_argument("--no-stagger", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--versions", type=int, nargs="+", help="이 판들만 (기본 rival_obs.LAYOUT 전부)")
    ap.add_argument("--graph", action="store_true",
                    help="입력 만들기 · 행동 기록을 CUDA 그래프로 녹화해 재생한다 (`League._rival_step` 처럼)")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    vs = sorted(a.versions or RO.LAYOUT)
    n, lo, hi = a.n, a.n // 4, (3 * a.n) // 4
    vecs = {}
    for v in vs:
        g = GpuVec(n, device="cuda", opponent="self", t_max=a.t_max, seed=a.seed, graph="off",
                   bootstrap=True, log_envs=0, replay_env=None, obs_version=v)
        g._step_foe = lambda: None                    # 상대 행동은 아래에서 직접 싣는다
        if g.foe_dim != RO.foe_width(v):
            print(f"판 {v}: foe_dim {g.foe_dim} != rival_obs 폭 {RO.foe_width(v)}")
            return 1
        vecs[v] = g
    for g in vecs.values():
        g.reset(seed=a.seed)
    if not a.no_stagger:
        # 판 시계를 흩는다 -- 엔진의 판 스텝 수 · 시각만 (관측 상태는 이미 새 판) -> 시간초과가 따로 난다
        off = torch.randint(0, int(vecs[vs[0]].eng._timeout_steps), (n,), device="cuda")
        for g in vecs.values():
            g.eng.n_step.copy_(off.to(g.eng.n_step.dtype))
            g.eng.t.copy_(off.to(g.eng.t.dtype) * 0.05)
    pairs = [(r, q) for r in vs for q in vs]
    bld = {(r, q): (RO.RivalObs(vecs[r], q, r, lo, hi) if RO.plan(q, r) == "build" else None)
           for r, q in pairs}
    worst, bad = {k: 0.0 for k in pairs}, {k: 0 for k in pairs}
    wworst, wbad = {k: 0.0 for k in pairs}, {k: 0 for k in pairs}
    edges = 0
    ref_v = vs[0]
    fa_buf = torch.zeros(n, dtype=torch.long, device="cuda")
    graphs = {}

    def run(r, q, b):
        """만들기 + 행동 기록 (fa_buf).  `--graph` 면 첫 번째는 eager, 그 뒤로 녹화 재생."""
        g = vecs[r]

        def f():
            x = b(g.eng.S, g.foe_stack[lo:hi])
            b.note_action(fa_buf[lo:hi])
            return x
        if not a.graph:
            return f()
        if (r, q) not in graphs:
            x = f().clone()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out = f()
            graphs[(r, q)] = (gr, out)
            return x
        graphs[(r, q)][0].replay()
        return graphs[(r, q)][1]
    for t in range(a.steps):
        if t == a.reset_at:
            for g in vecs.values():
                g.reset(seed=None)
        S0 = vecs[ref_v].eng.S
        for v, g in vecs.items():
            if not torch.equal(g.eng.S, S0):
                print(f"스텝 {t}: 판 {v} 엔진 상태가 판 {ref_v} 와 다르다 -- 대조가 성립하지 않는다")
                return 1
        fa = torch.randint(0, 9, (n,), device="cuda")
        fa_buf.copy_(fa)
        own = torch.randint(0, 9, (n,), device="cuda")
        if t < a.window:
            for (r, q), b in bld.items():           # 첫 창 -- 상태만 굴린다 (세지 않는다)
                if b is not None:
                    run(r, q, b)
        inwin = a.reset_at <= t < a.reset_at + a.window
        for (r, q), b in (bld.items() if t >= a.window else ()):
            g = vecs[r]
            x = (run(r, q, b) if b is not None
                 else g.foe_stack[lo:hi, :RO.foe_width(q)])
            ref = vecs[q].foe_stack[lo:hi]
            if x.shape != ref.shape:
                print(f"판 {r} 실행 / 판 {q} 라이벌: 폭 {tuple(x.shape)} != {tuple(ref.shape)}")
                return 1
            d = (x - ref).abs()
            W, B = (wworst, wbad) if inwin else (worst, bad)
            W[(r, q)] = max(W[(r, q)], float(d.max()))
            B[(r, q)] += int((d > 0).sum())
            if a.debug and int((d > 0).sum()):
                cols = torch.nonzero((d > 0).any(0)).flatten().tolist()
                print(f"  스텝 {t} 판 {r}/{q}: 칸 {cols[:12]} 행 {int((d > 0).any(1).sum())}")
        for g in vecs.values():
            dpsi, dv = g._decode(fa)
            g._foe_act_in.copy_(fa)
            g._foe_del_in[:, 0].copy_(dpsi)
            g._foe_del_in[:, 1].copy_(dv)
        done = None
        for g in vecs.values():
            _, _, done, _ = g.step(own)
        edges += int(done[lo:hi].sum())
        for b in bld.values():
            if b is not None:
                b.push_learner(own[lo:hi], done[lo:hi])
    fails = 0
    print(f"라이벌 입력 대조{' (CUDA 그래프 재생)' if a.graph else ''} -- 환경 {n} 중 구간 [{lo}, {hi}), {a.steps} 스텝, 판 경계 {edges} + 통째 리셋 1")
    print(f"  최대 |차| -- 처음 {a.window} 스텝 뒤, 통째 리셋 뒤 {a.window} 스텝 창 밖 (괄호: 창 안).  앞칸 = 상대 관측 앞 칸 그대로, "
          "만듦 = rival_obs")
    print("  실행 / 라이벌" + "".join(f"{q:>19d}" for q in vs))
    for r in vs:
        row = []
        for q in vs:
            k = (r, q)
            tag = "앞칸" if bld[k] is None else "만듦"
            row.append(f"{tag} {worst[k]:.0e} ({wworst[k]:.0e})".rjust(19))
            fails += bad[k] > 0
        print(f"  판 {r}        " + "".join(row))
    print(f"  {'OK' if not fails else 'FAIL'}  {len(pairs) - fails} / {len(pairs)} 짝이 창 밖에서 비트로 같다 "
          f"(창 안 최대 {max(wworst.values()):.1e}, 차가 난 원소 {sum(wbad.values())})")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

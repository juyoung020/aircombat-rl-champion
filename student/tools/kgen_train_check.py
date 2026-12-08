"""생성 커널 (`gpu/kgen`) 이 붙은 **실제 학습 경로** 시험 -- 인자 없이 = 지금 본학습 설정 (라이벌 · 착취자 · 좌석
몰아주기 · 롤아웃 그래프 켬 · 판 위상 흩뜨리기) 을 환경 수만 줄여 `--iters` 이터 돌린다.  중간에 좌석을 다시 짠다
(`_replan`: 그대로 다시 짜기 · 착취자 하나 휴식 · 복귀) -- 다시 짠 뒤 라이벌 구간 모양이 바뀌는 경로.

통과 = 오류 없이 끝나고, 생성 커널이 하나도 torch 판으로 물러서지 않았다 (`[kgen] ...` 줄 없음 -- 대조 실패 ·
생성 못 함 · 그래프 녹화 중 처음 보는 모양 전부).

    cd student
    PYTHONUTF8=1 python tools/kgen_train_check.py --iters 30 -- --envs 4224 --run kt --runs-dir <스크래치> --scratch
"""
from __future__ import annotations

import argparse
import builtins
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402


ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--replans", type=int, default=0,
                help="이터 3 부터 이터마다 착취자 '찾았다' 를 뒤집어 좌석 재배치를 잦게 (0 = 이터 5 · 15 두 번)")
ap.add_argument("--rest-k", type=int, default=1,
                help="재배치마다 '찾았다' 를 뒤집는 착취자 수 (3 = 본학습 11-26 처럼 셋이 쉬어 라이벌 구간 크기까지 바뀐다)")
ap.add_argument("--cap-gb", type=float, default=None, help="VRAM 상한 (기본 gpu_cap.CAP_GB)")
ap.add_argument("--no-kgen", action="store_true", help="비교용 (메모리): 생성 커널 없이 -- 통과 판정은 안 한다")
a, rest = ap.parse_known_args()
gpu_cap.cap(a.cap_gb or gpu_cap.CAP_GB)
if rest and rest[0] == "--":
    rest = rest[1:]

import gpu.train_gpu as T  # noqa: E402
import league as _league  # noqa: E402

_league.REPLAN_HOLD_IT = 1
from gpu import kgen as KG  # noqa: E402

_skip = [x for x in os.environ.get("KT_SKIP", "").split(",") if x]
if _skip:                                       # 메모리 원인 찾기: 이 자리들은 생성하지 않는다
    _tg = KG.targets
    KG.targets = lambda vec: [t for t in _tg(vec) if t[0] not in _skip]
if os.environ.get("KT_NOFOE"):
    import league as _LGx
    _fs = list(_LGx.SAMPLE_FNS)
    _ap0 = KG.apply

    def _ap1(vec, verify=True):
        r = _ap0(vec, verify)
        _LGx.SAMPLE_FNS[:] = _fs
        vec._kgen.pop("foe.softmax", None)
        vec._kgen.pop("foe.sample", None)
        return r
    KG.apply = _ap1
if os.environ.get("KT_NOPOL"):
    KG.apply_policy = lambda vec, learners, verify=True: None
if a.no_kgen:
    KG.apply = lambda vec, verify=True: []
    KG.apply_policy = lambda vec, learners, verify=True: None

bad: list[str] = []
_print = builtins.print


def _p(*x, **k):
    s = " ".join(str(v) for v in x)
    if "[kgen]" in s:
        bad.append(s.strip())
    _print(*x, **k)


builtins.print = _p

saved = {}
_rp = T._replan


def rp(lg, vec, main_L, exps, eps=None, force=False):
    saved["a"] = (lg, vec, main_L, exps, eps)
    return _rp(lg, vec, main_L, exps, eps, force=force)


T._replan = rp

cnt = {"n": 0}
mem: list = []
SNAP = int(os.environ.get("KT_SNAP", "0"))      # 이 롤아웃 뒤 살아 있는 블록을 할당한 자리별로 (메모리 원인 찾기)
if SNAP:
    import torch
    torch.cuda.memory._record_memory_history(max_entries=200000)


def _snap_report():
    import torch
    from collections import defaultdict
    sn = torch.cuda.memory._snapshot()
    by = defaultdict(int)
    for seg in sn["segments"]:
        for b in seg["blocks"]:
            if b["state"] != "active_allocated":
                continue
            fr = [f for f in b.get("frames", []) if "student" in f["filename"] and "kgen_train_check" not in f["filename"]]
            key = " < ".join(f"{f['filename'].split('student')[-1]}:{f['line']}" for f in fr[:8]) or "(밖)"
            by[key] += b["size"]
    _print("\n=== 살아 있는 블록 (할당한 자리, 상위 25) ===")
    for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:25]:
        _print(f"  {v / 2**20:8.1f} MiB  {k}")
_cm = T.collect_multi


def cm(vec, learners, acts):
    cnt["n"] += 1
    n = cnt["n"]
    if "a" not in saved:                        # 학습 루프 지역 변수 (리그 · 학습자) 를 부른 쪽 프레임에서
        f = sys._getframe(1)
        while f is not None and not all(k in f.f_locals for k in ("lg", "main_L", "exps")):
            f = f.f_back
        if f is not None:
            L = f.f_locals
            saved["a"] = (L["lg"], vec, L["main_L"], L["exps"], L.get("eps"))
    if "a" in saved:
        # 좌석 몰아주기를 학습 루프 그대로의 길로 -- 착취자 하나가 "찾았다" 로 보이게 해 (이터 5 ~ 14) 루프가 스스로
        # 다시 짜게 한다 (`REPLAN_HOLD_IT` = 1).  다시 짠 뒤 라이벌 · 착취자 구간 모양이 바뀐다
        lg = saved["a"][0]
        names = list(getattr(lg, "exp_names", []))
        for j, nm in enumerate(names[:max(1, a.rest_k)]):
            e = lg.exp_edge.setdefault(nm, {})
            want = (5 <= n < 15) if not a.replans else (3 <= n < 3 + a.replans and (n - 3 + j) % (2 + j) == 0)
            if bool(e.get("found")) != want:
                _print(f"  [시험] 이터 {n}: {nm} found={want}", flush=True)
            e["found"] = want
    import torch
    torch.cuda.reset_peak_memory_stats()
    r = _cm(vec, learners, acts)
    gens = getattr(vec, "_kgen", {}) or {}
    nk = sum(len(v) for g in gens.values() for v in g._k.values())
    import torch.utils._pytree as _pt
    cmb = sum(c.numel() * c.element_size() for g in gens.values() for v in g._k.values() for _, pl in v
              for c in pl["consts"]) / 2**20
    lmb = sum(t.numel() * t.element_size() for g in gens.values()
              for t in _pt.tree_leaves(getattr(g, "_last", None)) if torch.is_tensor(t)) / 2**20
    big = sorted(((sum(c.numel() * c.element_size() for v in g._k.values() for _, pl in v for c in pl["consts"]) / 2**20, k)
                  for k, g in gens.items()), reverse=True)[:3]
    mem.append((n, torch.cuda.memory_allocated() / 2**20, torch.cuda.max_memory_allocated() / 2**20,
                torch.cuda.memory_reserved() / 2**20, nk))
    _print(f"  [메모리] 롤아웃 {n}: 할당 {mem[-1][1]:,.0f} MiB  최고 {mem[-1][2]:,.0f}  예약 {mem[-1][3]:,.0f}  "
           f"판기록 줄 {[len(getattr(vec, k_, [])) for k_ in ('_ep_buf', '_xep_buf', '_rp_buf', '_xrp_buf')]}  생성 캐시 {nk} (상수 {cmb:.0f} MiB {big}, 대조 결과 {lmb:.0f} MiB)  스텝그래프 {len(getattr(vec, '_step_graphs', {}) or {})}  라이벌그래프 {len(getattr(getattr(vec, 'league', None), '_rival_graphs', {}) or {})}  학습자 {[id(L) % 1000 for L in learners]}", flush=True)
    if SNAP and n == SNAP:
        _snap_report()
        import gc
        La = int(vec._log_all.numel()) if vec._log_all is not None else -1
        ts = [o for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda and tuple(o.shape) == (La, 16)]
        _print(f"  살아 있는 ({La}, 16) 텐서 {len(ts)} 개")
        import types

        def desc(r):
            if isinstance(r, types.FrameType):
                return f"frame {r.f_code.co_name}@{r.f_code.co_filename.split('student')[-1]}:{r.f_lineno}"
            if isinstance(r, dict):
                return f"dict {list(r.keys())[:6]}"
            if isinstance(r, (list, tuple)):
                return f"{type(r).__name__}[{len(r)}]"
            return type(r).__name__
        seen = {id(ts)}

        def up(o, d):
            if d > 4:
                return
            for r in gc.get_referrers(o):
                if id(r) in seen or isinstance(r, types.FrameType) and r.f_code.co_name in ("cm", "up"):
                    continue
                seen.add(id(r))
                _print("    " + "  " * d + desc(r))
                up(r, d + 1)
        for t in ts[:1]:
            up(t, 0)
    lg_ = getattr(vec, "league", None)
    if lg_ is not None and (n <= 2 or n >= a.iters):
        # 라이벌 구간 (행 수) 과 머리 생성 여부 -- 작은 시험에서 구간이 너무 작으면 머리 생성 길을 안 탄다
        import league as _LGs
        sp = [(k, hi - lo, type(lg_.rival_actors.get(k)).__name__,
               type(getattr(lg_.rival_actors.get(k), "__dict__", {}).get("_head")).__name__)
              for k, _m, lo, hi in _LGs._spans(getattr(lg_, "_rival_env", []) or [])]
        _print(f"  [시험] 라이벌 구간 (열쇠, 행 수, 정책, 머리): {sp}", flush=True)
    if n >= a.iters:
        off = {k: g.off for k, g in gens.items() if g.off}
        built = sum(1 for g in gens.values() if g._k)
        _print(f"\n=== 실제 학습 경로 {n} 롤아웃: 생성 자리 {len(gens)} (만든 것 {built}), 물러선 것 {off or '없음'}, "
               f"[kgen] 줄 {len(bad)}")
        fk = {k: g.fake_err for k, g in gens.items() if getattr(g, "fake_err", None)}
        _print(f"  가짜 텐서로 못 떠 실제 뜨기로 간 자리: {fk or '없음'}")
        for s in bad[:20]:
            _print("   ", s)
        ok = not bad and not off and built == len(gens) and len(gens) > 0
        _print("통과" if ok else "실패", flush=True)
        os._exit(0 if ok else 1)
    return r


T.collect_multi = cm
T.main(rest)

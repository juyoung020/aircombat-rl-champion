"""롤아웃 한 스텝의 커널 수를 부분별로 센다 (eager, `docs/학습_루프_속도.md` 15 절).

    cd student
    AIRCOMBAT_ROLLOUT_GRAPHS=0 AIRCOMBAT_RIVAL_GRAPH=0 PYTHONUTF8=1 \
        python tools/prof_parts.py -- --envs 8448 --run pp --runs-dir <스크래치> --scratch

그래프를 끄고 (`_StepGraph._step` 이 eager 로 돈다) 부분 함수마다 `record_function` 을 씌운 뒤
롤아웃 하나를 `torch.profiler` 로 잡아 부분별 (안쪽 부분은 뺀) 커널 수 · 커널 시간을 스텝당으로 찍는다.
커널 수는 그래프로 돌 때와 같다 (그래프는 같은 커널을 녹화할 뿐이다).  시간은 eager 라 참고만.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402

gpu_cap.cap()
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402

rest = sys.argv[1:]
if rest and rest[0] == "--":
    rest = rest[1:]

import gpu.train_gpu as T  # noqa: E402
import league as LG  # noqa: E402
import vec as V  # noqa: E402
from gpu import vec as GV  # noqa: E402

TAG = "R:"


def wrap_method(cls, name, label=None):
    f = getattr(cls, name, None)
    if f is None:
        print("없음", cls, name)
        return
    lab = TAG + (label or f"{cls.__name__}.{name}")

    def w(*a, **k):
        with record_function(lab):
            return f(*a, **k)
    setattr(cls, name, w)


for nm in ("_step_foe", "_body", "_step_post", "_accumulate", "_v9_compose", "_v9_term_obs", "_push",
           "_push_foe", "_priv_fill", "_push_hist", "_v9_hist10", "_decode", "_deltas_to_index", "_own_deltas",
           "_refresh_ace", "_acc_rows"):
    wrap_method(V.GpuVec, nm)
    if GV.GpuVec is not V.GpuVec:          # train_gpu 는 `gpu.vec` 로 부른다 (경로가 둘이라 모듈도 둘)
        wrap_method(GV.GpuVec, nm)
for nm in ("foe_actions", "_script_step", "_rival_step", "report"):
    wrap_method(LG.League, nm)
wrap_method(LG.StackedActor, "act", "StackedActor.act")
wrap_method(T._StepGraph, "_step")
from gpu import combat as _GC  # noqa: E402
for _nm in ("ace_deltas", "look_batch"):
    if hasattr(_GC, _nm):
        _f1 = getattr(_GC, _nm)

        def _wc(*a, _f=_f1, _l=_nm, **k):
            with record_function(TAG + "combat." + _l):
                return _f(*a, **k)
        setattr(_GC, _nm, _wc)
_bv = T._boot_values


def _bv2(*a, **k):
    with record_function(TAG + "boot_values"):
        return _bv(*a, **k)


T._boot_values = _bv2
import fused_rollout as _FRm  # noqa: E402
for _nm in ("bufw_pre", "bufw_post"):
    _f0 = getattr(_FRm, _nm)

    def _wf(*a, _f=_f0, _l=_nm, **k):
        with record_function(TAG + _l):
            return _f(*a, **k)
    setattr(_FRm, _nm, _wf)

_patched = {"done": False}


def patch_instance(vec):
    """인스턴스 쪽 (엔진 · 보상 · 관측 객체) 은 클래스를 찾아 씌운다."""
    if _patched["done"]:
        return
    _patched["done"] = True
    for obj, names, lab in ((vec.eng, ("step",), "eng"), (vec.rw, ("step", "prime", "reset"), "rw"),
                            (vec.obs, ("snap", "post", "compose", "note_deltas", "reset", "cmd_candidate"), "obs"),
                            (vec.foe_obs, ("snap", "post", "compose", "note_deltas", "reset"), "foe_obs"),
                            (vec._fo, ("__call__", "note_deltas", "note_action"), "fo"),
                            (vec._ffo, ("__call__", "note_deltas", "note_action"), "ffo")):
        if obj is None:
            continue
        for n in names:
            f = getattr(type(obj), n, None)
            if f is None:
                continue
            # 같은 클래스를 두 번 씌우지 않게 인스턴스 속성 대신 바운드 감싸기
            bound = getattr(obj, n)

            def mk(bound=bound, l=f"{lab}.{n}"):
                def w(*a, **k):
                    with record_function(TAG + l):
                        return bound(*a, **k)
                return w
            if n == "__call__":
                # __call__ 은 인스턴스에 못 씌운다 -- vec 쪽 속성을 감싼 호출체로 바꾼다
                class _C:
                    def __init__(s, o, w):
                        s._o, s._w = o, w

                    def __call__(s, *a, **k):
                        return s._w(*a, **k)

                    def __getattr__(s, k):
                        return getattr(s._o, k)
                setattr(vec, "_fo" if lab == "fo" else "_ffo", _C(obj, mk()))
            else:
                setattr(obj, n, mk())
    lg = vec.league
    if lg is not None:
        for key, ra in list(getattr(lg, "rival_actors", {}).items()):
            if hasattr(ra, "act_rows"):
                b = ra.act_rows

                def w(*a, _b=b, _k=key, **k):
                    with record_function(TAG + f"rival.act_rows[{type(ra).__name__}]"):
                        return _b(*a, **k)
                ra.act_rows = w
        for key, (lo, hi, bot) in getattr(lg, "script_bots", {}).items():
            b = bot.act

            def w(*a, _b=b, _k=key, **k):
                with record_function(TAG + f"bot.act[{type(bot).__name__}]"):
                    return _b(*a, **k)
            bot.act = w
        for key, ro in getattr(lg, "rival_obs", {}).items():
            for n in ("__call__", "push_learner", "note"):
                pass


cnt = {"n": 0}
_cm = T.collect_multi


def cm(vec, learners, acts):
    cnt["n"] += 1
    if cnt["n"] < 3:
        return _cm(vec, learners, acts)
    patch_instance(vec)
    # 학습자 순전파 (정책 객체마다)
    for L in learners:
        p = L.model.policy
        if not getattr(p, "_rf", False):
            f = p.forward

            def w(*a, _f=f, **k):
                with record_function(TAG + "learner.policy"):
                    return _f(*a, **k)
            p.forward = w
            p._rf = True
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=bool(os.environ.get("PROF_DETAIL"))) as pr:
        r = _cm(vec, learners, acts)
        torch.cuda.synchronize()
    report(pr, learners[0].buf.T)
    os._exit(0)
    return r


def report(pr, T_steps):
    evs = pr.events()
    # 각 CPU 이벤트의 가장 가까운 R: 조상을 찾는다
    lab_of = {}

    def owner(e):
        x = e
        while x is not None:
            if x.name.startswith(TAG):
                return x.name[len(TAG):]
            x = x.cpu_parent
        return "(그 밖)"
    k_n, k_t = defaultdict(int), defaultdict(float)
    for e in evs:
        if e.device_type != torch.autograd.DeviceType.CPU:
            continue
        ks = [k for k in e.kernels if "emcpy" not in k.name and "emset" not in k.name]
        if not ks:
            continue
        o = owner(e)
        k_n[o] += len(ks)
        k_t[o] += sum(k.duration for k in ks) / 1e3
    det = os.environ.get("PROF_DETAIL")          # 부분 이름들 (쉼표) -- 그 부분의 연산 이름별 커널 수
    if det:
        want = set(det.split(","))
        dd = defaultdict(lambda: defaultdict(int))
        for e in evs:
            if e.device_type != torch.autograd.DeviceType.CPU:
                continue
            ks = [k for k in e.kernels if "emcpy" not in k.name and "emset" not in k.name]
            o = owner(e)
            if ks and o in want:
                # 가장 바깥 aten 연산 이름 (R: 부분 바로 아래)
                x, top = e, e
                while x is not None and not x.name.startswith(TAG):
                    top, x = x, x.cpu_parent
                fr = [f for f in (getattr(top, "stack", None) or []) if "student" in f and "prof_parts" not in f]
                dd[o][top.name + "  <- " + (fr[0].split("student")[-1] if fr else "")] += len(ks)
        for o, m in dd.items():
            print(f"\n--- {o} (연산별 커널 / 스텝)")
            for k, c in sorted(m.items(), key=lambda kv: -kv[1])[:60]:
                print(f"  {c / T_steps:7.1f}  {k}")
    tot = sum(k_n.values())
    # GPU 쪽 커널 전부 (NVRTC 생성 · 손 커널 -- 드라이버 API `cuLaunchKernel` 로 나가 위 CPU 짝 맞추기에 안 잡히는 것 포함)
    dev = [e for e in evs if e.device_type == torch.autograd.DeviceType.CUDA
           and "emcpy" not in e.name and "emset" not in e.name and not e.name.startswith(TAG)]
    nv = defaultdict(int)
    for e in dev:
        nv[e.name] += 1
    print(f"\n=== GPU 커널 전부 (NVRTC · 손 커널 포함): 스텝당 {len(dev) / T_steps:,.1f}")
    for k, c in sorted(nv.items(), key=lambda kv: -kv[1])[:int(os.environ.get("PROF_TOPK", "0"))]:
        print(f"  {c / T_steps:7.1f}  {k[:110]}")
    print(f"\n=== 롤아웃 eager, 스텝 {T_steps}: 커널 {tot:,} (스텝당 {tot / T_steps:,.0f}), 커널 시간 {sum(k_t.values()):.1f} ms")
    for o in sorted(k_n, key=lambda o: -k_n[o]):
        print(f"  {k_n[o] / T_steps:8.1f} 개/스텝  {k_t[o] / T_steps:7.3f} ms/스텝   {o}")
    sys.stdout.flush()


T.collect_multi = cm
T.main(rest)

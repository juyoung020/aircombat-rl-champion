"""원본 torch 함수 -> CUDA C++ 커널 생성기 (판 하나 = 스레드 하나, NVRTC, `--fmad=false`).

`docs/목표_구조_생성_커널.md` 의 생성기.  사람이 고치는 것은 원본 파이썬 식 (관측 · 보상 · 플러그인) 뿐이고,
이 모듈이 그 함수를 aten 연산 그래프로 떠서 (`make_fx` + `functionalize`) **ATen CUDA 가 하는 그대로의 스칼라 식**
으로 펼친다.  그래서 결과가 torch 낱 커널과 비트로 같다 -- 연산 표의 규칙 (`val-kernel` 의 `val_cuda.py` 가 손으로
지키던 것):

  * 스칼라 나누기 `t / c` = `t * (1.0f / (float)c)` (ATen 의 cpu 스칼라 경로), 텐서끼리 나누기는 IEEE `/`.
  * `remainder` = `fmodf` 뒤 부호 맞추기, `clamp` = NaN 통과 뒤 `fmaxf` · `fminf`.
  * `pow(x, 2)` = `x * x`, `pow(x, .5)` = `sqrtf`.  수학 함수는 CUDA 정밀 판 (`sinf` · `tanhf` · `acosf` ...).
  * 작은 축 줄이기 (`sum` · `mean` · `norm` · `amax`) = ATen 의 스레드 안 누산 (누산기 4 개에 4 칸 간격으로
    모은 뒤 앞에서부터 합침), `mean` = 합 x `(1.0f / k)`.
  * fp16 결과는 연산마다 `__float2half_rn` 왕복.

판 축 = 첫 축 (크기 `n`).  판 축이 첫 축인 텐서만 행마다 나뉘고, 나머지 (작은 상수 · 표) 는 포인터로 읽거나
(실수) 소스에 박는다 (정수 색인 -- 값이 생성 키에 들어간다).  판끼리 섞는 연산 (판 축 줄이기 · 판 축 색인 ·
난수) 은 `Unsupported` -- 그 함수는 생성하지 않는다.

    g = kgen.Gen(obj.compose, objs=[obj])       # 객체 상태 텐서 (속성 · dict) 는 입력으로 들어 올린다
    out = g(S, x, ...)                          # 첫 호출에 생성 · 컴파일 (모양 · 보폭 · 정수 상수로 캐시)

`check()` 가 원래 함수와 같은 입력 · 같은 상태로 돌려 출력 · 바뀐 상태를 비트로 댄다 (`--selftest`).
"""
from __future__ import annotations

import hashlib
import os
import math
import struct

import numpy as np
import torch
import torch.utils._pytree as pytree

from gpu import nvrtc

aten = torch.ops.aten


class Unsupported(Exception):
    pass


#: 뜨는 중 (make_fx) -- 그 안에서 불린 생성 커널 · 대조 감싸개는 원래 함수를 그대로 끌어들인다
TRACING = [0]


# ------------------------------------------------------------------------------------------ 리터럴 · 형

_CT = {torch.float32: "float", torch.float16: "float", torch.bfloat16: "float", torch.float64: "double",
       torch.int64: "long long", torch.int32: "int", torch.int16: "short", torch.int8: "signed char",
       torch.uint8: "unsigned char", torch.bool: "bool"}
_PT = {torch.float32: "float", torch.float16: "hbits", torch.float64: "double", torch.int64: "long long",
       torch.int32: "int", torch.int16: "short", torch.int8: "signed char", torch.uint8: "unsigned char",
       torch.bool: "bool"}


def _isf(dt) -> bool:
    return dt.is_floating_point


def f32(x) -> str:
    """파이썬 수 -> fp32 리터럴 (torch 가 스칼라를 fp32 로 내리는 값 그대로, 비트로)."""
    v = np.float32(float(x))
    if np.isnan(v):
        return "__int_as_float(0x7fc00000)"
    if np.isinf(v):
        return "__int_as_float(0x7f800000)" if v > 0 else "__int_as_float(0xff800000)"
    b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return f"__int_as_float(0x{b:08x})"


def lit(x, dt) -> str:
    if dt == torch.bool:
        return "true" if bool(x) else "false"
    if _isf(dt):
        if dt == torch.float64:
            return repr(float(x))
        s = f32(x)
        return f"h_({s})" if dt == torch.float16 else s
    return f"({_CT[dt]}){int(x)}LL"


def _red4(xs: list[str], op) -> str:
    """ATen 스레드 안 누산: 누산기 vt0=4 에 4 칸 간격, 앞에서부터 합침.  `op(a, b)` -> 식."""
    acc = [None] * 4
    for k, x in enumerate(xs):
        j = k % 4
        acc[j] = x if acc[j] is None else op(acc[j], x)
    acc = [a for a in acc if a is not None]
    r = acc[0]
    for a in acc[1:]:
        r = op(r, a)
    return r


RED_LANES = "last_pow2"


def _red_lanes(xs: list[str], op) -> str:
    """ATen 블록 x 줄이기: 레인 dx 개 (2 의 거듭제곱), 레인 j 가 j, j+dx, ... 를 누산기 4 개로 모으고
    (`_red4`), 레인끼리 간격 1, 2, 4 ... 로 합친다 (`block_x_reduce`)."""
    k = len(xs)
    if k == 1:
        return xs[0]
    dx = 1
    while dx * 2 <= min(k, 32):
        dx *= 2
    if RED_LANES == "next_pow2" and dx < k and k <= 32:
        dx *= 2
    lanes = [_red4(xs[j::dx], op) if xs[j::dx] else None for j in range(dx)]
    off = dx // 2                    # 간격 dx/2, ..., 2, 1 (shfl_down)
    while off >= 1:
        for j in range(off):
            if lanes[j + off] is not None:
                lanes[j] = lanes[j + off] if lanes[j] is None else op(lanes[j], lanes[j + off])
        off //= 2
    return lanes[0]


# ------------------------------------------------------------------------------------------ 값

class V:
    """그래프 노드 하나의 값: 원소별 C 식 (numpy object 배열).  `b` = 판 축이 있다 (배열 모양 = 텐서 모양[1:])."""
    __slots__ = ("a", "b", "dt")

    def __init__(self, a, b, dt):
        if not isinstance(a, np.ndarray):
            z = np.empty((), dtype=object)
            z[()] = a
            a = z
        self.a, self.b, self.dt = a, b, dt


_PRE = r"""
typedef long long i64;
typedef unsigned short hbits;
__device__ __forceinline__ hbits f2h_(float x) { hbits h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float h2f_(hbits h) { float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x; }
__device__ __forceinline__ float h_(float x) { return h2f_(f2h_(x)); }
__device__ __forceinline__ float rem_(float a, float b) {
    float m = fmodf(a, b);
    if ((m != 0.0f) && ((b < 0.0f) != (m < 0.0f))) m += b;
    return m;
}
// ATen 정수 floor 나누기 (div_floor_integer): 몫을 0 쪽으로 자른 뒤 부호가 다르고 나머지가 있으면 1 뺀다
__device__ __forceinline__ i64 fdivi_(i64 a, i64 b) { i64 q = a / b; i64 r = a % b; if (r != 0 && ((r < 0) != (b < 0))) q -= 1; return q; }
__device__ __forceinline__ i64 tdivi_(i64 a, i64 b) { return a / b; }
__device__ __forceinline__ i64 remi_(i64 a, i64 b) { i64 m = a % b; if (m != 0 && ((b < 0) != (m < 0))) m += b; return m; }
__device__ __forceinline__ float cmin_(float x, float lo) { return x != x ? x : (x < lo ? lo : x); }
__device__ __forceinline__ float cmax_(float x, float hi) { return x != x ? x : (x > hi ? hi : x); }
__device__ __forceinline__ float max_(float a, float b) { return (a != a || b != b) ? __int_as_float(0x7fc00000) : (a > b ? a : b); }
__device__ __forceinline__ float min_(float a, float b) { return (a != a || b != b) ? __int_as_float(0x7fc00000) : (a < b ? a : b); }
__device__ __forceinline__ float sgn_(float x) { return (float)((0.0f < x) - (x < 0.0f)); }
__device__ __forceinline__ float n2n_(float x, float nan, float pinf, float ninf) {
    return x != x ? nan : (x == __int_as_float(0x7f800000) ? pinf : (x == __int_as_float(0xff800000) ? ninf : x));
}
__device__ __forceinline__ float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float rint_(float x) { return rintf(x); }
// ATen lerp (Lerp.h) -- nvcc 기본 --fmad=true 로 빌드돼 두 갈래 다 fma 로 합쳐져 있다
__device__ __forceinline__ float lerp_(float a, float b, float w) {
    float d = b - a;
    return fabsf(w) < 0.5f ? fmaf(w, d, a) : fmaf(-d, 1.0f - w, b);
}
"""


class _Emit:
    def __init__(self, n):
        self.n = n
        self.lines: list[str] = []
        self.k = 0

    def var(self, ctype: str, expr: str) -> str:
        if _simple(expr):
            return expr
        self.k += 1
        nm = f"v{self.k}"
        self.lines.append(f"    const {ctype} {nm} = {expr};")
        return nm


def _simple(e: str) -> bool:
    return e.replace("_", "").isalnum() or e.startswith("__int_as_float(0x") and e.count("(") == 1


# ------------------------------------------------------------------------------------------ 상태 자리

def _walkable(o) -> bool:
    import types
    return (hasattr(o, "__dict__") and not isinstance(o, (type, types.ModuleType, types.FunctionType,
                                                           types.MethodType, torch.nn.Module))
            and not type(o).__module__.startswith(("torch", "numpy", "builtins", "pathlib", "ctypes")))


def slots_of(objs, depth: int = 4, only=None):
    """`only` = {뿌리 번호: 열쇠 집합} -- 그 뿌리는 그 열쇠만 훑는다 (큰 객체 -- `GpuVec` -- 의 일부만 상태로).
    `"eng.S"` 처럼 점으로 하위 열쇠까지 좁힌다.
    객체들이 (속성 · dict · list · 하위 객체로, `depth` 단까지) 들고 있는 CUDA 텐서의 자리 (그릇, 열쇠, 길).
    길 = 뿌리 객체 번호부터 열쇠들 -- 중간 객체가 새것으로 바뀌어도 (플러그인 전역 표 같은 것) 같은 자리를 찾는다."""
    import types
    out, seen, vis = [], set(), set()

    def walk(c, depth, path, top=False, keys=None):
        if id(c) in vis or depth < 0:
            return
        if not top and keys is None and type(c).__name__ in ("GpuVec", "League"):
            return                     # 큰 객체는 뿌리일 때 · 점 이름으로 좁혔을 때만 (안 그러면 판 기록 목록까지 붙잡는다)
        vis.add(id(c))
        if isinstance(c, dict):
            items = list(c.items())
            box = c
        elif isinstance(c, list):
            items = list(enumerate(c))
            box = c
        elif _walkable(c) or (top and isinstance(c, types.ModuleType)):   # 모듈은 맨 위에서만 (플러그인 전역)
            box = c.__dict__
            items = list(box.items())
        else:
            return
        for k, v in items:
            sub = None
            if keys is not None:
                if k not in keys:
                    sub = {x[len(str(k)) + 1:] for x in keys if isinstance(x, str) and x.startswith(f"{k}.")}
                    if not sub:
                        continue
            if torch.is_tensor(v):
                if v.is_cuda and id(v) not in seen:
                    seen.add(id(v))
                    out.append((box, k, path + (k,)))
            elif isinstance(v, (dict, list)) or _walkable(v):
                walk(v, depth - 1, path + (k,), keys=sub)
    for r, o in enumerate(objs):
        walk(o, depth, (r,), True, (only or {}).get(r))
    return out


# ------------------------------------------------------------------------------------------ 생성기

class Gen:
    """원본 함수 `fn` 을 생성 커널로.  `objs` 의 텐서 속성 (한 단 dict · list 포함) 을 입력으로 들어 올린다."""

    def __init__(self, fn, objs=(), name: str | None = None, block: int = 128, verify: bool = False,
                 n: int | None = None, full: int | None = None, only=None, n_arg: int | None = None):
        """`n` = 판 수 (주지 않으면 objs 의 `n` · 입력에서), `full` = 전체 판 수 (구간만 맡는 함수 -- 전체 판
        텐서를 `[lo, lo + n)` 으로 잘라 읽는다)."""
        self.fn, self.objs = fn, list(objs)
        self.only = only
        self.n_fix, self.full = n, full
        #: 판 수 = 이 번째 텐서 인자의 첫 축 (생성마다 -- 같은 객체가 행 수가 다른 구간으로 불릴 때, 라이벌 머리)
        self.n_arg = n_arg
        self.verify = verify
        self.off = None              # 생성 못 함 / 대조 실패 사유 -- 그러면 원래 함수 그대로
        self.name = name or getattr(fn, "__qualname__", "f").replace(".", "_").replace("<", "").replace(">", "")
        self.block = block
        self._k: dict = {}           # 키 -> (커널, 계획)
        self.last_src = None

    # -- 상태 텐서 자리 ---------------------------------------------------------------------------

    def _slots(self):
        return slots_of(self.objs, only=self.only)

    # -- 호출 ------------------------------------------------------------------------------------

    def __call__(self, *a, **kw):
        if TRACING[0] or self.off is not None:
            return self.fn(*a, **kw)
        slots = self._slots()
        flat, spec = pytree.tree_flatten((a, kw))
        tins = [x for x in flat if torch.is_tensor(x)]
        key = (spec, tuple(None if torch.is_tensor(x) else (type(x), x) if isinstance(x, (int, float, bool, type(None)))
                           else id(x) for x in flat),
               tuple((tuple(t.shape), t.stride(), t.dtype) for t in tins))
        cur = {p: c[k] for c, k, p in slots}
        for ent in self._k.get(key, ()):
            ins = self._bind(ent, cur, tins)
            if ins is not None:
                return self._run(ent, ins)
        # 새로 생성 -- 녹화 중에는 못 한다 (뜨기가 실제 커널을 돌린다).  호출하는 쪽이 eager 한 스텝 뒤에 녹화한다.
        if torch.cuda.is_current_stream_capturing():
            # 녹화 중에는 생성할 수 없다 (뜨기가 실제 커널을 돌린다) -- 이 녹화에는 torch 판을 넣는다 (값은 같다).
            # 다음 eager 호출 (다음 녹화 앞의 eager 스텝) 에서 생성한다.
            if not getattr(self, "_warned_cap", False):
                self._warned_cap = True
                print(f"  [kgen] {self.name}: 그래프 녹화 중에 처음 보는 모양 -- 이번 녹화는 torch 판", flush=True)
            return self.fn(*a, **kw)
        st = [c[k] for c, k, _ in slots]
        try:
            ent = self._build(slots, st, flat, spec, tins)
        except Unsupported as e:
            self.off = f"못 함: {e}"
            print(f"  [kgen] {self.name}: {self.off} -- torch 판 그대로")
            return self.fn(*a, **kw)
        except torch.OutOfMemoryError:
            # 새 모양 (좌석 재배치 뒤) 의 그래프 뜨기가 상한 가까이에서 메모리를 못 얻었다 -- 이번만 torch 판, 다음 호출에 다시 시도
            print(f"  [kgen] {self.name}: 생성할 메모리 모자람 -- 이번은 torch 판", flush=True)
            return self.fn(*a, **kw)
        self._k.setdefault(key, []).append(ent)
        if self.verify:
            # 대조는 커널마다 처음 한 번만 (같은 소스 · 같은 연산 -- 좌석 재배치로 모양만 바뀐 뒤에는 다시 대지 않는다).
            # 대조는 상태를 통째로 복제해 메모리가 크다 -- 본학습 좌석 재배치 직후 13 GB 상한을 넘겨 죽었다 (11-26)
            try:
                ok_o, ok_s, worst = check(self.fn, self, self.objs, *a, **kw, _ent=(key, ent))
            except torch.OutOfMemoryError:
                print(f"  [kgen] {self.name}: 대조할 메모리 모자람 -- 대조 없이 생성 커널", flush=True)
                self.verify = False
                return self._run(ent, self._bind(ent, cur, tins))
            if not (ok_o and ok_s):
                self.off = f"대조 실패 (최대차 {worst:.3e})"
                print(f"  [kgen] {self.name}: {self.off} -- torch 판 그대로")
                self._k[key].remove(ent)
            else:
                self.verify = False
            return self._last
        return self._run(ent, self._bind(ent, cur, tins))

    def _resolve(self, path):
        """뿌리 객체부터 길을 따라 지금 텐서를 (없으면 None)."""
        import types
        o = self.objs[path[0]]
        for k in path[1:]:
            try:
                if isinstance(o, (dict, list)):
                    o = o[k]
                elif isinstance(o, types.ModuleType) or hasattr(o, "__dict__"):
                    o = o.__dict__[k]
                else:
                    return None
            except (KeyError, IndexError, TypeError):
                return None
        return o if torch.is_tensor(o) else None

    def _bind(self, ent, cur, tins):
        """생성 때의 입력 자리 (상태는 뿌리부터의 길, 인자는 순번) 에 지금 텐서를 -- 쓰는 자리의 모양 · 보폭이 같아야.
        상태는 길을 직접 따라간다 (같은 텐서가 여러 길로 닿을 때 훑는 순서가 바뀌어도 같은 자리)."""
        _, plan = ent
        ins = {}
        for j in plan["used"]:
            kind, ref, sig = plan["src"][j]
            t = self._resolve(ref) if kind == "s" else tins[ref]
            if t is None or (tuple(t.shape), t.stride(), t.dtype) != sig:
                return None
            ins[j] = t
        return ins

    def _run(self, ent, ins):
        kern, plan = ent
        outs = []
        args = [plan["n"]]
        for i in plan["in_used"]:
            args.append(ins[i])
        for c in plan["consts"]:
            args.append(c)
        dev = next(iter(ins.values())).device if ins else torch.device("cuda")
        for shp, dt in plan["new_out"]:
            t = torch.empty(shp, device=dev, dtype=dt)
            outs.append(t)
            args.append(t)
        for i in plan["mut"]:
            args.append(ins[i])
        for i in plan.get("atom", ()):
            args.append(ins[i])
        n = plan["n"]
        kern(grid=((n + self.block - 1) // self.block, 1, 1), block=(self.block, 1, 1), args=args)
        res = []
        for kind, j in plan["ret"]:
            res.append(outs[j] if kind == "o" else ins[j] if kind == "i" else j)
        return pytree.tree_unflatten(res, plan["out_spec"])

    # -- 뜨기 ------------------------------------------------------------------------------------

    def _trace(self, slots, st, flat, spec, tins):
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.func import functionalize
        ns, nt = len(st), len(tins)
        box = {}

        def g(*xs):
            sv, tv = xs[:ns], xs[ns:]
            old = [c[k] for c, k, _ in slots]
            # 뿌리 객체의 속성 사본 -- 함수가 텐서 속성을 새로 걸면 (`self.frame = self.stack` 같은 별칭) 뜨기가 끝난 뒤
            # 가짜 텐서가 남는다.  상태 자리 밖의 바뀐 · 새 속성을 뜨기 앞 값으로 되돌린다
            roots = [o.__dict__ for o in self.objs if hasattr(o, "__dict__") and not isinstance(o, type)]
            saved = [dict(d) for d in roots]
            for (c, k, _), v in zip(slots, sv):
                c[k] = v
            try:
                it = iter(tv)
                ff = [next(it) if torch.is_tensor(x) else x for x in flat]
                a, kw = pytree.tree_unflatten(ff, spec)
                r = self.fn(*a, **kw)
            finally:
                for (c, k, _), v in zip(slots, old):
                    c[k] = v
                for d, sd in zip(roots, saved):
                    for k in [k for k in d if k not in sd and torch.is_tensor(d[k])]:
                        del d[k]
                    for k, v in sd.items():
                        if d.get(k) is not v and (torch.is_tensor(v) or torch.is_tensor(d.get(k))):
                            d[k] = v
            ro, box["spec"] = pytree.tree_flatten(r)
            box["ro"] = [x if torch.is_tensor(x) else ("k", x) for x in ro]
            # 입력 (상태 · 인자) 을 그대로 돌려주는 출력 (`out=` 버퍼 같은 것) -- 생성 판도 그 입력 텐서를 돌려줘야
            # 부르는 쪽이 그것에 제자리로 쓰는 것 (`_v9_term_obs` 의 `index_copy_`) 이 원래 버퍼로 간다
            box["alias"] = [next((j for j, y in enumerate(xs) if y is x), None) for x in ro if torch.is_tensor(x)]
            return [x for x in ro if torch.is_tensor(x)]

        # 가짜 텐서로 뜬다 (모양 · 형만 -- 실제 계산 · 메모리 없음, 상태도 안 바뀐다).  상태를 통째로 복제해 실제로
        # 돌리던 옛 뜨기는 본학습 (65,472) 좌석 재배치 직후 상한을 넘겼다.  가짜로 못 뜨는 함수만 사본 위 실제 뜨기
        TRACING[0] += 1
        try:
            try:
                gm = make_fx(functionalize(g, remove="mutations_and_views"), tracing_mode="fake",
                             record_stack_traces=True)(*(st + tins))
            except Unsupported:
                raise
            except Exception as e:  # noqa: BLE001
                self.fake_err = f"{type(e).__name__}: {str(e)[:160]}"
                ins = [t.clone() for t in st + tins]
                gm = make_fx(functionalize(g, remove="mutations_and_views"), tracing_mode="real",
                             record_stack_traces=True)(*ins)
        finally:
            TRACING[0] -= 1
        return gm, box

    def _build(self, slots, st, flat, spec, tins):
        gm, box = self._trace(slots, st, flat, spec, tins)
        ins = st + tins
        n = None
        for t in ins:
            if t.dim() >= 1 and t.shape[0] > 1:
                n = t.shape[0] if n is None else max(n, t.shape[0])
        # 판 축 크기 = 입력의 첫 축 가운데 가장 흔한 큰 값
        from collections import Counter
        cnt = Counter(t.shape[0] for t in ins if t.dim() >= 1)
        n = max(cnt, key=lambda s: (cnt[s] * (s > 8), s))
        for o in self.objs:                 # 객체가 판 수를 알면 그것 (k n 줄 묶음 텐서가 섞여도)
            if isinstance(getattr(o, "n", None), int) and o.n > 1:
                n = o.n
                break
        if self.n_fix:
            n = self.n_fix
        if self.n_arg is not None:
            n = tins[self.n_arg].shape[0]
        if os.environ.get("KGEN_DUMP"):
            with open(os.path.join(os.environ["KGEN_DUMP"], self.name + ".fx.py"), "w", encoding="utf8") as fh:
                fh.write(gm.code)
        src, plan = _Lower(gm, ins, n, self.name, full=self.full).run()
        nm = self.name + "_" + hashlib.sha1(src.encode()).hexdigest()[:10]
        src = src.replace("__KNAME__", nm)
        self.last_src = src
        if os.environ.get("KGEN_DUMP"):
            with open(os.path.join(os.environ["KGEN_DUMP"], nm + ".cu"), "w", encoding="utf8") as fh:
                fh.write(src + "\n// plan " + repr({k: v for k, v in plan.items() if k != "consts"})
                         + "\n// consts " + repr([(tuple(c.shape), c.dtype) for c in plan["consts"]]) + "\n")
        kern = nvrtc.load(src, nm, ["-std=c++17", "--fmad=false"])
        # 돌려줄 것: 텐서 출력 -> 새 출력 / (변이 출력이 아닌) 입력 그대로
        ret = []
        it = iter(plan.pop("outmap"))
        al = iter(box.get("alias") or [])
        for x in box["ro"]:
            if isinstance(x, tuple) and len(x) == 2 and x[0] == "k":
                ret.append(("k", x[1]))
            else:
                o, j = next(it), next(al, None)
                ret.append(("i", j) if j is not None else o)
        plan["ret"] = ret
        plan["out_spec"] = box["spec"]
        plan["n"] = n
        ns = len(st)
        plan["src"] = [("s", slots[j][2], (tuple(t.shape), t.stride(), t.dtype)) if j < ns
                       else ("t", j - ns, (tuple(t.shape), t.stride(), t.dtype)) for j, t in enumerate(ins)]
        plan["used"] = sorted(set(plan["in_used"]) | set(plan["mut"]) | set(plan.get("atom", ()))
                              | {j for k, j in ret if k == "i"})
        return kern, plan


# ------------------------------------------------------------------------------------------ 내리기

class _Lower:
    def __init__(self, gm, ins, n, name, full=None):
        self.gm, self.ins, self.n, self.name = gm, ins, n, name
        self.full = full if full and full != n else None    # 전체 판 수 (구간 [lo, hi) 만 맡을 때)
        self.e = _Emit(n)
        self.env: dict = {}
        self.params: list[str] = []
        self.in_used: list[int] = []
        self.consts: list[torch.Tensor] = []
        self.loaded: dict = {}
        self.raw: dict = {}

    # 입력 원소 읽기 (처음 쓸 때 지역 변수로)
    def _load(self, pname, t, idx, b, row=0):
        key = (pname, idx, row)
        v = self.loaded.get(key)
        if v is None:
            st = t.stride()
            if b == 1:
                ri = f"(i64)(i + {row})" if row else "(i64)i"
                off = " + ".join([f"{ri} * {st[0]}"] + [f"{k * s}" for k, s in zip(idx, st[1:]) if k * s])
            elif b:
                off = " + ".join([f"((i64)i * {b} + {idx[0]}) * {st[0]}"]
                                 + [f"{k * s}" for k, s in zip(idx[1:], st[1:]) if k * s])
            else:
                off = str(sum(k * s for k, s in zip(idx, st)))
            e = f"{pname}[{off}]"
            if t.dtype == torch.float16:
                e = f"h2f_({e})"
            v = self.e.var(_CT[t.dtype], e)
            self.loaded[key] = v
        return v

    def _input(self, t, pname, batch, row=0):
        shp = self._inner(t.shape, batch)
        a = np.empty(shp, dtype=object)
        for idx in np.ndindex(*shp) if shp else [()]:
            a[idx] = _Lazy(self, pname, t, idx, batch, row)
        return V(a, batch, t.dtype)

    def kof(self, shape) -> int:
        """판 축 묶음 수: 첫 축 = n -> 1, = k n -> k (판 하나가 연속 k 줄), 아니면 0 (판 축 없음)."""
        if self.full and len(shape) >= 1 and shape[0] == self.full:
            return 0
        if len(shape) >= 1 and self.n > 1 and shape[0] >= self.n and shape[0] % self.n == 0:
            return shape[0] // self.n
        return 0

    def is_b(self, meta) -> int:
        return self.kof(tuple(meta.shape)) if meta.dim() >= 1 else 0

    @staticmethod
    def _inner(shape, k):
        shape = tuple(shape)
        return shape if not k else shape[1:] if k == 1 else (k,) + shape[1:]

    def run(self):
        ph = 0
        new_out, mut, outmap = [], [], []
        for node in self.gm.graph.nodes:
            if node.op == "placeholder":
                t = self.ins[ph]
                pname = f"P{ph}"
                self.env[node] = ("in", ph, pname, t)
                ph += 1
            elif node.op == "get_attr":
                t = getattr(self.gm, node.target)
                self.env[node] = ("const", t)
            elif node.op == "call_function":
                try:
                    self.env[node] = self._call(node)
                except Unsupported as e:
                    st = (node.meta.get("stack_trace") or "").strip().splitlines()
                    raise Unsupported(f"{e} [{node.target}] {' | '.join(st[-2:])}") from None
            elif node.op == "output":
                outs = node.args[0]
                outs = list(outs) if isinstance(outs, (list, tuple)) else [outs]
                for o in outs:
                    tgt = o.target if hasattr(o, "target") else None
                    v = self._val(o)
                    meta = o.meta["val"]
                    if not v.b:
                        raise Unsupported(f"판 축 없는 출력 {meta.shape}")
                    new_out.append((tuple(meta.shape), meta.dtype, v))
                    outmap.append(("o", len(new_out) - 1))
        # functionalize 의 입력 변이 = 맨 끝 `copy_` (위 `_call` 이 모아 둔다)
        muts = getattr(self, "_muts", [])
        # 함수 결과 (출력 앞부분) 와 변이 결과: make_fx(functionalize) 는 변이를 copy_ 노드로 남긴다
        body = self.e.lines
        params = ["int n"]
        for i in self.in_used:
            t = self.ins[i]
            params.append(f"const {_PT[t.dtype]}* P{i}")
        for j, c in enumerate(self.consts):
            params.append(f"const {_PT[c.dtype]}* C{j}")
        stores = []
        for j, (shp, dt, v) in enumerate(new_out):
            params.append(f"{_PT[dt]}* O{j}")
            stores += self._store(f"O{j}", _contig(shp), dt, v)
        for j, (i, v) in enumerate(muts):
            t = self.ins[i]
            params.append(f"{_PT[t.dtype]}* M{j}")
            stores += self._store(f"M{j}", t.stride(), t.dtype, v)
        for j, (i, part) in enumerate(getattr(self, "_atomics", [])):
            t = self.ins[i]
            if t.dtype != torch.int64:
                raise Unsupported("원자 덧셈 형")
            params.append(f"{_PT[t.dtype]}* A{j}")
            stores.append(f"    if ({part} != 0) atomicAdd((unsigned long long*)A{j}, (unsigned long long)({part}));")
            muts_atomic = True
        src = (_PRE + f'extern "C" __global__ void __KNAME__({", ".join(params)}) {{\n'
               "    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i >= n) return;\n"
               + "\n".join(body) + "\n" + "\n".join(stores) + "\n}\n")
        plan = dict(in_used=list(self.in_used), consts=list(self.consts),
                    new_out=[(s, d) for s, d, _ in new_out], mut=[i for i, _ in muts], outmap=outmap,
                    atom=[i for i, _ in getattr(self, "_atomics", [])])
        return src, plan

    def _store(self, nm, stride, dt, v):
        out = []
        a = v.a
        b = v.b
        for idx in np.ndindex(*a.shape) if a.shape else [()]:
            e = str(a[idx])
            if b == 1:
                off = " + ".join([f"(i64)i * {stride[0]}"] + [f"{k * s}" for k, s in zip(idx, stride[1:]) if k * s])
            else:
                off = " + ".join([f"((i64)i * {b} + {idx[0]}) * {stride[0]}"]
                                 + [f"{k * s}" for k, s in zip(idx[1:], stride[1:]) if k * s])
            if dt == torch.float16:
                e = f"f2h_({e})"
            out.append(f"    {nm}[{off}] = {e};")
        return out

    # -- 값 꺼내기 ---------------------------------------------------------------------------------

    def _val(self, x) -> V:
        if isinstance(x, V):
            return x
        if isinstance(x, torch.fx.Node) and isinstance(self.env.get(x), _Atomic):
            raise Unsupported("판 축 합을 다른 연산에 씀")
        if isinstance(x, torch.fx.Node):
            ent = self.env[x]
            if isinstance(ent, V):
                return ent
            if isinstance(ent, _Full):
                raise Unsupported("전체 판 텐서를 구간으로 자르기 전에 씀")
            if isinstance(ent, tuple) and ent[0] == "in":
                _, ph, pname, t = ent
                if self.full and t.dim() >= 1 and t.shape[0] == self.full:
                    self.env[x] = _Full(t, pname, ph)
                    raise Unsupported("전체 판 텐서를 구간으로 자르기 전에 씀")
                b = self.kof(tuple(t.shape))
                if ph not in self.in_used:
                    self.in_used.append(ph)
                v = self._input(t, pname, b)
                self.env[x] = v
                return v
            if isinstance(ent, tuple) and ent[0] == "const":
                t = ent[1]
                return self._const(x, t)
            if isinstance(ent, list):
                raise Unsupported("목록 값")
        raise Unsupported(f"값 {type(x)}")

    def _const(self, node, t) -> V:
        if self.full and t.dim() >= 1 and t.shape[0] == self.full:
            raise Unsupported("전체 판 상수를 구간으로 자르기 전에 씀")
        b = self.kof(tuple(t.shape))
        if b or (t.is_floating_point() and t.numel() > 0):
            j = len(self.consts)
            self.consts.append(t)
            v = self._input(t, f"C{j}", b)
        else:                                            # 정수 · 참거짓 작은 상수: 소스에 박는다
            c = t.detach().cpu()
            self.raw[node] = c.numpy()
            a = np.empty(tuple(c.shape), dtype=object)
            for idx in np.ndindex(*c.shape) if c.dim() else [()]:
                a[idx] = lit(c[idx].item(), c.dtype)
            v = V(a, False, t.dtype)
        self.env[node] = v
        return v

    def _cval(self, x):
        """정수 상수 (색인용) -- 소스에 박힌 값."""
        if isinstance(x, torch.fx.Node):
            ent = self.env.get(x)
            if x not in self.raw and isinstance(ent, tuple) and ent[0] == "in":
                t = ent[3]                       # 상태의 정수 색인 (보기 표 같은 것) -- 생성 때 값을 박는다
                if not t.is_floating_point() and not self.kof(tuple(t.shape)):
                    self.raw[x] = t.detach().cpu().numpy()
            if x not in self.raw:
                self._val(x)
            if x in self.raw:
                return self.raw[x]
            raise Unsupported("색인이 상수가 아니다")
        return np.asarray(x)

    # -- 연산 ---------------------------------------------------------------------------------------

    def _call(self, node):
        tgt = node.target
        if "profiler" in str(tgt):                     # record_function (재기 도구가 씌운 것) -- 값 없음
            return None
        pk = getattr(tgt, "_overloadpacket", None)
        name = pk.__name__ if pk is not None else getattr(tgt, "__name__", str(tgt))
        meta = node.meta.get("val")
        f = getattr(self, "op_" + name.rstrip("_"), None)
        if f is None and name.endswith("_copy"):        # functionalize 의 보기 사본 (view_copy ...)
            f = getattr(self, "op_" + name[:-5], None)
        if name == "copy_" or name == "copy":
            return self.op_copy(node)
        if f is None:
            raise Unsupported(f"연산 {tgt}")
        return f(node, meta)

    # 모양 맞추기 (널리기): 값 v 를 출력 meta 모양 (판 축 제외) 으로
    def _bc(self, v: V, meta, ob) -> np.ndarray:
        a = v.a
        mshape = tuple(meta.shape)
        if not ob:
            if v.b:
                raise Unsupported("판 축 값이 판 축 없는 결과로")
            return np.broadcast_to(a, mshape) if a.shape != mshape else a
        inner = self._inner(mshape, ob)
        if v.b:
            if v.b != ob:
                raise Unsupported("판 축 묶음 수가 다르다")
            if a.ndim != len(inner):
                raise Unsupported("널리기 차원")
            return np.broadcast_to(a, inner)
        full_in = a.shape
        if len(full_in) > len(mshape):
            raise Unsupported("널리기 차원")
        full_in = (1,) * (len(mshape) - len(full_in)) + tuple(full_in)
        if full_in[0] != 1:
            raise Unsupported("판 축 크기 상수")
        a2 = a.reshape(full_in[1:] if ob == 1 else (1,) + full_in[1:])
        return np.broadcast_to(a2, inner)

    def _ew(self, node, meta, args, fn, cdt=None):
        """원소 연산.  args: V 또는 파이썬 수.  fn(식들) -> 식.  cdt = 계산 형 (기본 = 결과 형)."""
        ob = self.is_b(meta)
        odt = meta.dtype
        cdt = cdt or odt
        arrs = []
        for x in args:
            if isinstance(x, V):
                a = self._bc(x, meta, ob)
                if x.dt != cdt:
                    a = np.vectorize(lambda s, d=x.dt: _cast(s, d, cdt), otypes=[object])(a) if a.size else a
                arrs.append(a)
            else:
                arrs.append(x)
        shp = self._inner(meta.shape, ob)
        out = np.empty(shp, dtype=object)
        for idx in np.ndindex(*shp) if shp else [()]:
            es = [a[idx] if isinstance(a, np.ndarray) else a for a in arrs]
            e = fn(*[str(s) if isinstance(s, (str, _Lazy)) else s for s in es])
            if odt == torch.float16 and cdt != torch.bool:
                e = f"h_({e})"
            elif cdt != odt:
                e = _cast(e, cdt, odt)
            out[idx] = self.e.var(_CT[odt], e)
        return V(out, ob, odt)

    def _args(self, node):
        return [self._val(a) if isinstance(a, torch.fx.Node) else a for a in node.args]

    def _sc(self, x, dt):
        """스칼라 인자 -> 계산 형 리터럴."""
        return lit(x, dt)

    def _cdt(self, node, meta):
        """원소 연산의 계산 형 = 결과 형 (fp16 이면 float 로 계산 후 반올림)."""
        return meta.dtype

    # 산술
    def _bin(self, node, meta, op, scalar_div=False):
        a = self._args(node)
        x, y = a[0], a[1]
        alpha = node.kwargs.get("alpha", None)
        cdt = meta.dtype
        cw = torch.float32 if cdt == torch.float16 else cdt
        if not isinstance(y, V):
            if scalar_div and _isf(cw):
                inv = f32(np.float32(1.0) / np.float32(float(y)))
                return self._ew(node, meta, [x], lambda p: f"({p} * {inv})", cdt=cw)
            yl = self._sc(y if alpha is None else alpha * y, cw)
            return self._ew(node, meta, [x], lambda p: f"({p} {op} {yl})", cdt=cw)
        if not isinstance(x, V):
            xl = self._sc(x, cw)
            return self._ew(node, meta, [y], lambda q: f"({xl} {op} {q})", cdt=cw)
        if alpha is not None and alpha != 1:
            al = self._sc(alpha, cw)
            return self._ew(node, meta, [x, y], lambda p, q: f"({p} {op} ({al} * {q}))", cdt=cw)
        return self._ew(node, meta, [x, y], lambda p, q: f"({p} {op} {q})", cdt=cw)

    def op_add(self, node, meta):
        for k in (0, 1):
            x = node.args[k]
            y = node.args[1 - k]
            if isinstance(x, torch.fx.Node) and isinstance(self.env.get(x), _Atomic):
                at = self.env[x]
                ent = self.env.get(y)
                if isinstance(y, torch.fx.Node) and isinstance(ent, tuple) and ent[0] == "in" and ent[3].dim() == 0:
                    return _Atomic(at.part, ent[1], meta.dtype)
                raise Unsupported("판 축 합을 상태 아닌 곳에 더함")
        return self._bin(node, meta, "+")

    def op_sub(self, node, meta):
        return self._bin(node, meta, "-")

    def op_rsub(self, node, meta):
        a = self._args(node)
        x, y = a[0], a[1]
        cw = torch.float32 if meta.dtype == torch.float16 else meta.dtype
        if not isinstance(y, V):
            yl = self._sc(y, cw)
            return self._ew(node, meta, [x], lambda p: f"({yl} - {p})", cdt=cw)
        return self._ew(node, meta, [x, y], lambda p, q: f"({q} - {p})", cdt=cw)

    def op_mul(self, node, meta):
        return self._bin(node, meta, "*")

    def op_div(self, node, meta):
        mode = node.kwargs.get("rounding_mode")
        if mode is not None:
            a = self._args(node)
            fn = "floorf" if mode == "floor" else "truncf"
            if not _isf(meta.dtype):
                fi = "fdivi_" if mode == "floor" else "tdivi_"
                if isinstance(a[1], V):
                    return self._ew(node, meta, [a[0], a[1]], lambda p, q: f"{fi}((i64){p}, (i64){q})")
                yl = int(a[1])
                return self._ew(node, meta, [a[0]], lambda p: f"{fi}((i64){p}, (i64){yl})")
            if isinstance(a[1], V):
                return self._ew(node, meta, [a[0], a[1]], lambda p, q: f"{fn}({p} / {q})")
            yl = self._sc(a[1], meta.dtype)
            return self._ew(node, meta, [a[0]], lambda p: f"{fn}({p} / {yl})")
        a = self._args(node)
        if not isinstance(a[0], V) or not _isf(meta.dtype):
            if not isinstance(a[0], V):
                xl = self._sc(a[0], torch.float32)
                return self._ew(node, meta, [a[1]], lambda q: f"({xl} / {q})", cdt=torch.float32)
        return self._bin(node, meta, "/", scalar_div=True)

    def op_neg(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"(-{p})")

    def op_abs(self, node, meta):
        f = "fabsf" if _isf(meta.dtype) else "llabs"
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"{f}({p})")

    def _un(name, fn):
        def op(self, node, meta):
            cw = torch.float32 if meta.dtype in (torch.float16, torch.float32) else meta.dtype
            return self._ew(node, meta, self._args(node)[:1], lambda p: f"{fn}({p})", cdt=cw)
        op.__name__ = "op_" + name
        return op

    op_sqrt = _un("sqrt", "sqrtf")
    op_rsqrt = _un("rsqrt", "rsqrtf")
    op_sin = _un("sin", "sinf")
    op_cos = _un("cos", "cosf")
    op_tan = _un("tan", "tanf")
    op_tanh = _un("tanh", "tanhf")
    op_acos = _un("acos", "acosf")
    op_asin = _un("asin", "asinf")
    op_atan = _un("atan", "atanf")
    op_exp = _un("exp", "expf")
    op_log = _un("log", "logf")
    op_floor = _un("floor", "floorf")
    op_ceil = _un("ceil", "ceilf")
    op_round = _un("round", "rint_")
    op_trunc = _un("trunc", "truncf")
    op_sigmoid = _un("sigmoid", "sigm_")

    def op_lerp(self, node, meta):
        a = self._args(node)
        if isinstance(a[2], V):
            return self._ew(node, meta, a[:3], lambda p, q, w: f"lerp_({p}, {q}, {w})", cdt=torch.float32)
        wl = self._sc(a[2], torch.float32)
        return self._ew(node, meta, a[:2], lambda p, q: f"lerp_({p}, {q}, {wl})", cdt=torch.float32)

    def op_reciprocal(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"(1.0f / {p})", cdt=torch.float32)

    def op_sign(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"sgn_({p})")

    def op_relu(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"({p} != {p} ? {p} : ({p} > 0.0f ? {p} : 0.0f))")

    def op_atan2(self, node, meta):
        a = self._args(node)
        return self._ew(node, meta, a[:2], lambda p, q: f"atan2f({p}, {q})", cdt=torch.float32)

    def op_remainder(self, node, meta):
        a = self._args(node)
        f = "rem_" if _isf(meta.dtype) else "remi_"
        cw = torch.float32 if _isf(meta.dtype) else meta.dtype
        if not isinstance(a[1], V):
            yl = self._sc(a[1], cw)
            return self._ew(node, meta, [a[0]], lambda p: f"{f}({p}, {yl})", cdt=cw)
        return self._ew(node, meta, a[:2], lambda p, q: f"{f}({p}, {q})", cdt=cw)

    def op_fmod(self, node, meta):
        a = self._args(node)
        if not isinstance(a[1], V):
            yl = self._sc(a[1], torch.float32)
            return self._ew(node, meta, [a[0]], lambda p: f"fmodf({p}, {yl})", cdt=torch.float32)
        return self._ew(node, meta, a[:2], lambda p, q: f"fmodf({p}, {q})", cdt=torch.float32)

    def op_pow(self, node, meta):
        a = self._args(node)
        x, y = a[0], a[1]
        if not isinstance(x, V):
            xl = self._sc(x, torch.float32)
            return self._ew(node, meta, [y], lambda q: f"powf({xl}, {q})", cdt=torch.float32)
        if isinstance(y, V):
            return self._ew(node, meta, [x, y], lambda p, q: f"powf({p}, {q})", cdt=torch.float32)
        e = float(y)
        tab = {2.0: lambda p: f"({p} * {p})", 0.5: lambda p: f"sqrtf({p})", 1.0: lambda p: p,
               3.0: lambda p: f"({p} * {p} * {p})", -1.0: lambda p: f"(1.0f / {p})",
               -2.0: lambda p: f"(1.0f / ({p} * {p}))", -0.5: lambda p: f"rsqrtf({p})"}
        if e in tab and _isf(meta.dtype):
            return self._ew(node, meta, [x], tab[e], cdt=torch.float32)
        el = self._sc(e, torch.float32)
        return self._ew(node, meta, [x], lambda p: f"powf({p}, {el})", cdt=torch.float32)

    def _mm(self, node, meta, f):
        a = self._args(node)
        return self._ew(node, meta, a[:2], lambda p, q: f"{f}({p}, {q})")

    def op_maximum(self, node, meta):
        return self._mm(node, meta, "max_" if _isf(meta.dtype) else "max")

    def op_minimum(self, node, meta):
        return self._mm(node, meta, "min_" if _isf(meta.dtype) else "min")

    def op_clamp(self, node, meta):
        a = self._args(node)
        x = a[0]
        lo = a[1] if len(a) > 1 else node.kwargs.get("min")
        hi = a[2] if len(a) > 2 else node.kwargs.get("max")
        if isinstance(lo, V) or isinstance(hi, V):
            vs = [x] + [t for t in (lo, hi) if isinstance(t, V)]

            def fn(*es):
                e = es[0]
                k = 1
                if lo is not None:
                    l_ = es[k] if isinstance(lo, V) else self._sc(lo, meta.dtype)
                    k += isinstance(lo, V)
                    e = f"cmin_({e}, {l_})" if _isf(meta.dtype) else f"max({e}, {l_})"
                if hi is not None:
                    h_ = es[k] if isinstance(hi, V) else self._sc(hi, meta.dtype)
                    e = f"cmax_({e}, {h_})" if _isf(meta.dtype) else f"min({e}, {h_})"
                return e
            return self._ew(node, meta, vs, fn)
        isf = _isf(meta.dtype)
        cw = torch.float32 if isf else meta.dtype

        def fn1(p):
            e = p
            if lo is not None:
                e = f"cmin_({e}, {self._sc(lo, cw)})" if isf else f"max({e}, {self._sc(lo, cw)})"
            if hi is not None:
                e = f"cmax_({e}, {self._sc(hi, cw)})" if isf else f"min({e}, {self._sc(hi, cw)})"
            return e
        return self._ew(node, meta, [x], fn1, cdt=cw)

    def op_clamp_min(self, node, meta):
        a = self._args(node)
        node.kwargs = {"min": a[1]}
        node.args = node.args[:1]
        return self.op_clamp(node, meta)

    def op_clamp_max(self, node, meta):
        a = self._args(node)
        node.kwargs = {"max": a[1]}
        node.args = node.args[:1]
        return self.op_clamp(node, meta)

    def op_nan_to_num(self, node, meta):
        a = self._args(node)
        nan = a[1] if len(a) > 1 else node.kwargs.get("nan", 0.0)
        pi = a[2] if len(a) > 2 else node.kwargs.get("posinf")
        ni = a[3] if len(a) > 3 else node.kwargs.get("neginf")
        fm = float(np.finfo(np.float32).max)
        nan = 0.0 if nan is None else nan
        pi = fm if pi is None else pi
        ni = -fm if ni is None else ni
        return self._ew(node, meta, [a[0]], lambda p: f"n2n_({p}, {f32(nan)}, {f32(pi)}, {f32(ni)})")

    # 비교 · 논리 (계산 형 = 두 입력의 공통 형)
    def _cmp(self, node, meta, op):
        a = self._args(node)
        x, y = a[0], a[1]
        vs = [t for t in (x, y) if isinstance(t, V)]
        cdt = torch.promote_types(*[t.dt for t in vs]) if len(vs) == 2 else vs[0].dt
        if cdt == torch.float16:
            cdt = torch.float32
        if not isinstance(y, V):
            if not _isf(cdt) and isinstance(y, float):
                cdt = torch.float32
            yl = self._sc(y, cdt)
            return self._ew(node, meta, [x], lambda p: f"({p} {op} {yl})", cdt=cdt)
        if not isinstance(x, V):
            xl = self._sc(x, cdt)
            return self._ew(node, meta, [y], lambda q: f"({xl} {op} {q})", cdt=cdt)
        return self._ew(node, meta, [x, y], lambda p, q: f"({p} {op} {q})", cdt=cdt)

    def op_eq(self, node, meta):
        return self._cmp(node, meta, "==")

    def op_ne(self, node, meta):
        return self._cmp(node, meta, "!=")

    def op_lt(self, node, meta):
        return self._cmp(node, meta, "<")

    def op_le(self, node, meta):
        return self._cmp(node, meta, "<=")

    def op_gt(self, node, meta):
        return self._cmp(node, meta, ">")

    def op_ge(self, node, meta):
        return self._cmp(node, meta, ">=")

    def _lg(self, node, meta, op):
        a = self._args(node)
        if not all(isinstance(t, V) for t in a[:2]):
            raise Unsupported("논리 스칼라")
        return self._ew(node, meta, a[:2], lambda p, q: f"((bool){p} {op} (bool){q})", cdt=torch.bool)

    def op_logical_and(self, node, meta):
        return self._lg(node, meta, "&&")

    def op_logical_or(self, node, meta):
        return self._lg(node, meta, "||")

    def op_logical_xor(self, node, meta):
        return self._lg(node, meta, "!=")

    def op_logical_not(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"(!(bool){p})", cdt=torch.bool)

    def op_bitwise_and(self, node, meta):
        return self._bit(node, meta, "&")

    def op_bitwise_or(self, node, meta):
        return self._bit(node, meta, "|")

    def op_bitwise_xor(self, node, meta):
        return self._bit(node, meta, "^")

    def _bit(self, node, meta, op):
        a = self._args(node)
        if meta.dtype == torch.bool:
            op = {"&": "&&", "|": "||", "^": "!="}[op]
        if not isinstance(a[1], V):
            yl = self._sc(a[1], meta.dtype)
            return self._ew(node, meta, [a[0]], lambda p: f"({p} {op} {yl})")
        return self._ew(node, meta, a[:2], lambda p, q: f"({p} {op} {q})")

    def op_bitwise_not(self, node, meta):
        f = "!" if meta.dtype == torch.bool else "~"
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"({f}{p})")

    def op_isnan(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"({p} != {p})", cdt=self._val(node.args[0]).dt)

    def op_isinf(self, node, meta):
        return self._ew(node, meta, self._args(node)[:1], lambda p: f"isinf({p})", cdt=self._val(node.args[0]).dt)

    def op_where(self, node, meta):
        a = self._args(node)
        c, x, y = a[0], a[1], a[2]
        cw = torch.float32 if meta.dtype == torch.float16 else meta.dtype
        vs = [c] + [t for t in (x, y) if isinstance(t, V)]
        cb = self._bc(c, meta, self.is_b(meta))

        def fn(*es):
            k = 1
            xe = es[k] if isinstance(x, V) else self._sc(x, cw)
            k += isinstance(x, V)
            ye = es[k] if isinstance(y, V) else self._sc(y, cw)
            return f"({es[0]} ? {xe} : {ye})"
        # 조건은 bool 그대로 (형 바꾸지 않게 따로)
        ob = self.is_b(meta)
        arrs = [cb] + [self._cast_arr(self._bc(t, meta, ob), t.dt, cw) for t in (x, y) if isinstance(t, V)]
        shp = self._inner(meta.shape, ob)
        out = np.empty(shp, dtype=object)
        for idx in np.ndindex(*shp) if shp else [()]:
            e = fn(*[str(a_[idx]) for a_ in arrs])
            if meta.dtype == torch.float16:
                e = f"h_({e})"
            out[idx] = self.e.var(_CT[meta.dtype], e)
        return V(out, ob, meta.dtype)

    def _cast_arr(self, a, d0, d1):
        if d0 == d1 or not a.size:
            return a
        return np.vectorize(lambda s: _cast(s, d0, d1), otypes=[object])(a)

    def op_masked_fill(self, node, meta):
        a = self._args(node)
        x, m, v = a[0], a[1], a[2]
        node.args = (node.args[1], node.args[2], node.args[0])
        return self.op_where(node, meta)

    # 형 바꾸기
    def op__to_copy(self, node, meta):
        x = self._val(node.args[0])
        ob = self.is_b(meta)
        a = self._bc(x, meta, ob)
        out = np.empty(a.shape, dtype=object)
        for idx in np.ndindex(*a.shape) if a.shape else [()]:
            e = _cast(str(a[idx]), x.dt, meta.dtype)
            out[idx] = self.e.var(_CT[meta.dtype], e)
        return V(out, ob, meta.dtype)

    op_to = op__to_copy

    def op_clone(self, node, meta):
        return self._val(node.args[0])

    op_alias = op_clone
    op_detach = op_clone
    op_lift_fresh_copy = op_clone
    op_contiguous = op_clone

    # 만들기
    def _fill(self, meta, val):
        ob = self.is_b(meta)
        shp = self._inner(meta.shape, ob)
        a = np.empty(shp, dtype=object)
        e = lit(val, meta.dtype)
        for idx in np.ndindex(*shp) if shp else [()]:
            a[idx] = e
        return V(a, ob, meta.dtype)

    def op_zero(self, node, meta):
        return self._fill(meta, 0)

    def op_zeros_like(self, node, meta):
        return self._fill(meta, 0)

    def op_ones_like(self, node, meta):
        return self._fill(meta, 1)

    def op_empty_like(self, node, meta):
        return self._fill(meta, 0)

    def op_full_like(self, node, meta):
        return self._fill(meta, node.args[1])

    def op_full(self, node, meta):
        return self._fill(meta, node.args[1])

    def op_zeros(self, node, meta):
        return self._fill(meta, 0)

    def op_ones(self, node, meta):
        return self._fill(meta, 1)

    def op_scalar_tensor(self, node, meta):
        return self._fill(meta, node.args[0])

    def op_empty(self, node, meta):
        return self._fill(meta, 0)

    op_new_empty = op_empty

    def op_new_zeros(self, node, meta):
        return self._fill(meta, 0)

    def op_new_ones(self, node, meta):
        return self._fill(meta, 1)

    def op_fill(self, node, meta):
        a = self._args(node)
        if isinstance(a[1], V):
            return self._ew(node, meta, [a[1]], lambda p: p)
        return self._fill(meta, a[1])

    def op_arange(self, node, meta):
        c = torch.arange(*node.args, dtype=meta.dtype)
        self.raw[node] = c.numpy()
        a = np.empty(tuple(c.shape), dtype=object)
        for k in range(c.numel()):
            a[k] = lit(c[k].item(), meta.dtype)
        return V(a, False, meta.dtype)

    # 모양 연산 (식 배열만 옮긴다)
    def _shape_of(self, v):
        return ((self.n,) + v.a.shape) if v.b else v.a.shape

    def _reshape(self, node, meta):
        v = self._val(node.args[0])
        ob = self.is_b(meta)
        if v.b != ob:
            if v.b and not ob:
                raise Unsupported("판 축 섞는 reshape")
        if ob and v.b:
            return V(v.a.reshape(self._inner(meta.shape, ob)), ob, v.dt)
        if ob and not v.b:
            raise Unsupported("상수가 판 축으로")
        return V(v.a.reshape(tuple(meta.shape)), False, v.dt)

    op_view = _reshape
    op__unsafe_view = _reshape
    op_reshape = _reshape

    def op_unsqueeze(self, node, meta):
        v = self._val(node.args[0])
        d = node.args[1]
        ob = self.is_b(meta)
        if bool(v.b) != bool(ob) or (v.b and v.b != ob):
            raise Unsupported("판 축 앞에 축")
        return V(v.a.reshape(self._inner(meta.shape, ob)), ob, v.dt)

    op_squeeze = op_unsqueeze

    def op_expand(self, node, meta):
        v = self._val(node.args[0])
        ob = self.is_b(meta)
        return V(self._bc(v, meta, ob), ob, v.dt)

    def _tnd(self, v):
        return v.a.ndim + (1 if v.b == 1 else 0)

    def _ax(self, v, d):
        nd = self._tnd(v)
        d = d % nd
        if v.b:
            if d == 0:
                raise Unsupported("판 축 연산")
            return d - 1 if v.b == 1 else d
        return d

    def op_slice(self, node, meta):
        src = node.args[0]
        if self.full and isinstance(src, torch.fx.Node):
            ent = self.env.get(src)
            t = ph = pname = None
            if isinstance(ent, tuple) and ent[0] == "in":
                _, ph, pname, t = ent
            elif isinstance(ent, _Full):
                t, pname, ph = ent.t, ent.pname, ent.ph
            elif isinstance(ent, tuple) and ent[0] == "const":
                t = ent[1]
            if t is not None and t.dim() >= 1 and t.shape[0] == self.full:
                d = node.args[1] if len(node.args) > 1 else 0
                lo = node.args[2] if len(node.args) > 2 else 0
                hi = node.args[3] if len(node.args) > 3 else self.full
                sp = node.args[4] if len(node.args) > 4 else 1
                lo = lo or 0
                hi = min(self.full if hi is None else hi, self.full)
                if d % t.dim() != 0 or sp != 1 or hi - lo != self.n:
                    raise Unsupported("전체 판 텐서를 구간 아닌 모양으로 자름")
                if ph is None:                           # 상수 -- 포인터로
                    j = len(self.consts)
                    self.consts.append(t)
                    pname = f"C{j}"
                elif ph not in self.in_used:
                    self.in_used.append(ph)
                return self._input(t, pname, 1, row=lo)
        v = self._val(node.args[0])
        d = node.args[1] if len(node.args) > 1 else 0
        s = node.args[2] if len(node.args) > 2 else None
        e = node.args[3] if len(node.args) > 3 else None
        st = node.args[4] if len(node.args) > 4 else 1
        nd = self._tnd(v)
        if v.b and d % nd == 0:
            if (s in (None, 0)) and (e is None or e >= self.n) and st == 1:
                return v
            raise Unsupported("판 축 자르기")
        ax = self._ax(v, d)
        sl = [slice(None)] * v.a.ndim
        sl[ax] = slice(s, e, st)
        return V(v.a[tuple(sl)], v.b, v.dt)

    def op_select(self, node, meta):
        v = self._val(node.args[0])
        ax = self._ax(v, node.args[1])
        return V(np.take(v.a, node.args[2], axis=ax), v.b, v.dt)

    def op_permute(self, node, meta):
        v = self._val(node.args[0])
        p = list(node.args[1])
        nd = len(p)
        p = [q % nd for q in p]
        if v.b:
            if p[0] != 0:
                raise Unsupported("판 축 옮기기")
            if v.b > 1:
                return V(np.transpose(v.a, p), v.b, v.dt)
            return V(np.transpose(v.a, [q - 1 for q in p[1:]]), 1, v.dt)
        return V(np.transpose(v.a, p), False, v.dt)

    def op_transpose(self, node, meta):
        v = self._val(node.args[0])
        a0, a1 = self._ax(v, node.args[1]), self._ax(v, node.args[2])
        return V(np.swapaxes(v.a, a0, a1), v.b, v.dt)

    def op_t(self, node, meta):
        v = self._val(node.args[0])
        if v.b:
            raise Unsupported("t")
        return V(v.a.T, False, v.dt)

    def op_flip(self, node, meta):
        v = self._val(node.args[0])
        a = v.a
        for d in node.args[1]:
            a = np.flip(a, self._ax(v, d))
        return V(a, v.b, v.dt)

    def op_cat(self, node, meta):
        vs = [self._val(x) for x in node.args[0]]
        d = node.args[1] if len(node.args) > 1 else 0
        ob = self.is_b(meta)
        vs = [x for x in vs if x.a.size or self._shape_of(x) != (0,)]
        dt = meta.dtype
        arrs = []
        for x in vs:
            if x.b != ob:
                raise Unsupported("cat 판 축")
            arrs.append(self._cast_arr(x.a, x.dt, dt))
        ax = self._ax(vs[0], d)
        return V(np.concatenate(arrs, axis=ax), ob, dt)

    def op_stack(self, node, meta):
        vs = [self._val(x) for x in node.args[0]]
        d = node.args[1] if len(node.args) > 1 else 0
        ob = self.is_b(meta)
        nd = len(meta.shape)
        td = d % nd
        if ob and td == 0:
            raise Unsupported("판 축 앞 stack")
        d = td - 1 if ob == 1 else td
        arrs = [self._cast_arr(self._bc(x, _M(meta, td), ob), x.dt, meta.dtype) for x in vs]
        return V(np.stack(arrs, axis=d), ob, meta.dtype)

    def op_unbind(self, node, meta):
        v = self._val(node.args[0])
        ax = self._ax(v, node.args[1] if len(node.args) > 1 else 0)
        return [V(np.take(v.a, k, axis=ax), v.b, v.dt) for k in range(v.a.shape[ax])]

    def op_split(self, node, meta):
        v = self._val(node.args[0])
        sz = node.args[1]
        ax = self._ax(v, node.args[2] if len(node.args) > 2 else 0)
        L = v.a.shape[ax]
        out, s = [], 0
        sizes = [sz] * ((L + sz - 1) // sz) if isinstance(sz, int) else list(sz)
        for k in sizes:
            sl = [slice(None)] * v.a.ndim
            sl[ax] = slice(s, min(L, s + k))
            out.append(V(v.a[tuple(sl)], v.b, v.dt))
            s += k
        return out

    op_split_with_sizes = op_split

    def op_getitem(self, node, meta):
        lst = self.env[node.args[0]]
        return lst[node.args[1]]

    def op_index_select(self, node, meta):
        v = self._val(node.args[0])
        ax = self._ax(v, node.args[1])
        idx = self._cval(node.args[2]).reshape(-1)
        return V(np.take(v.a, idx, axis=ax), v.b, v.dt)

    def op_index_copy(self, node, meta):
        v = self._val(node.args[0])
        ax = self._ax(v, node.args[1])
        idx = self._cval(node.args[2]).reshape(-1)
        src = self._val(node.args[3])
        a = v.a.copy()
        sa = self._cast_arr(src.a, src.dt, v.dt)
        a = np.moveaxis(a, ax, 0)
        sa = np.moveaxis(sa, ax, 0)
        for k, j in enumerate(idx):
            a[j] = sa[k]
        return V(np.moveaxis(a, 0, ax), v.b, v.dt)

    def _scatter_into(self, node, meta, sl_fn):
        base = self._val(node.args[0])
        src = self._val(node.args[1])
        ob = self.is_b(meta)
        a = self._cast_arr(self._bc(base, meta, ob), base.dt, meta.dtype).copy()
        view = sl_fn(base)
        tshape = np.empty(a.shape, dtype=np.int8)[view].shape
        sa = self._cast_arr(src.a, src.dt, meta.dtype)
        if tshape == ():
            a[view] = sa.reshape(-1)[0]
        else:
            a[view] = np.broadcast_to(sa, tshape) if sa.shape != tshape else sa
        return V(a, ob, meta.dtype)

    def op_select_scatter(self, node, meta):
        base = self._val(node.args[0])
        ax = self._ax(base, node.args[2])
        k = node.args[3]

        def sl(b):
            ix = [slice(None)] * b.a.ndim
            ix[ax] = k
            return tuple(ix)
        return self._scatter_into(node, meta, sl)

    def op_slice_scatter(self, node, meta):
        base = self._val(node.args[0])
        d = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", 0)
        st = node.args[3] if len(node.args) > 3 else node.kwargs.get("start")
        en = node.args[4] if len(node.args) > 4 else node.kwargs.get("end")
        sp = node.args[5] if len(node.args) > 5 else node.kwargs.get("step", 1)
        if base.b and d % self._tnd(base) == 0:
            if (st in (None, 0)) and (en is None or en >= self.n * base.b) and sp == 1:
                src = self._val(node.args[1])
                return V(self._cast_arr(self._bc(src, meta, self.is_b(meta)), src.dt, meta.dtype),
                         self.is_b(meta), meta.dtype)
            raise Unsupported("판 축 slice_scatter")
        ax = self._ax(base, d)

        def sl(b):
            ix = [slice(None)] * b.a.ndim
            ix[ax] = slice(st, en, sp)
            return tuple(ix)
        return self._scatter_into(node, meta, sl)

    def op_index_put(self, node, meta):
        """`t[mask] = v` (판 축 참거짓 가림, 모양 같음) -> where."""
        base = self._val(node.args[0])
        ids = node.args[1]
        if len(ids) != 1 or ids[0] is None:
            raise Unsupported("index_put 색인")
        m = self._val(ids[0])
        if m.dt != torch.bool:
            raise Unsupported("index_put 정수 색인")
        if node.args[3] if len(node.args) > 3 else False:
            raise Unsupported("index_put accumulate")
        val = self._val(node.args[2])
        if val.a.size != 1 or val.b:
            raise Unsupported("index_put 값 모양")
        ob = self.is_b(meta)
        ma = m.a
        if ma.ndim < len(self._inner(meta.shape, ob)):
            ma = ma.reshape(ma.shape + (1,) * (len(self._inner(meta.shape, ob)) - ma.ndim))
        ma = np.broadcast_to(ma, self._inner(meta.shape, ob))
        ba = self._cast_arr(self._bc(base, meta, ob), base.dt, meta.dtype)
        ve = _cast(str(val.a.reshape(-1)[0]), val.dt, meta.dtype)
        out = np.empty(ba.shape, dtype=object)
        for idx in np.ndindex(*ba.shape) if ba.shape else [()]:
            out[idx] = self.e.var(_CT[meta.dtype], f"({ma[idx]} ? {ve} : {ba[idx]})")
        return V(out, ob, meta.dtype)

    def op_gather(self, node, meta):
        """`x.gather(d, idx)` -- 작은 축을 판 축 정수 색인으로 고르기 (값을 고를 뿐이라 비트 같다)."""
        x = self._val(node.args[0])
        ix = self._val(node.args[2])
        ax = self._ax(x, node.args[1])
        ob = self.is_b(meta)
        if not x.b or ix.b != x.b:
            raise Unsupported("gather 판 축")
        xa = np.moveaxis(x.a, ax, -1)
        ia = np.moveaxis(ix.a, ax, -1)
        K = xa.shape[-1]
        out = np.empty(ia.shape, dtype=object)
        for idx in np.ndindex(*ia.shape):
            src = xa[idx[:-1]] if xa.ndim > 1 else xa
            e = str(ia[idx])
            k = self.e.var("long long", f"((i64)({e}) < 0 ? (i64)({e}) + {K} : (i64)({e}))")
            sel = str(src[K - 1])
            for j in range(K - 2, -1, -1):
                sel = f"({k} == {j} ? {src[j]} : {sel})"
            out[idx] = self.e.var(_CT[x.dt], sel)
        return V(np.moveaxis(out, -1, ax), ob, meta.dtype)

    def op_logsumexp(self, node, meta):
        """ATen `logsumexp`: m = amax, m0 = (|m| == inf ? 0 : m), log(sum(exp(x - m0))) + m0 -- 합은 ATen 줄이기 순서."""
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        if v.dt != torch.float32:
            raise Unsupported("logsumexp 형")
        nd = self._tnd(v)
        ds = self._dims(v, dims, nd)
        if len(ds) != 1:
            raise Unsupported("logsumexp 축 여럿")
        fast = self._fast(node, v, ds)
        a = np.moveaxis(v.a, ds[0], -1)
        out = np.empty(a.shape[:-1], dtype=object)
        for idx in np.ndindex(*a.shape[:-1]) if a.ndim > 1 else [()]:
            xs = [str(x) for x in a[idx]]
            m = self.e.var("float", _red_lanes(xs, lambda p, q: f"max_({p}, {q})") if fast
                           else _red4(xs, lambda p, q: f"max_({p}, {q})"))
            m0 = self.e.var("float", f"(fabsf({m}) == __int_as_float(0x7f800000) ? 0.0f : {m})")
            es = [self.e.var("float", f"expf({x} - {m0})") for x in xs]
            sm = self.e.var("float", _red_lanes(es, lambda p, q: f"({p} + {q})") if fast
                            else _red4(es, lambda p, q: f"({p} + {q})"))
            out[idx] = self.e.var("float", f"(logf({sm}) + {m0})")
        ob = self.is_b(meta)
        keep = node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False)
        if keep:
            out = np.expand_dims(out, ds[0])
        return V(out.reshape(self._inner(meta.shape, ob)), ob, meta.dtype)

    def _fast(self, node, v, ds) -> bool:
        """줄이는 축이 가장 빠른 축인가 (`_reduce` 와 같은 판정)."""
        src = node.args[0]
        mv = src.meta.get("val") if isinstance(src, torch.fx.Node) else None
        if mv is None or mv.dim() < 1:
            return False
        off = 1 if v.b == 1 else 0
        sz, sd = list(mv.shape), list(mv.stride())
        cand = [d for d in range(len(sz)) if sz[d] > 1]
        if not cand:
            return False
        fd = min(cand, key=lambda d: (sd[d], -d))
        return (fd - off) in ds

    def op__softmax(self, node, meta):
        """ATen `softmax_warp_forward` (마지막 축 <= 32 칸): 레인 W = 2^k >= 칸 수, 빈 레인 = -inf, 최대 · 합을
        나비 (shfl_xor W/2 ... 1) 로, 출력 = exp(x - 최대) / 합."""
        v = self._val(node.args[0])
        if v.dt != torch.float32 or meta.dtype != torch.float32:
            raise Unsupported("softmax 형")
        nd = self._tnd(v)
        ax = self._dims(v, [node.args[1]], nd)[0]
        if ax != v.a.ndim - 1:
            raise Unsupported("softmax 축")
        K = v.a.shape[-1]
        if K > 32 or K < 1:
            raise Unsupported("softmax 칸 수")
        W = 1
        while W < K:
            W *= 2
        a = v.a
        out = np.empty(a.shape, dtype=object)
        ninf = "__int_as_float(0xff800000)"
        for idx in np.ndindex(*a.shape[:-1]) if a.ndim > 1 else [()]:
            xs = [str(x) for x in a[idx]] + [ninf] * (W - K)

            def bfly(vals, op):
                off = W // 2
                while off >= 1:
                    vals = [self.e.var("float", op(vals[l], vals[l ^ off])) for l in range(W)] if off > 1 else                         [self.e.var("float", op(vals[0], vals[1]))] + [None] * (W - 1)
                    off //= 2
                return vals[0]
            # 최대 (ATen: a < b ? b : a) -- 레인마다 같은 값
            mx = bfly(list(xs), lambda p, q: f"({p} < {q} ? {q} : {p})") if W > 1 else xs[0]
            ex = [self.e.var("float", f"expf({x} - {mx})") for x in xs[:K]] + ["0.0f"] * (W - K)
            sm = bfly(list(ex), lambda p, q: f"({p} + {q})") if W > 1 else ex[0]
            for j in range(K):
                out[idx + (j,)] = self.e.var("float", f"({ex[j]} / {sm})")
        ob = self.is_b(meta)
        return V(out, ob, meta.dtype)

    def op_index(self, node, meta):
        """상수 표 `t[idx...]` -- 표는 판 축 없음, 색인은 판 축 정수."""
        t = self._val(node.args[0])
        ids = node.args[1]
        if t.b:
            raise Unsupported("판 축 표 색인")
        ivs = [self._val(x) if x is not None else None for x in ids]
        if any(x is None for x in ivs):
            raise Unsupported("index None")
        ob = self.is_b(meta)
        k = len(ivs)
        # 표를 평탄한 C 배열로 (상수 포인터 원소 식 -> 지역 배열)
        tab = t.a
        rest = tab.shape[k:]
        if rest:
            raise Unsupported("index 꼬리 축")
        self.e.k += 1
        nm = f"tb{self.e.k}"
        flat = tab.reshape(-1)
        self.e.lines.append(f"    const {_CT[t.dt]} {nm}[{len(flat)}] = {{{', '.join(str(x) for x in flat)}}};")
        shp = self._inner(meta.shape, ob)
        arrs = [self._bc(x, meta, ob) for x in ivs]
        out = np.empty(shp, dtype=object)
        strides = [int(np.prod(tab.shape[j + 1:k])) for j in range(k)]
        for idx in np.ndindex(*shp) if shp else [()]:
            parts = []
            for j, a_ in enumerate(arrs):
                e = str(a_[idx])
                d = tab.shape[j]
                parts.append(f"(((i64)({e}) < 0 ? (i64)({e}) + {d} : (i64)({e})) * {strides[j]})")
            out[idx] = self.e.var(_CT[t.dt], f"{nm}[{' + '.join(parts)}]")
        return V(out, ob, t.dt)

    def op_searchsorted(self, node, meta):
        seq = self._val(node.args[0])
        x = self._val(node.args[1])
        right = node.kwargs.get("right", False) or node.kwargs.get("side") == "right"
        if seq.b or seq.a.ndim != 1:
            raise Unsupported("searchsorted 판 축 경계")
        L = seq.a.shape[0]
        ob = self.is_b(meta)
        xa = self._bc(x, meta, ob)
        op = "<=" if right else "<"
        out = np.empty(xa.shape, dtype=object)
        for idx in np.ndindex(*xa.shape) if xa.shape else [()]:
            e = str(xa[idx])
            # 왼쪽: seq[j] < x 인 개수 (정렬돼 있으므로) -- ATen 이분 탐색과 같은 답 (NaN: 전부 거짓 -> 끝)
            terms = " + ".join(f"(i64)({seq.a[j]} {op} {e})" for j in range(L))
            nan_fix = f"(({e}) != ({e}) ? (i64){L} : ({terms}))"
            out[idx] = self.e.var(_CT[meta.dtype], f"({_CT[meta.dtype]}){nan_fix}")
        return V(out, ob, meta.dtype)

    # 줄이기 (판 축 아닌 작은 축)
    def _dims(self, v, dims, nd):
        if dims is None or dims == [] or dims == ():
            dims = list(range(nd))
        if isinstance(dims, int):
            dims = [dims]
        ds = sorted(d % nd for d in dims)
        if v.b:
            if 0 in ds:
                raise Unsupported("판 축 줄이기")
            if v.b == 1:
                ds = [d - 1 for d in ds]
        return ds

    def _reduce(self, node, meta, v, dims, keep, comb, init=None, post=None, pre=None, cdt=None):
        nd = self._tnd(v)
        ds = self._dims(v, dims, nd)
        a = v.a
        cdt = cdt or meta.dtype
        a = self._cast_arr(a, v.dt, cdt)
        if pre is not None:
            a = np.vectorize(pre, otypes=[object])(a) if a.size else a
        keepax = [d for d in range(a.ndim) if d not in ds]
        # ATen: 줄이는 축이 가장 빠른 축 (보폭 최소) 이면 블록 x 레인이 줄이는 축을 나눠 맡고 (레인 수 = 2 의
        # 거듭제곱 <= 칸 수), 아니면 스레드 하나가 누산기 4 개로 홀로 줄인다
        fast = False
        src = node.args[0]
        mv = src.meta.get("val") if isinstance(src, torch.fx.Node) else None
        if mv is not None and mv.dim() >= 1:
            off = 1 if v.b == 1 else 0
            sz, sd = list(mv.shape), list(mv.stride())
            cand = [d for d in range(len(sz)) if sz[d] > 1]
            if cand:
                fd = min(cand, key=lambda d: (sd[d], -d))
                fast = (fd - off) in ds
        a2 = np.transpose(a, keepax + ds)
        kshape = a2.shape[:len(keepax)]
        rn = int(np.prod(a2.shape[len(keepax):])) if ds else 1
        a2 = a2.reshape(kshape + (rn,))
        out = np.empty(kshape, dtype=object)
        for idx in np.ndindex(*kshape) if kshape else [()]:
            xs = [str(s) for s in a2[idx]]
            if init is not None:
                xs = [init] + xs if False else xs
            e = (_red_lanes(xs, comb) if fast else _red4(xs, comb)) if xs else init
            if post is not None:
                e = post(e, rn)
            if meta.dtype == torch.float16:
                e = f"h_({e})"
            out[idx] = self.e.var(_CT[meta.dtype], e)
        ob = self.is_b(meta)
        return V(out.reshape(self._inner(meta.shape, ob)), ob, meta.dtype)

    def op_sum(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        if v.b and not dims and not _isf(meta.dtype):
            # 판 축까지 다 더하는 정수 합 (진단 세기 같은 것) -- 행마다 부분합, 상태 0 차원 텐서에 원자 덧셈.
            # 정수라 더하는 순서와 무관하게 비트 같다
            xs = [_cast(str(x), v.dt, meta.dtype) for x in v.a.reshape(-1)]
            part = self.e.var(_CT[meta.dtype], " + ".join(f"({x})" for x in xs) if xs else "0")
            return _Atomic(part, None, meta.dtype)
        cw = torch.float32 if meta.dtype in (torch.float16,) else meta.dtype
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"({p} + {q})", init="0", cdt=cw)

    def op_mean(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"({p} + {q})",
                            post=lambda e, k: f"({e} * {f32(np.float32(1.0) / np.float32(k))})", cdt=torch.float32)

    def op_amax(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        f = "max_" if _isf(meta.dtype) else "max"
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"{f}({p}, {q})")

    def op_amin(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        f = "min_" if _isf(meta.dtype) else "min"
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"{f}({p}, {q})")

    def op_any(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"({p} || {q})", cdt=torch.bool)

    def op_all(self, node, meta):
        v = self._val(node.args[0])
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"({p} && {q})", cdt=torch.bool)

    def _argx(self, node, meta, lt):
        v = self._val(node.args[0])
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        if dim is None:
            raise Unsupported("arg 줄이기 축 없음")
        nd = self._tnd(v)
        ax = self._dims(v, [dim], nd)[0]
        a = np.moveaxis(v.a, ax, -1)
        out = np.empty(a.shape[:-1], dtype=object)
        ct = _CT[v.dt]
        for idx in np.ndindex(*a.shape[:-1]) if a.ndim > 1 else [()]:
            xs = [str(x) for x in a[idx]]
            bv, bi = xs[0], "(i64)0"
            for k in range(1, len(xs)):
                x = xs[k]
                c = self.e.var("bool", f"((({x}) {lt} ({bv})) || ((({x}) != ({x})) && (({bv}) == ({bv}))))")
                bv = self.e.var(ct, f"({c} ? {x} : {bv})")
                bi = self.e.var("long long", f"({c} ? (i64){k} : {bi})")
            out[idx] = bi
        ob = self.is_b(meta)
        return V(out.reshape(self._inner(meta.shape, ob)), ob, meta.dtype)

    def op_argmin(self, node, meta):
        return self._argx(node, meta, "<")

    def op_argmax(self, node, meta):
        return self._argx(node, meta, ">")

    def op_linalg_vector_norm(self, node, meta):
        v = self._val(node.args[0])
        ordv = node.args[1] if len(node.args) > 1 else node.kwargs.get("ord", 2)
        dims = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim")
        if ordv != 2:
            raise Unsupported("norm ord")
        return self._reduce(node, meta, v, dims, False, lambda p, q: f"({p} + {q})",
                            pre=lambda s: f"({s} * {s})", post=lambda e, k: f"sqrtf({e})", cdt=torch.float32)

    def op_linalg_cross(self, node, meta):
        x, y = self._val(node.args[0]), self._val(node.args[1])
        d = node.args[2] if len(node.args) > 2 else -1
        ob = self.is_b(meta)
        xa, ya = self._bc(x, meta, ob), self._bc(y, meta, ob)
        ax = (d % len(meta.shape)) - (1 if ob == 1 else 0)
        xa, ya = np.moveaxis(xa, ax, -1), np.moveaxis(ya, ax, -1)
        out = np.empty(xa.shape, dtype=object)
        for idx in np.ndindex(*xa.shape[:-1]) if xa.ndim > 1 else [()]:
            a0, a1, a2 = (str(s) for s in xa[idx])
            b0, b1, b2 = (str(s) for s in ya[idx])
            # ATen 의 cross 커널은 nvcc 기본 (--fmad=true) 으로 빌드돼 `a*b - c*d` 가 fma 로 합쳐져 있다
            out[idx + (0,)] = self.e.var("float", CROSS_FMA(a1, b2, a2, b1))
            out[idx + (1,)] = self.e.var("float", CROSS_FMA(a2, b0, a0, b2))
            out[idx + (2,)] = self.e.var("float", CROSS_FMA(a0, b1, a1, b0))
        return V(np.moveaxis(out, -1, ax), ob, meta.dtype)

    # 변이 (functionalize 가 남긴 입력 copy_)
    def op_copy(self, node):
        dst = node.args[0]
        if isinstance(self.env.get(node.args[1]), _Atomic):
            at = self.env[node.args[1]]
            ent = self.env.get(dst)
            if at.base is None or not (isinstance(ent, tuple) and ent[0] == "in" and ent[1] == at.base):
                raise Unsupported("원자 덧셈 자리")
            if not hasattr(self, "_atomics"):
                self._atomics = []
            self._atomics.append((at.base, at.part))
            return at
        src = self._val(node.args[1])
        ent = self.env.get(dst)
        if isinstance(ent, tuple) and ent[0] == "in":
            ph = ent[1]
        elif isinstance(ent, V) and dst.op == "placeholder":
            ph = list(self.gm.graph.nodes).index(dst)
        else:
            if node.target == aten.copy.default:       # 함수형 copy -- 모양 맞춘 src
                meta = node.meta["val"]
                return V(self._cast_arr(self._bc(src, meta, self.is_b(meta)), src.dt, meta.dtype),
                         self.is_b(meta), meta.dtype)
            raise Unsupported("입력 아닌 곳 copy_")
        t = self.ins[ph]
        meta = t
        ob = self.kof(tuple(t.shape))
        if not ob:
            raise Unsupported("판 축 없는 상태 변이")
        a = self._cast_arr(self._bc(src, t, ob), src.dt, t.dtype)
        if not hasattr(self, "_muts"):
            self._muts = []
        self._muts.append((ph, V(a, ob, t.dtype)))
        return V(a, ob, t.dtype)


def CROSS_FMA(a, b, c, d):
    return f"fmaf({a}, {b}, -({c} * {d}))"


class _Full:
    """전체 판 (`full` 줄) 텐서 -- 판 축 구간 [lo, lo + n) 으로 자르는 것만 된다."""

    def __init__(self, t, pname, ph):
        self.t, self.pname, self.ph = t, pname, ph


class _Atomic:
    """판 축 정수 합 (행 부분합 식) -- 상태 0 차원 텐서 `base` (자리 번호) 에 더해질 것."""

    def __init__(self, part, base, dt):
        self.part, self.base, self.dt = part, base, dt


class _M:
    """stack 용 가짜 meta (넣을 축을 뺀 모양)."""

    def __init__(self, meta, td):
        shp = list(meta.shape)
        del shp[td]
        self.shape = tuple(shp)
        self.dtype = meta.dtype

    def dim(self):
        return len(self.shape)


class _Lazy:
    """입력 원소 -- 처음 쓸 때 읽기 문장을 낸다."""
    __slots__ = ("L", "p", "t", "idx", "b", "row", "_s")

    def __init__(self, L, p, t, idx, b, row=0):
        self.L, self.p, self.t, self.idx, self.b, self.row, self._s = L, p, t, idx, b, row, None

    def __str__(self):
        if self._s is None:
            self._s = self.L._load(self.p, self.t, self.idx, self.b, self.row)
        return self._s


def _cast(e, d0, d1) -> str:
    e = str(e)
    if d0 == d1:
        return e
    if d1 == torch.bool:
        return f"((bool)({e}))" if not _isf(d0) else f"(({e}) != 0.0f)"
    if d1 == torch.float16:
        return f"h_((float)({e}))"
    if _isf(d1):
        return f"(({_CT[d1]})({e}))"
    if _isf(d0):
        return f"(({_CT[d1]})({e}))"
    return f"(({_CT[d1]})({e}))"


def _contig(shp):
    st, s = [], 1
    for d in reversed(shp):
        st.append(s)
        s *= d
    return tuple(reversed(st))


# ------------------------------------------------------------------------------------------ 대조

def snapshot(objs, args, only=None):
    """대조용: 객체 상태 텐서 + 인자 텐서."""
    ts, seen = [], set()
    for c, k, _ in slots_of(objs, only=only):
        t = c[k]
        if id(t) not in seen:
            seen.add(id(t))
            ts.append(t)
    for t in pytree.tree_leaves(args):
        if torch.is_tensor(t) and t.is_cuda and id(t) not in seen:
            seen.add(id(t))
            ts.append(t)
    return ts


def bits_equal(x, y) -> bool:
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        it = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        xi, yi = x.contiguous().view(it), y.contiguous().view(it)
        nan = torch.isnan(x) & torch.isnan(y)
        return bool(((xi == yi) | nan).all())
    return bool(torch.equal(x, y))


def check(fe, g: Gen, objs, *a, _ent=None, **kw):
    """원래 함수 `fe` 와 생성 커널 `g` 를 같은 입력 · 같은 상태로 -- (출력 비트 같음, 상태 비트 같음, 최대차).
    끝난 뒤 상태는 생성 커널이 낸 것이다 (같으면 원래 함수가 낸 것과 같다)."""
    if _ent is not None:
        # 생성 계획이 쓰는 (바꾸는) 텐서만 -- 원본 그래프의 `copy_` 에서 나온 것이라 원래 함수가 바꾸는 것과 같다
        plan = _ent[1][1]
        flat0, _ = pytree.tree_flatten((a, kw))
        tins0 = [x for x in flat0 if torch.is_tensor(x)]
        st, seen = [], set()
        for j in list(plan["mut"]) + list(plan.get("atom", ())):
            kind, ref, _sig = plan["src"][j]
            t = g._resolve(ref) if kind == "s" else tins0[ref]
            if t is not None and id(t) not in seen:
                seen.add(id(t))
                st.append(t)
    else:
        st = snapshot(objs, (a, kw), only=g.only)
    saved = [t.clone() for t in st]
    re = fe(*a, **kw)
    oe = [t.clone() for t in pytree.tree_leaves(re) if torch.is_tensor(t)]
    se = [t.clone() for t in st]
    for t, s in zip(st, saved):
        t.copy_(s)
    if _ent is not None:
        cur = {p: c[k] for c, k, p in g._slots()}
        flat, _ = pytree.tree_flatten((a, kw))
        rc = g._run(_ent[1], g._bind(_ent[1], cur, [x for x in flat if torch.is_tensor(x)]))
        g._last = rc
    else:
        rc = g(*a, **kw)
    oc = [t for t in pytree.tree_leaves(rc) if torch.is_tensor(t)]
    worst = 0.0
    ok_o = len(oe) == len(oc)
    for x, y in zip(oe, oc):
        if not bits_equal(x, y):
            ok_o = False
            if x.shape == y.shape:
                worst = max(worst, float((x.double() - y.double()).abs().nan_to_num(0).max()))
    ok_s = True
    for x, y in zip(se, st):
        if not bits_equal(x, y):
            ok_s = False
            worst = max(worst, float((x.double() - y.double()).abs().nan_to_num(0).max()))
    if os.environ.get("KGEN_DEBUG") and not (ok_o and ok_s):     # 어느 출력 · 상태가 갈렸나
        names = {}
        for c, k, p in g._slots():
            names[id(c[k])] = ".".join(str(x) for x in p)
        for i, (x, y) in enumerate(zip(oe, oc)):
            if not bits_equal(x, y):
                nb = int((x != y).sum()) if x.shape == y.shape else -1
                print(f"  [kgen 대조] {g.name} 출력 {i} {tuple(x.shape)} 다른 칸 {nb}", flush=True)
        for x, y in zip(se, st):
            if not bits_equal(x, y):
                d = (x != y) & ~(x.isnan() & y.isnan()) if x.is_floating_point() else (x != y)
                idx = d.nonzero()[:3].tolist()
                print(f"  [kgen 대조] {g.name} 상태 {names.get(id(y), '?')} {tuple(x.shape)} 다른 칸 {int(d.sum())} 예 {idx}",
                      flush=True)
    if _ent is not None and not (ok_o and ok_s):    # 갈렸다 -- 원래 함수가 낸 상태 · 출력으로 되돌린다
        for t, s in zip(st, se):
            t.copy_(s)
        g._last = re
    return ok_o, ok_s, worst


# ------------------------------------------------------------------------------------------ 학습 배선

def targets(vec) -> list:
    """(이름, 객체, 속성, 상태 객체들, Gen 추가 인자) -- 롤아웃 스텝에서 생성 커널로 바꿀 자리."""
    from gpu import reward_t as GR
    out = []
    for nm, bs in (("obs", vec.obs), ("foe_obs", getattr(vec, "foe_obs", None))):
        if bs is not None and hasattr(bs, "compose"):
            for a in ("compose", "cmd_candidate", "post"):
                out.append((f"{nm}.{a}", bs, a, [bs], {}))
    plug = [GR.PLUGIN] if GR.PLUGIN is not None else []
    rw = vec.rw
    if hasattr(rw, "rw"):                        # BlendedReward (Main + 착취자 가중치)
        out.append(("rw.step", rw, "step", [rw, rw.rw] + plug, {}))
    else:
        out.append(("rw.step", rw, "step", [rw] + plug, {}))
    # 엔진: 물리 뒤 시계 · 판정 뒤 (고도 띠 · 시간초과 체력 · auto-reset 의 엔진 몫) -- 융합 교전 커널 경로만
    eng = vec.eng
    if getattr(eng, "_fused_combat", False) and hasattr(eng, "_post_engage"):
        es = set(type(eng).ROW_STATE)
        if not (hasattr(eng, "_phys_ok") and eng._phys_ok()):     # 묶음 커널 (`fused_phys`) 이 시계까지 한다
            out.append(("eng.clock", eng, "_clock", [eng], dict(only={0: es})))
        out.append(("eng.post_engage", eng, "_post_engage", [eng], dict(only={0: es})))
    # 판 9 행마다 묶음 (`_body` 의 `_v9_rows`): 손 커널 (융합 관측 우리 · 상대) 사이를 하나씩
    if getattr(vec, "_v9_rows", False):
        rws = [rw, rw.rw] if hasattr(rw, "rw") else [rw]
        inner = rws[-1]
        out.append(("vec.rows_a", vec, "_rows_a", [vec, *rws, *plug, vec.obs],
                    dict(only={0: set(type(vec).ROWS_A_STATE)})))
        out.append(("vec.rows_b", vec, "_rows_b", [vec, vec.obs, inner, *plug, vec.foe_obs],
                    dict(only={0: set(type(vec).ROWS_B_STATE)})))
        out.append(("vec.rows_c", vec, "_rows_c", [vec, vec.foe_obs],
                    dict(only={0: set(type(vec).ROWS_C_STATE)})))
    # 상대 델타 -> 행동 칸 (`_step_foe`)
    out.append(("vec.deltas_to_index", vec, "_deltas_to_index", [vec], dict(only={0: {"_hgrid", "_vgrid"}})))
    # 엔진 앞 (ace 덮기 · 행동 풀기 · 엔진 입력)
    out.append(("vec.pre_engine", vec, "_pre_engine", [vec], dict(only={0: set(type(vec).PRE_STATE)})))
    # 판 장부의 행마다 부분 · 판 9 특권 칸 -- `GpuVec` 는 크다, 읽고 쓰는 속성만 상태로
    out.append(("vec.acc_rows", vec, "_acc_rows", [vec], dict(only={0: set(type(vec).ACC_STATE)})))
    if getattr(vec, "v9", False) and getattr(vec, "priv_dim", 0):
        out.append(("vec.priv_fill", vec, "_priv_fill", [vec],
                    dict(only={0: {"_priv_buf", "_foe_hist", "_v9_hist_k", "_tgt"}})))
    lg = getattr(vec, "league", None)
    if lg is not None:                           # 리그 전적의 행마다 부분 (상태 없음)
        out.append(("league.report_rows", lg, "_report_rows", [], dict(n=vec.n)))
        if hasattr(lg, "_act_deltas"):           # 상대 행동 -> 엔진 델타 (풀기 · 쌓기)
            import sys as _sys
            for _m in ("combat", "gpu.combat"):    # 격자 캐시를 뜨기 앞에 진짜 텐서로 (경로가 둘이라 모듈도 둘)
                if _m in _sys.modules:
                    _sys.modules[_m]._delta_grids(vec.eng.S.device)
            out.append(("league.act_deltas", lg, "_act_deltas", [], dict(n=vec.n)))
    return out


def apply(vec, verify: bool = True) -> list[str]:
    """롤아웃 자리를 생성 커널로 (첫 호출에 생성 · 컴파일 · torch 판과 비트 대조, 갈리면 그 자리만 torch 판).
    여러 번 불러도 된다 -- 새로 생긴 라이벌 입력만 더 감싼다 (리그가 좌석을 다시 짜면 새 객체가 생긴다)."""
    gens = getattr(vec, "_kgen", None)
    if gens is None:
        gens = vec._kgen = {}
        for nm, obj, a, objs, kw in targets(vec):
            fe = getattr(obj, a)
            g = Gen(fe, objs=objs, name=nm.replace(".", "_"), verify=verify, **kw)
            setattr(obj, a, g)
            gens[nm] = g
    # 얼린 상대 표본 (`league.sample_cat`) -- 모양마다 따로 생성된다
    import league as _LGm
    if not isinstance(_LGm.SAMPLE_FNS[0], Gen):
        _LGm.SAMPLE_FNS[:] = [Gen(_LGm.SAMPLE_FNS[0], name="foe_softmax", verify=verify),
                              Gen(_LGm.SAMPLE_FNS[1], name="foe_sample", verify=verify)]
    gens["foe.softmax"], gens["foe.sample"] = _LGm.SAMPLE_FNS
    # 라이벌 입력 (리그가 만드는 것) -- 구간 [lo, hi) 만 맡는다
    lg = getattr(vec, "league", None)
    # 좌석을 다시 짜 리그가 버린 라이벌 입력의 생성 커널을 놓는다 -- 안 놓으면 Gen.objs 가 옛 라이벌 객체 (상태 텐서
    # 전부) 를 붙잡아 좌석 재배치마다 VRAM 이 는다 (환경 4,224 에서 재배치마다 +420 MiB, 11-26)
    live = set()
    for b in (getattr(lg, "rival_obs", {}) or {}).values() if lg is not None else ():
        if isinstance(b, _Call):
            live.add(id(b._fn))
            b = b._obj
        for at in ("_fill_ext", "push_learner"):
            x = getattr(b, "__dict__", {}).get(at)
            if isinstance(x, Gen):
                live.add(id(x))
    gone = [k for k, g in gens.items() if k.startswith("rival_obs[") and id(g) not in live]
    for k in gone:
        g = gens.pop(k)
        # 옛 라이벌 객체 <-> 커널 고리 (b._fill_ext = g, g.fn = b 의 메서드) 를 끊어 참조 수로 바로 풀리게 한다.
        g.fn, g.objs, g._k, g._last = None, [], {}, None
    # 공유 정책 라이벌의 머리 (`share_rival.ShareActor._head`) -- 버려진 라이벌 것은 고리를 끊어 놓는다
    acts_ = (getattr(lg, "rival_actors", {}) or {}) if lg is not None else {}
    live_h = {id(a.__dict__["_head"]) for a in acts_.values() if isinstance(a.__dict__.get("_head"), Gen)}
    for k in [k for k, g in gens.items() if k.startswith("rival_head[") and id(g) not in live_h]:
        g = gens.pop(k)
        g.fn, g.objs, g._k, g._last = None, [], {}, None
    for key, a in list(acts_.items()):
        if type(a).__name__ != "ShareActor" or isinstance(a.__dict__.get("_head"), Gen):
            continue
        if a.continuous and a.last_d is None:      # 연속 머리의 `last_d` 는 첫 호출이 만든다 -- 그 뒤 apply 에서
            continue
        # 격자 옮김 표 `_map` (9 칸) 의 첫 축이 구간 행 수의 배수면 판 축 묶음과 구별이 안 된다 (작은 시험 크기에서만 --
        # 본학습 구간은 수백 행) -- 그 구간은 torch 판
        ms = [hi - lo for k2, _m, lo, hi in __import__("league")._spans(getattr(lg, "_rival_env", []) or []) if k2 == key]
        if a._map is not None and any(m <= a._map.shape[0] for m in ms):
            continue
        tag = _rival_tag(key)
        g = Gen(a._head, objs=[a], name=f"share_head_{tag}", verify=verify, only={0: {"last_d", "_map"}}, n_arg=0)
        a._head = g
        gens[f"rival_head[{key}]"] = g
        getattr(lg, "_rival_graphs", {}).pop(key, None)    # torch 판으로 녹화된 옛 그래프 (아래 라이벌 입력과 같은 까닭)
    for key, b in list(getattr(lg, "rival_obs", {}).items()) if lg is not None else []:
        if isinstance(b, _Call) or isinstance(getattr(b, "__dict__", {}).get("_fill_ext"), Gen):
            continue
        m = int(b.hi - b.lo)
        tag = _rival_tag(key)
        if type(b).__name__ == "ShareObs":
            g = Gen(b.__call__, objs=[b], name=f"share_obs_{tag}", verify=verify, n=m, full=vec.n,
                    only=_rival_only(b))
            lg.rival_obs[key] = _Call(b, g)
            gens[f"rival_obs[{key}]"] = g
        elif getattr(b, "fb", None) is not None:
            g = Gen(b._fill_ext, objs=[b], name=f"rival_ext_{tag}", verify=verify, n=m, full=vec.n,
                    only=_rival_only(b))
            b._fill_ext = g
            gens[f"rival_obs[{key}].ext"] = g
            if getattr(b, "hist", None) is not None:   # 판 4 특권 이력 밀기 (`League.report` 가 부른다)
                g = Gen(b.push_learner, objs=[b], name=f"rival_hist_{tag}", verify=verify, n=m,
                        only={0: {"hist", "_hist_tmp", "_zeros_m", "_cmd_scale"}})
                b.push_learner = g
                gens[f"rival_obs[{key}].push"] = g
        else:
            continue
        # 이 라이벌의 옛 그래프 (torch 판으로 녹화된 것 -- 흩뜨리기 예열 같은 apply 앞 스텝) 를 버린다.  안 버리면
        # eager 스텝이 옛 그래프를 재생만 해 생성이 롤아웃 녹화 안에서 처음 일어난다
        getattr(lg, "_rival_graphs", {}).pop(key, None)
    return list(gens)


def attach_dist(f, nm: str, verify: bool = True):
    """`fused_policy.FusedV2` 하나에 이산 표본 앞 · 뒤 생성 커널을 단다 -> (앞, 뒤)."""
    import fused_policy as FP
    g0 = Gen(FP.dist_pre, name=f"dist_pre_{nm}", verify=verify)
    g1 = Gen(FP.dist_post, name=f"dist_post_{nm}", verify=verify)
    f._dist = (g0, g1)
    return g0, g1


def apply_policy(vec, learners, verify: bool = True) -> None:
    """학습자 이산 표본의 앞 · 뒤를 생성 커널로 (`fused_policy.FusedV2._dist`).  logits 는 그대로 `fused_mlp` --
    갱신과 비트 같다 (PPO 첫 ratio = 1).  새 학습자 (다시 묶인 정책) 만 더 단다."""
    import my_network as N
    if N.CONTINUOUS:
        return
    gens = vec._kgen
    for L in learners:
        f = getattr(L.model.policy, "_fused_v2", None)
        if f is None or f._dist is not None or getattr(L.model.policy, "log_std", None) is not None:
            continue
        nm = f"{L.name}"
        g0, g1 = attach_dist(f, nm, verify)
        k = 0
        while f"learner[{nm}].dist_pre#{k}" in gens:
            k += 1
        gens[f"learner[{nm}].dist_pre#{k}"] = g0
        gens[f"learner[{nm}].dist_post#{k}"] = g1


def _rival_tag(key) -> str:
    """라이벌 열쇠 -> C 이름에 쓸 수 있는 짧은 꼬리.  묶음 열쇠 (`("grp", ...)`, 11-28) 는 해시로."""
    import hashlib
    if isinstance(key, tuple) and key and key[0] == "grp":
        return "g" + hashlib.sha1(repr(key).encode()).hexdigest()[:12]
    t = "_".join(str(x) for x in (key if isinstance(key, tuple) else (key,)))
    return "".join(c if (c.isalnum() or c == "_") else "_" for c in t)


def _rival_only(b) -> dict:
    """라이벌 입력 객체의 상태 자리 -- 자기 속성 + 소스가 읽는 `self.vec.<속성>` 만.  `vec` 를 통째로 훑으면
    판 기록 목록 (`_ep_buf` 등, 흩뜨리기 예열 줄 수천 개) 까지 상태로 들어 올려 붙잡는다 (환경 1,152 에서 +115 MiB,
    좌석 재배치마다 더, 11-26)."""
    import inspect
    import re
    src = ""
    for c in type(b).__mro__:
        try:
            src += inspect.getsource(c)
        except (OSError, TypeError):
            pass
    keys = {k for k in b.__dict__ if k != "vec"}
    keys |= {f"vec.{m}" for m in re.findall(r"self\.vec\.(\w+)", src)}
    return {0: keys}


class _Call:
    """`__call__` 만 생성 커널로, 나머지 속성은 원래 객체로 (객체의 `__call__` 은 인스턴스에 못 씌운다)."""

    def __init__(self, obj, fn):
        self._obj, self._fn = obj, fn

    def __call__(self, *a, **k):
        return self._fn(*a, **k)

    def __getattr__(self, k):
        return getattr(self._obj, k)


# ------------------------------------------------------------------------------------------ 자체 대조 (`--selftest`)

def selftest(n: int = 256, steps: int = 40, seed: int = 3) -> int:
    """GpuVec (관측 v9, 보상 플러그인, 판 기록 · 궤적 켬) 을 무작위 행동으로 굴리며 `targets` 자리마다 스텝마다 원래
    함수와 생성 커널을 같은 입력 · 같은 상태로 돌려 비트로 댄다 (상태는 원래 함수 쪽으로 이어 간다).  상대 둘 (self ·
    ace -- ace 는 엔진 앞 ace 덮기 길).  돌려주는 것 = 실패 수."""
    return sum(_selftest1(n, steps, seed, opp) for opp in ("self", "ace"))


def _selftest1(n, steps, seed, opponent) -> int:
    import traceback
    from gpu import vec as V
    v = V.GpuVec(n, device="cuda", opponent=opponent, t_max=6.0, seed=seed, graph="off", log_envs=min(64, n),
                 replay_env=0, bootstrap=True, obs_version=9)
    v.reset(seed=seed)
    stats = {}
    for nm, obj, attr, objs, kw in targets(v):
        fe = getattr(obj, attr)
        g = Gen(fe, objs=objs, name=nm.replace(".", "_"), **kw)
        s = stats.setdefault(nm, [0, 0, 0.0, None])

        def w(*a, _fe=fe, _g=g, _s=s, _objs=objs, **k):
            if _s[3] is not None or TRACING[0]:
                return _fe(*a, **k)
            st = snapshot(_objs, (a, k), only=_g.only)
            saved = [t.clone() for t in st]
            try:
                ok_o, ok_s, worst = check(_fe, _g, _objs, *a, **k)
                if _g.off:
                    _s[3] = _g.off
            except Exception as e:  # noqa: BLE001
                _s[3] = f"오류: {type(e).__name__}: {str(e)[:200]}"
                traceback.print_exc()
                ok_o = ok_s = True
                worst = 0.0
            if _s[3] is None:
                _s[0] += 1
                if not (ok_o and ok_s):
                    _s[1] += 1
                    _s[2] = max(_s[2], worst)
            for t, x in zip(st, saved):
                t.copy_(x)
            return _fe(*a, **k)
        setattr(obj, attr, w)
    rng = np.random.default_rng(1)
    for _ in range(steps):
        v.step(torch.as_tensor(rng.integers(0, 9, n)).to(v.device))
    torch.cuda.synchronize()
    print(f"\n=== 생성 커널 (gpu/kgen) 대 torch 판 -- 상대 {opponent}, 환경 {n} x {steps} 스텝 (부른 수 / 갈린 수 / 최대차) ===")
    bad = 0
    for k, (c, b, w, msg) in sorted(stats.items()):
        print(f"  {k:24s} {c:6d} {b:6d}  {w:.3e}  {msg or ''}")
        bad += b + (msg is not None) + (c == 0 and k not in ("vec.deltas_to_index",))
    print("  " + ("통과" if bad == 0 else "실패"))
    return int(bad > 0)

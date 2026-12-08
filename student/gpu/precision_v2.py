"""v2 정밀도 스위치 -- 몸통 GEMM 만 bf16, 나머지는 fp32.  `torch.compile` 포함.

v2 는 정책·가치 분리 [1024, 1024] 라 갱신 비용이 v1 의 예닐곱 배다 (근거는
`docs/학습_루프_속도.md` 9 절).  **몸통 GEMM 만 bf16 으로 내리고 미니배치 한
스텝 전체를 `torch.compile` 하면 갱신이 41.7 -> 25.0 초/이터 (-40 %)** 다.

    합성 v2 모양, 미니배치 65,536, 경사 960 회/이터 (Main 640 + 착취자 320)

        off (TF32, 지금 기본)      43.45 ms/경사   41.71 s   기준
        bf16 몸통                 29.49 ms/경사   28.31 s   -32 %
        compile (몸통만)           43.91 ms/경사   42.15 s     0 %   <- 범위가 좁으면 안 번다
        compile (스텝 전체)         41.21 ms/경사   39.56 s    -5 %
        bf16 + compile 몸통        29.39 ms/경사   28.21 s   -32 %
        bf16 + compile 스텝        25.99 ms/경사   24.95 s   -40 %  <- 이것을 써라

    🔴 **컴파일 범위가 값을 정한다.**  몸통(Linear+tanh)만 넘기면 **0 %** 다 --
    인덕터가 버는 것은 GEMM 이 아니라 손실·역전파의 elementwise 사슬 융합이라,
    순전파+손실+역전파+옵티마이저를 통째로 넘겨야 값이 나온다.

    정확도 (fp32 eager 기준, 합성 v2, 같은 가중치·같은 입력)

        TF32              logit 최대오차 3.254e-04   경사 cosine 0.999999936
        bf16 몸통          logit 최대오차 2.689e-03   경사 cosine 0.999994177
        compile (fp32)    logit 최대오차 0           경사 cosine 1.000000000
        bf16 + compile    logit 최대오차 2.689e-03   경사 cosine 0.999994177

    즉 **`torch.compile` 자체는 값을 한 비트도 안 바꾼다.**  수치를 바꾸는 것은
    bf16 하나뿐이고, 그 크기는 logit 상대오차 3.7e-03 · 경사 cosine 0.99999 다
    (60 경사 손실 곡선이 fp32 와 1.2e-05 차이로 갈라지지 않는다).

## 쓰는 법 (함수 셋)

```python
import precision_v2 as P

P.configure(bf16=True, compile=True, scope="step")   # 실행 시작에 한 번
print(P.describe())                                  # 로그에 한 줄 남겨라

# 1) 정책 몸통(정규화 + MLP) 순전파.  망을 만들 때 한 번 감싼다.
self.fwd_pi = P.wrap_body(self.pi_body.forward)      # fp32 텐서가 나온다
self.fwd_vf = P.wrap_body(self.vf_body.forward)

# 2) 미니배치 한 스텝 전체 (순전파+손실+역전파+clip+옵티마이저)
self._step = P.compile_step(self._step)

# 3) CUDA 그래프를 뜨기 **전에** 예열 -- 컴파일을 캡처 밖으로 낸다
P.warmup(self._step, idx, n=3)
```

* **꺼져 있으면 셋 다 받은 것을 그대로 돌려준다** (`wrap_body(f) is f`).
  그래서 v1 경로는 이 파일을 임포트해도 한 비트도 안 바뀐다 -- 실제로 v1 은
  임포트조차 안 한다.
* 머리(logits·value)·`log_prob`·엔트로피·`ratio`·value loss·aux loss·정규화
  통계 갱신은 전부 래퍼 **밖**이라 fp32 다.  `wrap_body` 가 결과를 fp32 로
  되돌려 주므로 뒤쪽 코드는 아무것도 안 바꿔도 된다.

## 반드시 지킬 것 셋

1. **롤아웃 순전파와 갱신이 같은 래퍼를 타야 한다.**  한쪽만 bf16 이면 PPO 첫
   미니배치의 `ratio = exp(log_prob - old_log_prob)` 가 1 에서 벗어난다 -- 그것은
   "정책이 움직였다" 는 거짓 신호라 첫 경사부터 오염된다.  자체 검사 3 절이
   이것을 잰다: **같은 경로면 `|ratio-1|` 최대 0 (비트까지 같다), 섞으면 2.2e-03**.
2. **CUDA 그래프를 뜨기 전에 `warmup()`.**  `torch.compile` 은 첫 호출에 컴파일을
   하는데 그것이 캡처 안에서 일어나면 캡처가 깨진다 (`gpu/vec.py:_capture` 가
   같은 이유로 예열을 세 번 돈다).  인덕터 자신의 cudagraphs 도 꺼 둔다
   (`configure` 가 한다) -- 안 끄면 우리 캡처와 부딪힌다.  `mode="reduce-overhead"`
   는 **쓰면 안 된다**, 그것이 안에서 CUDA 그래프를 뜬다.
   자체 검사 4 절이 bf16+compile 한 벌을 실제로 캡처해 **재생 vs eager 최대오차 0**
   과 "입력을 바꾸면 재생 결과도 바뀐다"를 확인한다.
3. **미니배치 모양이 둘이면 컴파일도 둘이다** (꽉 찬 65,536 과 꼬리).  기존
   업데이트 그래프도 같은 이유로 둘이니(`_Slot._graph` 의 `key`) 새로 생기는
   비용은 아니다.  다만 모양이 자꾸 바뀌면 dynamo 가 재컴파일 한도에 걸린다 --
   `dynamic=False` 로 박아 두었으니 모양을 고정해서 불러라.

## 자체 검사

    python gpu/precision_v2.py                 속도·오차·ratio=1·그래프 캡처
    python gpu/precision_v2.py --skip-compile  빠른 확인 (컴파일 항목 건너뜀)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch


@dataclass
class _Cfg:
    bf16: bool = False
    compile: bool = False
    #: `torch.compile` 의 mode.  기본(None)은 인덕터 기본 융합이고, 더 짜내려면
    #: "max-autotune-no-cudagraphs" -- **"reduce-overhead" 는 쓰면 안 된다**
    #: (그것이 안에서 CUDA 그래프를 뜨므로 우리 캡처와 부딪힌다).
    mode: str | None = None
    #: `torch.compile` 을 어디에 씌우나.  "body" 는 몸통만, "step" 은 미니배치
    #: 한 스텝 전체(순전파+손실+역전파+옵티마이저).  **넓을수록 많이 번다**
    #: (자체 검사 1 절: 몸통만 -0.5 %, 스텝 전체 -14 %).
    scope: str = "body"
    dtype: torch.dtype = torch.bfloat16


_CFG = _Cfg()


def configure(bf16: bool = False, compile: bool = False,
              mode: str | None = None, scope: str = "body") -> None:
    """실행 시작에 **한 번**.  `wrap_body` 를 부르기 전에 정해야 한다.

    인덕터가 자기 CUDA 그래프를 뜨지 않게 같이 꺼 둔다 -- 롤아웃(`GpuVec._capture`)
    과 갱신(`_Slot._graph`)이 이미 손으로 뜨고 있어서 겹치면 캡처가 깨진다.
    """
    _CFG.bf16 = bool(bf16)
    _CFG.compile = bool(compile)
    _CFG.mode = mode
    assert scope in ("body", "step"), scope
    _CFG.scope = scope
    if compile:
        try:
            import torch._inductor.config as ic
            ic.triton.cudagraphs = False
        except Exception:                       # noqa: BLE001 -- 버전 차이는 경고만
            pass


def is_on() -> bool:
    return _CFG.bf16 or _CFG.compile


def describe() -> str:
    if not is_on():
        return "precision_v2 off (fp32/TF32 경로 그대로)"
    return (f"precision_v2 bf16={'on' if _CFG.bf16 else 'off'} "
            f"compile={'on' if _CFG.compile else 'off'}"
            + (f" scope={_CFG.scope}" if _CFG.compile else "")
            + (f" mode={_CFG.mode}" if _CFG.mode else ""))


def _to_fp32(x):
    """몸통이 낸 것을 fp32 로 되돌린다.  머리와 손실이 fp32 여야 하기 때문."""
    if torch.is_tensor(x):
        return x.float() if x.dtype != torch.float32 else x
    if isinstance(x, (tuple, list)):
        return type(x)(_to_fp32(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_fp32(v) for k, v in x.items()}
    return x


def wrap_body(fn):
    """정책 **몸통** 순전파를 감싼다 (정규화 + Linear/tanh).  머리는 넣지 마라.

    꺼져 있으면 `fn` 을 **그대로** 돌려준다 -- v1 경로에 아무 효과가 없다.

    autocast 는 GEMM 계열(`linear`/`matmul`/`bmm`)만 bf16 으로 내린다.  관측
    정규화의 뺄셈·곱셈·`rsqrt` 는 입력 dtype 그대로라 **fp32 다** -- 정규화를
    이 안에 넣어도 통계가 bf16 으로 깎이지 않는다.  `tanh` 는 앞 Linear 의
    출력(bf16)을 받으므로 bf16 인데, 위 표의 -32 % 는 그 구성으로 잰 값이다.

    `cache_enabled=False` 다.  autocast 의 가중치 캐시는 CUDA 그래프 캡처와
    같이 쓰면 **캡처 당시의 bf16 사본**에 묶일 수 있다.  캐시를 끄면 캐스팅
    커널이 캡처 안에 들어가 재생마다 지금 fp32 가중치를 다시 내린다.  우리
    패턴(호출 하나에 가중치 한 번 사용)에서는 속도 차이도 없다.
    """
    if not is_on():
        return fn
    amp, dt = _CFG.bf16, _CFG.dtype

    def body(*a, **k):
        if amp:
            with torch.autocast("cuda", dt, cache_enabled=False):
                return fn(*a, **k)
        return fn(*a, **k)

    if _CFG.compile and _CFG.scope == "body":
        body = torch.compile(body, dynamic=False,
                             **({"mode": _CFG.mode} if _CFG.mode else {}))

    def wrapped(*a, **k):
        return _to_fp32(body(*a, **k))

    wrapped._precision_v2 = True               # 이미 감쌌나 보는 표시
    wrapped._inner = fn
    return wrapped


def compile_step(fn):
    """미니배치 한 스텝 전체를 `torch.compile` 한다 (`scope="step"` 일 때만).

    **몸통만 컴파일하면 거의 안 번다** -- 자체 검사에서 몸통만 -0.5 %, 스텝
    전체 -14 % 였다 (bf16 위에서).  인덕터가 버는 것은 GEMM 이 아니라 손실·
    역전파의 elementwise 사슬 융합이라, 넘기는 범위가 넓어야 값이 나온다.

    `scope="step"` 이면 `wrap_body` 는 컴파일을 안 하고 autocast 만 씌운다
    (중첩 컴파일을 피한다).  꺼져 있으면 `fn` 을 그대로 돌려준다.
    """
    if not (_CFG.compile and _CFG.scope == "step"):
        return fn
    out = torch.compile(fn, dynamic=False,
                        **({"mode": _CFG.mode} if _CFG.mode else {}))
    out._precision_v2 = True
    return out


def warmup(fn, *a, n: int = 3, **k):
    """CUDA 그래프를 뜨기 **전에** 돌려라.  컴파일·오토튠을 캡처 밖으로 낸다.

    `GpuVec._capture` / `_Slot._graph` 가 옆 스트림에서 예열하는 것과 같은 일이고,
    `torch.compile` 은 그 예열보다 **더 앞**에서 끝나 있어야 한다 (예열도 캡처
    직전이라 컴파일이 거기서 터지면 늦다).
    """
    out = None
    for _ in range(max(1, n)):
        out = fn(*a, **k)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out


# =============================================================================
# 자체 검사 -- 합성 v2 모양
# =============================================================================

OBS, PRIV, HID, ACT, AUX = 330, 18, 1024, 9, 6


def _make_net():
    import torch.nn as nn

    class Body(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.register_buffer("mean", torch.zeros(d))
            self.register_buffer("var", torch.ones(d))
            self.l1 = nn.Linear(d, HID)
            self.l2 = nn.Linear(HID, HID)

        def forward(self, x):
            x = (x - self.mean) * torch.rsqrt(self.var + 1e-8)
            return torch.tanh(self.l2(torch.tanh(self.l1(x))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi, self.vf = Body(OBS), Body(OBS + PRIV)
            self.action_net = nn.Linear(HID, ACT)
            self.value_net = nn.Linear(HID, 1)
            self.aux_pi = nn.Linear(HID, AUX)
            self.aux_vf = nn.Linear(HID, AUX)
            self.fpi = self.pi.forward
            self.fvf = self.vf.forward

        def bind(self):
            """v2 에이전트가 할 일을 흉내 낸다 -- 몸통 둘만 감싼다."""
            self.fpi = wrap_body(self.pi.forward)
            self.fvf = wrap_body(self.vf.forward)

        def heads(self, obs, priv):
            zp = self.fpi(obs)                       # fp32
            zv = self.fvf(torch.cat((obs, priv), 1))
            return zp, zv

    torch.manual_seed(0)
    return Net().to("cuda")


def _batch(n, g):
    return (torch.randn(n, OBS, device="cuda", generator=g),
            torch.randn(n, PRIV, device="cuda", generator=g),
            torch.randint(0, ACT, (n,), device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g),
            torch.randn(n, AUX, device="cuda", generator=g),
            (torch.rand(n, AUX, device="cuda", generator=g) < 0.7).float())


def _loss(net, b):
    """머리·손실은 전부 fp32 다 (몸통만 감싼 것을 확인하는 식이기도 하다)."""
    import torch.nn.functional as F
    obs, priv, act, old_lp, adv, tgt, msk = b
    zp, zv = net.heads(obs, priv)
    assert zp.dtype is torch.float32 and zv.dtype is torch.float32
    logits = net.action_net(zp)
    lp_all = torch.log_softmax(logits, -1)
    log_prob = lp_all.gather(1, act.unsqueeze(1)).squeeze(1)
    ent = -(lp_all.exp() * lp_all).sum(-1)
    values = net.value_net(zv).flatten()
    a = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = torch.exp(log_prob - old_lp)
    pg = -torch.min(a * ratio, a * torch.clamp(ratio, 0.8, 1.2)).mean()
    vl = F.mse_loss(adv, values)
    aux = (((net.aux_pi(zp) - tgt) ** 2 * msk).sum()
           + ((net.aux_vf(zv) - tgt) ** 2 * msk).sum()) / msk.sum().clamp(min=1)
    return pg + 0.5 * vl - 0.003 * ent.mean() + 0.1 * aux, logits, log_prob


def _speed(tag, bf16, comp, scope="body", n=65536, reps=12):
    import torch.nn as nn
    configure(bf16=bf16, compile=comp, scope=scope)
    net = _make_net()
    net.bind()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
    g = torch.Generator(device="cuda").manual_seed(0)
    b = _batch(n, g)

    def step():
        loss, _, _ = _loss(net, b)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

    step = compile_step(step)
    t0 = time.perf_counter()
    warmup(step, n=5)
    tc = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        step()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    ms = ts[len(ts) // 2] * 1e3
    print(f"  {tag:22s} {ms:7.2f} ms/경사   이터(960) {ms*960/1e3:6.2f} s"
          + (f"   준비 {tc:5.1f} s" if comp else ""))
    del net, opt, b
    torch.cuda.empty_cache()
    return ms


def _accuracy(n=16384):
    import torch.nn.functional as F
    configure()                                  # 꺼짐 = 기준
    net = _make_net()
    net.bind()
    assert not hasattr(net.fpi, "_precision_v2"), "꺼져 있으면 원본 그대로여야 한다"
    g = torch.Generator(device="cuda").manual_seed(1)
    b = _batch(n, g)

    def grads(tf32):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for p in net.parameters():
            p.grad = None
        loss, logits, _ = _loss(net, b)
        loss.backward()
        return (logits.detach().clone(),
                torch.cat([p.grad.flatten() for p in net.parameters()]).clone())

    l0, g0 = grads(False)
    print("  기준 = fp32 eager (TF32 off)")
    for tag, bf, cp, tf in (("TF32", False, False, True),
                            ("bf16 몸통", True, False, True),
                            ("compile (fp32)", False, True, False),
                            ("bf16 + compile", True, True, True)):
        configure(bf16=bf, compile=cp)
        net.bind()
        warmup(lambda: net.heads(b[0], b[1]), n=2)
        l, gr = grads(tf)
        me = float((l - l0).abs().max())
        cos = float(F.cosine_similarity(gr.double(), g0.double(), dim=0))
        print(f"    {tag:16s} logit 최대오차 {me:.3e}   경사 cosine {cos:.9f}")
    torch.backends.cuda.matmul.allow_tf32 = True
    del net, b
    torch.cuda.empty_cache()


def _ratio_one(n=16384):
    """첫 미니배치의 `ratio` -- 롤아웃과 갱신이 같은 경로면 정확히 1 이어야 한다."""
    configure(bf16=True, compile=False)
    net = _make_net()
    net.bind()
    g = torch.Generator(device="cuda").manual_seed(2)
    b = _batch(n, g)
    warmup(lambda: net.heads(b[0], b[1]), n=2)

    with torch.no_grad():                        # 롤아웃 -- bf16 경로
        _, _, lp_roll = _loss(net, b)
    b_same = b[:3] + (lp_roll,) + b[4:]
    with torch.no_grad():                        # 갱신 -- 같은 bf16 경로
        _, _, lp_upd = _loss(net, b_same)
    same = float((torch.exp(lp_upd - lp_roll) - 1).abs().max())

    configure(bf16=False, compile=False)         # 갱신만 fp32 로 섞어 본다
    net.bind()
    with torch.no_grad():
        _, _, lp_mix = _loss(net, b_same)
    mix = float((torch.exp(lp_mix - lp_roll) - 1).abs().max())
    print(f"    같은 경로 (롤아웃 bf16 / 갱신 bf16)  |ratio-1| 최대 {same:.3e}")
    print(f"    섞은 경로 (롤아웃 bf16 / 갱신 fp32)  |ratio-1| 최대 {mix:.3e}")
    ok = same == 0.0 and mix > 0.0
    print(f"    -> {'통과' if ok else '🔴 실패'}  "
          f"(같은 경로는 비트까지 같고, 섞으면 {mix:.1e} 만큼 어긋난다)")
    return ok


def _graph_capture(n=8192):
    """bf16 + compile 한 벌을 CUDA 그래프로 뜨고, 재생이 eager 와 같은지 본다."""
    configure(bf16=True, compile=True)
    net = _make_net()
    net.bind()
    g = torch.Generator(device="cuda").manual_seed(3)
    b = _batch(n, g)
    obs = b[0].clone()
    priv = b[1].clone()

    def fwd():
        zp, zv = net.heads(obs, priv)
        return net.action_net(zp) + net.value_net(zv)

    warmup(fwd, n=4)                             # 🔴 컴파일을 캡처 밖으로
    ref = fwd().detach().clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fwd()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = fwd()
    gr.replay()
    torch.cuda.synchronize()
    err = float((out - ref).detach().abs().max())
    print(f"    캡처 성공, 재생 vs eager 최대오차 {err:.3e}  "
          f"-> {'통과' if err == 0.0 else '🔴 값이 다르다'}")
    # 입력을 바꾸면 재생 결과도 바뀌어야 한다 (그래프가 죽은 값을 안 문다)
    obs.copy_(torch.randn_like(obs))
    gr.replay()
    torch.cuda.synchronize()
    moved = float((out - ref).detach().abs().max()) > 0
    print(f"    입력을 바꾸면 재생 결과도 바뀐다 -> {'통과' if moved else '🔴 굳었다'}")
    del net, b
    torch.cuda.empty_cache()
    return err == 0.0 and moved


def selftest(skip_compile: bool = False) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"precision_v2 자체 검사  (합성 v2: 입력 {OBS}+{PRIV}, 은닉 "
          f"[{HID},{HID}], 미니배치 65,536)\n")
    print("(1) 속도")
    _speed("off (TF32)", False, False)
    _speed("bf16 몸통", True, False)
    if not skip_compile:
        _speed("compile (몸통만)", False, True, "body")
        _speed("compile (스텝 전체)", False, True, "step")
        _speed("bf16 + compile 몸통", True, True, "body")
        _speed("bf16 + compile 스텝", True, True, "step")
    print("\n(2) 정확도")
    _accuracy()
    print("\n(3) ratio = 1  (롤아웃과 갱신이 같은 경로인가)")
    ok1 = _ratio_one()
    print("\n(4) CUDA 그래프 캡처 (bf16 + compile)")
    ok2 = True if skip_compile else _graph_capture()
    print("\n(5) 스위치를 끄면 아무 효과가 없다")
    configure()
    f = (lambda x: x)
    ok3 = wrap_body(f) is f
    print(f"    wrap_body(f) is f -> {'통과' if ok3 else '🔴 실패'}")
    print("\n=== " + ("통과" if (ok1 and ok2 and ok3) else "🔴 실패") + " ===")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-compile", action="store_true",
                    help="컴파일 항목을 건너뛴다 (빠른 확인용)")
    a = ap.parse_args()
    raise SystemExit(selftest(a.skip_compile))
